"""Тесты абляционного раннера (§4) — фейковый сервис + in-memory БД.

Живая БД/Stanza не используются. Фейковый сервис возвращает предсказания,
зависящие от оверрайдов конфигурации, чтобы метрики конфигураций отличались.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

from src.ablation import AblationRunner, CANONICAL_PRESETS, Configuration  # noqa: E402
from src.evaluation.matching import MatchMode  # noqa: E402
from tests.test_batch import FakeDatabase, make_pubs  # noqa: E402

GOLD = {1: ["ключевой термин", "метод извлечения"],
        2: ["нейронная сеть", "метод извлечения"],
        3: ["дерево зависимостей"]}


class FakeService:
    """extract() возвращает термины, зависящие от флагов конфигурации."""

    def extract(self, document, overrides):
        overrides = overrides or {}
        doc_id = int(document.doc_id)
        gold = GOLD.get(doc_id, [])
        terms = list(gold)
        # без обхода дерева — теряем один многословный термин
        if overrides.get("use_dep_candidates", True) is False and len(terms) > 1:
            terms = terms[1:]
        # без нормализации — формы, которые не совпадут с авторскими КС
        # (в жизни разница видна прежде всего под exact-режимом; здесь для
        #  детерминизма подставляем заведомо иную форму)
        if overrides.get("normalize_phrases", True) is False:
            terms = ["форма-в-тексте-" + str(i) for i in range(len(terms))]
        kws = [SimpleNamespace(normalized_surface_form=t) for t in terms]
        return SimpleNamespace(keywords=kws)


def make_db():
    return FakeDatabase(make_pubs(3), author_keywords=GOLD)


def run(runner, **kw):
    defaults = dict(configs=CANONICAL_PRESETS, source="480", tag=None,
                    limit=None, top_k=10, match_mode=MatchMode.LEMMA,
                    k_values=[5, 10], export=[], dsn=None)
    defaults.update(kw)
    task = runner.start(**defaults)
    task._thread.join(timeout=30)
    assert not task._thread.is_alive()
    return task


@pytest.fixture
def db():
    return make_db()


@pytest.fixture
def runner(db):
    return AblationRunner(lambda: FakeService(), db_factory=lambda dsn: db)


def test_canonical_run(runner, db):
    task = run(runner)
    assert task.status == "done"
    assert task.num_documents == 3            # все с авторскими КС
    assert task.total == 4 * 3 and task.processed == 12
    assert [r["method"] for r in task.results] == \
        ["Полная", "Без обхода дерева", "Без нормализации", "Только дерево"]
    by = {r["method"]: r for r in task.results}
    # Полная — идеальное покрытие; без нормализации — 0 (леммы не совпадают)
    assert by["Полная"]["coverage"] == pytest.approx(1.0)
    assert by["Без нормализации"]["coverage"] == pytest.approx(0.0)
    # Без обхода дерева хуже полной по покрытию
    assert by["Без обхода дерева"]["coverage"] < by["Полная"]["coverage"]
    assert db.closed


def test_config_order_preserved(runner):
    custom = [Configuration("A", {"normalize_phrases": False}),
              Configuration("B", {})]
    task = run(runner, configs=custom)
    assert [r["method"] for r in task.results] == ["A", "B"]


def test_limit(runner):
    task = run(runner, limit=1)
    assert task.num_documents == 1
    assert task.total == 4 * 1


def test_export_files(runner, tmp_path, monkeypatch):
    import src.ablation as abl
    monkeypatch.setattr(abl, "MODULE_ROOT", tmp_path, raising=False)
    # export пишет в results/ablation/<ts> под MODULE_ROOT из evaluation.runner;
    # проверяем, что файлы созданы и непусты
    task = run(runner, export=["csv", "markdown"])
    assert task.status == "done"
    assert len(task.export_files) == 3  # csv + md + summary.json
    for p in task.export_files:
        assert Path(p).exists() and Path(p).stat().st_size > 0


def test_cancel(db):
    import time

    class SlowService:
        def extract(self, document, overrides):
            time.sleep(0.1)
            return SimpleNamespace(keywords=[])

    db2 = FakeDatabase(make_pubs(20),
                       author_keywords={i: ["x"] for i in range(1, 21)})
    runner = AblationRunner(lambda: SlowService(), db_factory=lambda dsn: db2)
    task = runner.start(configs=CANONICAL_PRESETS, source="480", tag=None,
                        limit=None, top_k=10, match_mode=MatchMode.LEMMA,
                        k_values=[5], export=[], dsn=None)
    time.sleep(0.3)
    runner.cancel(task.task_id)
    task._thread.join(timeout=30)
    assert task.status == "cancelled"
    assert 0 < task.processed < 80


def test_db_failure(runner):
    def broken(dsn):
        raise ConnectionError("нет БД")
    runner.db_factory = broken
    task = run(runner)
    assert task.status == "failed"
    assert "нет БД" in task.error
