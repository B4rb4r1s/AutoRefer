"""Тесты анализа вклада стратегий по origin (M1).

Фейковый сервис возвращает пул кандидатов с origin и score; сценарий
детерминирован, значения посчитаны вручную (режим exact).
"""
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

from src.origin_analysis import OriginRunner  # noqa: E402
from src.evaluation.matching import MatchMode  # noqa: E402
from tests.test_batch import FakeDatabase, make_pubs  # noqa: E402

GOLD = {1: ["термин а", "термин б", "термин в"], 2: ["термин г"]}

# Пул на документ: (нормализованная форма, origin, score)
POOL = {
    1: [("термин а", ["dep"], 0.9),        # g1: dep-эксклюзивно
        ("термин б", ["ngram"], 0.8),      # g2: ngram + (ниже)
        ("термин б", ["dep"], 0.05),       # g2: dep-вариант ниже порога выдачи
        ("термин в", ["single"], 0.2)],    # g3: single-эксклюзивно
    2: [("термин г", ["dep"], 0.5)],       # g4: dep-эксклюзивно
}


class FakeOriginService:
    def extract(self, document, overrides):
        items = POOL.get(int(document.doc_id), [])
        kws = [SimpleNamespace(normalized_surface_form=f, origin=o, score=s)
               for f, o, s in items]
        return SimpleNamespace(keywords=kws)


def make_db():
    return FakeDatabase(make_pubs(2), author_keywords=GOLD)


def run(runner, **kw):
    d = dict(source="480", tag=None, limit=None, top_k=20,
             match_modes=[MatchMode.EXACT], export=[], dsn=None)
    d.update(kw)
    task = runner.start(**d)
    task._thread.join(timeout=30)
    assert not task._thread.is_alive()
    return task


@pytest.fixture
def db():
    return make_db()


@pytest.fixture
def runner(db):
    return OriginRunner(lambda: FakeOriginService(), db_factory=lambda dsn: db)


def test_generative_vs_delivered(runner, db):
    task = run(runner)
    assert task.status == "done"
    assert task.num_documents == 2 and task.processed == 2
    res = task.results[0]
    assert res["match_mode"] == "exact"

    gen = res["generative"]
    # matched: все 4 авторских КС покрыты
    assert gen["matched"] == 4 and gen["total_gold"] == 4
    # g1,g4 — dep-эксклюзивно; g3 — single; g2 — совместное (dep+ngram)
    assert gen["exclusive"]["dep"] == 2
    assert gen["exclusive"]["single"] == 1
    assert gen["exclusive"].get("ngram", 0) == 0
    assert gen["shared"] == 1
    assert gen["exclusive_share_of_matched"]["dep"] == pytest.approx(0.5)

    deliv = res["delivered"]
    # dep-вариант "термин б" (0.05) ниже порога 0.1 -> g2 становится ngram-эксклюзивным
    assert deliv["exclusive"]["dep"] == 2      # g1, g4
    assert deliv["exclusive"]["ngram"] == 1    # g2
    assert deliv["exclusive"]["single"] == 1   # g3
    assert deliv["shared"] == 0
    assert db.closed


def test_multiple_modes(runner):
    task = run(runner, match_modes=[MatchMode.EXACT, MatchMode.LEMMA])
    assert [r["match_mode"] for r in task.results] == ["exact", "lemma"]


def test_export(runner):
    task = run(runner, export=["csv", "markdown"])
    assert task.status == "done"
    assert len(task.export_files) == 3  # json + csv + md
    for p in task.export_files:
        assert Path(p).exists() and Path(p).stat().st_size > 0
    # в CSV есть строки generative/delivered
    csv = Path([p for p in task.export_files if p.endswith(".csv")][0]).read_text(encoding="utf-8")
    assert "generative" in csv and "delivered" in csv


def test_cancel():
    class SlowService:
        def extract(self, document, overrides):
            time.sleep(0.1)
            return SimpleNamespace(keywords=[])
    db2 = FakeDatabase(make_pubs(30), author_keywords={i: ["x"] for i in range(1, 31)})
    runner = OriginRunner(lambda: SlowService(), db_factory=lambda dsn: db2)
    task = runner.start(source="480", tag=None, limit=None, top_k=20,
                        match_modes=[MatchMode.EXACT], export=[], dsn=None)
    time.sleep(0.3)
    runner.cancel(task.task_id)
    task._thread.join(timeout=30)
    assert task.status == "cancelled"
    assert 0 < task.processed < 30


def test_db_failure(runner):
    runner.db_factory = lambda dsn: (_ for _ in ()).throw(ConnectionError("нет БД"))
    task = run(runner)
    assert task.status == "failed"
    assert "нет БД" in task.error
