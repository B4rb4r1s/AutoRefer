"""Тесты пакетной обработки (Ф4, бриф §5) — BatchRunner с in-memory БД.

Живая БД НЕ используется (канон проекта: тесты — только на подмене).
"""
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pytest

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

from src.batch import BatchRunner  # noqa: E402
from src.extractors import build_registry  # noqa: E402
from src.extractors.base import BaseExtractor, ExtractedTerm  # noqa: E402

TEXT = ("Автоматическое реферирование научных публикаций опирается на "
        "извлечение ключевых терминов из дерева синтаксических зависимостей. "
        "Многофакторное ранжирование кандидатов использует признаки TF-IDF, "
        "C-value, TextRank и позиционный признак.")


class FakeDatabase:
    """In-memory подмена data/db.py Database (только используемые методы)."""

    def __init__(self, publications: List[dict],
                 author_keywords: Optional[Dict[int, List[str]]] = None):
        self.publications = publications
        self.author_keywords = author_keywords or {}
        self.method_ids: Dict[str, int] = {}
        self.method_names: Dict[int, str] = {}
        # pub_id -> список записей {word, weight, method_id}
        self.extracted: Dict[int, List[dict]] = defaultdict(list)
        self.closed = False

    def _filtered(self, source, tag):
        return [p for p in self.publications
                if (source is None or p.get("source") == source)
                and (tag is None or p.get("tag") == tag)]

    def count_publications_filtered(self, source=None, tag=None):
        return len(self._filtered(source, tag))

    def iter_publications_filtered(self, source=None, tag=None):
        yield from self._filtered(source, tag)

    def add_extraction_method(self, name, description=None):
        if name not in self.method_ids:
            new_id = len(self.method_ids) + 1
            self.method_ids[name] = new_id
            self.method_names[new_id] = name
        return self.method_ids[name]

    def get_keywords(self, publication_id, source=None):
        author = [{"word": w, "weight": None, "source": "author", "method": None}
                  for w in self.author_keywords.get(publication_id, [])]
        extracted = sorted(self.extracted[publication_id],
                           key=lambda r: -r["weight"])  # как ORDER BY weight DESC
        extracted = [{"word": r["word"], "weight": r["weight"],
                      "source": "extracted",
                      "method": self.method_names[r["method_id"]]}
                     for r in extracted]
        if source == "author":
            return author
        if source == "extracted":
            return extracted
        return author + extracted

    def delete_extracted_keywords(self, publication_id, extraction_method_id):
        self.extracted[publication_id] = [
            r for r in self.extracted[publication_id]
            if r["method_id"] != extraction_method_id]

    def add_extracted_keywords(self, publication_id, extraction_method_id,
                               keywords_with_weights: List[Tuple[str, float]]):
        for word, weight in keywords_with_weights:
            self.extracted[publication_id].append(
                {"word": word, "weight": weight,
                 "method_id": extraction_method_id})

    def close(self):
        self.closed = True


def make_pubs(n: int = 3) -> List[dict]:
    return [{"id": i + 1, "title": f"pub{i + 1}", "clean_text": TEXT,
             "full_text": TEXT, "source": "480", "tag": None}
            for i in range(n)]


def run_and_wait(runner: BatchRunner, **kwargs):
    defaults = dict(methods=["yake"], source="480", tag=None, top_k=5,
                    params=None, overwrite=False, limit=None, dsn=None)
    defaults.update(kwargs)
    task = runner.start(**defaults)
    task._thread.join(timeout=60)
    assert not task._thread.is_alive(), "задача не завершилась за 60 с"
    return task


@pytest.fixture
def fake_db():
    return FakeDatabase(make_pubs(3))


@pytest.fixture
def runner(fake_db):
    registry = build_registry(lambda: pytest.fail("dep_tree не должен вызываться"))
    return BatchRunner(registry, db_factory=lambda dsn: fake_db)


def test_batch_two_methods(runner, fake_db):
    task = run_and_wait(runner, methods=["yake", "rake"])
    assert task.status == "done"
    assert task.total == 6 and task.processed == 6
    assert task.methods_done == ["yake", "rake"]
    assert fake_db.closed
    # Термины записаны по обоим методам для каждой публикации
    for pub_id in (1, 2, 3):
        methods = {fake_db.method_names[r["method_id"]]
                   for r in fake_db.extracted[pub_id]}
        assert methods == {"yake", "rake"}
        for r in fake_db.extracted[pub_id]:
            assert 0.0 <= r["weight"] <= 1.0


def test_batch_skip_existing(runner, fake_db):
    run_and_wait(runner)
    counts = {p: len(fake_db.extracted[p]) for p in (1, 2, 3)}
    task2 = run_and_wait(runner)  # повторно, overwrite=False
    assert task2.status == "done"
    assert task2.skipped == 3 and task2.processed == 0
    assert {p: len(fake_db.extracted[p]) for p in (1, 2, 3)} == counts


def test_batch_overwrite(runner, fake_db):
    run_and_wait(runner)
    task2 = run_and_wait(runner, overwrite=True)
    assert task2.status == "done"
    assert task2.processed == 3 and task2.skipped == 0
    # Записи не задвоены: один набор терминов на метод
    for pub_id in (1, 2, 3):
        words = [r["word"] for r in fake_db.extracted[pub_id]]
        assert len(words) == len(set(words))


def test_batch_limit(runner, fake_db):
    task = run_and_wait(runner, methods=["yake", "rake"], limit=1)
    assert task.status == "done"
    assert task.total == 2 and task.processed == 2
    assert len(fake_db.extracted[1]) > 0
    assert len(fake_db.extracted[2]) == 0


def test_batch_empty_text_skipped(runner, fake_db):
    fake_db.publications[1]["clean_text"] = ""
    fake_db.publications[1]["full_text"] = "  "
    task = run_and_wait(runner)
    assert task.status == "done"
    assert task.processed == 2 and task.skipped == 1


def test_batch_cancel(fake_db):
    class SlowExtractor(BaseExtractor):
        name = "slow"

        def extract(self, text, top_k=None, params=None):
            time.sleep(0.2)
            return [ExtractedTerm(term="t", normalized="t", score=1.0)]

    fake_db.publications = make_pubs(50)
    runner = BatchRunner({"slow": SlowExtractor()},
                         db_factory=lambda dsn: fake_db)
    task = runner.start(methods=["slow"], source="480", tag=None, top_k=None,
                        params=None, overwrite=False, limit=None, dsn=None)
    time.sleep(0.3)
    runner.cancel(task.task_id)
    task._thread.join(timeout=30)
    assert task.status == "cancelled"
    assert 0 < task.processed < 50


def test_batch_db_failure_marks_failed(runner):
    def broken_factory(dsn):
        raise ConnectionError("нет подключения к БД")

    runner.db_factory = broken_factory
    task = run_and_wait(runner)
    assert task.status == "failed"
    assert "нет подключения" in task.error
