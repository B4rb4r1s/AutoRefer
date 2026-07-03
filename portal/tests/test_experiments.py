"""test_experiments.py — пакетный эксперимент Ф3 на фейках (без сети и БД).

Запуск (WSL, venv .auref; plain-скрипт или pytest):
    ./.auref/bin/python portal/tests/test_experiments.py

Переиспользует FakePortalDB и записывающие Dummy-клиенты из test_orchestrator;
проверяет резолв выборки, прогон нескольких документов, агрегаты, CSV, мягкую
отмену и учёт ошибок отдельных документов.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

_PORTAL_ROOT = Path(__file__).resolve().parents[1]  # portal/
if str(_PORTAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_PORTAL_ROOT))

from src.clients import DummyKGSClient, UpstreamError  # noqa: E402
from src.experiments import (inner_config, resolve_selection,  # noqa: E402
                             run_experiment, wrap_experiment_config)
from src.results import build_rows, rows_to_csv  # noqa: E402
from src.schemas import CorpusSelection, RunConfig  # noqa: E402
from test_orchestrator import FakePortalDB, RecordingKGS, RecordingKWE  # noqa: E402

TEXT = "Документ корпуса для пакетного эксперимента портала. " * 4


def _db_with_corpus(n: int) -> FakePortalDB:
    db = FakePortalDB()
    for i in range(n):
        db.publications[500 + i] = {
            "id": 500 + i, "title": f"Статья {i}", "full_text": TEXT + str(i),
            "clean_text": None, "tag": "ИТ", "source": "480"}
    return db

# list_publications фейку нужен для resolve_selection по фильтрам.
def _list_publications(self, source=None, tag=None, limit=None, offset=0):
    items = [p for p in self.publications.values()
             if (source is None or p["source"] == source)
             and (tag is None or p["tag"] == tag)]
    items.sort(key=lambda p: p["id"])
    return items[:limit] if limit else items


FakePortalDB.list_publications = _list_publications


class FlakyKGS(DummyKGSClient):
    """Итерация падает на конкретной публикации (эмуляция сбоя апстрима)."""
    def __init__(self, fail_pub):
        self.fail_pub = fail_pub

    def iterate(self, original_text, keywords, profile_id, **kwargs):
        if kwargs.get("publication_id") == self.fail_pub:
            raise UpstreamError("KGS", "сбой на документе")
        return super().iterate(original_text, keywords, profile_id, **kwargs)


def _config(**over):
    return RunConfig(profile_id="p1", **over)


def test_resolve_selection_filters_and_ids():
    db = _db_with_corpus(5)
    ids = resolve_selection(db, CorpusSelection(source="480", tag="ИТ"))
    assert ids == [500, 501, 502, 503, 504]
    assert resolve_selection(db, CorpusSelection(limit=2, source="480")) == [500, 501]
    # Явные id перекрывают фильтры и сохраняют порядок/дедуп.
    assert resolve_selection(db, CorpusSelection(ids=[503, 500, 503])) == [503, 500]


def test_experiment_runs_all_documents():
    db = _db_with_corpus(3)
    kwe, kgs = RecordingKWE(), RecordingKGS()
    pub_ids = resolve_selection(db, CorpusSelection(source="480"))
    exp_id = db.create_run("experiment",
                           wrap_experiment_config(_config(), CorpusSelection(source="480")))
    with tempfile.TemporaryDirectory() as tmp:
        run_experiment(db, kwe, kgs, exp_id, _config().model_dump(), pub_ids, Path(tmp))
        csv_path = Path(tmp) / f"experiment_{exp_id}.csv"
        assert csv_path.exists()
        csv_text = csv_path.read_text(encoding="utf-8")

    exp = db.runs[exp_id]
    assert exp["status"] == "done"
    r = exp["result"]
    assert r["total"] == 3 and r["processed"] == 3 and r["failed"] == 0
    assert r["mean_q"] == 0.9 and r["share_c1"] == 1.0
    assert r["by_class"] == {"c1": 3}
    # Три элемента-прогона под родителем, каждый done.
    items = [v for v in db.runs.values() if v["kind"] == "experiment_item"]
    assert len(items) == 3 and all(i["status"] == "done" for i in items)
    assert all(i["parent_id"] == exp_id for i in items)
    # CSV: заголовок + строка на документ.
    lines = csv_text.strip().splitlines()
    assert len(lines) == 4 and lines[0].startswith("run_id,publication_id")
    assert kgs.calls[0]["endpoint"] == "iterate"


def test_experiment_counts_failures():
    db = _db_with_corpus(3)
    pub_ids = resolve_selection(db, CorpusSelection(source="480"))
    exp_id = db.create_run("experiment", wrap_experiment_config(
        _config(), CorpusSelection(source="480")))
    with tempfile.TemporaryDirectory() as tmp:
        run_experiment(db, RecordingKWE(), FlakyKGS(fail_pub=501),
                       exp_id, _config().model_dump(), pub_ids, Path(tmp))
    r = db.runs[exp_id]["result"]
    assert r["processed"] == 3 and r["failed"] == 1
    # Средние считаются только по успешным (2 из 3).
    assert r["share_c1"] == 1.0 and r["by_class"] == {"c1": 2}


def test_experiment_soft_cancel():
    db = _db_with_corpus(4)
    pub_ids = resolve_selection(db, CorpusSelection(source="480"))
    exp_id = db.create_run("experiment", wrap_experiment_config(
        _config(), CorpusSelection(source="480")))

    # После обработки первого документа оператор отменяет эксперимент.
    orig_finish = db.finish_run
    processed_pubs = []

    def hook_finish(run_id, result):
        orig_finish(run_id, result)
        if db.runs[run_id]["kind"] == "experiment_item":
            processed_pubs.append(run_id)
            if len(processed_pubs) == 1:
                db.cancel_run(exp_id)
    db.finish_run = hook_finish

    with tempfile.TemporaryDirectory() as tmp:
        run_experiment(db, RecordingKWE(), RecordingKGS(),
                       exp_id, _config().model_dump(), pub_ids, Path(tmp))

    exp = db.runs[exp_id]
    assert exp["status"] == "cancelled"           # статус не перетёрт в done
    assert exp["result"]["cancelled"] is True
    # Обработан только первый документ, остальные не запускались.
    items = [v for v in db.runs.values() if v["kind"] == "experiment_item"]
    assert len(items) == 1


def test_inner_config_unwraps():
    cfg = _config(use_feedback=False)
    wrapped = wrap_experiment_config(cfg, CorpusSelection(source="480"))
    assert inner_config(wrapped)["profile_id"] == "p1"
    assert inner_config(wrapped)["use_feedback"] is False
    # Плоская форма (одиночный прогон) возвращается как есть.
    assert inner_config(cfg.model_dump())["profile_id"] == "p1"


def test_csv_rows_shape():
    db = _db_with_corpus(2)
    pub_ids = resolve_selection(db, CorpusSelection(source="480"))
    exp_id = db.create_run("experiment", wrap_experiment_config(
        _config(use_feedback=False), CorpusSelection(source="480")))
    with tempfile.TemporaryDirectory() as tmp:
        run_experiment(db, RecordingKWE(), RecordingKGS(),
                       exp_id, _config(use_feedback=False).model_dump(),
                       pub_ids, Path(tmp))
    rows = build_rows(db, exp_id)
    assert len(rows) == 2
    assert rows[0]["publication_id"] == 500 and rows[0]["class"] == "c1"
    assert rows[0]["q"] == 0.9 and rows[0]["status"] == "done"
    assert "run_id,publication_id,status,class,q" in rows_to_csv(rows)


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"PASS  {test.__name__}")
        except Exception as exc:                       # noqa: BLE001
            failed += 1
            print(f"FAIL  {test.__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
