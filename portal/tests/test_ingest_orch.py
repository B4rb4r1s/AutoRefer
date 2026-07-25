"""test_ingest_orch.py — оркестрация загрузки И1 на фейках (без сети, без БД).

Запуск (WSL, venv .auref):
    ./.auref/bin/python portal/tests/test_ingest_orch.py

Логика preview/commit проверяется на FakeIngestDB (in-memory) и реальных PDF
корпуса (пропуск без него). Стейджинг — во временном каталоге.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

_PORTAL_ROOT = Path(__file__).resolve().parents[1]  # portal/
if str(_PORTAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_PORTAL_ROOT))

from src.ingest import commit_batch, preview_batch  # noqa: E402
from test_orchestrator import FakePortalDB  # noqa: E402

_CORPUS = (_PORTAL_ROOT.parent / "data" / "2026-04_PDF" / "SID2SUBSCR")


class FakeIngestDB(FakePortalDB):
    """FakePortalDB + слой загрузки (content_hash-дедуп, вставка публикаций)."""

    def __init__(self):
        super().__init__()
        self._hashes: set[str] = set()

    def hashes_present(self, hashes):
        return {h for h in hashes if h in self._hashes}

    def add_ingested_publication(self, title, full_text, clean_text, source,
                                 tag, content_hash):
        pid = self.add_publication(title=title, full_text=full_text,
                                   clean_text=clean_text, source=source, tag=tag)
        if content_hash:
            self._hashes.add(content_hash)
        return pid


def _sample_pdfs(n: int) -> list:
    if not _CORPUS.is_dir():
        return []
    return list(_CORPUS.rglob("*.pdf"))[:n]


def test_preview_and_commit_real_pdf():
    pdfs = _sample_pdfs(2)
    if len(pdfs) < 2:
        print("SKIP test_preview_and_commit_real_pdf: корпус 2026-04_PDF отсутствует")
        return
    db = FakeIngestDB()
    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp)
        run_id = db.create_run("ingest", {"mode": "upload"})
        sources = [(str(p), p.name) for p in pdfs]
        preview_batch(db, run_id, sources, staging)

        run = db.runs[run_id]
        assert run["status"] == "done", run.get("error")
        manifest = run["result"]["manifest"]
        assert len(manifest) == 2
        assert all(e["ok"] for e in manifest)
        assert all(e["hash"] and e["title"] and e["staged"] for e in manifest)
        assert not any(e["dup_in_db"] for e in manifest)      # корпус пуст в фейке
        # Стейджинг .txt на диске, исходные .pdf удалены.
        assert (staging / f"batch_{run_id}" / "0.txt").exists()
        assert not (staging / f"batch_{run_id}" / "raw").exists()

        selection = {0: {"include": True}, 1: {"include": True}}
        summary = commit_batch(db, run_id, source="ingest-test", tag="ИТ",
                               selection=selection, staging_root=staging)
    assert summary["committed"] == 2 and summary["skipped"] == 0
    # Публикации созданы с нужным source; ingest_item на каждый документ.
    pubs = [p for p in db.publications.values() if p["source"] == "ingest-test"]
    assert len(pubs) == 2
    items = [r for r in db.runs.values() if r["kind"] == "ingest_item"]
    assert len(items) == 2 and all(i["status"] == "done" for i in items)


def test_dedup_within_batch_and_db():
    pdfs = _sample_pdfs(1)
    if not pdfs:
        print("SKIP test_dedup_within_batch_and_db: корпус отсутствует")
        return
    db = FakeIngestDB()
    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp)
        run_id = db.create_run("ingest", {"mode": "upload"})
        p = pdfs[0]
        # один и тот же файл дважды → второй помечается дублем внутри партии.
        preview_batch(db, run_id, [(str(p), p.name), (str(p), p.name)], staging)
        manifest = db.runs[run_id]["result"]["manifest"]
        assert manifest[0]["dup_in_batch"] is False
        assert manifest[1]["dup_in_batch"] is True

        # Коммит: дубль не записывается (по умолчанию include=not dup).
        summary = commit_batch(db, run_id, source="ingest-test", tag=None,
                               selection={}, staging_root=staging)
        assert summary["committed"] == 1

        # Повторная партия того же файла → dup_in_db (уже в корпусе).
        run2 = db.create_run("ingest", {"mode": "upload"})
        preview_batch(db, run2, [(str(p), p.name)], staging)
        assert db.runs[run2]["result"]["manifest"][0]["dup_in_db"] is True


def test_commit_respects_deselection():
    pdfs = _sample_pdfs(2)
    if len(pdfs) < 2:
        print("SKIP test_commit_respects_deselection: корпус отсутствует")
        return
    db = FakeIngestDB()
    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp)
        run_id = db.create_run("ingest", {"mode": "upload"})
        preview_batch(db, run_id, [(str(p), p.name) for p in pdfs], staging)
        # Явно исключаем первый, второй с переопределённым заголовком.
        selection = {0: {"include": False},
                     1: {"include": True, "title": "Мой заголовок"}}
        summary = commit_batch(db, run_id, source="ingest-test", tag=None,
                               selection=selection, staging_root=staging)
    assert summary["committed"] == 1 and summary["skipped"] == 1
    titles = [p["title"] for p in db.publications.values()
              if p["source"] == "ingest-test"]
    assert titles == ["Мой заголовок"]


def test_commit_uses_edited_text_and_read_item_text():
    from src.ingest import read_item_text
    pdfs = _sample_pdfs(1)
    if not pdfs:
        print("SKIP test_commit_uses_edited_text: корпус отсутствует")
        return
    db = FakeIngestDB()
    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp)
        run_id = db.create_run("ingest", {"mode": "upload"})
        preview_batch(db, run_id, [(str(pdfs[0]), pdfs[0].name)], staging)
        manifest = db.runs[run_id]["result"]["manifest"]

        # read_item_text: полный очищенный текст есть; несуществующий idx → None.
        full = read_item_text(run_id, 0, manifest, staging)
        assert full and len(full) > 50
        assert read_item_text(run_id, 999, manifest, staging) is None

        # Коммит с правленым текстом → он идёт в clean_text; full_text сырой.
        edited = "ПРАВЛЕНЫЙ оператором связный текст документа для проверки."
        commit_batch(db, run_id, source="ingest-test", tag=None,
                     selection={0: {"include": True, "text": edited}},
                     staging_root=staging)
    pubs = [p for p in db.publications.values() if p["source"] == "ingest-test"]
    assert len(pubs) == 1
    assert pubs[0]["clean_text"] == edited
    assert pubs[0]["full_text"] != edited          # сырой текст сохранён отдельно


def test_preview_handles_bad_file():
    db = FakeIngestDB()
    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp)
        bad = staging / "not_a.pdf"
        bad.write_bytes(b"%PDF-broken\nnonsense")       # не настоящий PDF
        run_id = db.create_run("ingest", {"mode": "upload"})
        preview_batch(db, run_id, [(str(bad), "not_a.pdf")], staging)
    run = db.runs[run_id]
    assert run["status"] == "done"                       # партия не падает
    entry = run["result"]["manifest"][0]
    assert entry["ok"] is False and entry.get("error")
    assert run["result"]["failed"] == 1


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"PASS  {test.__name__}")
        except Exception as exc:                         # noqa: BLE001
            failed += 1
            print(f"FAIL  {test.__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
