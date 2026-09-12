"""test_orchestrator.py — сквозной сценарий Ф1 на фейках (без сети и БД).

Запуск (WSL, venv .auref; plain-скрипт или pytest):
    ./.auref/bin/python portal/tests/test_orchestrator.py

FakePortalDB — in-memory замена слоя portal_runs + публикаций/терминов;
клиенты — Dummy из src.clients, обёрнутые записью вызовов. Проверяются оба
пути генерации, режим без КС, ошибка апстрима, мягкая отмена, очистка текста.
"""

from __future__ import annotations

import sys
from pathlib import Path

_PORTAL_ROOT = Path(__file__).resolve().parents[1]  # portal/
if str(_PORTAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_PORTAL_ROOT))

from src.clients import DummyKGSClient, DummyKWEClient, UpstreamError  # noqa: E402
from src.orchestrator import PORTAL_SOURCE, execute_run  # noqa: E402
from src.schemas import RunConfig, RunRequest, TermsSource, Theta0  # noqa: E402

TEXT = ("Автоматическое реферирование научных публикаций опирается на "
        "извлечение ключевых терминов и итерационную генерацию рефератов "
        "с диагностической обратной связью по классам качества. " * 3)


class FakePortalDB:
    """In-memory реализация методов, которые зовут orchestrator/tasks."""

    def __init__(self):
        self.runs: dict[int, dict] = {}
        self.publications: dict[int, dict] = {}
        self.methods: dict[str, int] = {}
        self.extracted: list[tuple[int, int, list]] = []
        self._next_run = 1
        self._next_pub = 100
        self.after_extract_hook = None

    # — прогоны —
    def create_run(self, kind, config, publication_id=None, parent_id=None):
        run_id = self._next_run
        self._next_run += 1
        self.runs[run_id] = {
            "id": run_id, "kind": kind, "status": "pending", "config": config,
            "publication_id": publication_id, "parent_id": parent_id,
            "result": None, "progress": None, "error": None}
        return run_id

    def start_run(self, run_id):
        self.runs[run_id]["status"] = "running"

    def get_run(self, run_id):
        return self.runs.get(run_id)

    def get_run_status(self, run_id):
        return self.runs[run_id]["status"]

    def set_result(self, run_id, result):
        self.runs[run_id]["result"] = result

    def list_runs(self, kind=None, status=None, parent_id=None, limit=50, offset=0):
        rows = [r for r in self.runs.values()
                if (kind is None or r["kind"] == kind)
                and (status is None or r["status"] == status)
                and (parent_id is None or r["parent_id"] == parent_id)]
        rows.sort(key=lambda r: r["id"], reverse=True)   # как реальный (id DESC)
        return len(rows), rows[offset:offset + limit]

    def update_progress(self, run_id, progress):
        self.runs[run_id]["progress"] = progress

    def set_run_publication(self, run_id, publication_id):
        self.runs[run_id]["publication_id"] = publication_id

    def finish_run(self, run_id, result):
        self.runs[run_id].update(status="done", result=result)

    def fail_run(self, run_id, error, result=None):
        self.runs[run_id].update(status="error", error=error)
        if result is not None:
            self.runs[run_id]["result"] = result

    def cancel_run(self, run_id):
        self.runs[run_id]["status"] = "cancelled"
        return True

    # — публикации/термины —
    def add_publication(self, title, full_text, clean_text=None, tag=None,
                        source=None):
        pub_id = self._next_pub
        self._next_pub += 1
        self.publications[pub_id] = {
            "id": pub_id, "title": title, "full_text": full_text,
            "clean_text": clean_text, "tag": tag, "source": source}
        return pub_id

    def get_publication(self, publication_id):
        return self.publications.get(publication_id)

    def add_extraction_method(self, name, description=None):
        self.methods.setdefault(name, len(self.methods) + 1)
        return self.methods[name]

    def add_extracted_keywords(self, publication_id, method_id, pairs):
        self.extracted.append((publication_id, method_id, list(pairs)))
        if self.after_extract_hook:
            self.after_extract_hook()


class RecordingKWE(DummyKWEClient):
    def __init__(self):
        self.calls = []

    def extract(self, text, **kwargs):
        self.calls.append({"text": text, **kwargs})
        return super().extract(text, **kwargs)


class RecordingKGS(DummyKGSClient):
    def __init__(self):
        self.calls = []

    def summarize(self, original_text, keywords, profile_id, **kwargs):
        self.calls.append({"endpoint": "summarize",
                           "original_text": original_text,
                           "keywords": keywords, **kwargs})
        return super().summarize(original_text, keywords, profile_id, **kwargs)

    def iterate(self, original_text, keywords, profile_id, **kwargs):
        self.calls.append({"endpoint": "iterate",
                           "original_text": original_text,
                           "keywords": keywords, **kwargs})
        return super().iterate(original_text, keywords, profile_id, **kwargs)


class FailingKGS(DummyKGSClient):
    def iterate(self, *args, **kwargs):
        raise UpstreamError("KGS", "недоступен (тест)")


def _setup(config=None, **request_kwargs):
    db, kwe, kgs = FakePortalDB(), RecordingKWE(), RecordingKGS()
    config = config or RunConfig(profile_id="p1")
    request = RunRequest(config=config, **(request_kwargs or {"text": TEXT}))
    run_id = db.create_run("single", config.model_dump(),
                           publication_id=request.publication_id)
    return db, kwe, kgs, run_id, request


def test_new_text_iterative_full_flow():
    db, kwe, kgs, run_id, request = _setup(text=TEXT)
    execute_run(db, kwe, kgs, run_id, request)

    run = db.runs[run_id]
    assert run["status"] == "done", run["error"]
    # Публикация создана с source=portal и привязана к прогону.
    pub = db.publications[run["publication_id"]]
    assert pub["source"] == PORTAL_SOURCE and pub["full_text"] == TEXT
    # Термины извлечены и сохранены (метод по конвенции KWE).
    assert kwe.calls and db.extracted
    assert "dep_tree" in db.methods
    # KGS получил термины и позван итерационно.
    call = kgs.calls[0]
    assert call["endpoint"] == "iterate" and call["keywords"]
    assert call["use_feedback"] is True and call["publication_id"] == pub["id"]
    # Итог: единая форма + тайминги всех шагов.
    result = run["result"]
    assert result["summary"] and result["class"] == "c1"
    assert result["trajectory"] and result["iterations"] == 1
    assert result["keywords"][0]["term"]
    for key in ("extract_s", "generate_s", "total_s"):
        assert key in result["timings"], result["timings"]
    assert run["progress"] == {"step": "generate"}


def test_english_run_skips_kwe_and_single_pass():
    # EN-режим: KWE не вызывается, генерация однопроходная (summarize) с lang=en,
    # диагноз пуст. Профиль не требуется (валидатор RunConfig разрешает None).
    cfg = RunConfig(lang="en", use_keywords=True, use_feedback=True)
    db, kwe, kgs, run_id, request = _setup(config=cfg, text=TEXT)
    execute_run(db, kwe, kgs, run_id, request)

    run = db.runs[run_id]
    assert run["status"] == "done", run["error"]
    assert kwe.calls == [] and db.extracted == []      # KWE не тронут
    call = kgs.calls[0]
    assert call["endpoint"] == "summarize"             # однопроходно
    assert call["lang"] == "en" and call["keywords"] == []
    result = run["result"]
    assert result["summary"]
    assert result["class"] is None and result["q"] is None and result["z"] is None
    assert result["keywords"] == []


def test_publication_single_pass_uses_clean_text():
    db, kwe, kgs, _, _ = _setup()
    pub_id = db.add_publication("т", full_text="сырой " + TEXT,
                                clean_text="чистый " + TEXT, source="480")
    config = RunConfig(profile_id="p1", use_feedback=False,
                       theta0=Theta0(k=5))
    request = RunRequest(publication_id=pub_id, config=config)
    run_id = db.create_run("single", config.model_dump(),
                           publication_id=pub_id)
    execute_run(db, kwe, kgs, run_id, request)

    run = db.runs[run_id]
    assert run["status"] == "done", run["error"]
    call = kgs.calls[0]
    # Однопроходная генерация → /summarize, текст — clean_text.
    assert call["endpoint"] == "summarize"
    assert call["original_text"].startswith("чистый ")
    assert call["theta"] == {"k": 5}
    result = run["result"]
    assert result["iterations"] == 1 and result["stop_reason"] is None
    assert result["trajectory"] is None


def test_no_keywords_skips_kwe():
    config = RunConfig(profile_id="p1", use_keywords=False,
                       preset="E3")
    db, kwe, kgs, run_id, request = _setup(config=config, text=TEXT)
    execute_run(db, kwe, kgs, run_id, request)

    assert db.runs[run_id]["status"] == "done"
    assert kwe.calls == [] and db.extracted == []
    call = kgs.calls[0]
    assert call["keywords"] == [] and call["use_keywords"] is False
    assert db.runs[run_id]["result"]["keywords"] == []


def test_upstream_error_marks_run_failed():
    db, kwe, _, run_id, request = _setup(text=TEXT)
    execute_run(db, kwe, FailingKGS(), run_id, request)

    run = db.runs[run_id]
    assert run["status"] == "error"
    assert "KGS" in run["error"]
    # Тайминги выполненных шагов сохранены для разбора.
    assert "extract_s" in run["result"]["timings"]


def test_cancel_between_steps():
    db, kwe, kgs, run_id, request = _setup(text=TEXT)
    # Оператор отменяет прогон, пока идёт извлечение терминов.
    db.after_extract_hook = lambda: db.cancel_run(run_id)
    execute_run(db, kwe, kgs, run_id, request)

    assert db.runs[run_id]["status"] == "cancelled"
    assert db.runs[run_id]["result"] is None
    assert kgs.calls == []          # до генерации не дошло


def test_clean_applied_to_new_text():
    raw = "﻿  Заголовок статьи  \n\n" + TEXT
    config = RunConfig(profile_id="p1", clean=True,
                       terms=TermsSource(top_k=5))
    db, kwe, kgs, run_id, request = _setup(config=config, text=raw)
    execute_run(db, kwe, kgs, run_id, request)

    run = db.runs[run_id]
    assert run["status"] == "done", run["error"]
    pub = db.publications[run["publication_id"]]
    # Сырой текст сохранён, очищенный — в clean_text и ушёл сервисам.
    assert pub["full_text"] == raw
    assert pub["clean_text"] and not pub["clean_text"].startswith("﻿")
    assert not kgs.calls[0]["original_text"].startswith("﻿")
    assert "clean_s" in run["result"]["timings"]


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
