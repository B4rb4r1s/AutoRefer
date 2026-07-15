"""test_resilience.py — устойчивость расчётов (У1): сбой не теряет данные.

Запуск (WSL, venv .auref; plain-скрипт или pytest):
    ./.auref/bin/python portal/tests/test_resilience.py

Регрессия на реальный инцидент: сбой ВНУТРИ цикла эксперимента/исследования
ронял фоновую задачу — прогон навсегда оставался `running` без текста ошибки,
а таблицы не записывались. Проверяем, что теперь при любом исходе статус и
файлы фиксируются, и что обрыв соединения с БД лечится повтором.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import psycopg

_PORTAL_ROOT = Path(__file__).resolve().parents[1]  # portal/
if str(_PORTAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_PORTAL_ROOT))

from src.db import _resilient  # noqa: E402
from src.experiments import run_experiment  # noqa: E402
from src.schemas import RunConfig  # noqa: E402
from src.study import run_study  # noqa: E402
from test_experiments import _list_publications  # noqa: E402
from test_orchestrator import FakePortalDB, RecordingKGS, RecordingKWE  # noqa: E402

FakePortalDB.list_publications = _list_publications


def _base(**over):
    return RunConfig(profile_id="p1", **over)


def _db_with_corpus(n: int) -> FakePortalDB:
    db = FakePortalDB()
    for i in range(n):
        db.publications[900 + i] = {
            "id": 900 + i, "title": f"Статья {i}", "full_text": "текст " * 20,
            "clean_text": None, "tag": "ИТ", "source": "480"}
    return db


# ── Сбой уровня цикла эксперимента ────────────────────────────────────
def test_experiment_loop_failure_is_recorded_and_csv_written():
    db = _db_with_corpus(2)

    # Сбой не документа, а самого цикла (аналог обрыва БД на create_run).
    calls = {"n": 0}
    orig_create = db.create_run

    def flaky_create(kind, config, publication_id=None, parent_id=None):
        if kind == "experiment_item":
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("обрыв на втором документе")
        return orig_create(kind, config, publication_id=publication_id,
                           parent_id=parent_id)
    db.create_run = flaky_create

    exp_id = orig_create("experiment", _base().model_dump())
    with tempfile.TemporaryDirectory() as tmp:
        run_experiment(db, RecordingKWE(), RecordingKGS(), exp_id,
                       _base().model_dump(), [900, 901], Path(tmp))
        csv_path = Path(tmp) / f"experiment_{exp_id}.csv"
        assert csv_path.exists(), "CSV должен писаться даже после сбоя цикла"

    run = db.runs[exp_id]
    # Раньше: остался бы running без ошибки. Теперь — error с причиной.
    assert run["status"] == "error", run["status"]
    assert "обрыв на втором документе" in run["error"]
    # Первый документ успел посчитаться — итог сохранён, а не потерян.
    assert run["result"]["count"] == 1, run["result"]


# ── Сбой уровня цикла исследования ────────────────────────────────────
def test_study_config_failure_does_not_kill_whole_study():
    db = _db_with_corpus(1)
    factors = {"use_feedback": [False, True]}     # 2 конфигурации
    study_id = db.create_run("study", {"design": factors})

    # Первая конфигурация падает целиком, вторая должна отработать.
    state = {"experiments": 0}
    orig_create = db.create_run

    def flaky_create(kind, config, publication_id=None, parent_id=None):
        if kind == "experiment":
            state["experiments"] += 1
            if state["experiments"] == 1:
                raise RuntimeError("сбой конфигурации №1")
        return orig_create(kind, config, publication_id=publication_id,
                           parent_id=parent_id)
    db.create_run = flaky_create

    with tempfile.TemporaryDirectory() as tmp:
        run_study(db, RecordingKWE(), RecordingKGS(), study_id,
                  _base().model_dump(), factors, [900], Path(tmp))
        assert (Path(tmp) / f"study_{study_id}" / "summary.json").exists()

    study = db.runs[study_id]
    # Исследование доведено до конца, сбойная конфигурация — учтена.
    assert study["status"] == "done", study.get("error")
    assert study["result"]["failed_configs"] == 1
    # Вторая конфигурация посчиталась (одна публикация).
    assert study["result"]["items_done"] == 1


def test_study_outer_failure_records_error_and_tables():
    db = _db_with_corpus(1)
    study_id = db.create_run("study", {})

    # Сбой ДО цикла (аналог недоступной БД при чтении существующих конфигураций).
    def boom(*a, **kw):
        raise RuntimeError("БД недоступна")
    db.list_runs = boom

    with tempfile.TemporaryDirectory() as tmp:
        run_study(db, RecordingKWE(), RecordingKGS(), study_id,
                  _base().model_dump(), {}, [900], Path(tmp))

    study = db.runs[study_id]
    assert study["status"] == "error"
    assert "БД недоступна" in study["error"]


# ── Повтор при обрыве соединения ──────────────────────────────────────
class _FlakyDB:
    """Имитация PortalDB: первый вызов рвётся, повтор на свежем соединении."""

    def __init__(self, exc):
        self.calls = 0
        self.reset_calls = 0
        self._exc = exc

    def reset_connection(self):
        self.reset_calls += 1

    @_resilient
    def op(self, value):
        self.calls += 1
        if self.calls == 1:
            raise self._exc
        return value


def test_resilient_retries_after_connection_loss():
    for exc in (psycopg.OperationalError("server closed the connection"),
                psycopg.InterfaceError("connection already closed")):
        db = _FlakyDB(exc)
        assert db.op("ок") == "ок"          # повтор удался
        assert db.calls == 2 and db.reset_calls == 1


def test_resilient_does_not_retry_data_errors():
    class _BadData(_FlakyDB):
        @_resilient
        def op(self, value):
            self.calls += 1
            raise ValueError("невалидные данные")

    db = _BadData(None)
    try:
        db.op("x")
    except ValueError:
        pass
    else:
        raise AssertionError("ошибка данных не должна повторяться")
    assert db.calls == 1 and db.reset_calls == 0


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
