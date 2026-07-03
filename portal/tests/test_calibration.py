"""test_calibration.py — управление калибровкой Ф4 на фейках (без сети и БД).

Запуск (WSL, venv .auref; plain-скрипт или pytest):
    ./.auref/bin/python portal/tests/test_calibration.py

Проверяет: параметры уходят в TSM как есть, успешный итог сохраняется как
профиль, недоступность TSM помечает калибровку ошибкой.
"""

from __future__ import annotations

import sys
from pathlib import Path

_PORTAL_ROOT = Path(__file__).resolve().parents[1]  # portal/
if str(_PORTAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_PORTAL_ROOT))

from src.calibration import run_calibration  # noqa: E402
from src.clients import DummyTSMClient, UpstreamError  # noqa: E402
from test_orchestrator import FakePortalDB  # noqa: E402


class RecordingTSM(DummyTSMClient):
    def __init__(self):
        self.params = None

    def calibrate(self, params):
        self.params = params
        return super().calibrate(params)


class FailingTSM(DummyTSMClient):
    def calibrate(self, params):
        raise UpstreamError("TSM", "недоступен (тест)")


def test_calibration_success_records_profile():
    db = FakePortalDB()
    tsm = RecordingTSM()
    params = {"source": "480", "alpha": 20, "kfold": 5, "label": "тест"}
    cal_id = db.create_run("calibration", params)

    run_calibration(db, tsm, cal_id, params)

    run = db.runs[cal_id]
    assert run["status"] == "done", run.get("error")
    assert run["result"]["profile_id"] == "dummy-profile"
    assert run["result"]["method"] == "dummy"
    # Параметры ушли в TSM без изменений (portal — не владелец контракта).
    assert tsm.params == params


def test_calibration_upstream_error():
    db = FakePortalDB()
    cal_id = db.create_run("calibration", {"source": "480"})

    run_calibration(db, FailingTSM(), cal_id, {"source": "480"})

    run = db.runs[cal_id]
    assert run["status"] == "error"
    assert "TSM" in run["error"]
    assert run["result"] is None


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
