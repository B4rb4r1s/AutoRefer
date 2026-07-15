"""test_e2e_run.py — живой сквозной прогон через API (нужен postgres).

Клиенты сервисов — заглушки (PORTAL_*_DUMMY), БД — настоящая локальная:
проверяется весь путь POST /api/runs → фоновая задача → статусы/термины/итог
в БД → GET /api/runs/{id}, плюс цикл мягкой отмены. Без доступного postgres
тест ПРОПУСКАЕТСЯ (exit 0 / pytest skip).

Запуск (WSL, venv .auref):
    ./.auref/bin/python portal/tests/test_e2e_run.py

Тест чистит за собой: удаляет свои строки portal_runs и созданную публикацию
(source='portal'; каскад уносит её термины).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import psycopg

# Заглушки клиентов — ДО импорта приложения (если его ещё не импортировали).
os.environ.setdefault("PORTAL_KWE_DUMMY", "true")
os.environ.setdefault("PORTAL_KGS_DUMMY", "true")
os.environ.setdefault("PORTAL_TSM_DUMMY", "true")

_PORTAL_ROOT = Path(__file__).resolve().parents[1]  # portal/
if str(_PORTAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_PORTAL_ROOT))

DSN_CANDIDATES = [
    os.environ.get("DB_DSN"),
    "postgresql://user:1234@localhost:5534/articles",   # data/docker-compose
    "postgresql://user:1234@localhost:5535/articles",   # modules/TSM tsm-db
]


def _pick_dsn() -> str | None:
    for dsn in DSN_CANDIDATES:
        if not dsn:
            continue
        try:
            with psycopg.connect(dsn, connect_timeout=2) as conn:
                conn.execute("SELECT 1")
            return dsn
        except psycopg.Error:
            continue
    return None


DSN = _pick_dsn()

if DSN is None and "pytest" in sys.modules:
    import pytest
    pytest.skip("postgres недоступен — e2e пропущен", allow_module_level=True)

if DSN is not None:
    from fastapi.testclient import TestClient  # noqa: E402

    from src.api import app  # noqa: E402
    from src.config import settings  # noqa: E402
    from src.db import PortalDB  # noqa: E402
    from src.results import STUDY_COLUMNS  # noqa: E402

_ORIG_DSN: str | None = None


def setup_module(module=None):
    """Форсим живой DSN ТОЛЬКО на время тестов этого модуля.

    settings — модульный синглтон, его читают динамически _db()/tasks; менять
    его на этапе импорта нельзя — pytest импортирует все файлы до прогона, и
    контрактные тесты (рассчитанные на «без БД») увидели бы живую БД.
    """
    global _ORIG_DSN
    _ORIG_DSN = settings.db_dsn
    settings.db_dsn = DSN

TEXT = ("Автоматическое реферирование научных публикаций опирается на "
        "извлечение ключевых терминов и итерационную генерацию рефератов "
        "с диагностической обратной связью по классам качества. " * 3)

_CLEANUP: dict[str, list[int]] = {"runs": [], "pubs": []}


def _cleanup() -> None:
    db = PortalDB(DSN)
    try:
        with db.cursor() as cur:
            if _CLEANUP["runs"]:
                cur.execute("DELETE FROM portal_runs WHERE id = ANY(%s)",
                            (_CLEANUP["runs"],))
            if _CLEANUP["pubs"]:
                cur.execute(
                    "DELETE FROM publications WHERE id = ANY(%s) "
                    "AND source = 'portal'", (_CLEANUP["pubs"],))
    finally:
        db.close()


def test_run_via_api_end_to_end():
    with TestClient(app) as client:      # lifespan применяет миграцию
        resp = client.post("/api/runs", json={
            "text": TEXT, "title": "e2e-тест портала",
            "config": {"profile_id": "dummy-profile"}})
        assert resp.status_code == 202, resp.text
        run_id = resp.json()["run_id"]
        _CLEANUP["runs"].append(run_id)

        # Фоновая задача TestClient выполняется до возврата ответа —
        # прогон уже завершён.
        info = client.get(f"/api/runs/{run_id}").json()
        assert info["status"] == "done", info
        assert info["publication_id"], "публикация не привязана"
        _CLEANUP["pubs"].append(info["publication_id"])

        result = info["result"]
        assert result["summary"] and result["class"] == "c1"
        assert result["keywords"], "термины не попали в итог"
        assert result["timings"]["total_s"] >= 0

        # Термины сохранены в общую БД (source='extracted').
        db = PortalDB(DSN)
        try:
            saved = db.get_keywords(info["publication_id"], source="extracted")
        finally:
            db.close()
        assert saved, "термины не записаны в publication_keywords"

        # Завершённый прогон не отменяется.
        cancel = client.post(f"/api/runs/{run_id}/cancel")
        assert cancel.status_code == 409, cancel.text

        # История видит прогон.
        listing = client.get("/api/runs", params={"kind": "single"}).json()
        assert any(item["run_id"] == run_id for item in listing["items"])


def test_cancel_cycle():
    with TestClient(app) as client:
        # Running-прогон создаётся ПОСЛЕ старта приложения: на старте lifespan
        # честно помечает повисшие running-задачи как interrupted.
        db = PortalDB(DSN)
        try:
            run_id = db.create_run("single", {"profile_id": "p"})
            _CLEANUP["runs"].append(run_id)
            db.start_run(run_id)
        finally:
            db.close()

        ok = client.post(f"/api/runs/{run_id}/cancel")
        assert ok.status_code == 200 and ok.json()["status"] == "cancelled"

        again = client.post(f"/api/runs/{run_id}/cancel")
        assert again.status_code == 409

        missing = client.post("/api/runs/999999999/cancel")
        assert missing.status_code == 404


def test_missing_publication_rejected():
    with TestClient(app) as client:
        resp = client.post("/api/runs", json={
            "publication_id": 999999999,
            "config": {"profile_id": "dummy-profile"}})
        assert resp.status_code == 404, resp.text


def _seed_publications(n: int) -> list[int]:
    """Создать n временных публикаций (source='portal') для эксперимента."""
    db = PortalDB(DSN)
    ids = []
    try:
        for i in range(n):
            pid = db.add_publication(
                title=f"e2e-эксперимент {i}",
                full_text="Текст публикации корпуса для эксперимента. " * 5,
                source="portal")
            ids.append(pid)
    finally:
        db.close()
    _CLEANUP["pubs"].extend(ids)
    return ids


def test_experiment_end_to_end():
    ids = _seed_publications(3)
    with TestClient(app) as client:
        resp = client.post("/api/experiments", json={
            "config": {"profile_id": "dummy-profile"},
            "selection": {"ids": ids}})
        assert resp.status_code == 202, resp.text
        exp_id = resp.json()["run_id"]
        _CLEANUP["runs"].append(exp_id)

        # Фоновая задача TestClient отрабатывает синхронно — эксперимент готов.
        detail = client.get(f"/api/experiments/{exp_id}").json()
        exp = detail["experiment"]
        assert exp["status"] == "done", exp
        assert exp["result"]["total"] == 3 and exp["result"]["processed"] == 3
        assert exp["result"]["mean_q"] is not None
        assert len(detail["items"]) == 3
        for item in detail["items"]:
            assert item["status"] == "done"
            _CLEANUP["runs"].append(item["run_id"])
        # Провенанс: конфигурация + выборка в строке эксперимента.
        assert exp["config"]["selection"]["ids"] == ids

        # CSV-выгрузка: заголовок + строка на документ.
        csv_resp = client.get(f"/api/experiments/{exp_id}/export.csv")
        assert csv_resp.status_code == 200
        assert csv_resp.headers["content-type"].startswith("text/csv")
        lines = csv_resp.text.strip().splitlines()
        assert len(lines) == 4 and lines[0].startswith("run_id,publication_id")


def test_empty_selection_rejected():
    with TestClient(app) as client:
        resp = client.post("/api/experiments", json={
            "config": {"profile_id": "dummy-profile"},
            "selection": {"source": "нет-такого-источника-zzz"}})
        assert resp.status_code == 400, resp.text


def test_study_end_to_end():
    ids = _seed_publications(2)
    with TestClient(app) as client:
        # Сетка 2 конфигурации (use_feedback) × 2 документа = 4 элемента.
        resp = client.post("/api/studies", json={
            "base": {"profile_id": "dummy-profile"},
            "design": {"use_feedback": [False, True]},
            "selection": {"ids": ids}})
        assert resp.status_code == 202, resp.text
        study_id = resp.json()["run_id"]
        _CLEANUP["runs"].append(study_id)

        detail = client.get(f"/api/studies/{study_id}").json()
        study = detail["study"]
        assert study["status"] == "done", study
        assert study["result"]["configs"] == 2
        assert study["result"]["items_done"] == 4
        assert study["result"]["rows"], "сводка модель×режим пуста"
        # Провенанс: дизайн, выборка, версия, снимок сервисов.
        assert study["config"]["design"] == {"use_feedback": [False, True]}
        assert study["config"]["grid_size"] == 2
        assert "services" in study["config"]
        # Две конфигурации-эксперимента под исследованием — для уборки.
        for exp in detail["experiments"]:
            _CLEANUP["runs"].append(exp["run_id"])

        # Сводная таблица CSV.
        csv_resp = client.get(f"/api/studies/{study_id}/export.csv")
        assert csv_resp.status_code == 200
        # Заголовок сводки — из STUDY_COLUMNS (бэкенд входит в ключ группы:
        # одна модель локально и через облако — разные технологии).
        assert csv_resp.text.startswith(",".join(STUDY_COLUMNS))

        # Возобновление идемпотентно: элементов не прибавилось.
        before = study["result"]["items_done"]
        resume = client.post(f"/api/studies/{study_id}/resume")
        assert resume.status_code == 202
        after = client.get(f"/api/studies/{study_id}").json()
        assert after["study"]["result"]["items_done"] == before


def test_calibration_end_to_end():
    with TestClient(app) as client:
        resp = client.post("/api/calibrations", json={
            "source": "480", "label": "e2e-калибровка"})
        assert resp.status_code == 202, resp.text
        cal_id = resp.json()["run_id"]
        _CLEANUP["runs"].append(cal_id)

        # Фоновая задача TestClient отработала синхронно (dummy TSM).
        info = client.get(f"/api/runs/{cal_id}").json()
        assert info["status"] == "done", info
        assert info["kind"] == "calibration"
        assert info["result"]["profile_id"] == "dummy-profile"
        # Параметры сохранены в конфигурации прогона (провенанс).
        assert info["config"]["source"] == "480"


def teardown_module(module=None):
    """Уборка и возврат исходного DSN (plain-скрипт чистит в main)."""
    if DSN is not None:
        _cleanup()
        settings.db_dsn = _ORIG_DSN


def main() -> int:
    if DSN is None:
        print("SKIP: postgres недоступен (кандидаты: env DB_DSN, "
              "localhost:5534, localhost:5535)")
        return 0
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    setup_module()
    try:
        for test in tests:
            try:
                test()
                print(f"PASS  {test.__name__}")
            except Exception as exc:                   # noqa: BLE001
                failed += 1
                print(f"FAIL  {test.__name__}: {exc}")
    finally:
        _cleanup()
    print(f"\n{len(tests) - failed}/{len(tests)} PASS (DSN {DSN})")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
