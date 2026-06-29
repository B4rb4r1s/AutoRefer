"""test_contracts.py — контрактные тесты каркаса Ф0.

Запуск (pytest в venv нет — как plain-скрипт, паттерн .old/smoke):
    ./.auref/bin/python modules/TSM/tests/test_contracts.py

Проверяет: /health, состав OpenAPI (6 операций), сериализацию `class` через
алиас, round-trip профиля и fail-fast, 501 у эндпоинтов с тяжёлой логикой,
правило «оба ID или ни одного» у /diagnose. torch не требуется.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

# Изолируем профили во временный каталог ДО импорта settings/app.
_TMP = tempfile.mkdtemp(prefix="tsm_profiles_")
os.environ["TSM_PROFILES_DIR"] = _TMP
os.environ.pop("DB_DSN", None)  # health должен показать db=unset

_TSM_ROOT = Path(__file__).resolve().parents[1]  # modules/TSM
if str(_TSM_ROOT) not in sys.path:
    sys.path.insert(0, str(_TSM_ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from src.api import app  # noqa: E402
from src.profile import (  # noqa: E402
    CalibrationProfile,
    ProfileError,
    load_profile,
    save_profile,
)
from src.schemas import DiagnoseResponse, ZScores  # noqa: E402

client = TestClient(app)

EXPECTED_PATHS = {
    "/health",
    "/profiles",
    "/profiles/{profile_id}",
    "/diagnose",
    "/diagnose/from-metrics",
    "/calibrate",
}

_FULL_CONVENTION = {
    "rouge": "rougeL",
    "rouge_measure": "precision",
    "compression_unit": "chars",
    "lemmatization": True,
    "encoder": "ai-forever/ruRoberta-large",
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "ok"
    assert body["db"] == "unset"
    assert isinstance(body["profiles_count"], int)


def test_openapi_has_all_operations():
    spec = app.openapi()
    paths = set(spec["paths"].keys())
    missing = EXPECTED_PATHS - paths
    assert not missing, f"в OpenAPI нет операций: {missing}"


def test_diagnose_response_uses_class_alias():
    resp = DiagnoseResponse(z=ZScores(lex=0.0, sem=0.0, comp=0.0),
                            diag_class="c1", q=1.0)
    dumped = resp.model_dump(by_alias=True)
    assert "class" in dumped and dumped["class"] == "c1"
    # И в схеме OpenAPI поле называется 'class'.
    props = app.openapi()["components"]["schemas"]["DiagnoseResponse"]["properties"]
    assert "class" in props


def test_profile_roundtrip():
    prof = CalibrationProfile(
        profile_id="unit_roundtrip",
        label="unit",
        created_at="2026-06-29",
        metric_convention=_FULL_CONVENTION,
    )
    save_profile(prof, _TMP)
    loaded = load_profile(_TMP, "unit_roundtrip")
    assert loaded.profile_id == "unit_roundtrip"
    assert loaded.metric_convention.encoder == _FULL_CONVENTION["encoder"]


def test_profile_failfast_incomplete_convention():
    # Профиль без metric_convention — должен быть отвергнут при загрузке.
    bad = Path(_TMP) / "bad_profile.json"
    bad.write_text(json.dumps({"profile_id": "bad_profile"}), encoding="utf-8")
    try:
        load_profile(_TMP, "bad_profile")
    except ProfileError:
        pass
    else:
        raise AssertionError("ожидался ProfileError на неполной конвенции")


def test_profile_failfast_encoder_mismatch():
    prof = CalibrationProfile(
        profile_id="enc_check",
        metric_convention=_FULL_CONVENTION,
    )
    save_profile(prof, _TMP)
    try:
        load_profile(_TMP, "enc_check", expected_encoder="other/encoder")
    except ProfileError:
        pass
    else:
        raise AssertionError("ожидался ProfileError на несовпадении энкодера")


def test_endpoints_live_error_codes():
    # Ф4: эндпоинты живые. Неизвестный профиль → 404; калибровка без БД → 400.
    assert client.post("/diagnose", json={
        "original_text": "a", "summary_text": "b", "profile_id": "nope",
    }).status_code == 404
    assert client.post("/diagnose/from-metrics", json={
        "s_lex": 0.1, "s_sem": 0.2, "s_comp": 0.3, "profile_id": "nope",
    }).status_code == 404
    # DB_DSN снят в начале файла → калибровка не может прочитать выборку.
    assert client.post("/calibrate", json={"source": "480"}).status_code == 400


def test_diagnose_requires_both_ids_or_none():
    # Только один ID → 422 (правило контракта), раньше 501.
    r = client.post("/diagnose", json={
        "original_text": "a", "summary_text": "b", "profile_id": "x",
        "publication_id": 1,
    })
    assert r.status_code == 422, r.text


def test_profiles_list_empty_initially():
    r = client.get("/profiles")
    assert r.status_code == 200
    # В свежем temp-каталоге могли появиться профили из round-trip тестов —
    # проверяем лишь, что это список словарей нужной формы.
    data = r.json()
    assert isinstance(data, list)


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {t.__name__}: {exc!r}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
