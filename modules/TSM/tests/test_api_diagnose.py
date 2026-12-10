"""test_api_diagnose.py — живые эндпоинты диагностики Ф4.

Запуск (без torch — BERTScore подменяется):
    ./.auref/bin/python modules/TSM/tests/test_api_diagnose.py

Готовит калиброванный профиль во временном каталоге и проверяет /diagnose,
/diagnose/from-metrics, 404 (нет профиля), 422 (профиль не откалиброван).
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np

_TMP = tempfile.mkdtemp(prefix="tsm_api_")
os.environ["TSM_PROFILES_DIR"] = _TMP
os.environ.pop("DB_DSN", None)

_TSM_ROOT = Path(__file__).resolve().parents[1]
if str(_TSM_ROOT) not in sys.path:
    sys.path.insert(0, str(_TSM_ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from src import calibration as C  # noqa: E402
from src import metrics as M  # noqa: E402
from src.api import app  # noqa: E402
from src.profile import CalibrationProfile, save_profile  # noqa: E402

client = TestClient(app)
ENC = "ai-forever/ruRoberta-large"
TRUE_MU = np.array([0.5, 0.7, 0.3])
TRUE_SD = np.array([0.10, 0.08, 0.05])

# Калиброванный профиль во временном каталоге.
_X = np.random.default_rng(1).normal(TRUE_MU, TRUE_SD, size=(1500, 3))
PROFILE = C.build_profile("p_test", _X, h_sem=2.0, h_comp=1.5, beta=2.0, alpha=20.0,
                          kfold=0, bootstrap=0, encoder=ENC)
save_profile(PROFILE, _TMP)

# Профиль-скелет (только конвенция) — не откалиброван.
save_profile(CalibrationProfile(
    profile_id="p_skel",
    metric_convention={"rouge": "rougeL", "rouge_measure": "precision",
                       "compression_unit": "chars", "lemmatization": True,
                       "encoder": ENC},
), _TMP)


def test_from_metrics_center_is_c1():
    # Метрики = μ профиля → z=0 → класс c1, Q≈1.
    r = client.post("/diagnose/from-metrics", json={
        "s_lex": float(PROFILE.mu.lex), "s_sem": float(PROFILE.mu.sem),
        "s_comp": float(PROFILE.mu.comp), "profile_id": "p_test",
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["class"] == "c1"
    assert abs(body["q"] - 1.0) < 1e-6
    assert abs(body["z"]["lex"]) < 1e-9
    assert body["metrics"] is None


def test_from_metrics_high_compression_is_c5():
    r = client.post("/diagnose/from-metrics", json={
        "s_lex": float(PROFILE.mu.lex), "s_sem": float(PROFILE.mu.sem),
        "s_comp": float(PROFILE.mu.comp + 100 * TRUE_SD[2]), "profile_id": "p_test",
    })
    assert r.status_code == 200, r.text
    assert r.json()["class"] == "c5"


def test_diagnose_texts_with_stubbed_bertscore():
    orig = M.bertscore_f1
    M.bertscore_f1 = lambda a, b, encoder=None, device=None: float(PROFILE.mu.sem)
    try:
        r = client.post("/diagnose", json={
            "original_text": "нейронные сети обучаются на данных",
            "summary_text": "нейронные сети обучаются",
            "profile_id": "p_test",
        })
    finally:
        M.bertscore_f1 = orig
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["class"] in {f"c{i}" for i in range(1, 8)}
    assert 0.0 < body["q"] <= 1.0
    assert body["metrics"] is not None and "lex" in body["metrics"]


def test_diagnose_profile_not_found_404():
    r = client.post("/diagnose/from-metrics", json={
        "s_lex": 0.5, "s_sem": 0.7, "s_comp": 0.3, "profile_id": "nope",
    })
    assert r.status_code == 404, r.text


def test_diagnose_profile_not_calibrated_422():
    r = client.post("/diagnose/from-metrics", json={
        "s_lex": 0.5, "s_sem": 0.7, "s_comp": 0.3, "profile_id": "p_skel",
    })
    assert r.status_code == 422, r.text


def test_profiles_listing_includes_built():
    r = client.get("/profiles")
    assert r.status_code == 200
    ids = {p["profile_id"] for p in r.json()}
    assert "p_test" in ids


def test_target_comp_mean_flips_compression_class():
    # Реферат на среднем сжатии; подменяем целевое среднее.
    base = {"s_lex": float(PROFILE.mu.lex), "s_sem": float(PROFILE.mu.sem),
            "s_comp": float(PROFILE.mu.comp), "profile_id": "p_test"}
    # Цель ВЫШЕ фактического сжатия (реферат короче цели) → c6 «избыточное сжатие».
    r6 = client.post("/diagnose/from-metrics", json={
        **base, "target_comp_mean": float(PROFILE.mu.comp) + 4 * TRUE_SD[2]})
    assert r6.status_code == 200 and r6.json()["class"] == "c6", r6.text
    # Цель НИЖЕ (реферат длиннее цели) → c5 «недостаточное сжатие».
    r5 = client.post("/diagnose/from-metrics", json={
        **base, "target_comp_mean": float(PROFILE.mu.comp) - 4 * TRUE_SD[2]})
    assert r5.status_code == 200 and r5.json()["class"] == "c5", r5.text
    # Без подмены — целевая зона c1.
    r1 = client.post("/diagnose/from-metrics", json=base)
    assert r1.status_code == 200 and r1.json()["class"] == "c1", r1.text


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


def test_expected_encoder_rejected_before_metrics():
    response = client.post("/diagnose", json={
        "profile_id": "p_test", "original_text": "статья", "summary_text": "реферат",
        "expected_encoder": "another/encoder",
    })
    assert response.status_code == 409
    assert ENC in response.json()["detail"]
