"""test_calibration.py — калибровочная математика Ф3 (бриф §4).

Запуск (numpy/scipy; БД и BERTScore не нужны — оркестратор calibrate() не вызываем):
    ./.auref/bin/python modules/TSM/tests/test_calibration.py

Покрывает build_profile на синтетике: опциональный k-fold, опциональный бутстрэп,
итеративное 3σ, пороги/ν, нормальность, round-trip профиля (с fail-fast).
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

_TSM_ROOT = Path(__file__).resolve().parents[1]
if str(_TSM_ROOT) not in sys.path:
    sys.path.insert(0, str(_TSM_ROOT))

from src import calibration as C  # noqa: E402
from src.profile import load_profile, save_profile  # noqa: E402

ENC = "ai-forever/ruRoberta-large"
TRUE_MU = np.array([0.5, 0.7, 0.3])
TRUE_SD = np.array([0.10, 0.08, 0.05])


def _sample(n: int, seed: int = 42) -> np.ndarray:
    return np.random.default_rng(seed).normal(TRUE_MU, TRUE_SD, size=(n, 3))


def _build(X, *, kfold=0, bootstrap=0, sample_ids=None):
    return C.build_profile(
        "unit_calib", X,
        h_sem=2.0, h_comp=1.5, beta=2.0, alpha=20.0,
        kfold=kfold, bootstrap=bootstrap, encoder=ENC, sample_ids=sample_ids,
    )


def test_plain_estimates_recover_mu_sigma():
    p = _build(_sample(2000), kfold=0, bootstrap=0)
    assert p.meta.method == "plain"
    for i, ax in enumerate(("lex", "sem", "comp")):
        assert abs(getattr(p.mu, ax) - TRUE_MU[i]) < 0.02
        assert abs(getattr(p.sigma, ax) - TRUE_SD[i]) < 0.02


def test_kfold_optional():
    p = _build(_sample(2000), kfold=5)
    assert p.meta.method == "kfold_avg"
    # k-fold усреднение близко к истинным параметрам.
    assert abs(p.mu.lex - TRUE_MU[0]) < 0.02
    assert abs(p.sigma.sem - TRUE_SD[1]) < 0.02


def test_bootstrap_optional():
    off = _build(_sample(800), bootstrap=0)
    assert off.meta.bootstrap_ci == {}
    on = _build(_sample(800), bootstrap=200)
    ci = on.meta.bootstrap_ci
    assert set(ci) == {"ci", "mu_lo", "mu_hi"}
    for ax in ("lex", "sem", "comp"):
        assert ci["mu_lo"][ax] < ci["mu_hi"][ax]


def test_iterative_3sigma_removes_outliers():
    clean = _sample(500)
    outliers = TRUE_MU + 30.0 * TRUE_SD  # далеко за 3σ
    X = np.vstack([clean, np.tile(outliers, (5, 1))])
    ids = list(range(len(X)))  # 500..504 — выбросы
    p = _build(X, sample_ids=ids)
    assert p.meta.outliers["count"] >= 5
    assert set(range(500, 505)).issubset(set(p.meta.outliers["ids"]))
    assert p.meta.corpus_size <= 500


def test_thresholds_and_nu_valid():
    p = _build(_sample(2000), kfold=0)
    for ax in ("lex", "sem", "comp"):
        q_thr = getattr(p.thresholds, ax)
        assert 0.0 < q_thr < 1.0, (ax, q_thr)
        assert p.nu[ax].lo > 0 and p.nu[ax].hi > 0
    # Лексическая ось симметрична (h_lex=1) → ν_lo ≈ ν_hi.
    assert abs(p.nu["lex"].lo - p.nu["lex"].hi) < 1e-6


def test_normality_pvalues_present():
    p = _build(_sample(1000))
    assert set(p.meta.normality_p) == {"lex", "sem", "comp"}


def test_profile_roundtrip_with_failfast():
    p = _build(_sample(1000))
    with tempfile.TemporaryDirectory() as tmp:
        save_profile(p, tmp)
        loaded = load_profile(tmp, "unit_calib", expected_encoder=ENC)
    assert loaded.meta.method == p.meta.method
    assert abs(loaded.mu.sem - p.mu.sem) < 1e-9
    assert loaded.metric_convention.encoder == ENC


def test_slug():
    assert C._slug("calib 480 / тест") == "calib_480_тест"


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
