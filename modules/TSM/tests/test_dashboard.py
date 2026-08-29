"""test_dashboard.py — дашборд Ф5 (без БД и браузера).

Запуск (нужны dash, plotly, pandas; torch не требуется):
    ./.auref/bin/python modules/TSM/tests/test_dashboard.py

Проверяет: построение layout, живую калибровку+классификацию на синтетике
(reuse build_profile), plotly-фигуры, разрешение имён метрик.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

os.environ["TSM_PROFILES_DIR"] = tempfile.mkdtemp(prefix="tsm_dash_")
os.environ.pop("DB_DSN", None)

_TSM_ROOT = Path(__file__).resolve().parents[1]
if str(_TSM_ROOT) not in sys.path:
    sys.path.insert(0, str(_TSM_ROOT))

import plotly.graph_objects as go  # noqa: E402

from dashboard import data, figures, styling  # noqa: E402
from dashboard.app import app  # noqa: E402


def _synthetic_df(n_oa=400, n_sr=300, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    oa = rng.normal([0.5, 0.7, 0.3], [0.10, 0.08, 0.05], size=(n_oa, 3))
    for i, (a, b, c) in enumerate(oa):
        rows.append({"doc_id": i, "model": "reference", "comparison": "OT-AR",
                     "lexical": a, "semantic": b, "compression_ratio": c})
    for mdl in ("modelA::v1", "modelB::v2"):
        sr = rng.normal([0.45, 0.65, 0.35], [0.12, 0.10, 0.08], size=(n_sr, 3))
        for i, (a, b, c) in enumerate(sr):
            rows.append({"doc_id": i, "model": mdl, "comparison": "OT-SR",
                         "lexical": a, "semantic": b, "compression_ratio": c})
    return pd.DataFrame(rows)


def test_layout_builds():
    assert app.layout is not None


def test_resolve_metric_names():
    lex, sem, comp = styling.resolve_metric_names("rougeL", "p", "bertscore", "f", "chars")
    assert (lex, sem, comp) == ("ROUGE-L-P", "BERTScore-F1", "compression_ratio_chars")
    assert styling.resolve_metric_names("rouge1", "f", "bertscore", "p", "words")[2] \
        == "compression_ratio_words"


def test_calibrate_and_classify():
    df = _synthetic_df()
    profile, df_z = data.calibrate_and_classify(
        df, h_sem=2.0, h_comp=1.5, beta=2.0, alpha=20.0,
        lex_mode="rougeL", rouge_measure="p", comp_unit="chars")
    assert profile.nu and profile.mu is not None
    assert {"z_lex", "z_sem", "z_comp", "diag_class", "q_inf"}.issubset(df_z.columns)
    classes = set(df_z["diag_class"])
    assert classes.issubset({f"c{i}" for i in range(1, 8)})
    # Профиль зафиксировал выбранную конвенцию.
    assert profile.metric_convention.compression_unit == "chars"


def test_figures_build():
    df = _synthetic_df()
    profile, df_z = data.calibrate_and_classify(
        df, h_sem=2.0, h_comp=1.5, beta=2.0, alpha=20.0,
        lex_mode="rougeL", rouge_measure="p", comp_unit="chars")
    oa = df_z[df_z["comparison"] == "OT-AR"]
    sub = df_z[(df_z["comparison"] == "OT-SR") & (df_z["model"] == "modelA::v1")]
    dens = figures.density_grid_figure(sub, oa, profile)
    assert isinstance(dens, go.Figure)
    assert "c1=" in dens.layout.title.text and "Q̄" in dens.layout.title.text
    q_thr = {"lex": profile.thresholds.lex, "sem": profile.thresholds.sem,
             "comp": profile.thresholds.comp}
    assert isinstance(figures.kernel_shapes(1.0, 2.0, 1.5, 2.0, q_thr), go.Figure)
    assert isinstance(figures.probe_bar(0.9, 0.8, 0.7, q_thr), go.Figure)
    # #5/#6 reference distribution (+ опц. точка) и #7 3D по моделям.
    ref = figures.reference_distribution(oa, profile)
    assert isinstance(ref, go.Figure)
    # Точки эталона окрашены по классам: есть трейсы с именем класса и долей (%).
    ref_names = [t.name for t in ref.data if t.name]
    assert any(nm.startswith("c1") and "%" in nm for nm in ref_names), ref_names
    pt = figures.reference_distribution(oa, profile, point=(0.5, -0.5))
    assert isinstance(pt, go.Figure)
    sr_all = df_z[df_z["comparison"] == "OT-SR"]
    fig3d = figures.scatter_3d(sr_all, color_by="model")
    names = {t.name for t in fig3d.data}
    assert names == {styling.model_short_label("modelA::v1"),
                     styling.model_short_label("modelB::v2")}


def test_calibrate_h_lex_configurable():
    df = _synthetic_df()
    profile = data.calibrate(df, h_lex=1.4, h_sem=2.0, h_comp=1.5, beta=2.0, alpha=20.0,
                             lex_mode="rougeL", rouge_measure="p", comp_unit="chars")
    assert profile.hyperparams.h_lex == 1.4
    # h_lex≠1 → лексическая ось становится асимметричной: ν_lo ≠ ν_hi.
    assert abs(profile.nu["lex"].lo - profile.nu["lex"].hi) > 1e-6


def test_axis_thresholds_recompute():
    df = _synthetic_df()
    profile = data.calibrate(df, h_sem=2.0, h_comp=1.5, beta=2.0, alpha=20.0,
                             lex_mode="rougeL", rouge_measure="p", comp_unit="chars")
    oa = df[df["comparison"] == "OT-AR"]
    q_thr, nu = data.axis_thresholds(oa, profile.mu, profile.sigma,
                                     1.0, 2.0, 1.5, 2.0, 20.0)
    assert set(q_thr) == {"lex", "sem", "comp"}
    for ax in ("lex", "sem", "comp"):
        assert 0.0 < q_thr[ax] < 1.0
        assert nu[ax]["lo"] > 0 and nu[ax]["hi"] > 0
    # Меняем α → пороги меняются.
    q_thr2, _ = data.axis_thresholds(oa, profile.mu, profile.sigma,
                                     1.0, 2.0, 1.5, 2.0, 40.0)
    assert q_thr2["sem"] != q_thr["sem"]


def test_model_group():
    assert styling.model_group("Qwen2.5-7B::yake") == "yake"
    assert styling.model_group("plainname") == "—"


def test_metric_names_from_convention():
    from src.profile import MetricConvention
    conv = MetricConvention(rouge="rougeL", rouge_measure="precision",
                            compression_unit="words", lemmatization=True, encoder="e")
    assert styling.metric_names_from_convention(conv) == (
        "ROUGE-L-P", "BERTScore-F1", "compression_ratio_words")
    conv2 = MetricConvention(rouge="rouge1", rouge_measure="f",
                             compression_unit="chars", lemmatization=False, encoder="e")
    assert styling.metric_names_from_convention(conv2)[0] == "ROUGE-1-F1"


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
