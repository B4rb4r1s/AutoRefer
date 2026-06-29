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
    assert isinstance(figures.density_grid_figure(sub, oa, profile), go.Figure)
    assert isinstance(figures.scatter_3d(sub), go.Figure)
    q_thr = {"lex": profile.thresholds.lex, "sem": profile.thresholds.sem,
             "comp": profile.thresholds.comp}
    assert isinstance(figures.kernel_shapes(1.0, 2.0, 1.5, 2.0, q_thr), go.Figure)
    assert isinstance(figures.probe_bar(0.9, 0.8, 0.7, q_thr), go.Figure)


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
