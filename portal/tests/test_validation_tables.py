"""test_validation_tables.py — выгрузка таблиц экспертной валидации (§ 4.3.4).

Запуск (WSL, venv .auref; plain-скрипт или pytest):
    ./.auref/bin/python portal/tests/test_validation_tables.py

Статистику считает TSM — здесь проверяется только представление: три таблицы
в CSV / Markdown / LaTeX, точки рисунка и полный ответ анализа на диске.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

_PORTAL_ROOT = Path(__file__).resolve().parents[1]  # portal/
if str(_PORTAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_PORTAL_ROOT))

from src.results import (agreement_rows, correlation_rows,  # noqa: E402
                         defect_columns, defect_rows, expert_study_dir,
                         validation_csv, write_validation_tables)

ANALYSIS = {
    "scope": "core",
    "agreement": [
        {"criterion": "coherence", "alpha": 0.812, "alpha_level": "ordinal",
         "icc_single": 0.51, "icc_mean": 0.76, "n_complete": 56, "n_raters": 3,
         "interpretation": "надёжно"},
        {"criterion": "mean", "alpha": 0.788, "alpha_level": "interval",
         "icc_single": 0.49, "icc_mean": 0.74, "n_complete": 56, "n_raters": 3,
         "interpretation": "приемлемо для предварительных выводов"},
    ],
    "correlations": {
        "method": "spearman",
        "cells": [
            {"metric": "Q", "criterion": "mean", "rho": 0.42, "p_value": 0.001,
             "ci_low": 0.18, "ci_high": 0.62, "n": 56, "p_adjusted": 0.004},
            {"metric": "ROUGE-L", "criterion": "mean", "rho": 0.21,
             "p_value": 0.12, "ci_low": -0.05, "ci_high": 0.45, "n": 56,
             "p_adjusted": 0.19},
        ],
        "comparisons": [
            {"baseline": "ROUGE-L", "rho_q": 0.42, "rho_baseline": 0.21,
             "rho_between": 0.55, "n": 56,
             "williams": {"difference": 0.21, "t": 2.1, "df": 53,
                          "p_value": 0.04}},
        ],
    },
    "defects": {
        "vote": "majority", "defects": ["copying", "too_short"],
        "rows": [
            {"class": "c2", "n": 10, "shares": {"copying": 0.8, "too_short": 0.1},
             "own_defect": "copying", "precision": 0.8, "recall": 0.67},
            {"class": "c6", "n": 5, "shares": {"copying": 0.0, "too_short": 0.6},
             "own_defect": "too_short", "precision": 0.6, "recall": 0.75},
        ],
    },
    "points": [
        {"item_id": 1, "class": "c2", "role": "core", "q": 0.51,
         "expert_mean": 3.33, "rouge_l": 0.4, "bertscore": 0.7},
        {"item_id": 2, "class": "c6", "role": "anchor_author", "q": 0.88,
         "expert_mean": 4.67, "rouge_l": 0.5, "bertscore": 0.8},
    ],
    "notes": ["Корреляции посчитаны на случайном ядре выборки."],
}


def test_agreement_rows_translate_criteria():
    rows = agreement_rows(ANALYSIS)
    assert [r["criterion"] for r in rows] == ["связность", "усреднённая"]
    assert rows[0]["alpha"] == 0.812


def test_correlation_rows_keep_statistics():
    rows = correlation_rows(ANALYSIS)
    assert rows[0]["metric"] == "Q" and rows[0]["criterion"] == "усреднённая"
    assert rows[0]["p_adjusted"] == 0.004


def test_defect_rows_flatten_shares():
    rows, codes = defect_rows(ANALYSIS)
    assert codes == ["copying", "too_short"]
    assert rows[0]["class"] == "c2" and rows[0]["copying"] == 0.8
    assert defect_columns(codes) == ["class", "n", "copying", "too_short",
                                     "own_defect", "precision", "recall"]


def test_validation_csv_tables():
    corr = validation_csv(ANALYSIS)                     # по умолчанию — главная
    assert corr.splitlines()[0].startswith("metric,criterion,rho")
    assert "Q," in corr

    agreement = validation_csv(ANALYSIS, "agreement")
    assert agreement.splitlines()[0].startswith("criterion,alpha")

    defects = validation_csv(ANALYSIS, "defects")
    assert "copying" in defects.splitlines()[0]

    points = validation_csv(ANALYSIS, "points")
    assert points.splitlines()[0].startswith("item_id,class,role,q,expert_mean")
    assert len(points.strip().splitlines()) == 3       # заголовок + 2 точки


def test_write_validation_tables_creates_all_formats():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        paths = write_validation_tables(ANALYSIS, 7, root)
        out = expert_study_dir(root, 7)
        assert out.name == "expert_study_7"

        for name in ("agreement", "correlations", "defects"):
            for ext in ("csv", "md", "tex"):
                path = paths[f"{name}_{ext}"]
                assert path.exists() and path.stat().st_size > 0, path
        assert paths["points_csv"].exists()

        # Markdown — таблица с шапкой и разделителем.
        md = paths["correlations_md"].read_text(encoding="utf-8").splitlines()
        assert md[0].startswith("| Оценка | Критерий | ρ |")
        assert set(md[1].replace(" ", "")) <= set("|-")

        # LaTeX — окружение tabular.
        tex = paths["agreement_tex"].read_text(encoding="utf-8")
        assert tex.startswith("\\begin{tabular}") and "\\end{tabular}" in tex
        assert "связность" in tex

        # Спецсимволы экранированы: иначе .tex не компилируется. Коды
        # недостатков содержат подчёркивания (too_short, meaning_loss).
        defects_tex = paths["defects_tex"].read_text(encoding="utf-8")
        assert "too\\_short" in defects_tex, defects_tex.splitlines()[2]
        body = "\n".join(defects_tex.splitlines()[1:])   # без \begin{tabular}{...}
        assert "_" not in body.replace("\\_", ""), "остались неэкранированные _"

        # Markdown: подчёркивания тоже экранируются (иначе курсив).
        defects_md = paths["defects_md"].read_text(encoding="utf-8")
        assert "too\\_short" in defects_md

        # Полный ответ анализа сохранён как есть — рисунок воспроизводим.
        saved = json.loads(paths["analysis_json"].read_text(encoding="utf-8"))
        assert saved["points"] == ANALYSIS["points"]
        assert saved["notes"] == ANALYSIS["notes"]


def test_write_validation_tables_handles_empty_analysis():
    empty = {"agreement": [], "correlations": {"cells": [], "comparisons": []},
             "defects": {"rows": [], "defects": []}, "points": [], "notes": []}
    with tempfile.TemporaryDirectory() as tmp:
        paths = write_validation_tables(empty, 1, Path(tmp))
        # Файлы создаются даже без данных — только заголовки.
        assert paths["correlations_csv"].read_text(encoding="utf-8").strip() \
            .startswith("metric,criterion")
        assert paths["points_csv"].exists()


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
