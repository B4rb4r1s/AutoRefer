#!/usr/bin/env python3
"""
tsm_analyze.py — CLI-обёртка над офлайн-аналитикой TSM.

Запускает полный аналитический конвейер TSM в headless-режиме (без фигур
и анимаций) поверх данных, уже лежащих в PostgreSQL:

  1. Загрузка метрик из БД через `TSM.tsm_db.prepare_dataframe_from_db`.
  2. Калибровка эталонного распределения ОТ-АР (μ, σ, фильтрация 3σ).
  3. Вычисление z-scores для всех машинных рефератов и авторских (reference).
  4. Диагностическая классификация (режимы: centered | reference | adaptive).
  5. Композитная метрика Q_inf = α·q_sem + β·q_lex + γ·q_align + δ·q_comp
     (с поддержкой несимметричного ядра через параметры h, k).

На выходе:
  - JSON-отчёт с калибровкой, порогами, распределением классов и агрегатами Q
    по моделям/группам ключевых слов;
  - опционально CSV с построчной диагностикой (`--dump-rows`).

Главное отличие от `TSM/tsm.py`: скрипт не строит графики, не зовёт
`expert_validation`/`report.report_generation` (они печатают в stdout),
и подходит для автоматического прогона в пилотных экспериментах КГС.

Примеры:
    # Базовый запуск: 480-корпус, пороги по ±2σ, вывод в JSON.
    python scripts/tsm_analyze.py --source 480 --threshold-mode centered \\
        --output results/tsm_480.json

    # С фильтрацией моделей и дампом построчной диагностики:
    python scripts/tsm_analyze.py --source 480 \\
        --models "Qwen/Qwen3-8B,ai-sage/GigaChat3-10B-A1.8B-bf16" \\
        --dump-rows results/tsm_480_rows.csv

    # Альтернативное ядро Q_inf (h=3, k=2 — сильнее штраф за большое z_comp):
    python scripts/tsm_analyze.py --source 480 --h-comp 3.0 --k-comp 2.0
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Подключение TSM / DATA как namespace-пакетов workspace.
_KGS_ROOT = Path(__file__).resolve().parents[1]
if str(_KGS_ROOT) not in sys.path:
    sys.path.insert(0, str(_KGS_ROOT))

from src import _bridge  # noqa: F401 — side-effect: добавляет AutoRefer/ в sys.path

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from TSM.tsm_db import prepare_dataframe_from_db  # noqa: E402
from TSM.src.calibrate_reference_distribution import (  # noqa: E402
    calibrate_reference_distribution,
)
from TSM.src.compute_z_score import compute_z_scores  # noqa: E402
from TSM.src.calibrate_thresholds import diagnose_all_summaries  # noqa: E402
from TSM.src.composite_metric import compute_quality_score  # noqa: E402

from DATA.db import Database as TSMDatabase  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("tsm_analyze")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_models(spec: Optional[str]) -> Optional[List[str]]:
    if not spec:
        return None
    return [s.strip() for s in spec.split(",") if s.strip()]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Headless-запуск аналитического конвейера TSM поверх БД",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- Источник данных ----------------------------------------------------
    p.add_argument("--dsn", default=None,
                   help="PostgreSQL DSN (если None — берётся из DATA/config).")
    p.add_argument("--source", default="480",
                   help="Значение publications.source для фильтра выборки.")
    p.add_argument("--models", default=None,
                   help="CSV-список имён моделей (whitelist). По умолчанию — все.")
    p.add_argument("--model-label", choices=["name", "name_version"],
                   default="name",
                   help="Как формировать метку model в DataFrame.")

    # --- Метрики ------------------------------------------------------------
    p.add_argument("--lex-mode",
                   choices=["rouge1", "rouge2", "rougeL", "bleu",
                            "chrf", "meteor", "ter"],
                   default="rougeL",
                   help="Какая лексическая метрика берётся из БД.")
    p.add_argument("--rouge-measure", choices=["f", "p", "r"], default="p",
                   help="Мера ROUGE (игнорируется для не-ROUGE).")
    p.add_argument("--sem-mode", choices=["bertscore"], default="bertscore",
                   help="Какая семантическая метрика берётся из БД.")
    p.add_argument("--bertscore-measure", choices=["f", "p", "r"], default="f",
                   help="Мера BERTScore.")
    p.add_argument("--compression-unit", choices=["chars", "words"],
                   default="chars",
                   help="Единица measure для compression_ratio.")

    # --- Пороги диагностики ------------------------------------------------
    p.add_argument("--threshold-mode",
                   choices=["centered", "reference", "adaptive"],
                   default="centered",
                   help="Метод калибровки порогов τ.")
    p.add_argument("--tau", type=float, default=2.0,
                   help="τ для режима centered.")
    p.add_argument("--percentile-low", type=float, default=10.0,
                   help="Нижний процентиль для reference/adaptive.")
    p.add_argument("--percentile-high", type=float, default=90.0,
                   help="Верхний процентиль для reference/adaptive.")

    # --- Композитная метрика ----------------------------------------------
    p.add_argument("--alpha", type=float, default=0.45, help="Вес q_sem.")
    p.add_argument("--beta", type=float, default=0.25, help="Вес q_lex.")
    p.add_argument("--gamma", type=float, default=0.15, help="Вес q_align.")
    p.add_argument("--delta", type=float, default=0.15, help="Вес q_comp.")
    p.add_argument("--h-comp", type=float, default=2.0,
                   help="Параметр h ядра q_comp (g_funk).")
    p.add_argument("--k-comp", type=float, default=2.0,
                   help="Параметр k ядра q_comp (крутизна sigmoid).")

    # --- Вывод -------------------------------------------------------------
    p.add_argument("--output", "-o", default=None,
                   help="Путь к JSON-отчёту (по умолчанию — stdout).")
    p.add_argument("--dump-rows", default=None,
                   help="Если задан — CSV с построчной диагностикой.")
    p.add_argument("--include-reference", action="store_true",
                   help="Добавить в отчёт агрегаты для reference (АР).")
    p.add_argument("--quiet", action="store_true",
                   help="Подавить INFO-логи (оставить только ошибки).")

    return p.parse_args()


# ---------------------------------------------------------------------------
# Конвейер
# ---------------------------------------------------------------------------

def _summarize_calibration(calib: Dict[str, Any]) -> Dict[str, Any]:
    """Выжимка калибровочного словаря (без массивов)."""
    out: Dict[str, Any] = {
        "mu_lex": float(calib["mu_lex"]),
        "sigma_lex": float(calib["sigma_lex"]),
        "mu_sem": float(calib["mu_sem"]),
        "sigma_sem": float(calib["sigma_sem"]),
        "n_used": int(calib.get("n_used", 0)),
        "outlier_doc_ids": list(calib.get("outlier_doc_ids", [])),
    }
    if "mu_comp" in calib:
        out["mu_comp"] = float(calib["mu_comp"])
        out["sigma_comp"] = float(calib["sigma_comp"])
    # Shapiro p-values, если посчитаны
    for key in ("shapiro_p_lex", "shapiro_p_sem", "shapiro_p_comp"):
        if key in calib and calib[key] is not None:
            try:
                out[key] = float(calib[key])
            except (TypeError, ValueError):
                pass
    return out


def _summarize_thresholds(th: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "mode": th.get("mode"),
    }
    for k in ("tau_lex_lower", "tau_lex_upper",
              "tau_sem_lower", "tau_sem_upper",
              "tau_comp_lower", "tau_comp_upper",
              "tau_value", "percentile_low", "percentile_high"):
        if k in th and th[k] is not None:
            try:
                out[k] = float(th[k])
            except (TypeError, ValueError):
                out[k] = th[k]
    if th.get("correlation") is not None:
        try:
            out["correlation"] = float(th["correlation"])
        except (TypeError, ValueError):
            pass
    return out


def _aggregate_q_by(df: pd.DataFrame, by: List[str]) -> List[Dict[str, Any]]:
    """Агрегирует Q и распределение диагнозов по произвольным столбцам."""
    if df.empty or not all(c in df.columns for c in by):
        return []
    rows: List[Dict[str, Any]] = []
    for key, grp in df.groupby(by, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        row: Dict[str, Any] = {col: (None if pd.isna(v) else v)
                               for col, v in zip(by, key)}
        row["n"] = int(len(grp))
        if "Q" in grp.columns:
            q = grp["Q"].dropna().astype(float)
            if not q.empty:
                row["Q_mean"] = round(float(q.mean()), 4)
                row["Q_std"] = round(float(q.std(ddof=1)), 4) if len(q) > 1 else 0.0
                row["Q_median"] = round(float(q.median()), 4)
        for metric in ("z_lex", "z_sem", "z_comp"):
            if metric in grp.columns:
                vals = grp[metric].dropna().astype(float)
                if not vals.empty:
                    row[f"{metric}_mean"] = round(float(vals.mean()), 4)
        if "diagnosis_type" in grp.columns:
            counts = grp["diagnosis_type"].value_counts()
            total = int(counts.sum())
            row["diag_dist"] = {
                str(k): {
                    "count": int(v),
                    "pct": round(100.0 * v / total, 2) if total else 0.0,
                }
                for k, v in counts.items()
            }
        rows.append(row)
    # Стабильный порядок: сначала по первому столбцу, затем по n убыв.
    rows.sort(key=lambda r: (str(r.get(by[0], "")), -r.get("n", 0)))
    return rows


def run(args: argparse.Namespace) -> Dict[str, Any]:
    if args.quiet:
        logging.getLogger().setLevel(logging.WARNING)

    logger.info("Подключение к БД (source=%s)…", args.source)
    db = TSMDatabase(dsn=args.dsn) if args.dsn else TSMDatabase()

    models = _parse_models(args.models)
    df_raw = prepare_dataframe_from_db(
        db,
        source=args.source,
        lex_mode=args.lex_mode,
        sem_mode=args.sem_mode,
        rouge_measure=args.rouge_measure,
        bertscore_measure=args.bertscore_measure,
        compression_unit=args.compression_unit,
        models=models,
        model_label=args.model_label,
        verbose=not args.quiet,
    )
    logger.info("Загружено строк: %d; уникальных doc_id: %d; моделей: %d",
                len(df_raw), df_raw["doc_id"].nunique(), df_raw["model"].nunique())

    # --- Калибровка ОТ-АР ---
    calibration = calibrate_reference_distribution(df_raw)

    # --- Z-scores ---
    df_models = df_raw[(df_raw["comparison"] == "OT-SR")
                       & (df_raw["model"] != "reference")].copy()
    df_z = compute_z_scores(df_models, calibration)

    df_z_ref = None
    if args.include_reference:
        df_ref_raw = df_raw[df_raw["model"] == "reference"].copy()
        if not df_ref_raw.empty:
            df_z_ref = compute_z_scores(df_ref_raw, calibration)

    # --- Диагностика ---
    df_diagnosed, thresholds = diagnose_all_summaries(
        df_z,
        df_raw,
        calibration,
        mode=args.threshold_mode,
        tau=args.tau,
        percentile_low=args.percentile_low,
        percentile_high=args.percentile_high,
    )

    df_diagnosed_ref = None
    thresholds_ref = None
    if df_z_ref is not None:
        df_diagnosed_ref, thresholds_ref = diagnose_all_summaries(
            df_z_ref,
            df_raw,
            calibration,
            mode=args.threshold_mode,
            tau=args.tau,
            percentile_low=args.percentile_low,
            percentile_high=args.percentile_high,
        )

    # --- Композитная метрика Q_inf ---
    df_final = compute_quality_score(
        df_diagnosed, df_raw,
        alpha=args.alpha, beta=args.beta,
        gamma=args.gamma, delta=args.delta,
        h=args.h_comp, k=args.k_comp,
        verbose=not args.quiet,
    )

    df_final_ref = None
    if df_diagnosed_ref is not None:
        df_final_ref = compute_quality_score(
            df_diagnosed_ref, df_raw,
            alpha=args.alpha, beta=args.beta,
            gamma=args.gamma, delta=args.delta,
            h=args.h_comp, k=args.k_comp,
            verbose=False,
        )

    # --- Сборка отчёта ----------------------------------------------------
    report: Dict[str, Any] = {
        "source": args.source,
        "corpus": {
            "n_rows": int(len(df_raw)),
            "n_docs": int(df_raw["doc_id"].nunique()),
            "n_models": int(df_raw["model"].nunique()),
            "models": sorted(df_raw["model"].unique().tolist()),
        },
        "metrics_config": {
            "lex_mode": args.lex_mode,
            "rouge_measure": args.rouge_measure,
            "sem_mode": args.sem_mode,
            "bertscore_measure": args.bertscore_measure,
            "compression_unit": args.compression_unit,
        },
        "calibration": _summarize_calibration(calibration),
        "thresholds": _summarize_thresholds(thresholds),
        "quality_weights": {
            "alpha": args.alpha, "beta": args.beta,
            "gamma": args.gamma, "delta": args.delta,
            "h_comp": args.h_comp, "k_comp": args.k_comp,
        },
    }

    # Агрегаты Q и диагностики
    report["by_model"] = _aggregate_q_by(df_final, ["model"])
    if "version" in df_final.columns:
        report["by_model_version"] = _aggregate_q_by(df_final, ["model", "version"])

    # Общая сводка по диагностическим классам
    diag_counts = df_final["diagnosis_type"].value_counts()
    total = int(diag_counts.sum())
    report["diagnosis_distribution"] = {
        str(k): {
            "count": int(v),
            "pct": round(100.0 * v / total, 2) if total else 0.0,
        }
        for k, v in diag_counts.items()
    }

    if df_final_ref is not None:
        report["reference"] = {
            "thresholds": _summarize_thresholds(thresholds_ref) if thresholds_ref else None,
            "by_model": _aggregate_q_by(df_final_ref, ["model"]),
        }

    # Глобальная статистика Q
    if "Q" in df_final.columns:
        q_all = df_final["Q"].dropna().astype(float)
        if not q_all.empty:
            report["Q_global"] = {
                "mean": round(float(q_all.mean()), 4),
                "std": round(float(q_all.std(ddof=1)), 4),
                "median": round(float(q_all.median()), 4),
                "p10": round(float(np.percentile(q_all, 10)), 4),
                "p90": round(float(np.percentile(q_all, 90)), 4),
                "n": int(len(q_all)),
            }

    # --- Опциональный дамп построчной диагностики -------------------------
    if args.dump_rows:
        dump_cols = [c for c in (
            "publication_id", "doc_id", "model", "version",
            "lexical", "semantic", "compression_ratio",
            "z_lex", "z_sem", "z_comp",
            "diagnosis_type", "diagnosis_confidence",
            "q_sem", "q_lex", "q_align", "q_comp", "Q",
        ) if c in df_final.columns]
        out_path = Path(args.dump_rows)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df_final[dump_cols].to_csv(out_path, index=False)
        logger.info("Построчная диагностика сохранена: %s (%d строк)",
                    out_path, len(df_final))
        report["dump_rows_path"] = str(out_path)

    return report


def main() -> int:
    args = parse_args()
    try:
        report = run(args)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Ошибка при выполнении TSM-анализа: %s", exc)
        return 1

    payload = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(payload, encoding="utf-8")
        logger.info("Отчёт сохранён: %s", out)
    else:
        # stdout — плоский JSON, удобно цеплять pipe'ом
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
