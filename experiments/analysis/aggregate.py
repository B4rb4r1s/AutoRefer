"""Агрегации результатов прогонов для Главы 4 (Фаза 5).

Читает выгрузки раннера (`<results>/runs/<hash>/results.jsonl`) в tidy-DataFrame
и строит сводки по `model × mode`: средняя Q, доля в целевой зоне (c1), средние z
по осям, среднее число итераций, доля досрочной остановки.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

# Колонки одной записи результата (per (run, doc)).
RESULT_COLUMNS = [
    "run_hash", "mode", "model", "keyword_source", "doc_id",
    "lex_score", "sem_score", "comp_ratio",
    "z_lex", "z_sem", "z_comp",
    "diagnostic_class", "class_code", "q_inf",
    "n_iterations", "reached_target", "stop_reason",
]


def load_run_results(results_dir: str | Path) -> pd.DataFrame:
    """Собирает все `runs/*/results.jsonl` в один DataFrame (одна строка = (прогон, документ))."""
    runs_dir = Path(results_dir) / "runs"
    rows: list[dict] = []
    if runs_dir.exists():
        for rf in sorted(runs_dir.glob("*/results.jsonl")):
            for line in rf.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except Exception:  # noqa: BLE001
                    continue
    if not rows:
        return pd.DataFrame(columns=RESULT_COLUMNS)
    return pd.DataFrame(rows)


def aggregate_by_model_mode(df: pd.DataFrame) -> pd.DataFrame:
    """Сводка по model × mode (таблица Главы 4)."""
    if df.empty:
        return pd.DataFrame()
    g = df.groupby(["model", "mode"], sort=True)
    agg = g.agg(
        n=("q_inf", "size"),
        q_mean=("q_inf", "mean"),
        q_std=("q_inf", "std"),
        target_zone_share=("diagnostic_class", lambda s: float((s == 1).mean())),
        z_lex_mean=("z_lex", "mean"),
        z_sem_mean=("z_sem", "mean"),
        z_comp_mean=("z_comp", "mean"),
        iters_mean=("n_iterations", "mean"),
        early_stop_share=("reached_target", "mean"),
    ).reset_index()
    # Округление для читаемости таблиц.
    for col in agg.columns:
        if agg[col].dtype.kind == "f":
            agg[col] = agg[col].round(4)
    return agg.sort_values(["mode", "model"]).reset_index(drop=True)


def trajectory_long(df: pd.DataFrame) -> pd.DataFrame:
    """Длинный формат траекторий: строка на (прогон, документ, итерация)."""
    recs: list[dict] = []
    if df.empty or "trajectory" not in df.columns:
        return pd.DataFrame(columns=["mode", "model", "run_hash", "doc_id", "iteration", "q_inf"])
    for _, r in df.iterrows():
        for step in (r.get("trajectory") or []):
            recs.append({
                "mode": r["mode"], "model": r["model"], "run_hash": r["run_hash"],
                "doc_id": r["doc_id"], "iteration": step["iteration"],
                "q_inf": step["q_inf"], "diagnostic_class": step["diagnostic_class"],
            })
    return pd.DataFrame(recs)


def class_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Доли диагностических классов c1..c7 по режимам (для диаграмм/таблиц)."""
    if df.empty:
        return pd.DataFrame()
    ct = df.groupby(["mode", "class_code"]).size().unstack(fill_value=0)
    share = ct.div(ct.sum(axis=1), axis=0).round(4)
    return share.reset_index()
