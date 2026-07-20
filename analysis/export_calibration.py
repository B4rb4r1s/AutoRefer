"""export_calibration.py — вход канонической калибровки (§4.3.1, артефакт 3).

Выгружает сырые базовые метрики пар «текст — авторский реферат» корпуса 480,
на которых построен канонический профиль `calib-480-v15-rRl` (ruRoberta, α=15).

**Отбор слоя.** В `similarity_metrics` для этих пар накоплено ~16 исторических
слоёв расчёта (апрель–май — эпоха rubert-tiny2, μ_lex≈0.514). Канонический
профиль создан 2026-07-05; слой с этой датой расчёта воспроизводит μ профиля
с точностью ~1e-5 и берётся как вход калибровки. Дата задаётся `--date`.

Результат: analysis/results/snapshot/calibration_pairs.parquet
    (publication_id, s_lex, s_sem, s_comp, is_outlier)
`is_outlier` — из meta.outliers.ids профиля (правило 3σ, 67 документов).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import psycopg
from psycopg.rows import dict_row

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "results" / "snapshot" / "calibration_pairs.parquet"
PROFILE = ROOT / "modules" / "TSM" / "profiles" / "calib-480-v15-rRl.json"
DEFAULT_DSN = "postgresql://user:1234@localhost:5534/articles"
CALIB_DATE = "2026-07-05"

NAMES = {"ROUGE-L-P": "s_lex", "BERTScore-F1": "s_sem",
         "compression_ratio_chars": "s_comp"}

SQL = """
SELECT sm.publication_id, sm.metric_name,
       count(*) AS n_rows,
       count(DISTINCT sm.metric_value) AS n_vals,
       avg(sm.metric_value) AS v
FROM similarity_metrics sm
JOIN publications p ON p.id = sm.publication_id AND p.source = '480'
JOIN abstracts a ON a.id = sm.abstract_id AND a.abstract_type = 'author'
WHERE sm.comparison_type = 'text_vs_author'
  AND sm.calculated_at::date = %s
  AND sm.metric_name = ANY(%s)
GROUP BY 1, 2
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dsn", default=DEFAULT_DSN)
    ap.add_argument("--date", default=CALIB_DATE,
                    help="дата расчёта слоя метрик (по умолчанию дата профиля)")
    args = ap.parse_args()

    with psycopg.connect(args.dsn, row_factory=dict_row) as conn:
        cur = conn.cursor()
        cur.execute(SQL, [args.date, list(NAMES)])
        df = pd.DataFrame(cur.fetchall())
    if df.empty:
        raise SystemExit(f"нет метрик text_vs_author за {args.date}")

    multi = int((df["n_vals"] > 1).sum())
    print(f"слой {args.date}: групп (док×метрика) {len(df)}, "
          f"строк на группу ~{df['n_rows'].mean():.1f}, "
          f"групп с расхождением значений внутри слоя: {multi}")

    wide = (df.pivot(index="publication_id", columns="metric_name", values="v")
            .rename(columns=NAMES).dropna().sort_index())
    prof = json.loads(PROFILE.read_text(encoding="utf-8"))
    out_ids = set(prof["meta"]["outliers"]["ids"])
    wide["is_outlier"] = wide.index.isin(out_ids)
    wide = wide.reset_index()

    kept = wide[~wide["is_outlier"]]
    print(f"документов: {len(wide)}; выбросов: {int(wide['is_outlier'].sum())}; "
          f"осталось: {len(kept)} (в профиле corpus_size={prof['meta']['corpus_size']})")
    for ax in ("lex", "sem", "comp"):
        print(f"  μ_{ax:5} профиль {prof['mu'][ax]:.6f} | "
              f"пересчёт {kept['s_' + ax].mean():.6f}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    wide.to_parquet(OUT, index=False)
    print(f"\ncalibration_pairs.parquet: {len(wide)} строк → {OUT}")


if __name__ == "__main__":
    main()
