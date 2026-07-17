"""recompute_baselines.py — пересчёт сырых метрик базлайнов под ruRoberta (GPU).

Зачем (бриф §1.2, блок 1): рефераты дообученных трансформеров и экстрактивных
методов лежат в ``abstracts``; их BERTScore в БД посчитан неизвестным энкодером.
Для сравнения с LLM под каноническим профилем (ruRoberta-large) сырые метрики
пересчитываются ЗАНОВО — той же конвенцией, тем же кодом ``modules/TSM/src``,
что использовался при калибровке и в прогонах:

    s_lex  — ROUGE-L precision по леммам (metrics.rouge_l_precision);
    s_sem  — BERTScore-F1, encoder=ai-forever/ruRoberta-large
             (metrics.bertscore_f1_batch: усечение до лимита позиций энкодера —
             та же конвенция, что в /diagnose и калибровке);
    s_comp — отношение длин в символах (metrics.compression_ratio_chars).

Q и классы по профилям НЕ считаются здесь — это делает ноутбук локально
(diagnose_from_metrics), чтобы одни и те же сырые метрики можно было прогнать
под всеми тремя профилями α.

ЗАПУСК НА СЕРВЕРЕ (venv/образ TSM: torch+cuda, bert_score, pymorphy3, psycopg):

    cd <корень AutoRefer>
    BERTSCORE_DEVICE=cuda python analysis/server/recompute_baselines.py \
        --dsn postgresql://user:1234@localhost:5534/articles \
        --out results/snapshot/baseline_raw_ruroberta.csv

Только SELECT; в БД ничего не пишется. Результат (CSV + .meta.json) вернуть
в рабочую копию анализа: results/snapshot/.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import psycopg
from psycopg.rows import dict_row

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "modules" / "TSM"))

from src import metrics as M  # noqa: E402  (конвенция TSM — единственный источник)

ENCODER = "ai-forever/ruRoberta-large"
# bert_score не содержит эту модель в своей встроенной карте model2layers →
# без явного num_layers лезет за конфигом сам (AutoConfig.from_pretrained) и
# при недоступности HF Hub с сервера роняется в чужой KeyError вместо внятной
# ошибки (тот же слепой fallback в modules/TSM/src/metrics._resolve_num_layers
# молча глотает исключение и подставляет None). Фиксируем число слоёв явно —
# проверено: AutoConfig.from_pretrained(ENCODER).num_hidden_layers == 24
# (стандартная архитектура RoBERTa-large) — сеть на этапе счёта не нужна.
ENCODER_NUM_LAYERS = 24

# Базлайны блока 1 (утверждено): 4 дообученных трансформера + 2 экстрактивных.
BASELINE_MODELS = {
    # models.name                              → семейство для анализа
    "IlyaGusev/rut5_base_sum_gazeta":            "transformer",
    "IlyaGusev/mbart_ru_sum_gazeta":             "transformer",
    "csebuetnlp/mT5_multilingual_XLSum":         "transformer",
    "utrobinmv/t5_summary_en_ru_zh_base_2048":   "transformer",
    "lexrank":                                   "extractive",
    "textrank":                                  "extractive",
}

PAIRS_SQL = """
SELECT p.id  AS publication_id,
       a.id  AS abstract_id,
       m.name    AS model_name,
       m.version AS model_version,
       COALESCE(p.clean_text, p.full_text) AS original_text,
       a.text    AS summary_text
FROM abstracts a
JOIN publications p ON p.id = a.publication_id AND p.source = '480'
JOIN models m       ON m.id = a.model_id
WHERE a.abstract_type = 'machine'
  AND m.name = ANY(%s)
  AND m.version IN ('abstractive', 'extractive')
ORDER BY m.name, p.id
"""


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Пересчёт сырых метрик базлайнов (ruRoberta)")
    ap.add_argument("--dsn", default=os.environ.get(
        "DB_DSN", "postgresql://user:1234@localhost:5534/articles"))
    ap.add_argument("--out", default=str(ROOT / "analysis" / "results"
                                         / "snapshot"
                                         / "baseline_raw_ruroberta.csv"))
    ap.add_argument("--device", default=os.environ.get("BERTSCORE_DEVICE", "cuda"))
    ap.add_argument("--chunk", type=int, default=256,
                    help="размер чанка BERTScore (пар за один вызов score)")
    ap.add_argument("--limit", type=int, default=None,
                    help="пробный прогон: только первые N пар (проверка GPU/энкодера)")
    ap.add_argument("--models", default=None,
                    help="фильтр по именам моделей (через запятую); по умолчанию все")
    args = ap.parse_args()

    models = list(BASELINE_MODELS)
    if args.models:
        models = [m.strip() for m in args.models.split(",")]
        unknown = [m for m in models if m not in BASELINE_MODELS]
        if unknown:
            sys.exit(f"Неизвестные модели (нет в BASELINE_MODELS): {unknown}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"DSN: {args.dsn.split('@')[-1]}  device={args.device}  encoder={ENCODER}")
    sql = PAIRS_SQL + (f" LIMIT {int(args.limit)}" if args.limit else "")
    conn = psycopg.connect(args.dsn)
    try:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(sql, [models])
            pairs = cur.fetchall()
    finally:
        conn.close()
    print(f"Пар (оригинал, реферат): {len(pairs)} "
          f"по {len({r['model_name'] for r in pairs})} моделям")
    if not pairs:
        sys.exit("Пары не найдены — проверьте DSN/наличие данных.")

    # ── 1. Дешёвые метрики + защита от пустых рефератов ──────────────────
    rows: list[dict] = []
    t0 = time.perf_counter()
    for i, r in enumerate(pairs):
        summary = (r["summary_text"] or "").strip()
        original = r["original_text"] or ""
        empty = not summary
        rows.append({
            "publication_id": r["publication_id"],
            "abstract_id": r["abstract_id"],
            "model_name": r["model_name"],
            "model_version": r["model_version"],
            "family": BASELINE_MODELS[r["model_name"]],
            "chars_original": len(original.strip()),
            "chars_summary": len(summary),
            "empty_summary": empty,
            "s_lex": 0.0 if empty else M.rouge_l_precision(original, summary, True),
            "s_comp": M.compression_ratio_chars(original, summary),
            "s_sem": None,  # заполняется батчем ниже
        })
        if (i + 1) % 200 == 0:
            print(f"  lex/comp: {i + 1}/{len(pairs)} "
                  f"({time.perf_counter() - t0:.0f}s)")

    # ── 2. BERTScore батчами (GPU) ────────────────────────────────────────
    todo = [(i, pairs[i]) for i, row in enumerate(rows) if not row["empty_summary"]]
    print(f"BERTScore: {len(todo)} пар (пустых рефератов: {len(rows) - len(todo)})")
    t0 = time.perf_counter()
    for start in range(0, len(todo), args.chunk):
        chunk = todo[start:start + args.chunk]
        originals = [p["original_text"] or "" for _, p in chunk]
        summaries = [(p["summary_text"] or "").strip() for _, p in chunk]
        f1 = M.bertscore_f1_batch(originals, summaries,
                                  encoder=ENCODER, device=args.device,
                                  num_layers=ENCODER_NUM_LAYERS)
        for (idx, _), v in zip(chunk, f1):
            rows[idx]["s_sem"] = v
        done = min(start + args.chunk, len(todo))
        print(f"  bertscore: {done}/{len(todo)} ({time.perf_counter() - t0:.0f}s)")

    # ── 3. Запись CSV + метаданные ────────────────────────────────────────
    fields = ["publication_id", "abstract_id", "model_name", "model_version",
              "family", "s_lex", "s_sem", "s_comp",
              "chars_original", "chars_summary", "empty_summary"]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: row[k] for k in fields})

    meta = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "encoder": ENCODER,
        "device": args.device,
        "dsn_host": args.dsn.split("@")[-1],
        "git_commit": git_commit(),
        "n_pairs": len(rows),
        "n_empty_summaries": sum(r["empty_summary"] for r in rows),
        "models": {name: sum(r["model_name"] == name for r in rows)
                   for name in BASELINE_MODELS},
        "convention": {
            "s_lex": "ROUGE-L precision, lemmatize=True (pymorphy3), "
                     "modules/TSM/src/metrics.rouge_l_precision",
            "s_sem": f"BERTScore-F1, metrics.bertscore_f1_batch, "
                     f"num_layers={ENCODER_NUM_LAYERS} (фиксировано явно), "
                     f"truncation до лимита позиций энкодера",
            "s_comp": "chars(summary)/chars(original), "
                      "metrics.compression_ratio_chars",
        },
    }
    out_path.with_suffix(".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Готово: {out_path}\n       + {out_path.with_suffix('.meta.json')}")


if __name__ == "__main__":
    main()
