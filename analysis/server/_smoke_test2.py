"""Смоук: воспроизвести путь recompute_baselines с ruRoberta + явным num_layers."""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "modules" / "TSM"))
sys.path.insert(0, str(ROOT / "analysis" / "server"))

import psycopg
from psycopg.rows import dict_row
from recompute_baselines import BASELINE_MODELS, ENCODER, ENCODER_NUM_LAYERS, PAIRS_SQL
from src import metrics as M

conn = psycopg.connect("postgresql://user:1234@localhost:5534/articles")
with conn.cursor(row_factory=dict_row) as cur:
    cur.execute(PAIRS_SQL + " LIMIT 3", [list(BASELINE_MODELS)])
    pairs = cur.fetchall()
conn.close()

t0 = time.perf_counter()
f1 = M.bertscore_f1_batch(
    [p["original_text"] for p in pairs],
    [p["summary_text"] for p in pairs],
    encoder=ENCODER, device="cpu", num_layers=ENCODER_NUM_LAYERS)
print(f"bertscore({ENCODER}, num_layers={ENCODER_NUM_LAYERS}, cpu):",
      [round(x, 4) for x in f1], f"{time.perf_counter() - t0:.1f}s")
print("SMOKE2 OK")
