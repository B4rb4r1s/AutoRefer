"""test_bertscore_smoke.py — РЕАЛЬНЫЙ путь BERTScore (torch). Тяжёлый.

Пропускается, если torch/bert_score не установлены. На сервере/в образе с
WITH_BERTSCORE=1 проверяет, что семантическая метрика и сквозной /diagnose
действительно работают. Локально использует лёгкий энкодер rubert-tiny2
(скачивается с HF при первом запуске).

    ./.auref/bin/python modules/TSM/tests/test_bertscore_smoke.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np

TINY_ENC = "cointegrated/rubert-tiny2"

try:
    import bert_score  # noqa: F401
    import torch  # noqa: F401
    _HAVE_TORCH = True
except Exception:
    _HAVE_TORCH = False

_TMP = tempfile.mkdtemp(prefix="tsm_bs_")
os.environ["TSM_PROFILES_DIR"] = _TMP
os.environ.pop("DB_DSN", None)

_TSM_ROOT = Path(__file__).resolve().parents[1]
if str(_TSM_ROOT) not in sys.path:
    sys.path.insert(0, str(_TSM_ROOT))


def main() -> int:
    if not _HAVE_TORCH:
        print("SKIP  torch/bert_score не установлены — тяжёлый путь не проверяется")
        return 0

    from fastapi.testclient import TestClient
    from src import calibration as C
    from src import metrics as M
    from src.api import app
    from src.profile import save_profile

    # 1) Реальный BERTScore F1 на крошечной паре.
    f1 = M.bertscore_f1("Нейронные сети обучаются на данных.",
                        "Нейросети учатся на данных.",
                        encoder=TINY_ENC, device="cpu")
    assert 0.0 <= f1 <= 1.0, f1
    print(f"PASS  bertscore_f1 (rubert-tiny2) = {f1:.4f}")

    # 2) Сквозной /diagnose с реальным BERTScore (профиль на энкодере tiny).
    X = np.random.default_rng(0).normal([0.5, 0.7, 0.3], [0.1, 0.08, 0.05], size=(800, 3))
    prof = C.build_profile("p_tiny", X, h_sem=2.0, h_comp=1.5, beta=2.0, alpha=20.0,
                           kfold=0, bootstrap=0, encoder=TINY_ENC)
    save_profile(prof, _TMP)

    client = TestClient(app)
    r = client.post("/diagnose", json={
        "original_text": "Нейронные сети обучаются на больших корпусах текстов.",
        "summary_text": "Нейросети учатся на текстах.",
        "profile_id": "p_tiny",
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["class"] in {f"c{i}" for i in range(1, 8)}
    assert 0.0 < body["q"] <= 1.0
    assert 0.0 <= body["metrics"]["sem"] <= 1.0
    print(f"PASS  /diagnose e2e → class={body['class']} q={body['q']:.4f} "
          f"sem={body['metrics']['sem']:.4f}")

    print("\n2/2 passed (real BERTScore)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
