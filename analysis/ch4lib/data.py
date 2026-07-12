"""data.py — загрузка снапшота и канонические срезы (бриф §0, §1).

Канон анализа (утверждён):
    * 5 моделей сетки (см. CANON_MODEL_MAP) — прочие в раздел аномалий;
    * канонический профиль calib-480-v15-rRl (α=15, ruRoberta);
    * режимы E1–E4 (E5/revise в исследовании не участвует);
    * dep_tree = предложенный метод KWE («dep-trees» в брифе).

Дедупликация: у ~3.3 тыс. групп (модель, режим, метод, профиль, документ)
есть повторные прогоны (ранние тестовые исследования) — берём ПОСЛЕДНИЙ
(max run_id); политика фиксируется в §3 ноутбука.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / "results" / "snapshot"

# Полное имя в config.model → короткая метка для таблиц/рисунков.
CANON_MODEL_MAP = {
    "yandex/YandexGPT-5-Lite-8B-instruct-GGUF:latest": "YandexGPT-5-Lite-8B",
    "forzer/GigaChat3-10B-A1.8B:latest":               "GigaChat3-10B-A1.8B",
    "qwen3:4b-fp16":                                   "Qwen3-4B",
    "qwen3:8b-fp16":                                   "Qwen3-8B",
    "qwen2.5:7b-instruct":                             "Qwen2.5-7B",
}
# Порядок — как в брифе (§0 «состав сетки»).
MODEL_ORDER = ["YandexGPT-5-Lite-8B", "GigaChat3-10B-A1.8B",
               "Qwen3-4B", "Qwen3-8B", "Qwen2.5-7B"]

# Оговорка §1.3: неоднородность размеров/квантования — приводится в ноутбуке.
MODEL_NOTES = {
    "YandexGPT-5-Lite-8B": "8B, GGUF-квантование",
    "GigaChat3-10B-A1.8B": "10B MoE (~1.8B актив.), GGUF",
    "Qwen3-4B": "4B, fp16",
    "Qwen3-8B": "8B, fp16",
    "Qwen2.5-7B": "7B, instruct",
}

CANONICAL_PROFILE = "calib-480-v15-rRl"
PROFILE_ALPHA = {"calib-480-v10": 10, "calib-480-v15-rRl": 15,
                 "calib-480-v20-rRl": 20}

MODE_ORDER = ["E1", "E2", "E3", "E4"]

TERMS_ORDER = ["dep_tree", "tfidf", "spacy", "keybert", "textrank",
               "rutermextract"]
TERMS_LABELS = {
    "dep_tree": "dep-trees (KWE)", "tfidf": "TF-IDF", "spacy": "spaCy",
    "keybert": "KeyBERT", "textrank": "TextRank",
    "rutermextract": "rutermextract",
}

CLASS_ORDER = ["c1", "c2", "c3", "c4", "c5", "c6", "c7"]


# ── Загрузка ─────────────────────────────────────────────────────────────

def load_manifest() -> dict:
    return json.loads((SNAPSHOT / "manifest.json").read_text(encoding="utf-8"))


def load_items() -> pd.DataFrame:
    """items.parquet + производные колонки (model_label, terms_key)."""
    df = pd.read_parquet(SNAPSHOT / "items.parquet")
    df["model_label"] = df["model"].map(CANON_MODEL_MAP)
    df["is_canon_model"] = df["model_label"].notna()
    # У режимов без КС источник терминов не участвует в прогоне —
    # нормализуем к '—', чтобы дедуп/группировки не дробились (ср. study.py).
    df["terms_key"] = df["terms_method"].where(df["use_keywords"], "—")
    return df


def load_trajectories() -> pd.DataFrame:
    return pd.read_parquet(SNAPSHOT / "trajectories.parquet")


def load_publications() -> pd.DataFrame:
    return pd.read_csv(SNAPSHOT / "publications.csv")


# ── Срезы и дедупликация ─────────────────────────────────────────────────

DEDUP_KEYS = ["model", "mode", "terms_key", "profile_id", "publication_id"]


def dedup_latest(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Один прогон на (модель, режим, метод, профиль, документ): последний.

    Возвращает (дедуплицированный df, сколько строк отброшено).
    """
    before = len(df)
    out = (df.sort_values("run_id")
             .groupby(DEDUP_KEYS, dropna=False, sort=False)
             .tail(1))
    return out, before - len(out)


def slice_canonical(items: pd.DataFrame,
                    profile: str = CANONICAL_PROFILE,
                    status: str | None = "done") -> pd.DataFrame:
    """Канонический срез: 5 моделей, один профиль, (по умолчанию) done."""
    m = items["is_canon_model"] & (items["profile_id"] == profile)
    if status is not None:
        m &= items["status"] == status
    return items.loc[m].copy()
