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
CLASS_LABELS = {
    "c1": "c1 целевая зона", "c2": "c2 избыточное копирование",
    "c3": "c3 семантическая неполнота", "c4": "c4 лексическая неполнота",
    "c5": "c5 недостаточное сжатие", "c6": "c6 избыточное сжатие",
    "c7": "c7 семантический выброс",
}

# ── Базлайны блока 1 (abstracts, source=480) ─────────────────────────────
BASELINE_LABELS = {
    "IlyaGusev/rut5_base_sum_gazeta":          "ruT5-Gazeta",
    "IlyaGusev/mbart_ru_sum_gazeta":           "mBART-Gazeta",
    "csebuetnlp/mT5_multilingual_XLSum":       "mT5-XLSum",
    "utrobinmv/t5_summary_en_ru_zh_base_2048": "T5-sum (utrobinmv)",
    "lexrank":                                 "LexRank",
    "textrank":                                "TextRank",
}
FAMILY_RU = {"llm": "LLM", "transformer": "трансформер",
             "extractive": "экстрактивный"}

# Новая внутренняя оценка методов извлечения (modules/KWE, 2026-07-11):
# три режима сопоставления с авторскими КС; KWE == dep_tree сетки.
KWE_EVAL_DIRS = {
    "exact":   ROOT / "modules/KWE/results/evaluation/20260711_213626",
    "lemma":   ROOT / "modules/KWE/results/evaluation/20260711_212633",
    "partial": ROOT / "modules/KWE/results/evaluation/20260711_223733",
}
# Старая оценка (KWE-evaluation, 2026-04-03, 5000 док 17k, partial):
KWE_EVAL_OLD_CSV = ROOT / "modules/KWE-evaluation/reports/5000-17k/final_ranking.csv"
# Имя метода старого отчёта → ключ новой оценки.
KWE_OLD_NAME_MAP = {
    "KWE": "KWE", "TextRank": "textrank", "SpaCy": "spacy",
    "ruTermExtrac": "rutermextract", "TF-IDF": "tfidf", "YAKE": "yake",
    "BM25": "bm25", "RAKE": "rake", "KeyBERT": "keybert",
}
# Ключ внутренней оценки → метод сетки (для сопоставления с блоком 4).
KWE_TO_TERMS = {"KWE": "dep_tree", "tfidf": "tfidf", "spacy": "spacy",
                "keybert": "keybert", "textrank": "textrank",
                "rutermextract": "rutermextract"}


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


def load_raw_metrics() -> pd.DataFrame:
    """Сырые s_lex/s_sem/s_comp рефератов прогонов (по abstract_id)."""
    return pd.read_parquet(SNAPSHOT / "raw_metrics.parquet")


def load_baseline_raw() -> pd.DataFrame:
    """Сырые метрики базлайнов (серверный CSV + локальный доп. utrobinmv).

    Дедупликация по abstract_id (последний файл в списке приоритетнее).
    """
    frames = []
    for name in ("baseline_raw_ruroberta.csv",
                 "baseline_raw_ruroberta_utrobinmv.csv"):
        p = SNAPSHOT / name
        if p.exists():
            frames.append(pd.read_csv(p))
    if not frames:
        raise FileNotFoundError("нет baseline_raw_ruroberta*.csv в snapshot/")
    df = (pd.concat(frames, ignore_index=True)
          .drop_duplicates(subset="abstract_id", keep="last"))
    df = df[df["empty_summary"] == False].copy()  # noqa: E712
    df["method_label"] = df["model_name"].map(BASELINE_LABELS)
    df["family"] = df["family"].map(FAMILY_RU).fillna(df["family"])
    return df


def load_kwe_eval_new() -> pd.DataFrame:
    """Новая внутренняя оценка (3 режима сопоставления) → tidy DataFrame."""
    import json as _json
    rows = []
    for mode, d in KWE_EVAL_DIRS.items():
        j = _json.loads((d / "summary.json").read_text(encoding="utf-8"))
        for r in j["results"]:
            rows.append({
                "match_mode": mode, "method": r["method"],
                "docs_covered": r["docs_covered"],
                "num_documents": r["num_documents"],
                "p_at_5": r["precision_at_k"]["5"],
                "r_at_5": r["recall_at_k"]["5"],
                "f1_at_5": r["f1_at_k"]["5"],
                "f1_at_10": r["f1_at_k"]["10"],
                "map": r["map"], "coverage": r["coverage"],
            })
    df = pd.DataFrame(rows)
    return df[df["docs_covered"] > 0].reset_index(drop=True)


def load_kwe_eval_old() -> pd.DataFrame:
    """Старая оценка (2026-04, 5000 док, partial) из final_ranking.csv."""
    df = pd.read_csv(KWE_EVAL_OLD_CSV)
    df["method"] = df[df.columns[0]].map(KWE_OLD_NAME_MAP)
    return df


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
