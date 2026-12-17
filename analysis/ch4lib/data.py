"""data.py — загрузка снапшота и канонические срезы (бриф §0, §1).

Канон анализа (утверждён):
    * 5 моделей сетки (см. CANON_MODEL_MAP) — прочие в раздел аномалий;
    * канонический профиль calib-480-v15-rRl (α=15, ruRoberta);
    * режимы E1–E4 (E5/revise в исследовании не участвует);
    * dep_tree = предложенный метод KWE («dep-trees» в брифе).

В каждой ячейке (условия, документ, индекс повтора) берём запись с
максимальным run_id до фильтрации статусов.

**Эпохи KWE (решение автора).** 12–13.07 метод `dep_tree` (KWE) обновлён —
термины приводятся к согласованному именительному падежу; исследование
`study=26226` перепрогнало этим KWE арм `dep_tree` и режимы без КС (E1/E3)
по всем моделям и профилям. Между эпохами не менялось НИЧЕГО, кроме KWE
(подтверждено автором), поэтому разница эпох = эффект обновления.

Канон: для армов, затронутых перепрогоном, берём ТОЛЬКО новую эпоху — иначе
дедуп «последний run_id» откатывался бы на старый KWE там, где новый прогон
упал (2–8% ячеек), и арм становился бы молчаливой смесью двух версий метода.
Нетронутые источники терминов (tfidf/spacy/keybert/textrank/rutermextract)
остаются старой эпохи — их код не менялся.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
# SNAPSHOT = ROOT / "results" / "snapshot"
SNAPSHOT = ROOT / "analysis" / "results" / "snapshot"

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

# CANONICAL_PROFILE = "calib-480-v10"
CANONICAL_PROFILE = "calib-480-v15-rRl"
# CANONICAL_PROFILE = "calib-480-v20-rRl"
PROFILE_ALPHA = {"calib-480-v10": 10, "calib-480-v15-rRl": 15,
                 "calib-480-v20-rRl": 20}

# Граница эпох KWE: прогоны с created_at >= ERA_CUT сделаны обновлённым
# dep_tree (study 26226, 12–13.07; смоук 32322, 14.07).
ERA_CUT = pd.Timestamp("2026-07-12")
ERA_NEW, ERA_OLD = "новый KWE", "старый KWE"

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

# Внутренняя оценка методов извлечения (modules/KWE) — ФИНАЛЬНАЯ (!final,
# 2026-07-16): корпус 17k, N=9 991, покрытие всех методов 100% (KWE-легаси
# 9 895/9 991), три режима сопоставления с авторскими КС.
KWE_EVAL_FINAL = ROOT / "modules/KWE/results/evaluation/!final"
KWE_EVAL_DIRS = {
    "exact":   KWE_EVAL_FINAL / "exact",
    "lemma":   KWE_EVAL_FINAL / "lemma",
    "partial": KWE_EVAL_FINAL / "partial",
}
KWE_EVAL_DIRS_PRE = {   # до обновления (для сверки воспроизводимости)
    "exact":   ROOT / "modules/KWE/results/evaluation/20260711_213626",
    "lemma":   ROOT / "modules/KWE/results/evaluation/20260711_212633",
    "partial": ROOT / "modules/KWE/results/evaluation/20260711_223733",
}
# Старая оценка (KWE-evaluation, 2026-04-03, 5000 док 17k, partial):
KWE_EVAL_OLD_CSV = ROOT / "modules/KWE-evaluation/reports/5000-17k/final_ranking.csv"
# Имя метода старого отчёта → ключ оценки.
KWE_OLD_NAME_MAP = {
    "KWE": "KWE",
    "TextRank": "textrank",
    "SpaCy": "spacy",
    "ruTermExtrac":
    "rutermextract",
    "TF-IDF": "tfidf",
    "YAKE": "yake",
    "BM25": "bm25",
    "RAKE": "rake",
    "KeyBERT": "keybert",
}
# Ключ внутренней оценки → источник терминов сетки.
# ВАЖНО: сеточный `dep_tree` пишут портал и KWE /batch (имя из реестра
# DepTreeExtractor.name); строка `KWE` — легаси-пайплайн
# modules/KWE-evaluation (другая реализация/конфиг), в сетке НЕ участвует.
KWE_TO_TERMS = {
    "dep_tree": "dep_tree",
    "tfidf": "tfidf",
    "spacy": "spacy",
    "keybert": "keybert",
    "textrank": "textrank",
    "rutermextract": "rutermextract"
}
KWE_LEGACY_ROW = "KWE"   # в Главе 4 — справочно (в сетке не участвует)

# ── Аналитика методов извлечения (kwe_evaluation.ipynb) ──────────────────
# Решение автора (17.07): предложенный метод — ОДИН, текущий модуль KWE
# (dep-trees); легаси-реализация (строка 'KWE') из аналитики исключена
# (load_kwe_final по умолчанию её отфильтровывает).
KWE_METHOD_LABELS = {
    "dep_tree": "KWE (dep-trees)",
    "KWE": "KWE (легаси, исключён)",
    "textrank": "TextRank",
    "rutermextract": "ruTermExtract",
    "spacy": "spaCy",
    "tfidf": "TF-IDF",
    "bm25": "BM25",
    "yake": "YAKE",
    "keybert": "KeyBERT",
    "rake": "RAKE",
}
KWE_METHOD_FAMILIES = {
    "dep_tree": "предложенный",
    "KWE": "предложенный",
    "tfidf": "статистический",
    "bm25": "статистический",
    "yake": "статистический",
    "rake": "статистический",
    "textrank": "графовый",
    "rutermextract": "лингвистический",
    "spacy": "лингвистический",
    "keybert": "нейросетевой",
}
MATCH_MODE_LABELS = {
    "exact": "exact (точное)",
    "lemma": "lemma (леммы)",
    "partial": "partial (подстроки)"
}


def load_kwe_final(include_legacy: bool = False) -> pd.DataFrame:
    """Финальная оценка методов извлечения: !final/*/summary.csv → tidy df.

    Колонки: method, method_label, family, match_mode, docs_covered, n_docs,
    p_at_{5,10,20}, r_at_{5,10,20}, f1_at_{5,10,20}, map, coverage.

    По умолчанию строка легаси-реализации ('KWE') ИСКЛЮЧАЕТСЯ (решение
    автора 17.07: предложенный метод один — текущий модуль dep-trees).
    """
    frames = []
    for mode, d in KWE_EVAL_DIRS.items():
        df = pd.read_csv(d / "summary.csv")
        cov = df["docs"].str.split("/", expand=True).astype(int)
        out = pd.DataFrame({
            "method":           df["method"],
            "match_mode":       mode,
            "docs_covered":     cov[0],
            "n_docs":           cov[1],
            "map":              df["MAP"],
            "coverage":         df["Coverage"],
        })
        for k in (5, 10, 20):
            out[f"p_at_{k}"] =  df[f"P@{k}"]
            out[f"r_at_{k}"] =  df[f"R@{k}"]
            out[f"f1_at_{k}"] = df[f"F1@{k}"]
        frames.append(out)
    df = pd.concat(frames, ignore_index=True)
    if not include_legacy:
        df = df[df["method"] != KWE_LEGACY_ROW].reset_index(drop=True)
    df["method_label"] = df["method"].map(KWE_METHOD_LABELS)
    df["family"] = df["method"].map(KWE_METHOD_FAMILIES)
    return df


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
    df["era"] = np.where(df["created_at"] >= ERA_CUT, ERA_NEW, ERA_OLD)
    return df


def load_trajectories() -> pd.DataFrame:
    return pd.read_parquet(SNAPSHOT / "trajectories.parquet")


def load_publications() -> pd.DataFrame:
    return pd.read_csv(SNAPSHOT / "publications.csv")


def load_raw_metrics() -> pd.DataFrame:
    """Сырые s_lex/s_sem/s_comp рефератов прогонов (по abstract_id)."""
    return pd.read_parquet(SNAPSHOT / "raw_metrics.parquet")


def load_calibration_pairs() -> pd.DataFrame:
    """Сырые метрики пар «документ — АВТОРСКИЙ реферат» (эталон калибровки).

    Те самые пары, на которых оценены μ/σ и пороги ν профиля. Колонка
    ``is_outlier`` помечает отбракованные правилом 3σ при калибровке.

    ВАЖНО при интерпретации: профиль построен на этих же парах, поэтому после
    отбраковки их z-облако центрировано (среднее 0, с.к.о. 1) ПО ПОСТРОЕНИЮ, а
    не по измерению. Использовать как эталон-ориентир, не как контрольную
    группу: доля попаданий в целевую зону здесь — следствие выбора α.
    """
    return pd.read_parquet(SNAPSHOT / "calibration_pairs.parquet")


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


def load_kwe_eval_new(dirs: dict | None = None) -> pd.DataFrame:
    """Внутренняя оценка (3 режима сопоставления) → tidy DataFrame."""
    import json as _json
    rows = []
    for mode, d in (dirs or KWE_EVAL_DIRS).items():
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

# Archived factorial series. Pilot 1734 uses different limits.
CANONICAL_STUDIES = (4925, 20163, 26226)
DEDUP_KEYS = ["model", "mode", "terms_key", "profile_id", "publication_id"]
ARM_KEYS = ["model", "mode", "terms_key"]


def _condition_keys(df):
    if "condition_id" in df:
        if df["condition_id"].isna().any():
            raise ValueError("Missing condition_id")
        return ["condition_id"]
    # Older snapshots lack the full configuration. Preserve every available axis.
    return [k for k in ("backend", "model", "mode", "terms_key", "terms_top_k",
                         "profile_id", "profile_revision", "encoder", "policy_version",
                         "selection_strategy", "think", "num_ctx", "t_max", "max_generation_requests",
                         "seed_base", "theta0_json", "prompts_json", "aspect", "lang")
            if k in df]


def cell_keys(df):
    return _condition_keys(df) + ["publication_id"] + (["repeat_index"] if "repeat_index" in df else [])


def dedup_latest(df: pd.DataFrame,
                 keys: list[str] | None = None) -> tuple[pd.DataFrame, int]:
    """Highest run_id in each condition × publication × repeat, before filtering errors."""
    if keys is None:
        keys = cell_keys(df)
    out = df.sort_values("run_id").drop_duplicates(keys, keep="last")
    return out, len(df) - len(out)


def require_single_condition(df):
    """Stop the single-series notebook instead of pooling multiple designs."""
    keys = [*ARM_KEYS, "profile_id"]
    cols = list(dict.fromkeys(keys + _condition_keys(df)))
    if "repeat_index" in df:
        cols.append("repeat_index")
    designs = df[cols].drop_duplicates()
    if designs.duplicated(keys).any():
        raise ValueError("Multiple conditions or repeats per arm. Filter condition_id and repeat_index first.")


def _arm(df: pd.DataFrame) -> pd.Series:
    keys = _condition_keys(df)
    if "repeat_index" in df:
        keys.append("repeat_index")
    # Include missing levels in an explicit group, rather than losing all NULL backends.
    return df.groupby(keys, dropna=False, sort=False).ngroup()


def apply_era_policy(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Арм перепрогнан новым KWE → берём только новую эпоху; иначе — как есть.

    Иначе дедуп «последний run_id» откатится на старый KWE в ячейках, где
    новый прогон упал, и арм станет смесью версий метода (см. модульный
    docstring). Возвращает (df, статистика отброшенного).
    """
    arm = _arm(df)
    touched = set(arm[df["era"] == ERA_NEW])
    is_touched = arm.isin(touched)
    keep = (~is_touched) | (df["era"] == ERA_NEW)
    return df.loc[keep].copy(), {
        "armов перепрогнано": len(touched),
        "старых строк отброшено в перепрогнанных армах": int((~keep).sum()),
    }


def slice_canonical(items: pd.DataFrame,
                    profile: str | None = CANONICAL_PROFILE,
                    status: str | None = "done",
                    era_policy: bool = True, *,
                    study_ids=CANONICAL_STUDIES) -> pd.DataFrame:
    """Канонический срез: 5 моделей, профиль, done, политика эпох + дедуп."""
    m = items["is_canon_model"].copy()
    if study_ids is not None:
        m &= items.study_id.isin(study_ids)
        if not m.any():
            raise ValueError("No matching study. Specify study_ids for this snapshot.")
    if profile is not None:
        m &= items["profile_id"] == profile
    else:
        m &= items["profile_id"].isin(PROFILE_ALPHA)
    df = items.loc[m].copy()
    if era_policy:
        df, _ = apply_era_policy(df)
    df, _ = dedup_latest(df)
    require_single_condition(df)
    return df if status is None else df[df["status"] == status].copy()
