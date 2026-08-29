"""styling.py — палитра классов, имена метрик в БД, метки моделей.

Цвета классов c1…c7 — из UI_REFRESH_BRIEF §2.3. Имена классов берём из
единого источника q_kernel.CLASS_LABELS (не дублируем).
"""

from __future__ import annotations

from src.q_kernel import CLASS_LABELS  # единый источник имён классов

# Цвета классов c1…c7 (ключи — строки, как возвращает q_kernel.classify).
CLASS_COLORS = {
    # "c1": "#2ca02c",  
    # "c2": "#d62728",  
    # "c3": "#1f77b4",  
    # "c4": "#9467bd",  
    # "c5": "#ff7f0e",  
    # "c6": "#17becf",  
    # "c7": "#8c564b",  
    
    "c1": '#2ecc71', # целевая зона — зелёный
    "c2": '#3498db', # избыточное копирование — красный
    "c3": '#9b59b6', # семантическая неполнота — синий
    "c4": '#f39c12', # лексическая неполнота — фиолетовый
    "c5": '#e74d3c', # информац. избыточность — оранжевый
    "c6": '#008f8f', # информац. недостаточность — голубой
    "c7": '#95a5a6', # семантический выброс — коричневый
}

CLASS_NAMES = dict(CLASS_LABELS)  # {"c1": "целевая зона", ...}

# ── Имена метрик в similarity_metrics ────────────────────────────────────
_MEASURE = {"p": "P", "r": "R", "f": "F1"}

_LEX_NAME = {
    "rouge1": lambda m: f"ROUGE-1-{_MEASURE[m]}",
    "rouge2": lambda m: f"ROUGE-2-{_MEASURE[m]}",
    "rougeL": lambda m: f"ROUGE-L-{_MEASURE[m]}",
}
_SEM_NAME = {"bertscore": lambda m: f"BERTScore-{_MEASURE[m]}"}
_COMP_NAME = {"chars": "compression_ratio_chars", "words": "compression_ratio_words"}


def resolve_metric_names(lex_mode: str, rouge_measure: str,
                         sem_mode: str, bert_measure: str,
                         comp_unit: str) -> tuple[str, str, str]:
    """(lex_mode, мера, sem_mode, мера, единица сжатия) → имена метрик в БД."""
    return (
        _LEX_NAME[lex_mode](rouge_measure),
        _SEM_NAME[sem_mode](bert_measure),
        _COMP_NAME[comp_unit],
    )


LEX_MODES = list(_LEX_NAME)        # для выпадающего списка
SEM_MODES = list(_SEM_NAME)
COMP_UNITS = list(_COMP_NAME)

# Обратное отображение: metric_convention профиля → имена метрик в БД
# (нужно, чтобы читать метрики под ВЫБРАННЫЙ профиль). Мера в профиле может быть
# словом ("precision") или кодом ("p").
_MEASURE_SUFFIX = {"p": "P", "r": "R", "f": "F1",
                   "precision": "P", "recall": "R", "f1": "F1"}
_ROUGE_PREFIX = {"rouge1": "ROUGE-1", "rouge2": "ROUGE-2", "rougeL": "ROUGE-L"}


def metric_names_from_convention(conv) -> tuple[str, str, str]:
    """Имена метрик в БД (lex, sem, comp) из metric_convention профиля."""
    lex = (f"{_ROUGE_PREFIX.get(conv.rouge, 'ROUGE-L')}"
           f"-{_MEASURE_SUFFIX.get(conv.rouge_measure, 'P')}")
    sem = "BERTScore-F1"      # семантическая ось — F1 (бриф §3)
    comp = _COMP_NAME.get(conv.compression_unit, "compression_ratio_chars")
    return lex, sem, comp


def model_short_label(label: str) -> str:
    """'org/Name::version' → компактная метка для подписи карточки."""
    if label == "reference":
        return "АР (эталон)"
    name = label.split("::", 1)[0]
    short = name.split("/")[-1]
    ver = label.split("::", 1)[1] if "::" in label else ""
    return f"{short} ({ver})" if ver else short


def model_group(label: str) -> str:
    """Группа модели для чекбоксов. По версии (в проекте версия ≈ конфиг/метод KWE).

    Если group-ключ хранится иначе (напр. в abstracts.keywords_config) — поправить здесь.
    """
    if "::" in label:
        return label.split("::", 1)[1] or "—"
    return "—"
