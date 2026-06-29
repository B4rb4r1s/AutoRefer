"""metrics.py — базовые метрики по паре текстов (бриф §3).

СКЕЛЕТ Ф0: сигнатуры зафиксированы, тела — в Ф2.

Конвенция (бриф §3):
    s_lex  — ROUGE-L precision по ЛЕММАТИЗИРОВАННОМУ тексту (pymorphy3).
             Реализуется в лоб через LCS, без зависимости rouge_score.
    s_sem  — BERTScore (F1). Энкодер и устройство — из конфига
             (settings.encoder / settings.bertscore_device). Эмбеддинги НЕ
             кэшируются (проще и надёжнее).
    s_comp — отношение длин реферата и оригинала В СИМВОЛАХ.

Результат пишется в общую БД вызывающим кодом (api → db.MetricsWriter),
а не здесь, чтобы метрики и их персистентность были разнесены.
"""

from __future__ import annotations

from .schemas import RawMetrics

_TODO = "Реализуется в Ф2 (базовые метрики)."


def rouge_l_precision(original_text: str, summary_text: str, lemmatize: bool = True) -> float:
    """ROUGE-L precision (LCS) по леммам. Лемматизация pymorphy3 при lemmatize=True."""
    raise NotImplementedError(_TODO)


def bertscore_f1(original_text: str, summary_text: str,
                 encoder: str | None = None, device: str | None = None) -> float:
    """BERTScore F1. Тяжёлая операция (torch) — только сервер/GPU."""
    raise NotImplementedError(_TODO)


def compression_ratio_chars(original_text: str, summary_text: str) -> float:
    """Отношение длин реферата и оригинала в символах."""
    raise NotImplementedError(_TODO)


def compute_metrics(original_text: str, summary_text: str) -> RawMetrics:
    """Главная операция сервиса: посчитать (s_lex, s_sem, s_comp) по двум текстам."""
    raise NotImplementedError(_TODO)
