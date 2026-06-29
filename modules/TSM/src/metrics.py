"""metrics.py — базовые метрики по паре текстов (бриф §3).

Конвенция (бриф §3), направление: оригинал — reference, реферат — candidate.
    s_lex  — ROUGE-L **precision** = LCS(ориг, реферат) / |реферат| по ЛЕММАМ
             (лемматизация pymorphy3). Реализовано в лоб (LCS), без rouge_score.
    s_sem  — BERTScore **F1** (score([реферат], [оригинал])). Энкодер и устройство
             из конфига. Эмбеддинги НЕ кэшируются (проще и надёжнее).
    s_comp — отношение длин реферата и оригинала В СИМВОЛАХ.

Токенизация/лемматизация совпадают с действующей конвенцией ядра
(`re.findall(r"[а-яёa-z0-9]+", text.lower())` + pymorphy3 normal_form).

Запись в общую БД делает вызывающий код через `db.MetricsWriter.write_base_metrics`,
а не этот модуль — расчёт и персистентность разнесены.
"""

from __future__ import annotations

import re
from functools import lru_cache

from .config import settings
from .schemas import RawMetrics

_TOKEN_RE = re.compile(r"[а-яёa-z0-9]+")


@lru_cache(maxsize=1)
def _morph():
    import pymorphy3
    return pymorphy3.MorphAnalyzer()


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _lemmas(text: str) -> list[str]:
    morph = _morph()
    return [morph.parse(t)[0].normal_form for t in _tokens(text)]


def _lcs_length(x: list[str], y: list[str]) -> int:
    """Длина наибольшей общей подпоследовательности (память O(n))."""
    m, n = len(x), len(y)
    if m == 0 or n == 0:
        return 0
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        xi = x[i - 1]
        for j in range(1, n + 1):
            if xi == y[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    return prev[n]


def rouge_l_precision(original_text: str, summary_text: str,
                      lemmatize: bool = True) -> float:
    """ROUGE-L precision = LCS / |реферат| (candidate=реферат)."""
    seq = _lemmas if lemmatize else _tokens
    src = seq(original_text)
    summ = seq(summary_text)
    if not summ:
        return 0.0
    lcs = _lcs_length(src, summ)
    return lcs / len(summ)


def compression_ratio_chars(original_text: str, summary_text: str) -> float:
    """Отношение длин реферата и оригинала в символах."""
    len_src = len(original_text.strip())
    if len_src == 0:
        return 0.0
    return len(summary_text.strip()) / len_src


def _resolve_num_layers(model_type: str) -> int | None:
    """Слой для BERTScore: тюнингованный из карты bert_score, иначе последний."""
    try:
        from bert_score.utils import model2layers
        if model_type in model2layers:
            return None  # bert_score сам подставит свой тюнингованный слой
    except Exception:
        pass
    try:
        from transformers import AutoConfig
        return int(AutoConfig.from_pretrained(model_type).num_hidden_layers)
    except Exception:
        return None


def bertscore_f1(original_text: str, summary_text: str,
                 encoder: str | None = None, device: str | None = None,
                 num_layers: int | None = None) -> float:
    """BERTScore F1. Тяжёлая операция (torch) — только сервер/GPU.

    Импорт bert_score ленивый, чтобы модуль грузился на CPU без torch. Для
    моделей вне встроенной карты bert_score слой выбирается автоматически
    (последний из конфига), если не задан явно.
    """
    from bert_score import score as bert_score_fn

    enc = (encoder if encoder is not None else settings.encoder or "").strip()
    dev = device if device is not None else settings.bertscore_device
    if enc:
        kwargs: dict = {"model_type": enc}
        nl = num_layers if num_layers is not None else settings.bertscore_num_layers
        if nl is None:
            nl = _resolve_num_layers(enc)
        if nl is not None:
            kwargs["num_layers"] = nl
    else:
        kwargs = {"lang": "ru"}

    P, R, F1 = bert_score_fn(
        [summary_text], [original_text],
        device=dev, verbose=False, **kwargs,
    )
    return float(F1[0].item())


def compute_metrics(original_text: str, summary_text: str) -> RawMetrics:
    """Главная операция сервиса: посчитать (s_lex, s_sem, s_comp) по двум текстам."""
    return RawMetrics(
        lex=rouge_l_precision(original_text, summary_text, settings.lemmatize),
        sem=bertscore_f1(original_text, summary_text),
        comp=compression_ratio_chars(original_text, summary_text),
    )
