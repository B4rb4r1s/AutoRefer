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

import logging
import re
from functools import lru_cache
from threading import Lock
from time import perf_counter

from .config import settings
from .profile import service_encoder
from .schemas import RawMetrics

_TOKEN_RE = re.compile(r"[а-яёa-z0-9]+")
logger = logging.getLogger("uvicorn.error")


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


def compression_ratio_words(original_text: str, summary_text: str) -> float:
    """Отношение длин реферата и оригинала в СЛОВАХ (той же токенизацией)."""
    n_src = len(_tokens(original_text))
    if n_src == 0:
        return 0.0
    return len(_tokens(summary_text)) / n_src


def compression_ratio(original_text: str, summary_text: str,
                      unit: str = "chars") -> float:
    """Коэффициент сжатия в заданных единицах ('chars' | 'words')."""
    if unit == "words":
        return compression_ratio_words(original_text, summary_text)
    if unit == "chars":
        return compression_ratio_chars(original_text, summary_text)
    raise ValueError(f"неизвестная единица сжатия: {unit!r} (ожидается 'chars'|'words')")


def word_count(text: str) -> int:
    """Число слов той же токенизацией, что и метрики (для целевого сжатия)."""
    return len(_tokens(text))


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


# Кэш скореров по (encoder, num_layers, device): модель энкодера грузится
# ОДИН раз, а не на каждую пару (калибровка идёт по всему корпусу — иначе
# перезагрузка весов на каждый вызов). Также даёт доступ к токенизатору, чтобы
# ограничить model_max_length (см. _cap_tokenizer).
_SCORER_CACHE: dict = {}
_SCORER_LOCK = Lock()

# Разумный потолок длины на случай, когда у токенизатора model_max_length —
# «бесконечный» сентинел transformers (VERY_LARGE_INTEGER ≈ 1e30). Такой
# гигантский int ломает Rust-токенизатор в enable_truncation
# (`OverflowError: int too big to convert`). 512 — предел позиций BERT/RoBERTa.
_MAXLEN_SENTINEL = 100_000
_MAXLEN_FALLBACK = 512


def _cap_tokenizer(scorer) -> None:
    """Ограничить model_max_length токенизатора скорера, если он «бесконечный».

    Для энкодеров вроде ai-forever/ruRoberta-large transformers выставляет
    model_max_length в VERY_LARGE_INTEGER; bert_score передаёт его в
    tokenizer.encode(..., max_length=model_max_length, truncation=True), а
    быстрый (Rust) токенизатор переполняется. Ставим потолок = число позиций
    модели (max_position_embeddings − 2) либо 512.
    """
    tok = getattr(scorer, "_tokenizer", None) or getattr(scorer, "tokenizer", None)
    if tok is None:
        return
    mm = getattr(tok, "model_max_length", None)
    if mm is not None and mm <= _MAXLEN_SENTINEL:
        return
    cap = _MAXLEN_FALLBACK
    model = getattr(scorer, "_model", None) or getattr(scorer, "model", None)
    max_pos = getattr(getattr(model, "config", None), "max_position_embeddings", None)
    if max_pos:
        cap = int(max_pos) - 2
    tok.model_max_length = cap


def _get_scorer(enc: str, num_layers: int | None, device: str):
    """Построить/взять из кэша BERTScorer с ограниченным токенизатором."""
    key = (enc, num_layers, device)
    with _SCORER_LOCK:
        if key in _SCORER_CACHE:
            return _SCORER_CACHE[key]
        from bert_score import BERTScorer

        started = perf_counter()
        logger.info("TSM: загрузка BERTScore %s, устройство %s", enc, device)
        if enc:
            kwargs: dict = {"model_type": enc}
            layers = _resolve_num_layers(enc) if num_layers is None else num_layers
            if layers is not None:
                kwargs["num_layers"] = layers
        else:
            kwargs = {"lang": "ru"}
        scorer = BERTScorer(device=device, **kwargs)
        _cap_tokenizer(scorer)
        _SCORER_CACHE[key] = scorer
        _SCORER_CACHE[(enc, scorer.num_layers, device)] = scorer
        logger.info("TSM: BERTScore готов за %.1f с", perf_counter() - started)
        return scorer


def calibration_layers(encoder: str) -> int:
    scorer = _get_scorer(encoder, settings.bertscore_num_layers, settings.bertscore_device)
    return scorer.num_layers


def bertscore_f1(original_text: str, summary_text: str,
                 encoder: str | None = None, device: str | None = None,
                 num_layers: int | None = None) -> float:
    """BERTScore F1. Тяжёлая операция (torch) — только сервер/GPU.

    Импорт bert_score ленивый, чтобы модуль грузился на CPU без torch. Для
    моделей вне встроенной карты bert_score слой выбирается автоматически
    (последний из конфига), если не задан явно. Модель энкодера кэшируется
    между вызовами; токенизатору ограничивается model_max_length (иначе
    «бесконечный» сентинел ломает усечение в bert_score).
    """
    enc = (encoder if encoder is not None else service_encoder() or "").strip()
    dev = device if device is not None else settings.bertscore_device
    nl = num_layers if num_layers is not None else settings.bertscore_num_layers
    scorer = _get_scorer(enc, nl, dev)
    P, R, F1 = scorer.score([summary_text], [original_text])
    return float(F1[0].item())


def bertscore_f1_batch(original_texts, summary_texts,
                       encoder: str | None = None, device: str | None = None,
                       num_layers: int | None = None) -> list[float]:
    """BERTScore F1 сразу для СПИСКА пар (реферат-i vs оригинал-i).

    Один вызов `BERTScorer.score` по спискам вместо вызова на каждую пару:
    bert_score батчит внутри (batch_size), поэтому калибровка по всему корпусу
    идёт кратно быстрее (модель энкодера уже кэширована; forward-проходы
    группируются). Значения совпадают с поэлементным `bertscore_f1`
    (idf выключен — пары независимы).
    """
    originals = list(original_texts)
    summaries = list(summary_texts)
    if not originals:
        return []
    enc = (encoder if encoder is not None else service_encoder() or "").strip()
    dev = device if device is not None else settings.bertscore_device
    nl = num_layers if num_layers is not None else settings.bertscore_num_layers
    scorer = _get_scorer(enc, nl, dev)
    P, R, F1 = scorer.score(summaries, originals)
    return [float(x) for x in F1]


def compute_metrics(original_text: str, summary_text: str) -> RawMetrics:
    """Главная операция сервиса: посчитать (s_lex, s_sem, s_comp) по двум текстам."""
    return RawMetrics(
        lex=rouge_l_precision(original_text, summary_text, settings.lemmatize),
        sem=bertscore_f1(original_text, summary_text),
        comp=compression_ratio(original_text, summary_text, settings.compression_unit),
    )
