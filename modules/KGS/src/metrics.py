"""
metrics.py — Расчёт метрик для оценки качества рефератов.

Метрики:
  Степень сжатия:
    - compression_ratio_chars  (по символам)
    - compression_ratio_words  (по словам)

  Лексические:
    - ROUGE-1, ROUGE-2, ROUGE-L  (F1)
    - BLEU
    - chrF++
    - METEOR  (с лемматизацией pymorphy3)
    - TER

  Семантические:
    - BERTScore  (F1)
    - SentenceEmbedding  (cosine similarity)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

# ── Реестр метрик ───────────────────────────────────────────────

# Все доступные метрики с ленивой инициализацией
METRIC_REGISTRY: Dict[str, "MetricFn"] = {}

# Кэш тяжёлых объектов (модели, лемматизатор)
_cache: Dict[str, object] = {}


@dataclass
class MetricResult:
    """Одно значение метрики."""
    name: str
    value: float


# Тип: функция (text_a, text_b) -> list[MetricResult]
MetricFn = Callable[[str, str], List[MetricResult]]


def available_metrics() -> List[str]:
    """Список всех зарегистрированных метрик."""
    _ensure_registered()
    return sorted(METRIC_REGISTRY.keys())


# Маппинг «имя в реестре» → список реально записываемых в БД имён.
# Нужен, чтобы evaluate.py мог корректно проверять, посчитаны ли уже метрики
# (например, "ROUGE-1" пишется в БД как три записи: ROUGE-1-P/R/F1).
METRIC_OUTPUTS: Dict[str, List[str]] = {
    "compression_ratio_chars": ["compression_ratio_chars"],
    "compression_ratio_words": ["compression_ratio_words"],
    "ROUGE-1": ["ROUGE-1-P", "ROUGE-1-R", "ROUGE-1-F1"],
    "ROUGE-2": ["ROUGE-2-P", "ROUGE-2-R", "ROUGE-2-F1"],
    "ROUGE-L": ["ROUGE-L-P", "ROUGE-L-R", "ROUGE-L-F1"],
    "BLEU": ["BLEU"],
    "chrF++": ["chrF++"],
    "METEOR": ["METEOR"],
    "TER": ["TER"],
    "BERTScore": ["BERTScore-P", "BERTScore-R", "BERTScore-F1"],
    "SentenceEmbedding": ["SentenceEmbedding"],
}


def expanded_metric_names(metric_names: Optional[List[str]] = None) -> List[str]:
    """Возвращает реальные имена метрик, которые будут сохранены в БД.

    Принимает имена из реестра (например, "ROUGE-1", "BERTScore") и возвращает
    плоский список фактических имён ("ROUGE-1-P", "ROUGE-1-R", "ROUGE-1-F1", ...).

    Если metric_names=None, берётся весь реестр.
    """
    _ensure_registered()
    if metric_names is None:
        metric_names = list(METRIC_REGISTRY.keys())
    out: List[str] = []
    for name in metric_names:
        out.extend(METRIC_OUTPUTS.get(name, [name]))
    return out


def compute_metrics(
    text_a: str,
    text_b: str,
    metric_names: Optional[List[str]] = None,
) -> List[MetricResult]:
    """Вычисляет выбранные метрики для пары текстов.

    Args:
        text_a: первый текст (reference / оригинал)
        text_b: второй текст (hypothesis / реферат)
        metric_names: список имён метрик (None = все)

    Returns:
        список MetricResult
    """
    _ensure_registered()

    if metric_names is None:
        metric_names = list(METRIC_REGISTRY.keys())

    results = []
    for name in metric_names:
        fn = METRIC_REGISTRY.get(name)
        if fn is None:
            logger.warning("Неизвестная метрика: %s (пропуск)", name)
            continue
        try:
            results.extend(fn(text_a, text_b))
        except Exception as e:
            logger.error("Ошибка при расчёте %s: %s", name, e)

    return results


# ── Регистрация ─────────────────────────────────────────────────

_registered = False


def _ensure_registered():
    global _registered
    if _registered:
        return
    _registered = True

    METRIC_REGISTRY["compression_ratio_chars"] = _compression_chars
    METRIC_REGISTRY["compression_ratio_words"] = _compression_words
    METRIC_REGISTRY["ROUGE-1"] = _rouge_1
    METRIC_REGISTRY["ROUGE-2"] = _rouge_2
    METRIC_REGISTRY["ROUGE-L"] = _rouge_l
    METRIC_REGISTRY["BLEU"] = _bleu
    METRIC_REGISTRY["chrF++"] = _chrf
    METRIC_REGISTRY["METEOR"] = _meteor
    METRIC_REGISTRY["TER"] = _ter
    METRIC_REGISTRY["BERTScore"] = _bertscore
    METRIC_REGISTRY["SentenceEmbedding"] = _sentence_embedding


# ── Степень сжатия ──────────────────────────────────────────────

def _compression_chars(text_a: str, text_b: str) -> List[MetricResult]:
    len_a = len(text_a.strip())
    len_b = len(text_b.strip())
    ratio = len_b / len_a if len_a > 0 else 0.0
    return [MetricResult("compression_ratio_chars", round(ratio, 4))]


def _compression_words(text_a: str, text_b: str) -> List[MetricResult]:
    words_a = len(text_a.split())
    words_b = len(text_b.split())
    ratio = words_b / words_a if words_a > 0 else 0.0
    return [MetricResult("compression_ratio_words", round(ratio, 4))]


# ── ROUGE (своя реализация для русского языка) ──────────────────

def _tokenize(text: str) -> List[str]:
    """Токенизирует текст: lowercase, слова (кириллица + латиница + цифры)."""
    import re
    return re.findall(r"[\w]+", text.lower())


def _ngrams(tokens: List[str], n: int) -> Dict[str, int]:
    """Считает n-граммы."""
    counts: Dict[str, int] = {}
    for i in range(len(tokens) - n + 1):
        ng = " ".join(tokens[i : i + n])
        counts[ng] = counts.get(ng, 0) + 1
    return counts


def _rouge_n(ref_tokens: List[str], hyp_tokens: List[str], n: int) -> tuple[float, float, float]:
    """ROUGE-N: возвращает (precision, recall, f1)."""
    ref_ng = _ngrams(ref_tokens, n)
    hyp_ng = _ngrams(hyp_tokens, n)

    overlap = 0
    for ng, count in hyp_ng.items():
        overlap += min(count, ref_ng.get(ng, 0))

    precision = overlap / max(sum(hyp_ng.values()), 1)
    recall = overlap / max(sum(ref_ng.values()), 1)

    if precision + recall == 0:
        return 0.0, 0.0, 0.0
    f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def _lcs_length(x: List[str], y: List[str]) -> int:
    """Длина наибольшей общей подпоследовательности (LCS)."""
    m, n = len(x), len(y)
    # Оптимизация памяти: две строки вместо полной матрицы
    prev = [0] * (n + 1)
    curr = [0] * (n + 1)
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if x[i - 1] == y[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev, curr = curr, [0] * (n + 1)
    return prev[n]


def _rouge_l_score(ref_tokens: List[str], hyp_tokens: List[str]) -> tuple[float, float, float]:
    """ROUGE-L: возвращает (precision, recall, f1)."""
    lcs = _lcs_length(ref_tokens, hyp_tokens)
    precision = lcs / max(len(hyp_tokens), 1)
    recall = lcs / max(len(ref_tokens), 1)

    if precision + recall == 0:
        return 0.0, 0.0, 0.0
    f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def _rouge_1(text_a: str, text_b: str) -> List[MetricResult]:
    ref, hyp = _tokenize(text_a), _tokenize(text_b)
    p, r, f1 = _rouge_n(ref, hyp, 1)
    return [
        MetricResult("ROUGE-1-P", round(p, 4)),
        MetricResult("ROUGE-1-R", round(r, 4)),
        MetricResult("ROUGE-1-F1", round(f1, 4)),
    ]


def _rouge_2(text_a: str, text_b: str) -> List[MetricResult]:
    ref, hyp = _tokenize(text_a), _tokenize(text_b)
    p, r, f1 = _rouge_n(ref, hyp, 2)
    return [
        MetricResult("ROUGE-2-P", round(p, 4)),
        MetricResult("ROUGE-2-R", round(r, 4)),
        MetricResult("ROUGE-2-F1", round(f1, 4)),
    ]


def _rouge_l(text_a: str, text_b: str) -> List[MetricResult]:
    ref, hyp = _tokenize(text_a), _tokenize(text_b)
    p, r, f1 = _rouge_l_score(ref, hyp)
    return [
        MetricResult("ROUGE-L-P", round(p, 4)),
        MetricResult("ROUGE-L-R", round(r, 4)),
        MetricResult("ROUGE-L-F1", round(f1, 4)),
    ]


# ── BLEU ────────────────────────────────────────────────────────

def _bleu(text_a: str, text_b: str) -> List[MetricResult]:
    import sacrebleu
    # sacrebleu ожидает: hypothesis (str), references (list[str])
    result = sacrebleu.sentence_bleu(text_b, [text_a])
    return [MetricResult("BLEU", round(result.score / 100, 4))]


# ── chrF++ ──────────────────────────────────────────────────────

def _chrf(text_a: str, text_b: str) -> List[MetricResult]:
    import sacrebleu
    result = sacrebleu.sentence_chrf(text_b, [text_a], word_order=2)
    return [MetricResult("chrF++", round(result.score / 100, 4))]


# ── TER ─────────────────────────────────────────────────────────

def _ter(text_a: str, text_b: str) -> List[MetricResult]:
    import sacrebleu
    result = sacrebleu.sentence_ter(text_b, [text_a])
    return [MetricResult("TER", round(result.score / 100, 4))]


# ── METEOR (с лемматизацией через pymorphy3) ───────────────────

def _get_lemmatizer():
    if "morph" not in _cache:
        import pymorphy3
        _cache["morph"] = pymorphy3.MorphAnalyzer()
    return _cache["morph"]


def _lemmatize(text: str) -> List[str]:
    """Лемматизирует текст через pymorphy3."""
    morph = _get_lemmatizer()
    import re
    tokens = re.findall(r"[а-яёa-z0-9]+", text.lower())
    return [morph.parse(t)[0].normal_form for t in tokens]


def _meteor(text_a: str, text_b: str) -> List[MetricResult]:
    from nltk.translate.meteor_score import single_meteor_score

    ref_lemmas = _lemmatize(text_a)
    hyp_lemmas = _lemmatize(text_b)

    score = single_meteor_score(ref_lemmas, hyp_lemmas)
    return [MetricResult("METEOR", round(score, 4))]


# ── BERTScore ───────────────────────────────────────────────────

def _bertscore(text_a: str, text_b: str) -> List[MetricResult]:
    from bert_score import score as bert_score_fn

# DeepPavlov/rubert-base-cased — классический выбор для русского.
# DeepPavlov/rubert-base-cased-sentence — отлично подходит для вычисления пословного и пофразового сходства.
# ai-forever/sbert_large_nlu_ru — мощная модель от команды Sber AI (ранее SberDevices).

    P, R, F1 = bert_score_fn(
        [text_b], [text_a],
        # lang="ru",
        lang="None",
        model_type="DeepPavlov/rubert-base-cased",
        verbose=True,
        device="cuda",
    )
    return [
        MetricResult("BERTScore-P", round(P[0].item(), 4)),
        MetricResult("BERTScore-R", round(R[0].item(), 4)),
        MetricResult("BERTScore-F1", round(F1[0].item(), 4)),
    ]


# ── Sentence Embedding (cosine similarity) ──────────────────────

def _get_sentence_model():
    if "sent_model" not in _cache:
        from sentence_transformers import SentenceTransformer
        import os
        cache_dir = os.environ.get("HF_HOME", None)
        _cache["sent_model"] = SentenceTransformer(
            "intfloat/multilingual-e5-large",
            cache_folder=cache_dir,
        )
    return _cache["sent_model"]


def _sentence_embedding(text_a: str, text_b: str) -> List[MetricResult]:
    from sentence_transformers import util

    model = _get_sentence_model()
    # multilingual-e5 рекомендует префикс "query: " / "passage: "
    emb_a = model.encode(f"passage: {text_a}", convert_to_tensor=True)
    emb_b = model.encode(f"passage: {text_b}", convert_to_tensor=True)

    similarity = util.cos_sim(emb_a, emb_b).item()
    return [MetricResult("SentenceEmbedding", round(similarity, 4))]
