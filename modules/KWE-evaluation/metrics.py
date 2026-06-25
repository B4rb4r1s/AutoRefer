"""
Evaluation Metrics for Keyword Extraction

Classic information retrieval metrics with support for fuzzy matching:
- Precision@K, Recall@K, F1@K
- Mean Average Precision (MAP)
- Hit Rate
"""

from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
import numpy as np

from fuzzy_matching import FuzzyMatcher, MatchType, create_matcher


@dataclass
class MetricResult:
    """Results for a single document evaluation"""
    doc_id: str
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    average_precision: float = 0.0
    hit: bool = False
    num_predicted: int = 0
    num_gold: int = 0
    num_matched: int = 0
    match_type: str = "lemma"


@dataclass
class AggregatedMetrics:
    """Aggregated metrics across multiple documents"""
    # Mean metrics
    precision_mean: float = 0.0
    precision_std: float = 0.0
    recall_mean: float = 0.0
    recall_std: float = 0.0
    f1_mean: float = 0.0
    f1_std: float = 0.0
    map_score: float = 0.0  # Mean Average Precision
    hit_rate: float = 0.0

    # By K values
    precision_at_k: Dict[int, float] = field(default_factory=dict)
    recall_at_k: Dict[int, float] = field(default_factory=dict)
    f1_at_k: Dict[int, float] = field(default_factory=dict)

    # Counts
    num_documents: int = 0
    total_predicted: int = 0
    total_gold: int = 0
    total_matched: int = 0

    match_type: str = "lemma"


def precision_at_k(
    predicted: List[str],
    gold: List[str],
    k: int,
    matcher: FuzzyMatcher,
    match_type: MatchType = MatchType.LEMMA
) -> float:
    """
    Compute Precision@K.

    P@K = |predicted[:k] ∩ gold| / k

    Args:
        predicted: Ranked list of predicted keywords
        gold: List of gold/reference keywords
        k: Number of top predictions to consider
        matcher: FuzzyMatcher instance
        match_type: Type of matching to use

    Returns:
        Precision@K score (0.0 - 1.0)
    """
    if k <= 0:
        return 0.0

    top_k = predicted[:k]
    if not top_k:
        return 0.0

    matched_pred, _, _ = matcher.find_matches(top_k, gold, match_type)
    return len(matched_pred) / k


def recall_at_k(
    predicted: List[str],
    gold: List[str],
    k: int,
    matcher: FuzzyMatcher,
    match_type: MatchType = MatchType.LEMMA
) -> float:
    """
    Compute Recall@K.

    R@K = |predicted[:k] ∩ gold| / |gold|

    Args:
        predicted: Ranked list of predicted keywords
        gold: List of gold/reference keywords
        k: Number of top predictions to consider
        matcher: FuzzyMatcher instance
        match_type: Type of matching to use

    Returns:
        Recall@K score (0.0 - 1.0)
    """
    if not gold:
        return 0.0

    top_k = predicted[:k]
    if not top_k:
        return 0.0

    _, matched_gold, _ = matcher.find_matches(top_k, gold, match_type)
    return len(matched_gold) / len(gold)


def f1_at_k(
    predicted: List[str],
    gold: List[str],
    k: int,
    matcher: FuzzyMatcher,
    match_type: MatchType = MatchType.LEMMA
) -> float:
    """
    Compute F1@K.

    F1@K = 2 * P@K * R@K / (P@K + R@K)

    Args:
        predicted: Ranked list of predicted keywords
        gold: List of gold/reference keywords
        k: Number of top predictions to consider
        matcher: FuzzyMatcher instance
        match_type: Type of matching to use

    Returns:
        F1@K score (0.0 - 1.0)
    """
    p = precision_at_k(predicted, gold, k, matcher, match_type)
    r = recall_at_k(predicted, gold, k, matcher, match_type)

    if p + r == 0:
        return 0.0

    return 2 * p * r / (p + r)


def average_precision(
    predicted: List[str],
    gold: List[str],
    matcher: FuzzyMatcher,
    match_type: MatchType = MatchType.LEMMA
) -> float:
    """
    Compute Average Precision (AP).

    AP = (1/|gold|) * Σ P@k * rel(k)

    where rel(k) = 1 if predicted[k] matches any gold, 0 otherwise

    Args:
        predicted: Ranked list of predicted keywords
        gold: List of gold/reference keywords
        matcher: FuzzyMatcher instance
        match_type: Type of matching to use

    Returns:
        Average Precision score (0.0 - 1.0)
    """
    if not gold or not predicted:
        return 0.0

    gold_set = set(range(len(gold)))  # Indices of unmatched gold
    matched_gold = set()

    precision_sum = 0.0
    num_relevant = 0

    for i, pred in enumerate(predicted):
        # Check if this prediction matches any unmatched gold
        for j in gold_set - matched_gold:
            result = matcher.match(pred, gold[j], match_type)
            if result.matched:
                matched_gold.add(j)
                num_relevant += 1
                precision_sum += num_relevant / (i + 1)
                break

    if len(gold) == 0:
        return 0.0

    return precision_sum / len(gold)


def mean_average_precision(
    predicted_list: List[List[str]],
    gold_list: List[List[str]],
    matcher: FuzzyMatcher,
    match_type: MatchType = MatchType.LEMMA
) -> float:
    """
    Compute Mean Average Precision (MAP) across multiple documents.

    MAP = (1/N) * Σ AP(i)

    Args:
        predicted_list: List of predicted keyword lists (one per document)
        gold_list: List of gold keyword lists (one per document)
        matcher: FuzzyMatcher instance
        match_type: Type of matching to use

    Returns:
        MAP score (0.0 - 1.0)
    """
    if not predicted_list or not gold_list:
        return 0.0

    if len(predicted_list) != len(gold_list):
        raise ValueError("Predicted and gold lists must have same length")

    ap_scores = []
    for predicted, gold in zip(predicted_list, gold_list):
        ap = average_precision(predicted, gold, matcher, match_type)
        ap_scores.append(ap)

    return float(np.mean(ap_scores))


def hit_rate(
    predicted: List[str],
    gold: List[str],
    k: int,
    matcher: FuzzyMatcher,
    match_type: MatchType = MatchType.LEMMA
) -> bool:
    """
    Check if at least one gold keyword is found in top-K predictions.

    Args:
        predicted: Ranked list of predicted keywords
        gold: List of gold/reference keywords
        k: Number of top predictions to consider
        matcher: FuzzyMatcher instance
        match_type: Type of matching to use

    Returns:
        True if at least one match found
    """
    if not predicted or not gold:
        return False

    top_k = predicted[:k]
    matched_pred, _, _ = matcher.find_matches(top_k, gold, match_type)
    return len(matched_pred) > 0


def evaluate_single_document(
    predicted: List[str],
    gold: List[str],
    doc_id: str,
    matcher: FuzzyMatcher,
    match_type: MatchType = MatchType.LEMMA,
    k: int = 10
) -> MetricResult:
    """
    Evaluate keyword extraction for a single document.

    Args:
        predicted: Extracted keywords (ranked)
        gold: Gold/reference keywords
        doc_id: Document identifier
        matcher: FuzzyMatcher instance
        match_type: Type of matching
        k: K value for metrics

    Returns:
        MetricResult with all metrics
    """
    matched_pred, matched_gold, _ = matcher.find_matches(
        predicted[:k], gold, match_type
    )

    p = precision_at_k(predicted, gold, k, matcher, match_type)
    r = recall_at_k(predicted, gold, k, matcher, match_type)
    f1 = f1_at_k(predicted, gold, k, matcher, match_type)
    ap = average_precision(predicted, gold, matcher, match_type)
    hit = hit_rate(predicted, gold, k, matcher, match_type)

    return MetricResult(
        doc_id=doc_id,
        precision=p,
        recall=r,
        f1=f1,
        average_precision=ap,
        hit=hit,
        num_predicted=len(predicted),
        num_gold=len(gold),
        num_matched=len(matched_gold),
        match_type=match_type.value
    )


def evaluate_extraction(
    predictions: Dict[str, List[str]],
    gold_standards: Dict[str, List[str]],
    matcher: Optional[FuzzyMatcher] = None,
    match_type: MatchType = MatchType.LEMMA,
    k_values: List[int] = None
) -> AggregatedMetrics:
    """
    Evaluate keyword extraction across multiple documents.

    Args:
        predictions: Dict mapping doc_id -> extracted keywords
        gold_standards: Dict mapping doc_id -> gold keywords
        matcher: FuzzyMatcher instance (created if None)
        match_type: Type of matching to use
        k_values: List of K values for P@K, R@K, F1@K

    Returns:
        AggregatedMetrics with mean scores and per-K breakdowns
    """
    if k_values is None:
        k_values = [5, 10, 20]

    if matcher is None:
        matcher = create_matcher(embedding_type='fasttext')

    # Collect individual results
    results: List[MetricResult] = []
    ap_scores = []

    for doc_id in predictions:
        if doc_id not in gold_standards:
            continue

        predicted = predictions[doc_id]
        gold = gold_standards[doc_id]

        # Use max K for full evaluation
        max_k = max(k_values) if k_values else 10
        result = evaluate_single_document(
            predicted, gold, doc_id, matcher, match_type, max_k
        )
        results.append(result)
        ap_scores.append(result.average_precision)

    if not results:
        return AggregatedMetrics(match_type=match_type.value)

    # Compute aggregated metrics
    precisions = [r.precision for r in results]
    recalls = [r.recall for r in results]
    f1s = [r.f1 for r in results]
    hits = [r.hit for r in results]

    agg = AggregatedMetrics(
        precision_mean=float(np.mean(precisions)),
        precision_std=float(np.std(precisions)),
        recall_mean=float(np.mean(recalls)),
        recall_std=float(np.std(recalls)),
        f1_mean=float(np.mean(f1s)),
        f1_std=float(np.std(f1s)),
        map_score=float(np.mean(ap_scores)),
        hit_rate=sum(hits) / len(hits),
        num_documents=len(results),
        total_predicted=sum(r.num_predicted for r in results),
        total_gold=sum(r.num_gold for r in results),
        total_matched=sum(r.num_matched for r in results),
        match_type=match_type.value
    )

    # Compute metrics at each K
    for k in k_values:
        p_at_k = []
        r_at_k = []
        f1_at_k_vals = []

        for doc_id in predictions:
            if doc_id not in gold_standards:
                continue

            predicted = predictions[doc_id]
            gold = gold_standards[doc_id]

            p_at_k.append(precision_at_k(predicted, gold, k, matcher, match_type))
            r_at_k.append(recall_at_k(predicted, gold, k, matcher, match_type))
            f1_at_k_vals.append(f1_at_k(predicted, gold, k, matcher, match_type))

        agg.precision_at_k[k] = float(np.mean(p_at_k))
        agg.recall_at_k[k] = float(np.mean(r_at_k))
        agg.f1_at_k[k] = float(np.mean(f1_at_k_vals))

    return agg


def format_metrics_report(metrics: AggregatedMetrics) -> str:
    """
    Format aggregated metrics as a readable report.

    Args:
        metrics: AggregatedMetrics instance

    Returns:
        Formatted string report
    """
    lines = [
        f"=== Evaluation Report ({metrics.match_type} matching) ===",
        f"Documents evaluated: {metrics.num_documents}",
        f"Total predicted: {metrics.total_predicted}",
        f"Total gold: {metrics.total_gold}",
        f"Total matched: {metrics.total_matched}",
        "",
        "--- Overall Metrics ---",
        f"Precision: {metrics.precision_mean:.4f} (±{metrics.precision_std:.4f})",
        f"Recall:    {metrics.recall_mean:.4f} (±{metrics.recall_std:.4f})",
        f"F1 Score:  {metrics.f1_mean:.4f} (±{metrics.f1_std:.4f})",
        f"MAP:       {metrics.map_score:.4f}",
        f"Hit Rate:  {metrics.hit_rate:.4f}",
        "",
        "--- Metrics at K ---",
    ]

    for k in sorted(metrics.precision_at_k.keys()):
        lines.append(
            f"  @{k:2d}: P={metrics.precision_at_k[k]:.4f}  "
            f"R={metrics.recall_at_k[k]:.4f}  "
            f"F1={metrics.f1_at_k[k]:.4f}"
        )

    return "\n".join(lines)
