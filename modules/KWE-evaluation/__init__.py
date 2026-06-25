"""
Evaluation Framework for Keyword Extraction

Multi-level evaluation system:
1. Classic metrics with fuzzy matching (P/R/F1, MAP)
2. Semantic coverage (abstract coverage, topic coverage)
3. Baseline comparisons (TF-IDF, RAKE, YAKE, TextRank)

Usage:
    python -m evaluation.runner --dataset dataset.json --sample 100 --output ./reports/
"""

from .metrics import (
    precision_at_k,
    recall_at_k,
    f1_at_k,
    mean_average_precision,
    evaluate_extraction,
    AggregatedMetrics,
    format_metrics_report,
)
from .fuzzy_matching import FuzzyMatcher, MatchType, create_matcher
from .semantic_coverage import SemanticCoverageEvaluator, create_coverage_evaluator
from .runner import EvaluationRunner, EvaluationConfig, run_evaluation
from .report import ReportGenerator

__all__ = [
    # Metrics
    "precision_at_k",
    "recall_at_k",
    "f1_at_k",
    "mean_average_precision",
    "evaluate_extraction",
    "AggregatedMetrics",
    "format_metrics_report",
    # Matching
    "FuzzyMatcher",
    "MatchType",
    "create_matcher",
    # Coverage
    "SemanticCoverageEvaluator",
    "create_coverage_evaluator",
    # Runner
    "EvaluationRunner",
    "EvaluationConfig",
    "run_evaluation",
    # Report
    "ReportGenerator",
]
