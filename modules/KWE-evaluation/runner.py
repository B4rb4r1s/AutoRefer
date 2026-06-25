"""
Evaluation Runner

Orchestrates the full evaluation pipeline:
1. Load dataset
2. Run baseline extractors
3. Compute all metrics
4. Generate reports
"""

import json
import time
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field, asdict
import logging

from tqdm import tqdm

from fuzzy_matching import FuzzyMatcher, MatchType, create_matcher
from metrics import (
    evaluate_extraction,
    evaluate_single_document,
    AggregatedMetrics,
    format_metrics_report
)
from semantic_coverage import SemanticCoverageEvaluator, create_coverage_evaluator
from baselines import get_all_extractors, BaseExtractor

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class EvaluationConfig:
    """Configuration for evaluation run"""
    dataset_path: str = "./dataset.json"
    output_dir: str = "./reports"
    sample_size: Optional[int] = None  # None = all documents
    k_values: List[int] = field(default_factory=lambda: [5, 10, 20])
    match_types: List[str] = field(default_factory=lambda: ["exact", "lemma", "partial"])
    embedding_type: str = "fasttext"  # or "sbert"
    fasttext_path: Optional[str] = None
    run_baselines: bool = True
    compute_coverage: bool = True
    verbose: bool = False


@dataclass
class MethodResults:
    """Results for a single extraction method"""
    name: str
    metrics_by_match_type: Dict[str, AggregatedMetrics] = field(default_factory=dict)
    coverage_scores: Dict[str, float] = field(default_factory=dict)
    extraction_time: float = 0.0


@dataclass
class EvaluationReport:
    """Full evaluation report"""
    config: Dict[str, Any]
    num_documents: int
    methods: Dict[str, MethodResults] = field(default_factory=dict)
    timestamp: str = ""

    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        result = {
            "config": self.config,
            "num_documents": self.num_documents,
            "timestamp": self.timestamp,
            "methods": {}
        }

        for name, method in self.methods.items():
            result["methods"][name] = {
                "name": method.name,
                "extraction_time": method.extraction_time,
                "coverage_scores": method.coverage_scores,
                "metrics": {}
            }
            for match_type, metrics in method.metrics_by_match_type.items():
                result["methods"][name]["metrics"][match_type] = {
                    "precision_mean": metrics.precision_mean,
                    "recall_mean": metrics.recall_mean,
                    "f1_mean": metrics.f1_mean,
                    "map_score": metrics.map_score,
                    "hit_rate": metrics.hit_rate,
                    "precision_at_k": metrics.precision_at_k,
                    "recall_at_k": metrics.recall_at_k,
                    "f1_at_k": metrics.f1_at_k
                }

        return result


class EvaluationRunner:
    """
    Main evaluation runner.

    Coordinates dataset loading, extraction, metric computation, and reporting.
    """

    def __init__(self, config: EvaluationConfig):
        """
        Initialize runner.

        Args:
            config: Evaluation configuration
        """
        self.config = config
        self.dataset = []
        self.matcher = None
        self.coverage_evaluator = None
        self.extractors: Dict[str, BaseExtractor] = {}

    def load_dataset(self) -> int:
        """
        Load evaluation dataset.

        Returns:
            Number of documents loaded
        """
        dataset_path = Path(self.config.dataset_path)

        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {dataset_path}")

        logger.info(f"Loading dataset from {dataset_path}")

        with open(dataset_path, 'r', encoding='utf-8') as f:
            self.dataset = json.load(f)

        # Sample if requested
        if self.config.sample_size and self.config.sample_size < len(self.dataset):
            import random
            random.seed(42)
            self.dataset = random.sample(self.dataset, self.config.sample_size)

        logger.info(f"Loaded {len(self.dataset)} documents")
        return len(self.dataset)

    def initialize_components(self):
        """Initialize matcher, coverage evaluator, and extractors."""
        logger.info("Initializing evaluation components...")

        # Initialize matcher
        fasttext_model = None
        if self.config.embedding_type == 'fasttext' and self.config.fasttext_path:
            try:
                # from gensim.models import KeyedVectors
                from gensim.models.fasttext import load_facebook_model
                fasttext_model = load_facebook_model(self.config.fasttext_path)
                logger.info(f"Loaded FastText model from {self.config.fasttext_path}")
            except Exception as e:
                logger.warning(f"Could not load FastText model: {e}")

        self.matcher = create_matcher(
            embedding_type=self.config.embedding_type,
            fasttext_model=fasttext_model
        )

        # Initialize coverage evaluator
        if self.config.compute_coverage:
            self.coverage_evaluator = create_coverage_evaluator(
                embedding_type=self.config.embedding_type,
                fasttext_model=fasttext_model
            )

        # Initialize baseline extractors
        if self.config.run_baselines:
            self.extractors = get_all_extractors()
            logger.info(f"Loaded {len(self.extractors)} baseline extractors: {list(self.extractors.keys())}")

    def _parse_gold_keywords(self, keywords_data) -> List[str]:
        """Parse gold keywords from various formats."""
        if not keywords_data:
            return []

        # If already a list
        if isinstance(keywords_data, list):
            return [str(kw).strip() for kw in keywords_data if kw]

        # If string, try to parse as JSON first
        if isinstance(keywords_data, str):
            keywords_str = keywords_data.strip()

            # Try JSON array
            if keywords_str.startswith('['):
                try:
                    parsed = json.loads(keywords_str)
                    if isinstance(parsed, list):
                        return [str(kw).strip() for kw in parsed if kw]
                except json.JSONDecodeError:
                    pass

            # Fallback: comma or semicolon separated
            if ';' in keywords_str:
                keywords = keywords_str.split(';')
            elif ',' in keywords_str:
                keywords = keywords_str.split(',')
            else:
                keywords = [keywords_str]

            return [kw.strip() for kw in keywords if kw.strip()]

        return []

    def _get_extracted_keywords(self, doc: Dict) -> List[str]:
        """Get extracted keywords from document record."""
        keywords = doc.get('keywords', [])

        if isinstance(keywords, list):
            if keywords and isinstance(keywords[0], dict):
                # List of dicts with 'surface_form'
                return [kw.get('surface_form', '') for kw in keywords]
            else:
                # List of strings
                return keywords

        return []

    def run(self) -> EvaluationReport:
        """
        Run full evaluation.

        Returns:
            EvaluationReport with all results
        """
        # Load data
        num_docs = self.load_dataset()
        self.initialize_components()

        report = EvaluationReport(
            config=asdict(self.config),
            num_documents=num_docs,
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S")
        )

        # Prepare predictions and gold standards
        kwe_predictions: Dict[str, List[str]] = {}
        gold_standards: Dict[str, List[str]] = {}
        abstracts: Dict[str, str] = {}

        for doc in self.dataset:
            doc_id = doc.get('doc_id', '')
            if not doc_id:
                continue

            # Gold keywords
            gold_kw = doc.get('keywords_original', '')
            if isinstance(gold_kw, str):
                gold_standards[doc_id] = self._parse_gold_keywords(gold_kw)
            elif isinstance(gold_kw, list):
                gold_standards[doc_id] = gold_kw

            # Extracted keywords (KWE)
            kwe_predictions[doc_id] = self._get_extracted_keywords(doc)

            # Abstract
            abstracts[doc_id] = doc.get('summary', '')
            # abstracts[doc_id] = doc.get('text', '')

        logger.info(f"Prepared {len(gold_standards)} documents with gold keywords")

        # Evaluate KWE (our method)
        report.methods['kwe'] = self._evaluate_method(
            'kwe', kwe_predictions, gold_standards, abstracts
        )

        # Evaluate baselines
        if self.config.run_baselines:
            for name, extractor in self.extractors.items():
                logger.info(f"Running baseline: {name}")

                # Extract keywords for each document
                baseline_predictions = {}
                start_time = time.time()

                for doc in tqdm(self.dataset):
                    doc_id = doc.get('doc_id', '')
                    text = doc.get('text', '')

                    if doc_id and text:
                        try:
                            keywords = extractor.extract(text, top_k=20)
                            baseline_predictions[doc_id] = keywords
                        except Exception as e:
                            logger.warning(f"Extraction failed for {doc_id}: {e}")
                            baseline_predictions[doc_id] = []

                extraction_time = time.time() - start_time

                # TEST OUTPUT
                with open(f'./outputs/{name}.json', 'w') as json_file:
                    json.dump(baseline_predictions, json_file, ensure_ascii=False)

                # Evaluate
                results = self._evaluate_method(
                    name, baseline_predictions, gold_standards, abstracts
                )
                results.extraction_time = extraction_time
                report.methods[name] = results

        return report

    def _evaluate_method(
        self,
        name: str,
        predictions: Dict[str, List[str]],
        gold_standards: Dict[str, List[str]],
        abstracts: Dict[str, str]
    ) -> MethodResults:
        """
        Evaluate a single extraction method.

        Args:
            name: Method name
            predictions: Dict of doc_id -> predicted keywords
            gold_standards: Dict of doc_id -> gold keywords
            abstracts: Dict of doc_id -> abstract text

        Returns:
            MethodResults with all metrics
        """
        results = MethodResults(name=name)

        # Evaluate with each match type
        for match_type_str in self.config.match_types:
            match_type = MatchType(match_type_str)

            metrics = evaluate_extraction(
                predictions=predictions,
                gold_standards=gold_standards,
                matcher=self.matcher,
                match_type=match_type,
                k_values=self.config.k_values
            )

            results.metrics_by_match_type[match_type_str] = metrics

            if self.config.verbose:
                logger.info(f"\n{name} - {match_type_str}:\n{format_metrics_report(metrics)}")

        # Compute coverage if evaluator available
        if self.coverage_evaluator:
            coverage_scores = []
            diversity_scores = []

            for doc_id, keywords in predictions.items():
                if doc_id in abstracts and abstracts[doc_id]:
                    coverage = self.coverage_evaluator.abstract_coverage(
                        keywords[:10], abstracts[doc_id]
                    )
                    coverage_scores.append(coverage)

                    diversity = self.coverage_evaluator.keyword_diversity(keywords[:10])
                    diversity_scores.append(diversity)

            if coverage_scores:
                import numpy as np
                results.coverage_scores['abstract_coverage'] = float(np.mean(coverage_scores))
                results.coverage_scores['keyword_diversity'] = float(np.mean(diversity_scores))

        return results


def run_evaluation(config: EvaluationConfig) -> EvaluationReport:
    """
    Convenience function to run evaluation.

    Args:
        config: Evaluation configuration

    Returns:
        EvaluationReport
    """
    runner = EvaluationRunner(config)
    return runner.run()


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Keyword Extraction Evaluation")

    parser.add_argument(
        "--dataset", "-d",
        type=str,
        default="./dataset.json",
        help="Path to evaluation dataset"
    )

    parser.add_argument(
        "--output", "-o",
        type=str,
        default="./evaluation/reports",
        help="Output directory for reports"
    )

    parser.add_argument(
        "--sample", "-s",
        type=int,
        default=None,
        help="Number of documents to sample (default: all)"
    )

    parser.add_argument(
        "--embedding-model",
        type=str,
        choices=["fasttext", "sbert"],
        default="fasttext",
        help="Embedding model for semantic matching"
    )

    parser.add_argument(
        "--fasttext-path",
        type=str,
        default=None,
        help="Path to FastText model file"
    )

    parser.add_argument(
        "--no-baselines",
        action="store_true",
        help="Skip baseline extractors"
    )

    parser.add_argument(
        "--no-coverage",
        action="store_true",
        help="Skip semantic coverage evaluation"
    )

    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Verbose output"
    )

    args = parser.parse_args()

    config = EvaluationConfig(
        dataset_path=args.dataset,
        output_dir=args.output,
        sample_size=args.sample,
        embedding_type=args.embedding_model,
        fasttext_path=args.fasttext_path,
        run_baselines=not args.no_baselines,
        compute_coverage=not args.no_coverage,
        verbose=args.verbose
    )

    # Run evaluation
    report = run_evaluation(config)

    # Save reports in all formats
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate all report formats
    from report import ReportGenerator
    report_gen = ReportGenerator(report.to_dict())
    report_files = report_gen.generate_all(output_dir)

    logger.info(f"Reports saved to {output_dir}")
    for fmt, path in report_files.items():
        logger.info(f"  {fmt}: {path}")

    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)

    # Comparison table header
    print("\n{:<12} {:>8} {:>8} {:>8} {:>8} {:>10}".format(
        "Method", "P@10", "R@10", "F1@10", "MAP", "Coverage"
    ))
    print("-" * 60)

    for name, method in report.methods.items():
        # Use partial matching as primary (better for phrase vs word comparison)
        match_key = 'partial' if 'partial' in method.metrics_by_match_type else 'lemma'
        if match_key not in method.metrics_by_match_type:
            match_key = list(method.metrics_by_match_type.keys())[0] if method.metrics_by_match_type else None

        if match_key:
            m = method.metrics_by_match_type[match_key]
            cov = method.coverage_scores.get('abstract_coverage', 0)
            print("{:<12} {:>8.4f} {:>8.4f} {:>8.4f} {:>8.4f} {:>10.4f}".format(
                name.upper(),
                m.precision_at_k.get(10, 0),
                m.recall_at_k.get(10, 0),
                m.f1_at_k.get(10, 0),
                m.map_score,
                cov
            ))

    print("\n(Using partial matching for comparison)")
    print(f"\nReports saved to: {output_dir}")

    return 0


if __name__ == "__main__":
    exit(main())
