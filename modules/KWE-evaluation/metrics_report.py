#!/usr/bin/env python3
"""
metrics_report.py — Вычисление метрик качества извлечения КС из БД.

Аналог runner.py, но вместо JSON-датасета + запуска экстракторов
данные берутся напрямую из PostgreSQL:
  - авторские КС (ground truth): publication_keywords WHERE source='author'
  - извлечённые КС:              publication_keywords WHERE source='extracted'
  - тексты публикаций:           publications.clean_text / full_text (для coverage)

Метрики считаются через те же модули, что и в runner.py:
  metrics.py, fuzzy_matching.py, semantic_coverage.py

Отчёты генерируются через ReportGenerator в ./reports/<run_name>/

Использование:
    python metrics_report.py --source 17k --output ./reports
    python metrics_report.py --methods tfidf,bm25,rake --no-coverage
    python metrics_report.py --sample 500 --verbose
"""

import sys
import time
import argparse
import logging
import random
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field

import numpy as np
import psycopg
import psycopg.rows

from fuzzy_matching import FuzzyMatcher, MatchType, create_matcher
from metrics import evaluate_extraction, AggregatedMetrics, format_metrics_report
from semantic_coverage import create_coverage_evaluator
from report import ReportGenerator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

DEFAULT_DSN = "postgresql://user:1234@10.36.60.78:5533/articles"


# ── Структуры данных (аналог runner.py) ─────────────────────────────

@dataclass
class MethodResults:
    """Результаты оценки одного метода извлечения."""
    name: str
    metrics_by_match_type: Dict[str, AggregatedMetrics] = field(default_factory=dict)
    coverage_scores: Dict[str, float] = field(default_factory=dict)
    extraction_time: float = 0.0   # не измеряется — КС уже в БД


@dataclass
class EvaluationReport:
    """Полный отчёт по оценке."""
    config: Dict[str, Any]
    num_documents: int
    methods: Dict[str, MethodResults] = field(default_factory=dict)
    timestamp: str = ""

    def to_dict(self) -> Dict:
        """Сериализация для ReportGenerator (формат идентичен runner.py)."""
        result = {
            "config": self.config,
            "num_documents": self.num_documents,
            "timestamp": self.timestamp,
            "methods": {},
        }
        for name, method in self.methods.items():
            result["methods"][name] = {
                "name": method.name,
                "extraction_time": method.extraction_time,
                "coverage_scores": method.coverage_scores,
                "metrics": {},
            }
            for match_type, metrics in method.metrics_by_match_type.items():
                result["methods"][name]["metrics"][match_type] = {
                    "precision_mean":  metrics.precision_mean,
                    "recall_mean":     metrics.recall_mean,
                    "f1_mean":         metrics.f1_mean,
                    "map_score":       metrics.map_score,
                    "hit_rate":        metrics.hit_rate,
                    "precision_at_k":  metrics.precision_at_k,
                    "recall_at_k":     metrics.recall_at_k,
                    "f1_at_k":         metrics.f1_at_k,
                }
        return result


# ── Загрузка данных из БД ────────────────────────────────────────────

def _load_gold_keywords(
    cur: psycopg.Cursor,
    source: Optional[str],
) -> Dict[int, List[str]]:
    """Загрузить авторские КС.  pub_id -> [слово, ...]"""
    if source:
        cur.execute(
            """
            SELECT pk.publication_id, k.word
            FROM publication_keywords pk
            JOIN keywords          k ON k.id  = pk.keyword_id
            JOIN publications      p ON p.id  = pk.publication_id
            WHERE pk.source = 'author'
              AND p.source  = %(src)s
            """,
            {"src": source},
        )
    else:
        cur.execute(
            """
            SELECT pk.publication_id, k.word
            FROM publication_keywords pk
            JOIN keywords k ON k.id = pk.keyword_id
            WHERE pk.source = 'author'
            """
        )
    gold: Dict[int, List[str]] = {}
    for row in cur:
        gold.setdefault(row["publication_id"], []).append(row["word"])
    return gold


def _load_extracted_keywords(
    cur: psycopg.Cursor,
    source: Optional[str],
) -> Dict[str, Dict[int, List[str]]]:
    """Загрузить извлечённые КС.  method_name -> pub_id -> [слово, ...] (по весу ↓)"""
    if source:
        cur.execute(
            """
            SELECT em.name AS method, pk.publication_id, k.word, pk.weight
            FROM publication_keywords pk
            JOIN keywords             k  ON k.id  = pk.keyword_id
            JOIN extraction_methods   em ON em.id = pk.extraction_method_id
            JOIN publications         p  ON p.id  = pk.publication_id
            WHERE pk.source = 'extracted'
              AND p.source  = %(src)s
            ORDER BY em.name, pk.publication_id, pk.weight DESC NULLS LAST
            """,
            {"src": source},
        )
    else:
        cur.execute(
            """
            SELECT em.name AS method, pk.publication_id, k.word, pk.weight
            FROM publication_keywords pk
            JOIN keywords           k  ON k.id  = pk.keyword_id
            JOIN extraction_methods em ON em.id = pk.extraction_method_id
            WHERE pk.source = 'extracted'
            ORDER BY em.name, pk.publication_id, pk.weight DESC NULLS LAST
            """
        )
    extracted: Dict[str, Dict[int, List[str]]] = {}
    for row in cur:
        m, p = row["method"], row["publication_id"]
        extracted.setdefault(m, {}).setdefault(p, []).append(row["word"])
    return extracted


def _load_texts(
    cur: psycopg.Cursor,
    source: Optional[str],
) -> Dict[int, str]:
    """Загрузить тексты публикаций.  pub_id -> текст (clean_text или full_text)"""
    if source:
        cur.execute(
            """
            SELECT id, COALESCE(clean_text, full_text) AS text
            FROM publications
            WHERE source = %(src)s
            """,
            {"src": source},
        )
    else:
        cur.execute(
            "SELECT id, COALESCE(clean_text, full_text) AS text FROM publications"
        )
    return {row["id"]: row["text"] or "" for row in cur}


# ── Основной класс ───────────────────────────────────────────────────

class DBEvaluationRunner:
    """
    Оценка качества извлечения КС с данными из PostgreSQL.

    Логика _evaluate_method полностью аналогична EvaluationRunner в runner.py:
    те же метрики, те же fuzzy-matchers, та же семантическая coverage.
    """

    def __init__(
        self,
        dsn: str = DEFAULT_DSN,
        source: Optional[str] = None,
        methods_filter: Optional[List[str]] = None,
        k_values: Optional[List[int]] = None,
        match_types: Optional[List[str]] = None,
        embedding_type: str = "fasttext",
        fasttext_path: Optional[str] = None,
        sbert_model: Optional[str] = None,
        hf_cache_dir: Optional[str] = None,
        compute_coverage: bool = True,
        verbose: bool = False,
        sample: Optional[int] = None,
    ):
        self.dsn = dsn
        self.source = source
        self.methods_filter = set(methods_filter) if methods_filter else None
        self.k_values = k_values or [5, 10, 20]
        self.match_types = [
            MatchType(m) for m in (match_types or ["exact", "lemma", "partial"])
        ]
        self.embedding_type = embedding_type
        self.fasttext_path = fasttext_path
        self.sbert_model = sbert_model
        self.hf_cache_dir = hf_cache_dir
        self.compute_coverage = compute_coverage
        self.verbose = verbose
        self.sample = sample

        self.matcher: Optional[FuzzyMatcher] = None
        self.coverage_evaluator = None

    # ------------------------------------------------------------------
    # Инициализация компонентов (аналог initialize_components в runner.py)
    # ------------------------------------------------------------------

    def _init_evaluators(self):
        """Инициализировать matcher и coverage evaluator через embeddings.py."""
        from embeddings import load_model, list_backends

        # Matcher (fuzzy_matching) пока не использует embeddings.py — оставляем legacy
        self.matcher = create_matcher(embedding_type="fasttext", fasttext_model=None)

        if not self.compute_coverage:
            return

        log.info(
            "Загрузка эмбеддинговой модели: %s%s",
            self.embedding_type,
            f" (cache: {self.hf_cache_dir})" if self.hf_cache_dir else "",
        )
        try:
            embed_model = load_model(
                backend=self.embedding_type,
                model_name=self.sbert_model,
                cache_dir=self.hf_cache_dir,
                fasttext_path=self.fasttext_path,
            )
            log.info(
                "  Загружено: %s  dim=%d",
                self.embedding_type, embed_model.dim,
            )
            # Создаём evaluator с готовой моделью
            from semantic_coverage import SemanticCoverageEvaluator
            self.coverage_evaluator = SemanticCoverageEvaluator(
                embed_model=embed_model,
            )
        except Exception as exc:
            log.warning(
                "Не удалось загрузить embedding модель (%s): %s\n"
                "  abstract_coverage и keyword_diversity будут 0.0.\n"
                "  Доступные бэкенды: %s",
                self.embedding_type, exc,
                ", ".join(list_backends()),
            )
            self.coverage_evaluator = None

    # ------------------------------------------------------------------
    # Загрузка данных
    # ------------------------------------------------------------------

    def _load_data(self):
        """Загрузить все данные из БД."""
        log.info(
            "Подключение к БД%s...",
            f" (source={self.source!r})" if self.source else " (все источники)",
        )
        with psycopg.connect(self.dsn) as conn:
            with conn.cursor(row_factory=psycopg.rows.dict_row) as cur:

                log.info("  Авторские КС...")
                gold_by_pub = _load_gold_keywords(cur, self.source)
                log.info("    %d публикаций с авторскими КС", len(gold_by_pub))

                log.info("  Извлечённые КС...")
                extracted_by_method = _load_extracted_keywords(cur, self.source)
                log.info(
                    "    Методы в БД: %s", sorted(extracted_by_method.keys())
                )

                log.info("  Тексты публикаций (для coverage)...")
                texts_by_pub = _load_texts(cur, self.source)
                log.info("    %d текстов загружено", len(texts_by_pub))

        return gold_by_pub, extracted_by_method, texts_by_pub

    # ------------------------------------------------------------------
    # Оценка одного метода (аналог _evaluate_method в runner.py)
    # ------------------------------------------------------------------

    def _evaluate_method(
        self,
        name: str,
        predictions: Dict[str, List[str]],
        gold_standards: Dict[str, List[str]],
        abstracts: Dict[str, str],
    ) -> MethodResults:
        """
        Вычислить все метрики для одного метода извлечения.

        Логика идентична EvaluationRunner._evaluate_method из runner.py:
        - P@K, R@K, F1@K, MAP, hit_rate через evaluate_extraction
        - abstract_coverage, keyword_diversity через SemanticCoverageEvaluator
        """
        results = MethodResults(name=name)

        # IR-метрики для каждого типа сопоставления
        for match_type in self.match_types:
            log.info(
                "    %s / %s  (%d doc)",
                name, match_type.value, len(predictions),
            )
            metrics = evaluate_extraction(
                predictions=predictions,
                gold_standards=gold_standards,
                matcher=self.matcher,
                match_type=match_type,
                k_values=self.k_values,
            )
            results.metrics_by_match_type[match_type.value] = metrics

            if self.verbose:
                print(format_metrics_report(metrics))

        # Семантическое покрытие (аналогично runner.py)
        if self.coverage_evaluator:
            cov_scores: List[float] = []
            div_scores: List[float] = []

            for doc_id, keywords in predictions.items():
                abstract = abstracts.get(doc_id, "")
                if abstract:
                    cov = self.coverage_evaluator.abstract_coverage(
                        keywords[:10], abstract
                    )
                    div = self.coverage_evaluator.keyword_diversity(keywords[:10])
                    cov_scores.append(cov)
                    div_scores.append(div)

            if cov_scores:
                results.coverage_scores["abstract_coverage"] = float(
                    np.mean(cov_scores)
                )
                results.coverage_scores["keyword_diversity"] = float(
                    np.mean(div_scores)
                )

        return results

    # ------------------------------------------------------------------
    # Основной запуск
    # ------------------------------------------------------------------

    def run(self) -> EvaluationReport:
        """Загрузить данные из БД, вычислить метрики, вернуть EvaluationReport."""
        self._init_evaluators()
        gold_by_pub, extracted_by_method, texts_by_pub = self._load_data()

        # Опциональная выборка (воспроизводимо, seed=42)
        if self.sample and len(gold_by_pub) > self.sample:
            sampled = set(random.Random(42).sample(sorted(gold_by_pub), self.sample))
            gold_by_pub = {p: v for p, v in gold_by_pub.items() if p in sampled}
            log.info("Выборка: %d публикаций", len(gold_by_pub))

        # Приводим pub_id (int) к str — стандарт doc_id в metrics.py
        gold_standards: Dict[str, List[str]] = {
            str(k): v for k, v in gold_by_pub.items()
        }
        abstracts: Dict[str, str] = {
            str(k): v for k, v in texts_by_pub.items()
        }

        config_dict: Dict[str, Any] = {
            "dsn":           self.dsn.replace(":1234@", ":****@"),  # маскируем пароль
            "source":        self.source or "all",
            "k_values":      self.k_values,
            "match_types":   [mt.value for mt in self.match_types],
            "embedding_type": self.embedding_type,
            "fasttext_path": self.fasttext_path,
            "sample":        self.sample,
            "compute_coverage": self.compute_coverage,
        }

        report = EvaluationReport(
            config=config_dict,
            num_documents=len(gold_standards),
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
        )

        # Фильтрация методов
        methods_to_run = sorted(extracted_by_method.keys())
        if self.methods_filter:
            unknown = self.methods_filter - set(methods_to_run)
            if unknown:
                log.warning("Методы не найдены в БД: %s", sorted(unknown))
            methods_to_run = [m for m in methods_to_run if m in self.methods_filter]

        if not methods_to_run:
            log.error("Нет методов для оценки.")
            return report

        for method_name in methods_to_run:
            common_pubs = set(extracted_by_method[method_name]) & set(gold_by_pub)
            if not common_pubs:
                log.warning(
                    "Метод %s: нет публикаций с авторскими КС — пропуск", method_name
                )
                continue

            preds = {
                str(p): extracted_by_method[method_name][p] for p in common_pubs
            }
            golds  = {str(p): gold_by_pub[p]       for p in common_pubs}
            abstr  = {str(p): texts_by_pub.get(p, "") for p in common_pubs}

            log.info("Метод: %s  (%d публикаций)", method_name, len(preds))
            result = self._evaluate_method(method_name, preds, golds, abstr)
            report.methods[method_name] = result

        return report


# ── Вывод результатов ────────────────────────────────────────────────

def _print_summary(report: EvaluationReport):
    """Вывести сводную таблицу (аналог main() в runner.py)."""
    print(f"\n{'=' * 65}")
    print("  РЕЗУЛЬТАТЫ ОЦЕНКИ")
    print(f"{'=' * 65}")
    print(
        f"  Документов: {report.num_documents}"
        f"  |  source: {report.config.get('source', 'all')}"
        f"  |  {report.timestamp}"
    )

    print(
        f"\n  {'Метод':<15} {'P@10':>8} {'R@10':>8} {'F1@10':>8}"
        f" {'MAP':>8} {'HitRate':>8} {'Coverage':>10}"
    )
    print(f"  {'-' * 62}")

    for name, method in report.methods.items():
        # Показываем partial (лучший для сравнения фраз), fallback → lemma → first
        match_key = (
            "partial" if "partial" in method.metrics_by_match_type else
            "lemma"   if "lemma"   in method.metrics_by_match_type else
            next(iter(method.metrics_by_match_type), None)
        )
        if not match_key:
            continue
        m = method.metrics_by_match_type[match_key]
        cov = method.coverage_scores.get("abstract_coverage", 0.0)
        print(
            f"  {name.upper():<15}"
            f" {m.precision_at_k.get(10, 0):>8.4f}"
            f" {m.recall_at_k.get(10, 0):>8.4f}"
            f" {m.f1_at_k.get(10, 0):>8.4f}"
            f" {m.map_score:>8.4f}"
            f" {m.hit_rate:>8.4f}"
            f" {cov:>10.4f}"
        )

    print(f"\n  (тип сопоставления: partial)")


# ── CLI ──────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Вычисление метрик извлечения КС из PostgreSQL + генерация отчётов",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--dsn",
        default=DEFAULT_DSN,
        help="PostgreSQL DSN",
    )
    p.add_argument(
        "--source", "-s",
        default=None,
        help="Фильтр publications.source (напр. '17k', '480'). По умолчанию — все.",
    )
    p.add_argument(
        "--methods", "-m",
        default=None,
        help="Методы через запятую (напр. tfidf,bm25,rake). По умолчанию — все в БД.",
    )
    p.add_argument(
        "--output", "-o",
        default="./reports",
        help="Корневая директория для отчётов. Итого: <output>/<source>/",
    )
    p.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Случайная выборка N публикаций (seed=42). По умолчанию — все.",
    )
    p.add_argument(
        "--k-values",
        default="5,10,20",
        help="K-значения для P@K, R@K, F1@K через запятую.",
    )
    p.add_argument(
        "--match-types",
        default="exact,lemma,partial",
        help="Типы сопоставления через запятую.",
    )
    p.add_argument(
        "--embedding-model",
        choices=["fasttext", "sbert_ru", "mbert", "sbert", "tfidf"],
        default="tfidf",
        help=(
            "Бэкенд эмбеддингов для abstract_coverage / keyword_diversity. "
            "tfidf — всегда доступен, не нужна модель. "
            "sbert_ru — ai-forever/sbert_large_nlu_ru, лучший для русского (GPU). "
            "mbert   — bert-base-multilingual-cased, многоязычный (CPU/GPU). "
            "fasttext — gensim FastText, нужен --fasttext-path. "
            "sbert   — произвольная HF-модель, нужен --sbert-model."
        ),
    )
    p.add_argument(
        "--fasttext-path",
        default=None,
        help="Путь к .bin/.vec файлу FastText (для --embedding-model fasttext).",
    )
    p.add_argument(
        "--sbert-model",
        default=None,
        help=(
            "HuggingFace-идентификатор для --embedding-model sbert. "
            "Например: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        ),
    )
    p.add_argument(
        "--hf-cache-dir",
        default="./model_cache",
        help=(
            "Директория для кеша HuggingFace-моделей. "
            "По умолчанию — ./model_cache внутри проекта. "
            "Используйте 'default' для стандартного ~/.cache/huggingface."
        ),
    )
    p.add_argument(
        "--list-backends",
        action="store_true",
        help="Показать доступные бэкенды эмбеддингов и выйти.",
    )
    p.add_argument(
        "--no-coverage",
        action="store_true",
        help="Пропустить вычисление abstract_coverage и keyword_diversity.",
    )
    p.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Подробный вывод метрик по каждому методу.",
    )
    return p.parse_args()


def main():
    args = parse_args()

    # Показать список бэкендов и выйти
    if args.list_backends:
        from embeddings import list_backends
        print("\nДоступные бэкенды эмбеддингов (--embedding-model):\n")
        for name, desc in list_backends().items():
            print(f"  {name:<12}  {desc}")
        print()
        return

    methods_filter = (
        [m.strip() for m in args.methods.split(",")]
        if args.methods else None
    )
    k_values = [int(k) for k in args.k_values.split(",")]
    match_types = [m.strip() for m in args.match_types.split(",")]

    # None → используем стандартный ~/.cache/huggingface
    hf_cache_dir = (
        None if args.hf_cache_dir == "default" else args.hf_cache_dir
    )

    runner = DBEvaluationRunner(
        dsn=args.dsn,
        source=args.source,
        methods_filter=methods_filter,
        k_values=k_values,
        match_types=match_types,
        embedding_type=args.embedding_model,
        fasttext_path=args.fasttext_path,
        sbert_model=args.sbert_model,
        hf_cache_dir=hf_cache_dir,
        compute_coverage=not args.no_coverage,
        verbose=args.verbose,
        sample=args.sample,
    )

    report = runner.run()

    # Сохранение отчётов: ./reports/<source>/
    run_name = args.source or "all"
    output_dir = Path(args.output) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    report_gen = ReportGenerator(report.to_dict())
    report_files = report_gen.generate_all(output_dir)

    _print_summary(report)

    print(f"\nОтчёты сохранены в: {output_dir}")
    for fmt, path in report_files.items():
        print(f"  {fmt:<8}: {path}")


if __name__ == "__main__":
    main()
