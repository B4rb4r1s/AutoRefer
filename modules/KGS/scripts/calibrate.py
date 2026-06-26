#!/usr/bin/env python3
"""
calibrate.py — Калибровка параметров референсного распределения (μ^OA, σ^OA).

Два режима работы:

1. ИЗ СЫРЫХ ТЕКСТОВ (legacy, по умолчанию)
   Читает публикации из БД, считает ROUGE-1 F1 и BERTScore F1 между
   оригиналом и авторским рефератом «на лету».

       python scripts/calibrate.py --config config.yaml --source 480 \\
           --kfold 5 --bootstrap 1000 --output calibration/calib_480.json

2. `--from-db` (TSM-flavored)
   Загружает ПРЕДВЫЧИСЛЕННЫЕ метрики из таблицы similarity_metrics
   через `TSM.tsm_db.prepare_dataframe_from_db`. Не требует GPU и
   пересчёта BERTScore. Использует OT-AR (оригинал↔авторский реферат)
   как выборку для калибровки эталонного распределения.

       python scripts/calibrate.py --config config.yaml --source 480 \\
           --from-db --lex-mode rougeL --rouge-measure p \\
           --outlier-tau 3.0 --kfold 5 --bootstrap 1000 \\
           --output calibration/calib_480_fromdb.json

Общие опции:
   --outlier-tau  : 3σ-фильтрация выбросов перед калибровкой (TSM-политика).
   --q-inf-mode   : asymmetric (default) | symmetric — тип Q_inf, влияет на
                    значение q_inf_early_stop.
   --h-comp/--k-comp : параметры g_funk для асимметричной q_comp.
"""

import argparse
import json
import logging
import os
import sys

_hf_cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.hf_cache")
os.makedirs(_hf_cache, exist_ok=True)
os.environ.setdefault("HF_HOME", _hf_cache)
os.environ.setdefault("HF_HUB_CACHE", _hf_cache)
os.environ.setdefault("TRANSFORMERS_CACHE", _hf_cache)

from tqdm import tqdm

from src import _bridge  # noqa: F401 — добавляет AutoRefer/ в sys.path
from src.config import load_config, parse_overrides
from src.db_reader import KGSDatabase
from src.diagnostics import (
    Q_INF_DEFAULT_MODE,
    Q_INF_MODE_ASYMMETRIC,
    Q_INF_MODE_SYMMETRIC,
    CalibrationParams,
    bootstrap_ci,
    calibrate,
    calibrate_kfold,
    compute_compression_ratio,
    compute_rouge1,
    compute_rougeL,
    filter_outliers_and_test_normality,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Режим 1: сбор метрик из сырых текстов (legacy)
# ---------------------------------------------------------------------------

def _compute_bertscore_batch(pairs, batch_size=32,
                             encoder="ai-forever/ruRoberta-large"):
    """Вычисляет BERTScore F1 для списка пар (text_a, text_b).

    encoder (Ф2.3): model_type для bert_score; имя записывается в профиль и
    сверяется на инференсе. Пустая строка → fallback на lang='ru'.
    """
    from bert_score import score as bert_score_fn

    refs = [p[0] for p in pairs]
    hyps = [p[1] for p in pairs]

    enc = (encoder or "").strip()
    score_kwargs = {"model_type": enc} if enc else {"lang": "ru"}

    logger.info("Вычисление BERTScore (encoder=%s) для %d пар...",
                enc or "lang:ru", len(pairs))
    P, R, F1 = bert_score_fn(
        hyps, refs,
        verbose=True,
        device="cuda",
        batch_size=batch_size,
        **score_kwargs,
    )
    return [f.item() for f in F1]


def _collect_scores_from_texts(cfg, args):
    """Собирает (lex, sem, comp, doc_ids) пересчётом метрик по сырым текстам."""
    db = KGSDatabase(cfg.database.dsn)

    total = db.count_publications(source=args.source, tag=args.tag)
    if args.n:
        total = min(total, args.n)
    logger.info("Публикаций для калибровки (raw-text mode): %d", total)

    if total == 0:
        logger.error("Нет публикаций. Проверьте фильтры.")
        db.close()
        return [], [], [], []

    pairs = []         # [(original_text, author_abstract)]
    lex_scores = []
    comp_ratios = []
    doc_ids: list[int] = []
    skipped = 0

    pubs_iter = db.iter_publications(source=args.source, tag=args.tag)

    for pub in tqdm(pubs_iter, total=total, desc="Сбор данных"):
        if args.n and len(pairs) >= args.n:
            break

        text = db.get_text(pub)
        if not text or len(text.strip()) < 100:
            skipped += 1
            continue

        abstracts = db.db.get_abstracts(pub["id"], abstract_type="author")
        if not abstracts:
            skipped += 1
            continue

        author_abstract = abstracts[0].get("text", "")
        if not author_abstract or len(author_abstract.strip()) < 20:
            skipped += 1
            continue

        # Вычисляем lex по той же конвенции, под которую будет сохранена
        # калибровка (см. Stage B.0/B.1). Если конвенция и вычисление расходятся —
        # μ/σ становятся бесполезными для iterative-диагностики.
        if args.lex_mode == "rouge1":
            lex = compute_rouge1(
                text, author_abstract,
                measure=args.rouge_measure, lemmatize=args.lemmatize,
            )
        elif args.lex_mode == "rougeL":
            lex = compute_rougeL(
                text, author_abstract,
                measure=args.rouge_measure, lemmatize=args.lemmatize,
            )
        else:
            # Не должно доходить сюда — отфильтровано в main() на входе.
            raise ValueError(f"raw-text калибровка не поддерживает lex_mode={args.lex_mode!r}")
        cr = compute_compression_ratio(text, author_abstract, unit=args.compression_unit)

        lex_scores.append(lex)
        comp_ratios.append(cr)
        pairs.append((text, author_abstract))
        doc_ids.append(int(pub["id"]))

    db.close()

    logger.info("Собрано %d пар (пропущено %d). Считаем BERTScore...",
                len(pairs), skipped)

    if len(pairs) < 10:
        logger.error("Слишком мало данных для калибровки (%d пар)", len(pairs))
        return [], [], [], []

    sem_scores = _compute_bertscore_batch(
        pairs, batch_size=args.bertscore_batch, encoder=args.bertscore_encoder,
    )
    return lex_scores, sem_scores, comp_ratios, doc_ids


# ---------------------------------------------------------------------------
# Режим 2: загрузка предвычисленных метрик через TSM.tsm_db
# ---------------------------------------------------------------------------

def _collect_scores_from_db_metrics(args):
    """Загружает OT-AR (lex, sem, comp) из similarity_metrics через TSM.tsm_db."""
    from TSM.tsm_db import prepare_dataframe_from_db
    from data.db import Database as TSMDatabase

    logger.info(
        "Загрузка предвычисленных метрик из БД (source=%s, lex=%s/%s, sem=%s/%s, comp=%s)",
        args.source, args.lex_mode, args.rouge_measure,
        args.sem_mode, args.bertscore_measure, args.compression_unit,
    )

    db = TSMDatabase() if not args.dsn else TSMDatabase(args.dsn)
    try:
        df = prepare_dataframe_from_db(
            db,
            source=args.source,
            lex_mode=args.lex_mode,
            sem_mode=args.sem_mode,
            rouge_measure=args.rouge_measure,
            bertscore_measure=args.bertscore_measure,
            compression_unit=args.compression_unit,
            models=args.models if args.models else None,
            verbose=True,
        )
    finally:
        db.close()

    # Для калибровки μ^OA, σ^OA берём только строки OT-AR
    # (оригинал↔авторский реферат — эталонное распределение).
    ot_ar = df[df["comparison"] == "OT-AR"].copy()
    if len(ot_ar) == 0:
        logger.error("В выгрузке нет строк comparison='OT-AR'")
        return [], [], [], []

    if args.n:
        ot_ar = ot_ar.head(args.n)

    lex_scores = ot_ar["lexical"].astype(float).tolist()
    sem_scores = ot_ar["semantic"].astype(float).tolist()
    comp_ratios = ot_ar["compression_ratio"].astype(float).tolist()
    doc_ids = ot_ar["publication_id"].astype(int).tolist()

    logger.info("Загружено %d OT-AR записей для калибровки", len(lex_scores))
    return lex_scores, sem_scores, comp_ratios, doc_ids


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_argparser():
    p = argparse.ArgumentParser(
        description="Калибровка референсного распределения для KGS",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Общие параметры
    p.add_argument("--config", required=True, help="Путь к YAML конфигу")
    p.add_argument("--source", default=None, help="Фильтр по полю source")
    p.add_argument("--tag", default=None, help="Фильтр по тегу")
    p.add_argument("--n", type=int, default=None,
                   help="Максимум публикаций для калибровки")
    p.add_argument("--output", default="calibration/calib.json",
                   help="Файл для сохранения параметров")

    # Bootstrap / k-fold
    p.add_argument("--kfold", type=int, default=None,
                   help="Число фолдов для k-fold калибровки")
    p.add_argument("--bootstrap", type=int, default=None,
                   help="Число bootstrap-итераций для CI параметров")

    # 3σ outlier filtering + Shapiro-Wilk (TSM-политика)
    p.add_argument("--outlier-tau", type=float, default=0.0,
                   help="Порог в σ для фильтрации выбросов (0 = выключено, 3.0 — TSM-стандарт)")
    p.add_argument("--no-normality-test", action="store_true",
                   help="Отключить тест Шапиро-Уилка (по умолчанию он включён)")

    # Режим Q_inf (h_comp/k_comp теперь константы внутри TSM/q_kernel.py
    # и в CalibrationParams больше не хранятся)
    p.add_argument("--q-inf-mode", choices=[Q_INF_MODE_ASYMMETRIC, Q_INF_MODE_SYMMETRIC],
                   default=Q_INF_DEFAULT_MODE,
                   help="Режим Q_inf (влияет на значение q_inf_early_stop)")

    # Режим загрузки метрик
    p.add_argument("--from-db", action="store_true",
                   help="Загрузить ПРЕДВЫЧИСЛЕННЫЕ метрики через TSM.tsm_db "
                        "вместо пересчёта BERTScore")
    p.add_argument("--dsn", default=None,
                   help="DSN для TSM-Database (по умолчанию — remote→local fallback)")
    # Метрическая конвенция — записывается в CalibrationParams и считывается
    # iterative_summarizer, чтобы избежать рассогласования (см. Stage B.0).
    # Для iterative-диагностики KGS поддерживаются только rouge1 и rougeL;
    # другие значения допустимы лишь как фильтр по БД (--from-db).
    p.add_argument("--lex-mode", default="rougeL",
                   choices=["rouge1", "rouge2", "rougeL", "bleu", "chrf", "meteor", "ter"],
                   help="Лексическая метрика (сохраняется в JSON калибровки)")
    p.add_argument("--sem-mode", default="bertscore", choices=["bertscore"],
                   help="Семантическая метрика в БД (только с --from-db)")
    p.add_argument("--rouge-measure", default="p", choices=["p", "r", "f"],
                   help="Мера ROUGE: p (precision) | r (recall) | f (F1)")
    p.add_argument("--bertscore-measure", default="f", choices=["p", "r", "f"],
                   help="Мера BERTScore: p | r | f (по умолчанию f)")
    p.add_argument("--compression-unit", default="chars", choices=["chars", "words"],
                   help="Единица compression_ratio (chars | words)")
    # Лемматизация ROUGE-токенов через pymorphy3 (Stage B.1).
    # По умолчанию — включена: для русского языка без неё ROUGE сильно занижена
    # из-за морфологии. Флаг --no-lemmatize сохранён для baseline-сравнений.
    lemm = p.add_mutually_exclusive_group()
    lemm.add_argument("--lemmatize", dest="lemmatize", action="store_true",
                      help="Нормализовать ROUGE-токены через pymorphy3 (default)")
    lemm.add_argument("--no-lemmatize", dest="lemmatize", action="store_false",
                      help="Считать ROUGE без лемматизации (baseline, быстрее)")
    p.set_defaults(lemmatize=True)
    # Режим классификации (Stage B.2):
    #   tau_zscore — legacy (пороги на z-отклонениях, рукопись диссертации)
    #   kernel     — новая по-осевая классификация через q_i < q_thr_i
    p.add_argument("--classification-mode", choices=["tau_zscore", "kernel"],
                   default="tau_zscore",
                   help="Режим классификации состояний (tau_zscore=legacy, "
                        "kernel=ядерная на α-перцентилях q_axis^OA)")
    p.add_argument("--classification-alpha", type=float, default=10.0,
                   help="Перцентиль (%%) q_axis^OA для порога kernel-классификации "
                        "(по умолчанию 10.0 — нижние 10%% калибровочного корпуса "
                        "считаются нарушениями)")
    p.add_argument("--models", nargs="*", default=[],
                   help="Явный whitelist моделей для --from-db")

    # Legacy BERTScore
    p.add_argument("--bertscore-batch", type=int, default=32,
                   help="Batch size для BERTScore (только в raw-text режиме)")
    p.add_argument("--bertscore-encoder", default="ai-forever/ruRoberta-large",
                   help="Энкодер BERTScore (model_type); пишется в профиль (Ф2.3)")

    p.add_argument("--set", nargs="*", default=[],
                   help="Override параметров конфига: key=value")
    return p


def main():
    args = _build_argparser().parse_args()

    overrides = parse_overrides(args.set)
    cfg = load_config(args.config, overrides=overrides)

    # iterative_summarizer и compute_lex_score поддерживают только rouge1/rougeL.
    # Остальные значения --lex-mode осмыслены лишь как фильтр БД — запрет fail-fast.
    if args.lex_mode not in ("rouge1", "rougeL"):
        logger.error(
            "Калибровка записывается как метаданные для iterative-диагностики, "
            "которая поддерживает только lex_mode='rouge1' | 'rougeL'. "
            "Получено: %s. Для экспериментов с BLEU/chrF/METEOR калибровка "
            "через этот скрипт пока не предназначена.", args.lex_mode,
        )
        sys.exit(2)

    logger.info("=" * 70)
    logger.info("Калибровка референсного распределения для KGS")
    logger.info("Режим: %s", "from-db (precomputed)" if args.from_db else "raw-text (recompute)")
    logger.info("Фильтр: source=%s, tag=%s", args.source, args.tag)
    logger.info("Метрики: lex=%s/%s, sem=%s/%s, comp=%s, lemmatize=%s",
                args.lex_mode, args.rouge_measure,
                args.sem_mode, args.bertscore_measure, args.compression_unit,
                args.lemmatize)
    logger.info("Q_inf mode: %s", args.q_inf_mode)
    logger.info("Classification: mode=%s, α=%.1f%%",
                args.classification_mode, args.classification_alpha)
    logger.info("=" * 70)

    # --- Загрузка метрик ---
    if args.from_db:
        lex, sem, comp, doc_ids = _collect_scores_from_db_metrics(args)
    else:
        lex, sem, comp, doc_ids = _collect_scores_from_texts(cfg, args)

    if len(lex) < 10:
        logger.error("Слишком мало данных для калибровки (%d пар)", len(lex))
        sys.exit(1)

    # --- 3σ outlier filtering + Shapiro-Wilk ---
    outlier_info = {
        "outlier_doc_ids": [],
        "n_outliers": 0,
        "normality_pvalues": {},
    }
    if args.outlier_tau > 0:
        logger.info("Фильтрация выбросов (τ=%gσ)...", args.outlier_tau)
        res = filter_outliers_and_test_normality(
            lex, sem, comp,
            doc_ids=doc_ids,
            tau_outlier=args.outlier_tau,
            enable_normality_test=not args.no_normality_test,
        )
        lex = res["clean_lex"]
        sem = res["clean_sem"]
        comp = res["clean_comp"]
        doc_ids = res["clean_doc_ids"]
        outlier_info["outlier_doc_ids"] = res["outlier_doc_ids"]
        outlier_info["n_outliers"] = res["n_outliers"]
        outlier_info["normality_pvalues"] = res["normality_pvalues"]

        if len(lex) < 10:
            logger.error("После фильтрации осталось слишком мало (%d)", len(lex))
            sys.exit(1)

    # --- Калибровка ---
    if args.kfold:
        logger.info("K-fold калибровка (%d фолдов, mode=%s)...",
                    args.kfold, args.q_inf_mode)
        avg_params, fold_params = calibrate_kfold(
            lex, sem, comp,
            lex_mode=args.lex_mode,
            rouge_measure=args.rouge_measure,
            compression_unit=args.compression_unit,
            lemmatize=args.lemmatize,
            n_folds=args.kfold,
            q_inf_mode=args.q_inf_mode,
            classification_mode=args.classification_mode,
            classification_alpha=args.classification_alpha,
        )
        params = avg_params

        folds_dir = os.path.splitext(args.output)[0] + "_folds"
        os.makedirs(folds_dir, exist_ok=True)
        for i, fp in enumerate(fold_params):
            fp.outlier_doc_ids = outlier_info["outlier_doc_ids"]
            fp.n_outliers = outlier_info["n_outliers"]
            fp.normality_pvalues = outlier_info["normality_pvalues"]
            fp.save(os.path.join(folds_dir, f"fold_{i}.json"))
        logger.info("Параметры фолдов сохранены в %s/", folds_dir)
    else:
        params = calibrate(
            lex, sem, comp,
            lex_mode=args.lex_mode,
            rouge_measure=args.rouge_measure,
            compression_unit=args.compression_unit,
            lemmatize=args.lemmatize,
            q_inf_mode=args.q_inf_mode,
            classification_mode=args.classification_mode,
            classification_alpha=args.classification_alpha,
        )

    # Пишем outlier/normality в итоговые params и помечаем способ
    params.outlier_doc_ids = outlier_info["outlier_doc_ids"]
    params.n_outliers = outlier_info["n_outliers"]
    params.normality_pvalues = outlier_info["normality_pvalues"]
    if args.from_db and not params.calibration_method.startswith("kfold"):
        params.calibration_method = "from_db"
    # Ф2.3: фиксируем энкодер BERTScore в профиле для fail-fast сверки на инференсе.
    params.encoder = args.bertscore_encoder

    params.save(args.output)

    # --- Bootstrap CI ---
    if args.bootstrap:
        logger.info("Bootstrap CI (%d итераций)...", args.bootstrap)
        ci = bootstrap_ci(lex, sem, comp, n_bootstrap=args.bootstrap)
        ci_path = os.path.splitext(args.output)[0] + "_ci.json"
        with open(ci_path, "w", encoding="utf-8") as f:
            json.dump({k: list(v) for k, v in ci.items()}, f, indent=2)
        logger.info("Bootstrap CI сохранены: %s", ci_path)
        for name, (lo, hi) in ci.items():
            logger.info("  %s: 95%% CI = [%.6f, %.6f]", name, lo, hi)

    # --- Итоговая статистика ---
    logger.info("=" * 70)
    logger.info("ИТОГИ КАЛИБРОВКИ")
    logger.info("=" * 70)
    logger.info("Корпус: %d пар (исходно), выбросов удалено: %d",
                len(lex) + outlier_info["n_outliers"], outlier_info["n_outliers"])
    logger.info("μ_lex=%.4f (σ=%.4f)", params.mu_lex, params.sigma_lex)
    logger.info("μ_sem=%.4f (σ=%.4f)", params.mu_sem, params.sigma_sem)
    logger.info("μ_comp=%.4f (σ=%.4f)", params.mu_comp, params.sigma_comp)
    logger.info("R*-границы (перцентили z):")
    logger.info("  z_lex  ∈ [%.3f, %.3f]", params.tau_lex_lo, params.tau_lex_hi)
    logger.info("  z_sem  ∈ [%.3f, %.3f]", params.tau_sem_lo, params.tau_sem_hi)
    logger.info("  z_comp ∈ [%.3f, %.3f]  (|z_comp|≤%.3f)",
                params.tau_comp_lo, params.tau_comp_hi, params.tau_comp)
    if outlier_info["normality_pvalues"]:
        logger.info("Shapiro-Wilk p-values:")
        for axis, p in outlier_info["normality_pvalues"].items():
            mark = "✓" if p > 0.05 else "✗"
            logger.info("  %-4s: p = %.4g  %s", axis, p, mark)
    logger.info("Q_inf early stop (%s): %.4f",
                params.q_inf_mode, params.q_inf_early_stop)
    logger.info(
        "Classification mode: %s (α=%.1f%%); q_thr = (lex=%.4f, sem=%.4f, comp=%.4f)",
        params.classification_mode, params.classification_alpha,
        params.q_thr_lex if params.q_thr_lex is not None else float("nan"),
        params.q_thr_sem if params.q_thr_sem is not None else float("nan"),
        params.q_thr_comp if params.q_thr_comp is not None else float("nan"),
    )
    logger.info("Параметры сохранены: %s", args.output)


if __name__ == "__main__":
    main()
