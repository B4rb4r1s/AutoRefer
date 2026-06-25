#!/usr/bin/env python3
"""
generate.py — Batch-генерация рефератов из БД.

Читает публикации из PostgreSQL, генерирует рефераты с помощью LLM,
сохраняет результаты обратно в БД.

Поддерживает четыре режима:
  legacy — оригинальный однопроходный режим (prompt.py, обратная совместимость)
  E2     — базовая линия без ключевых слов (prompt_library.py)
  E3     — однопроходный с ключевыми словами (prompt_library.py)
  E4     — итеративный диагностически-управляемый (Алгоритм 2.1)

Примеры:
    # legacy-режим (как раньше):
    python generate.py --config config.yaml --source 480

    # E2 — без ключевых слов:
    python generate.py --config config.yaml --source 480 --mode E2

    # E3 — однопроходный с ключевыми словами:
    python generate.py --config config.yaml --source 480 --mode E3

    # E4 — итеративный (требует калибровку):
    python generate.py --config config.yaml --source 480 --mode E4 \
        --calibration calibration/calib.json --t-max 5

    # legacy с извлечёнными ключевыми словами:
    python generate.py --config config.yaml --source 480 \
        --kw-source extracted --kw-method "TF-IDF"
"""

import argparse
import json
import logging
import os
import sys

# Устанавливаем HF_HOME ДО импорта transformers,
# чтобы HuggingFace не лез в ~/.cache/huggingface/
_hf_cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.hf_cache")
os.makedirs(_hf_cache, exist_ok=True)
os.environ.setdefault("HF_HOME", _hf_cache)
os.environ.setdefault("HF_HUB_CACHE", _hf_cache)
os.environ.setdefault("TRANSFORMERS_CACHE", _hf_cache)

from tqdm import tqdm

from src.config import load_config, parse_overrides
from src.db_reader import KGSDatabase
from src.model_loader import load_model, load_tokenizer
from src.summarizer import generate_summary

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _ask_overwrite(pub_id: int, existing_count: int) -> str:
    """Спрашивает пользователя, что делать с существующими рефератами.

    Returns: "overwrite", "skip", "overwrite_all", "skip_all"
    """
    while True:
        answer = input(
            f"\n  Публикация {pub_id}: найдено {existing_count} реферат(ов) "
            f"для этой модели.\n"
            f"  [o]verwrite / [s]kip / overwrite [a]ll / skip a[l]l? "
        ).strip().lower()
        if answer in ("o", "overwrite"):
            return "overwrite"
        if answer in ("s", "skip"):
            return "skip"
        if answer in ("a", "overwrite_all"):
            return "overwrite_all"
        if answer in ("l", "skip_all"):
            return "skip_all"
        print("  Введите o/s/a/l")


def _run_experiment_mode(args):
    """Запуск в экспериментальном режиме E2/E3/E4."""
    from functools import partial

    from src.diagnostics import CalibrationParams, compute_rougeL
    from src.iterative_summarizer import (
        iterative_generate,
        single_pass_generate,
        trajectory_to_dict,
    )
    from src.prompt_library import (
        extract_keyword_strings,
        get_baseline_theta,
        get_initial_theta,
        parse_revise_classes,
    )
    from src.summarizer import generate_summary_from_theta

    overrides = parse_overrides(args.set)
    cfg = load_config(args.config, overrides=overrides)

    mode = args.mode
    kw_source = args.kw_source or cfg.keywords.source
    kw_method = args.kw_method or cfg.keywords.extraction_method

    logger.info("=== KGS Batch Generation — режим %s ===", mode)
    logger.info("Модель: %s", cfg.model.name)

    # --- Калибровка (обязательна для всех режимов E2/E3/E4) ---
    # Без калибровки μ=0, σ=1, τ=±1.5 — z_score совпадает с сырой метрикой,
    # все точки попадают внутрь толерантной зоны и q_inf тождественно 1.0.
    # Это даёт пустую диагностику и несопоставимые результаты между режимами
    # (ровно та ошибка, что случилась в пилоте 2026-04-18). Поэтому требуем
    # явный --calibration всегда и fail-fast, если его нет.
    if not args.calibration:
        logger.error(
            "Для режима %s необходим файл калибровки: --calibration <path>. "
            "Без калибровки z-scores неинтерпретируемы и q_inf ≡ 1.0.", mode,
        )
        sys.exit(1)
    calib_params = CalibrationParams.load(args.calibration)
    logger.info(
        "Метрическая конвенция калибровки: lex=%s/%s, comp=%s, lemmatize=%s, "
        "classification=%s (α=%.1f%%)",
        calib_params.lex_mode, calib_params.rouge_measure,
        calib_params.compression_unit, calib_params.lemmatize,
        calib_params.classification_mode, calib_params.classification_alpha,
    )

    # --- Загрузка модели ---
    tokenizer = load_tokenizer(cfg)
    model = load_model(cfg)

    # --- BERTScore: ленивый кэш для объекта BERTScorer ---
    _bertscore_cache = {}

    def compute_bertscore_f1(text_a: str, text_b: str) -> float:
        """BERTScore F1 с кэшированием scorer."""
        if "scorer" not in _bertscore_cache:
            from bert_score import BERTScorer
            _bertscore_cache["scorer"] = BERTScorer(
                lang="ru", device="cuda",
            )
        scorer = _bertscore_cache["scorer"]
        P, R, F1 = scorer.score([text_b], [text_a])
        return F1[0].item()

    # --- generate_fn: адаптер для iterative_summarizer ---
    # Принимает опциональные previous_summary/edit_instruction и пробрасывает
    # их в generate_summary_from_theta. Для E2/E3/E4/E2-4 они приходят None
    # и не активируют edit-промпт (build_prompt regenerate). В E4-rev они
    # выставляются iterative_summarizer'ом начиная со 2-й итерации, если
    # класс предыдущего реферата попадает в revise_classes.
    def generate_fn(
        document_text, keywords_ranked, theta,
        *, previous_summary=None, edit_instruction=None,
    ):
        summary_text, prompt_tokens = generate_summary_from_theta(
            model=model,
            tokenizer=tokenizer,
            document_text=document_text,
            keywords_ranked=keywords_ranked,
            theta=theta,
            max_seq_len=cfg.model.max_seq_len,
            max_new_tokens=cfg.generation.max_new_tokens,
            min_new_tokens=cfg.generation.min_new_tokens,
            top_p=cfg.generation.top_p,
            top_k=cfg.generation.top_k,
            repetition_penalty=cfg.generation.repetition_penalty,
            do_sample=cfg.generation.do_sample,
            enable_thinking=cfg.model.enable_thinking,
            enforce_length=cfg.generation.enforce_length,
            length_buffer_words=cfg.generation.length_buffer_words,
            tokens_per_word=cfg.generation.tokens_per_word,
            previous_summary=previous_summary,
            edit_instruction=edit_instruction,
        )
        return summary_text, prompt_tokens

    # --- Подключение к БД ---
    db = KGSDatabase(cfg.database.dsn)

    # Определяем version для модели в БД.
    # E2-4 — абляция: итерационный алгоритм без КС. Параллелен E4 и нужен,
    # чтобы измерить, насколько политика теряет рычаги управления, когда у неё
    # нет доступа к θ.k/θ.format. Стартовая θ — baseline (FMT_NONE, k=0),
    # KW=[] — даже если в БД они есть.
    version_map = {
        "E2":     "E2_baseline",
        "E3":     "E3_single",
        "E4":     "E4_iterative",
        "E2-4":   "E2-4_iterative_nokw",
        "E4-rev": "E4-rev_iterative_revise",
    }
    model_version = version_map[mode]
    if mode in ("E3", "E4", "E4-rev") and kw_source == "extracted" and kw_method:
        model_version += f":{kw_method}"

    # Используем ли мы вообще ключевые слова в этом режиме.
    uses_keywords = mode in ("E3", "E4", "E4-rev")
    is_iterative = mode in ("E4", "E2-4", "E4-rev")
    uses_revise = mode == "E4-rev"

    # Парсим спецификацию revise-классов один раз — fail-fast при некорректном
    # значении до загрузки модели/БД.
    revise_classes = parse_revise_classes(args.revise_classes) if uses_revise else None
    if uses_revise:
        if not revise_classes:
            logger.error(
                "Режим E4-rev: --revise-classes='%s' дал пустое множество. "
                "Используйте 'safe', 'all' или явный список вида '2,5,6'.",
                args.revise_classes,
            )
            sys.exit(1)
        logger.info(
            "E4-rev: revise-классы = %s (правка предыдущего черновика "
            "вместо генерации с нуля)",
            sorted(revise_classes),
        )
        # Версия в БД дополняется составом revise-классов, чтобы пилоты
        # с разными --revise-classes хранились отдельно.
        rc_tag = ",".join(str(c) for c in sorted(revise_classes))
        model_version += f":rc[{rc_tag}]"

    model_id = db.get_or_create_model(
        name=cfg.model.name,
        version=model_version,
        parameters={
            "mode": mode,
            "max_seq_len": cfg.model.max_seq_len,
            "t_max": args.t_max if is_iterative else 1,
            "revise_classes": (
                sorted(revise_classes) if revise_classes else None
            ),
            "keywords": {
                "source": kw_source if uses_keywords else None,
                "method": kw_method if uses_keywords else None,
            },
            "generation": {
                "temperature": cfg.generation.temperature,
                "top_p": cfg.generation.top_p,
                "top_k": cfg.generation.top_k,
                "repetition_penalty": cfg.generation.repetition_penalty,
            },
        },
    )

    # --- Обработка публикаций ---
    total = db.count_publications(source=args.source, tag=args.tag)
    if args.n:
        total = min(total, args.n)
    logger.info("Публикаций к обработке: %d", total)

    if total == 0:
        logger.warning("Нет публикаций для обработки.")
        db.close()
        return

    results = []
    processed = 0
    skipped = 0
    global_action = None

    # Статистика для E4
    classes_reached_r = 0
    total_iterations_sum = 0

    pubs_iter = db.iter_publications(source=args.source, tag=args.tag)

    for pub in tqdm(pubs_iter, total=total, desc=f"Генерация ({mode})"):
        if args.n and processed >= args.n:
            break

        pub_id = pub["id"]
        text = db.get_text(pub)

        if not text or len(text.strip()) < 100:
            continue

        # Проверка существующих
        existing = db.get_existing_abstracts(pub_id, model_id)
        if existing:
            if global_action == "skip_all":
                skipped += 1
                continue
            elif global_action != "overwrite_all":
                action = _ask_overwrite(pub_id, len(existing))
                if action == "skip":
                    skipped += 1
                    continue
                elif action == "skip_all":
                    global_action = "skip_all"
                    skipped += 1
                    continue
                elif action == "overwrite_all":
                    global_action = "overwrite_all"
                db.delete_abstracts([a["id"] for a in existing])
            if global_action == "overwrite_all":
                db.delete_abstracts([a["id"] for a in existing])

        # Получаем ключевые слова — только для режимов, которым они нужны.
        # E2 и E2-4 принципиально работают с пустым списком: для E2 — это
        # одиночная baseline-генерация без КС, для E2-4 — абляция, в которой
        # итерационная политика лишена рычагов θ.k/θ.format. Если КС в БД для
        # такого pub_id есть — мы их сознательно игнорируем.
        keywords_ranked = []
        if uses_keywords:
            kw_raw = db.get_keywords_for_prompt(
                pub_id,
                kw_source=kw_source,
                extraction_method=kw_method,
                max_keywords=30,  # берём больше — theta.k ограничит
                min_score=cfg.keywords.min_score,
            )
            keywords_ranked = extract_keyword_strings(kw_raw)

        # --- Генерация по режиму ---
        if mode == "E2":
            theta = get_baseline_theta()
            iter_result = single_pass_generate(
                generate_fn, compute_bertscore_f1,
                text, [], calib_params, theta=theta,
            )
        elif mode == "E3":
            theta = get_initial_theta()
            iter_result = single_pass_generate(
                generate_fn, compute_bertscore_f1,
                text, keywords_ranked, calib_params, theta=theta,
            )
        elif mode == "E4-rev":
            # Итеративный режим с правкой черновика для классов из
            # revise_classes. При revise edit-промпт собирается через
            # build_edit_prompt, иначе — обычный regenerate. Стартовая θ
            # та же, что и в E4: get_initial_theta().
            theta = get_initial_theta()
            iter_result = iterative_generate(
                generate_fn, compute_bertscore_f1,
                text, keywords_ranked, calib_params,
                theta_0=theta, t_max=args.t_max,
                revise_classes=revise_classes,
            )
        elif mode == "E2-4":
            # Абляция E4 без КС: стартуем с baseline-θ (FMT_NONE, k=0) и
            # пробрасываем пустой список КС в iterative_generate. Политика
            # apply_policy не модифицируется намеренно — её попытки расширить
            # k/изменить format будут безрезультатны (build_prompt при
            # FMT_NONE не печатает КС, а keywords_ranked=[] всё равно даёт
            # selected=[]). Это и есть предмет абляции: какие классы цикл
            # способен исправлять без лексического рычага.
            theta = get_baseline_theta()
            iter_result = iterative_generate(
                generate_fn, compute_bertscore_f1,
                text, [], calib_params,
                theta_0=theta, t_max=args.t_max,
            )
        else:  # E4
            theta = get_initial_theta()
            iter_result = iterative_generate(
                generate_fn, compute_bertscore_f1,
                text, keywords_ranked, calib_params,
                theta_0=theta, t_max=args.t_max,
            )

        # ── Единый расширенный payload для всех режимов ──────────
        # Для E2/E3 (1 итерация) мы тоже кладём trajectory/timing/z,
        # чтобы пилот Е2/Е3/Е4 имел одинаковую структуру метрик.
        trajectory_payload = trajectory_to_dict(iter_result)

        # Сохранение в БД
        keywords_config = {
            "mode": mode,
            # keywords_available различает «КС не подавались» (E2/E2-4) и
            # «КС подавались, но политика их не использовала» (E4 при k=0).
            # Без этого флага E4 и E2-4 в JSON неотличимы при пустой первой θ.
            "keywords_available": uses_keywords,
            "revise_classes": (
                sorted(revise_classes) if revise_classes else None
            ),
            "keywords_used": ", ".join(keywords_ranked[:15]) if keywords_ranked else "",
            "trajectory": trajectory_payload,
            "q_inf": iter_result.best_q_inf,
            "diagnostic_class": iter_result.final_diagnostic_class,
            "final_class_code": iter_result.final_class_code,
            "total_iterations": iter_result.total_iterations,
            "reached_target": iter_result.reached_target,
            "stop_reason": iter_result.stop_reason,
            "final_z": iter_result.final_z,
            "best_z": iter_result.best_z,
            "timing": iter_result.timing,
        }
        abs_id = db.save_abstract(
            publication_id=pub_id,
            text=iter_result.best_summary,
            model_id=model_id,
            keywords_config=keywords_config,
        )

        # Статистика для итерационных режимов (E4, E2-4)
        if is_iterative:
            total_iterations_sum += iter_result.total_iterations
            if iter_result.reached_target:
                classes_reached_r += 1

        # ── Авторский реферат + его метрики против документа ──
        # Нужно, чтобы в финальном JSON можно было визуально сравнить
        # машинный вывод с «золотым» и понимать, насколько наш реферат
        # отходит от авторского стиля (ROUGE-L P) и семантики (BERTScore F1).
        author_block = None
        try:
            author_rows = db.db.get_abstracts(pub_id, abstract_type="author")
        except Exception as exc:  # БД-ошибка не должна валить всю генерацию
            logger.warning("pub_id=%d: не удалось получить авторский реферат: %s",
                           pub_id, exc)
            author_rows = []
        if author_rows:
            author_text = author_rows[0].get("text", "") or ""
            if author_text.strip():
                try:
                    a_lex = compute_rougeL(
                        text, author_text, measure="p",
                        lemmatize=calib_params.lemmatize,
                    )
                except Exception as exc:
                    logger.warning("pub_id=%d: ROUGE-L для авторского не посчитан: %s",
                                   pub_id, exc)
                    a_lex = None
                try:
                    a_sem = compute_bertscore_f1(text, author_text)
                except Exception as exc:
                    logger.warning("pub_id=%d: BERTScore для авторского не посчитан: %s",
                                   pub_id, exc)
                    a_sem = None
                author_block = {
                    "text": author_text,
                    "chars": len(author_text),
                    "words": len(author_text.split()),
                    "lex_score": round(a_lex, 4) if a_lex is not None else None,
                    "sem_score": round(a_sem, 4) if a_sem is not None else None,
                }

        # ── Лучший машинный реферат + его метрики ──
        best_rec = iter_result.trajectory[iter_result.best_iteration]
        best_block = {
            "text": iter_result.best_summary,
            "chars": len(iter_result.best_summary),
            "words": len(iter_result.best_summary.split()),
            "lex_score": round(best_rec.lex_score, 4),
            "sem_score": round(best_rec.sem_score, 4),
            "comp_ratio": round(best_rec.comp_ratio, 4),
            "q_inf": round(iter_result.best_q_inf, 4),
            "iteration": iter_result.best_iteration,
        }

        entry = {
            "publication_id": pub_id,
            "abstract_id": abs_id,
            "title": pub.get("title", ""),
            "mode": mode,
            "keywords_available": uses_keywords,
            "document_chars": len(text),
            "document_words": len(text.split()),
            "author_abstract": author_block,
            "best_summary": best_block,
            # Плоские поля для обратной совместимости со старым анализом.
            "generated_summary": iter_result.best_summary,
            "q_inf": round(iter_result.best_q_inf, 4),
            "total_iterations": iter_result.total_iterations,
            "reached_target": iter_result.reached_target,
            "stop_reason": iter_result.stop_reason,
            "best_iteration": iter_result.best_iteration,
            "final_diagnostic_class": iter_result.final_diagnostic_class,
            "final_class_code": iter_result.final_class_code,
            "final_z": {k: round(v, 4) for k, v in iter_result.final_z.items()},
            "best_z": {k: round(v, 4) for k, v in iter_result.best_z.items()},
            "timing": {k: round(v, 3) for k, v in iter_result.timing.items()},
        }
        # Полная траектория — пишем в JSON для итерационных режимов (E4, E2-4).
        # В E2/E3 она дублирует entry и раздувает файл, поэтому опускаем.
        if is_iterative:
            entry["trajectory"] = trajectory_payload["trajectory"]
        results.append(entry)
        processed += 1

        logger.info(
            "pub_id=%d: Q_inf=%.4f, iter=%d/%d, stop=%s, "
            "z_final=(lex=%.2f, sem=%.2f, comp=%.2f), t=%.1fs — %s",
            pub_id, iter_result.best_q_inf,
            iter_result.best_iteration + 1, iter_result.total_iterations,
            iter_result.stop_reason,
            iter_result.final_z.get("lex", float("nan")),
            iter_result.final_z.get("sem", float("nan")),
            iter_result.final_z.get("comp", float("nan")),
            iter_result.timing.get("total_s", 0.0),
            iter_result.best_summary[:120],
        )

    # --- Итоги ---
    logger.info("=== Готово [%s]: обработано %d, пропущено %d ===",
                mode, processed, skipped)

    if processed > 0:
        # Распределение по финальным классам (для всех режимов)
        from collections import Counter
        class_dist = Counter(r["final_class_code"] for r in results)
        logger.info("  Распределение финальных классов:")
        for code, cnt in class_dist.most_common():
            logger.info("    %-22s %d (%.1f%%)",
                        code, cnt, 100 * cnt / processed)

        # Агрегированные тайминги
        total_s = sum(r["timing"].get("total_s", 0.0) for r in results)
        gen_s   = sum(r["timing"].get("generate_s", 0.0) for r in results)
        bs_s    = sum(r["timing"].get("bertscore_s", 0.0) for r in results)
        logger.info(
            "  Тайминги: итого %.1f мин (gen %.1f + bertscore %.1f + прочее %.1f)",
            total_s / 60.0, gen_s / 60.0, bs_s / 60.0,
            (total_s - gen_s - bs_s) / 60.0,
        )
        logger.info("  Среднее время на документ: %.1f с", total_s / processed)

    if is_iterative and processed > 0:
        logger.info(
            "  Доля достигших R*: %d/%d (%.1f%%)",
            classes_reached_r, processed,
            100 * classes_reached_r / processed,
        )
        logger.info(
            "  Среднее T_stop: %.1f",
            total_iterations_sum / processed,
        )

    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        logger.info("Результаты сохранены: %s", args.output)

    db.close()


def main():
    parser = argparse.ArgumentParser(
        description="KGS: batch-генерация рефератов из БД",
    )
    parser.add_argument("--config", required=True, help="Путь к YAML конфигу")
    parser.add_argument("--source", default=None, help="Фильтр по полю source (480, 17k, ...)")
    parser.add_argument("--tag", default=None, help="Фильтр по тегу (ИТ, физика, ...)")
    parser.add_argument("--n", type=int, default=None, help="Максимум публикаций")
    parser.add_argument("--kw-source", default=None,
                        help="Источник КС: author / extracted (override конфига)")
    parser.add_argument("--kw-method", default=None,
                        help="Метод извлечения КС (для --kw-source extracted)")
    parser.add_argument("--no-keywords", action="store_true",
                        help="Генерация без ключевых слов")
    parser.add_argument("--output", default=None,
                        help="Путь для сохранения результатов в JSON")
    parser.add_argument("--set", nargs="*", default=[],
                        help="Override параметров: key=value")
    # --- Новые аргументы для режимов E2/E3/E4 ---
    parser.add_argument("--mode", default="legacy",
                        choices=["legacy", "E2", "E3", "E4", "E2-4", "E4-rev"],
                        help="Режим генерации: legacy, E2 (без КС), "
                             "E3 (однопроходный с КС), E4 (итеративный с КС), "
                             "E2-4 (итеративный без КС — абляция E4), "
                             "E4-rev (E4 + правка черновика для revise-классов)")
    parser.add_argument("--calibration", default=None,
                        help="Путь к файлу калибровки "
                             "(обязателен для E2/E3/E4/E2-4/E4-rev)")
    parser.add_argument("--t-max", type=int, default=5,
                        help="Максимум итераций для E4/E2-4/E4-rev (по умолчанию 5)")
    parser.add_argument("--revise-classes", default="safe",
                        help="Только для E4-rev: множество классов, к которым "
                             "применяется правка черновика. 'safe' = {2,5,6} "
                             "(c2 копирование, c5 длинно, c6 коротко); "
                             "'all' = {2,3,4,5,6}; 'none' = ни один (= E4); "
                             "явный список: '2,5,6'.")
    args = parser.parse_args()

    # ── Маршрутизация по режиму ──────────────────────────────────
    if args.mode in ("E2", "E3", "E4", "E2-4", "E4-rev"):
        return _run_experiment_mode(args)

    # ── legacy-режим (оригинальное поведение) ──────────────────

    # ── Конфигурация ────────────────────────────────────────────
    overrides = parse_overrides(args.set)
    cfg = load_config(args.config, overrides=overrides)

    # CLI-аргументы имеют приоритет над конфигом
    kw_source = args.kw_source or cfg.keywords.source
    kw_method = args.kw_method or cfg.keywords.extraction_method
    use_keywords = not args.no_keywords

    logger.info("=== KGS Batch Generation (legacy) ===")
    logger.info("Модель: %s", cfg.model.name)
    logger.info("Ключевые слова: %s", f"{kw_source}/{kw_method}" if use_keywords else "ВЫКЛ")
    logger.info("Фильтр: source=%s, tag=%s", args.source, args.tag)

    # ── Загрузка модели ─────────────────────────────────────────
    tokenizer = load_tokenizer(cfg)
    model = load_model(cfg)

    # ── Подключение к БД ────────────────────────────────────────
    db = KGSDatabase(cfg.database.dsn)

    # Регистрируем модель в БД
    # version кодирует конфигурацию ключевых слов:
    #   "no_keywords"       — без ключевых слов
    #   "author"            — авторские КС
    #   "extracted:TF-IDF"  — извлечённые методом TF-IDF
    if not use_keywords:
        model_version = "no_keywords"
    elif kw_source == "extracted" and kw_method:
        model_version = f"extracted:{kw_method}"
    else:
        model_version = kw_source  # "author"

    model_id = db.get_or_create_model(
        name=cfg.model.name,
        version=model_version,
        parameters={
            "max_seq_len": cfg.model.max_seq_len,
            "keywords": {
                "source": kw_source if use_keywords else None,
                "method": kw_method if use_keywords else None,
            },
            "generation": {
                "temperature": cfg.generation.temperature,
                "top_p": cfg.generation.top_p,
                "top_k": cfg.generation.top_k,
                "repetition_penalty": cfg.generation.repetition_penalty,
            },
        },
    )

    # ── Подсчёт публикаций ──────────────────────────────────────
    total = db.count_publications(source=args.source, tag=args.tag)
    if args.n:
        total = min(total, args.n)
    logger.info("Публикаций к обработке: %d", total)

    if total == 0:
        logger.warning("Нет публикаций для обработки. Проверьте фильтры.")
        db.close()
        return

    # ── Генерация ───────────────────────────────────────────────
    results = []
    processed = 0
    skipped = 0
    global_action = None  # "overwrite_all" или "skip_all"

    pubs_iter = db.iter_publications(source=args.source, tag=args.tag)

    for pub in tqdm(pubs_iter, total=total, desc="Генерация рефератов"):
        if args.n and processed >= args.n:
            break

        pub_id = pub["id"]
        text = db.get_text(pub)

        if not text or len(text.strip()) < 100:
            logger.debug("Пропуск pub_id=%d: текст слишком короткий", pub_id)
            continue

        # Проверяем существующие рефераты
        existing = db.get_existing_abstracts(pub_id, model_id)
        if existing:
            if global_action == "skip_all":
                skipped += 1
                continue
            elif global_action != "overwrite_all":
                action = _ask_overwrite(pub_id, len(existing))
                if action == "skip":
                    skipped += 1
                    continue
                elif action == "skip_all":
                    global_action = "skip_all"
                    skipped += 1
                    continue
                elif action == "overwrite_all":
                    global_action = "overwrite_all"
                # overwrite / overwrite_all — удаляем старые
                db.delete_abstracts([a["id"] for a in existing])

            if global_action == "overwrite_all":
                db.delete_abstracts([a["id"] for a in existing])

        # Получаем ключевые слова
        keywords = []
        if use_keywords:
            keywords = db.get_keywords_for_prompt(
                pub_id,
                kw_source=kw_source,
                extraction_method=kw_method,
                max_keywords=cfg.keywords.max_keywords,
                min_score=cfg.keywords.min_score,
            )

        # Генерация
        result = generate_summary(
            model, tokenizer, text, keywords, cfg,
            use_keywords=use_keywords,
        )

        # Сохранение в БД
        keywords_config = {
            "source": kw_source if use_keywords else None,
            "method": kw_method if use_keywords else None,
            "keywords_used": result.keywords_used,
            "use_keywords": use_keywords,
        }
        abs_id = db.save_abstract(
            publication_id=pub_id,
            text=result.text,
            model_id=model_id,
            keywords_config=keywords_config,
        )

        # Результат для JSON-вывода
        entry = {
            "publication_id": pub_id,
            "abstract_id": abs_id,
            "title": pub.get("title", ""),
            "generated_summary": result.text,
            "keywords_used": result.keywords_used,
            "prompt_tokens": result.prompt_tokens,
            "generated_length": result.generated_length,
        }
        results.append(entry)
        processed += 1

        logger.info(
            "pub_id=%d (prompt: %d tok, summary: %d сим.): %s",
            pub_id, result.prompt_tokens, result.generated_length,
            result.text[:150],
        )

    # ── Итоги ───────────────────────────────────────────────────
    logger.info("=== Готово: обработано %d, пропущено %d ===", processed, skipped)

    # Сохранение в JSON (опционально)
    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        logger.info("Результаты сохранены: %s", args.output)

    db.close()


if __name__ == "__main__":
    main()
