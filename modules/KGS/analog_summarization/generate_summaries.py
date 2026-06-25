#!/usr/bin/env python3
"""
generate_summaries.py — Генерация рефератов аналоговыми моделями (без LLM).

Использует 6 моделей:
  Экстрактивные (sumy):
    - textrank
    - lexrank
  Трансформерные seq2seq (HuggingFace):
    - mt5    (csebuetnlp/mT5_multilingual_XLSum)
    - mbart  (IlyaGusev/mbart_ru_sum_gazeta)
    - rut5   (IlyaGusev/rut5_base_sum_gazeta)
    - t5     (utrobinmv/t5_summary_en_ru_zh_base_2048)

Читает публикации из PostgreSQL (через KGSDatabase), сохраняет результаты
в таблицу abstracts с типом 'machine'. Для каждой модели регистрируется запись
в таблице models с version='extractive' или 'transformer'.

Примеры:
    # Все модели по всем публикациям source='480':
    python analog_summarization/generate_summaries.py --config config.yaml --source 480

    # Только экстрактивные:
    python analog_summarization/generate_summaries.py --config config.yaml \
        --source 480 --models textrank,lexrank

    # Только один трансформер с ограничением:
    python analog_summarization/generate_summaries.py --config config.yaml \
        --source 480 --models mbart --n 50

    python analog_summarization/generate_summaries.py --config config.yaml --source 480 --models mbart,t5
"""

import argparse
import logging
import os
import sys

# Устанавливаем HF_HOME ДО импорта transformers,
# чтобы HuggingFace не лез в ~/.cache/huggingface/
_kgs_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_hf_cache = os.path.join(_kgs_root, ".hf_cache")
os.makedirs(_hf_cache, exist_ok=True)
os.environ.setdefault("HF_HOME", _hf_cache)
os.environ.setdefault("HF_HUB_CACHE", _hf_cache)
os.environ.setdefault("TRANSFORMERS_CACHE", _hf_cache)

# Чтобы можно было импортировать src/* из подпапки analog_summarization
if _kgs_root not in sys.path:
    sys.path.insert(0, _kgs_root)

import warnings

warnings.filterwarnings("ignore")

from tqdm import tqdm

from src.config import load_config, parse_overrides
from src.db_reader import KGSDatabase

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ─── Реестр моделей ──────────────────────────────────────────────────────────

EXTRACTIVE_MODELS = [
    "textrank", 
    "lexrank",
]

# Ключ → HuggingFace ID (он же будет именем в таблице models)
HF_MODEL_IDS = {
    "mt5":   "csebuetnlp/mT5_multilingual_XLSum",
    "mbart": "IlyaGusev/mbart_ru_sum_gazeta",
    "rut5":  "IlyaGusev/rut5_base_sum_gazeta",
    "t5":    "utrobinmv/t5_summary_en_ru_zh_base_2048",
}

ALL_MODELS = EXTRACTIVE_MODELS + list(HF_MODEL_IDS.keys())


def model_db_name(key: str) -> str:
    """Имя модели для записи в таблицу models."""
    if key in HF_MODEL_IDS:
        return HF_MODEL_IDS[key]
    return key  # textrank, lexrank


def model_db_version(key: str) -> str:
    """Версия модели для записи в таблицу models."""
    if key in EXTRACTIVE_MODELS:
        return "extractive"
    return "abstractive"


# ─── NLTK для sumy ───────────────────────────────────────────────────────────

def ensure_nltk_data():
    """Скачивает данные NLTK, нужные для sumy.Tokenizer('russian')."""
    import nltk
    for resource in ("punkt_tab", "punkt"):
        try:
            nltk.data.find(f"tokenizers/{resource}")
        except LookupError:
            logger.info("[nltk] Скачиваю %s ...", resource)
            nltk.download(resource, quiet=True)


# ─── Экстрактивные модели ────────────────────────────────────────────────────

def build_extractive_summarizer(model_key: str):
    """Возвращает callable(text, num_sentences) -> str."""
    from sumy.parsers.plaintext import PlaintextParser
    from sumy.nlp.tokenizers import Tokenizer
    from sumy.nlp.stemmers import Stemmer

    if model_key == "textrank":
        from sumy.summarizers.text_rank import TextRankSummarizer as Summarizer
    elif model_key == "lexrank":
        from sumy.summarizers.lex_rank import LexRankSummarizer as Summarizer
    else:
        raise ValueError(f"Неизвестная экстрактивная модель: {model_key}")

    LANGUAGE = "russian"
    stemmer = Stemmer(LANGUAGE)
    summarizer = Summarizer(stemmer)

    def _summarize(text: str, num_sentences: int) -> str:
        parser = PlaintextParser.from_string(text, Tokenizer(LANGUAGE))
        sents = summarizer(parser.document, num_sentences)
        return " ".join(str(s) for s in sents)

    return _summarize


# ─── Трансформерные модели ───────────────────────────────────────────────────

def load_transformer(model_key: str):
    """Загружает seq2seq модель и токенизатор. Возвращает (tokenizer, model, device)."""
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

    hf_id = HF_MODEL_IDS[model_key]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Загрузка %s (%s) на %s ...", model_key, hf_id, device)

    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(hf_id).to(device)
    model.eval()
    return tokenizer, model, device


def unload_transformer(tokenizer, model, device):
    import torch
    del model
    del tokenizer
    if device == "cuda":
        torch.cuda.empty_cache()


def transformer_gen_kwargs(model_key: str, tokenizer) -> dict:
    """Параметры генерации для конкретной модели."""
    kwargs = {
        "num_beams": 4,
        "no_repeat_ngram_size": 3,
        "early_stopping": True,
        "max_new_tokens": 300,
        "min_new_tokens": 30,
    }
    if tokenizer.pad_token_id is not None:
        kwargs["pad_token_id"] = tokenizer.pad_token_id
    return kwargs


def prepare_text_for_transformer(model_key: str, text: str) -> str:
    """Готовит текст: добавляет префикс для t5, если нужно."""
    if model_key == "t5":
        # utrobinmv/t5_summary_en_ru_zh_base_2048 ожидает префикс задачи
        return "summary to ru: " + text
    return text


def transformer_summarize(
    tokenizer,
    model,
    device,
    model_key: str,
    text: str,
    max_source_tokens: int,
) -> str:
    """Генерирует реферат одной публикации трансформерной моделью."""
    import torch

    src = prepare_text_for_transformer(model_key, text)

    # mBART/T5 имеют служебные токены — оставляем небольшой буфер
    safe_max = max_source_tokens - 4 if max_source_tokens > 16 else max_source_tokens

    inputs = tokenizer(
        src,
        max_length=safe_max,
        truncation=True,
        return_tensors="pt",
    ).to(device)

    gen_kwargs = transformer_gen_kwargs(model_key, tokenizer)

    with torch.no_grad():
        output_ids = model.generate(**inputs, **gen_kwargs)

    summary = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return summary.strip()


# ─── Overwrite / skip dialog ─────────────────────────────────────────────────

def _ask_overwrite(pub_id: int, model_key: str, existing_count: int) -> str:
    """Спрашивает, что делать с уже существующими рефератами."""
    while True:
        answer = input(
            f"\n  [{model_key}] pub_id={pub_id}: уже есть {existing_count} реферат(ов).\n"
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


# ─── Обработка одной модели ──────────────────────────────────────────────────

def process_model(
    db: KGSDatabase,
    model_key: str,
    args,
):
    """Прогоняет одну модель по всем подходящим публикациям."""
    name = model_db_name(model_key)
    version = model_db_version(model_key)

    logger.info("=" * 60)
    logger.info("  МОДЕЛЬ: %s (%s)  [%s]", model_key, name, version)
    logger.info("=" * 60)

    # Регистрируем модель в БД
    parameters = {
        "type": version,
        "max_source_tokens": args.max_source_tokens,
    }
    if version == "extractive":
        parameters["num_sentences"] = args.num_sentences
    else:
        parameters["generation"] = {
            "num_beams": 4,
            "no_repeat_ngram_size": 3,
            # "max_new_tokens": 500,
            # "min_new_tokens": 80,
        }

    model_id = db.get_or_create_model(
        name=name,
        version=version,
        parameters=parameters,
    )

    # Подсчёт публикаций
    total = db.count_publications(source=args.source, tag=args.tag)
    if args.n:
        total = min(total, args.n)

    if total == 0:
        logger.warning("Нет публикаций для обработки. Проверьте фильтры.")
        return

    # Загружаем модель один раз
    summarize_fn = None  # для extractive
    tokenizer = model = device = None  # для transformer

    if version == "extractive":
        ensure_nltk_data()
        summarize_fn = build_extractive_summarizer(model_key)
    else:
        tokenizer, model, device = load_transformer(model_key)

    processed = 0
    skipped = 0
    failed = 0
    global_action = None

    try:
        pubs_iter = db.iter_publications(source=args.source, tag=args.tag)

        for pub in tqdm(pubs_iter, total=total, desc=model_key):
            if args.n and processed >= args.n:
                break

            pub_id = pub["id"]
            text = db.get_text(pub)

            if not text or len(text.strip()) < 100:
                logger.debug("Пропуск pub_id=%d: текст слишком короткий", pub_id)
                continue

            # Проверка существующих рефератов
            existing = db.get_existing_abstracts(pub_id, model_id)
            if existing:
                if global_action == "skip_all":
                    skipped += 1
                    continue
                if global_action != "overwrite_all":
                    action = _ask_overwrite(pub_id, model_key, len(existing))
                    if action == "skip":
                        skipped += 1
                        continue
                    if action == "skip_all":
                        global_action = "skip_all"
                        skipped += 1
                        continue
                    if action == "overwrite_all":
                        global_action = "overwrite_all"
                db.delete_abstracts([a["id"] for a in existing])

            # Генерация
            try:
                if version == "extractive":
                    summary_text = summarize_fn(text, args.num_sentences)
                else:
                    summary_text = transformer_summarize(
                        tokenizer, model, device, model_key,
                        text, args.max_source_tokens,
                    )
            except Exception as e:
                logger.error("[%s] pub_id=%d: ошибка генерации: %s",
                             model_key, pub_id, e)
                failed += 1
                continue

            if not summary_text:
                logger.warning("[%s] pub_id=%d: пустой результат", model_key, pub_id)
                failed += 1
                continue

            # Сохранение в БД
            keywords_config = {
                "type": version,
                "model_key": model_key,
            }
            if version == "extractive":
                keywords_config["num_sentences"] = args.num_sentences
            db.save_abstract(
                publication_id=pub_id,
                text=summary_text,
                model_id=model_id,
                keywords_config=keywords_config,
            )

            processed += 1
            logger.info("[%s] pub_id=%d (%d сим.): %s",
                        model_key, pub_id, len(summary_text), summary_text[:120])

    finally:
        if version == "transformer" and model is not None:
            unload_transformer(tokenizer, model, device)
            logger.info("Модель %s выгружена из памяти.", model_key)

    logger.info(
        "[%s] Готово: обработано=%d, пропущено=%d, ошибок=%d",
        model_key, processed, skipped, failed,
    )


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="KGS analog: генерация рефератов аналоговыми моделями",
    )
    parser.add_argument("--config", required=True, help="Путь к YAML конфигу (для DSN БД)")
    parser.add_argument("--source", default=None, help="Фильтр по полю source (480, 17k, ...)")
    parser.add_argument("--tag", default=None, help="Фильтр по тегу (ИТ, физика, ...)")
    parser.add_argument("--n", type=int, default=None, help="Максимум публикаций на каждую модель")
    parser.add_argument("--models", default="all",
                        help=f"Список моделей через запятую. По умолчанию: all. "
                             f"Допустимые: {','.join(ALL_MODELS)}")
    parser.add_argument("--max-source-tokens", type=int, default=1024,
                        help="Макс. длина исходного текста для трансформеров (default 1024)")
    parser.add_argument("--num-sentences", type=int, default=7,
                        help="Кол-во предложений для экстрактивных моделей (default 7)")
    parser.add_argument("--set", nargs="*", default=[],
                        help="Override параметров конфига: key=value")
    args = parser.parse_args()

    # ── Конфигурация (нужна только для DSN БД) ──
    overrides = parse_overrides(args.set)
    cfg = load_config(args.config, overrides=overrides)

    # ── Список моделей ──
    if args.models == "all":
        models_to_run = list(ALL_MODELS)
    else:
        models_to_run = [m.strip().lower() for m in args.models.split(",") if m.strip()]
        for m in models_to_run:
            if m not in ALL_MODELS:
                logger.error("Неизвестная модель '%s'. Допустимые: %s", m, ALL_MODELS)
                sys.exit(1)

    logger.info("=== KGS analog summarization ===")
    logger.info("Модели: %s", models_to_run)
    logger.info("Фильтр: source=%s, tag=%s, n=%s", args.source, args.tag, args.n)

    db = KGSDatabase(cfg.database.dsn)
    try:
        for model_key in models_to_run:
            process_model(db, model_key, args)
    finally:
        db.close()

    logger.info("=== Все модели обработаны ===")


if __name__ == "__main__":
    main()
