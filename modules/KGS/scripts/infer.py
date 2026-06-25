#!/usr/bin/env python3
"""
infer.py — Одиночный инференс: генерация реферата для одного текста.

Текст можно передать через файл, stdin или по publication_id из БД.
Результат выводится на stdout и/или в файл. В БД не сохраняется.

Примеры:
    # Текст из файла + ключевые слова через запятую:
    python infer.py --config config.yaml --file article.txt \
        --keywords "нейросеть, NLP, токенизация"

    # Текст из БД по ID (ключевые слова берутся из БД):
    python infer.py --config config.yaml --pub-id 42

    # Без ключевых слов:
    python infer.py --config config.yaml --file article.txt --no-keywords

    # Результат в файл:
    python infer.py --config config.yaml --file article.txt --output result.txt

    # Текст из stdin:
    cat article.txt | python infer.py --config config.yaml --keywords "ИИ, ML"
"""

import argparse
import logging
import os
import sys

# Устанавливаем HF_HOME ДО импорта transformers,
# чтобы HuggingFace не лез в ~/.cache/huggingface/
_hf_cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".hf_cache")
os.makedirs(_hf_cache, exist_ok=True)
os.environ.setdefault("HF_HOME", _hf_cache)
os.environ.setdefault("HF_HUB_CACHE", _hf_cache)
os.environ.setdefault("TRANSFORMERS_CACHE", _hf_cache)

from src.config import load_config, parse_overrides
from src.model_loader import load_model, load_tokenizer
from src.summarizer import generate_summary

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _parse_keywords_string(kw_string: str) -> list[dict]:
    """Парсит строку ключевых слов в формат для summarizer.

    Поддерживает:
        "слово1, слово2, слово3"                    → без весов
        "слово1 (0.85), слово2 (0.62)"              → с весами
    """
    if not kw_string or not kw_string.strip():
        return []

    keywords = []
    for part in kw_string.split(","):
        part = part.strip()
        if not part:
            continue

        # Пробуем извлечь вес: "слово (0.85)"
        if "(" in part and part.endswith(")"):
            word = part[: part.rindex("(")].strip()
            try:
                weight = float(part[part.rindex("(") + 1 : -1])
                keywords.append({"word": word, "weight": weight})
                continue
            except ValueError:
                pass

        keywords.append({"word": part, "weight": None})

    return keywords


def main():
    parser = argparse.ArgumentParser(
        description="KGS: одиночный инференс (без записи в БД)",
    )
    parser.add_argument("--config", required=True, help="Путь к YAML конфигу")

    # Источник текста (взаимоисключающие)
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument("--file", help="Путь к файлу с текстом статьи")
    source_group.add_argument("--pub-id", type=int,
                              help="ID публикации в БД")

    # Ключевые слова
    parser.add_argument("--keywords", default=None,
                        help='Ключевые слова через запятую: "слово1, слово2"')
    parser.add_argument("--no-keywords", action="store_true",
                        help="Генерация без ключевых слов")

    parser.add_argument("--output", default=None,
                        help="Файл для сохранения реферата")
    parser.add_argument("--set", nargs="*", default=[],
                        help="Override параметров: key=value")
    args = parser.parse_args()

    # ── Конфигурация ────────────────────────────────────────────
    overrides = parse_overrides(args.set)
    cfg = load_config(args.config, overrides=overrides)

    use_keywords = not args.no_keywords

    # ── Получение текста и ключевых слов ────────────────────────
    text = None
    keywords = []

    if args.pub_id is not None:
        # Текст и ключевые слова из БД
        from src.db_reader import KGSDatabase
        db = KGSDatabase(cfg.database.dsn)

        pub = db.get_publication(args.pub_id)
        if not pub:
            logger.error("Публикация с id=%d не найдена", args.pub_id)
            sys.exit(1)

        text = db.get_text(pub)
        logger.info("Публикация: id=%d, title=%s", pub["id"], pub.get("title", "")[:80])

        if use_keywords and not args.keywords:
            keywords = db.get_keywords_for_prompt(
                args.pub_id,
                kw_source=cfg.keywords.source,
                extraction_method=cfg.keywords.extraction_method,
                max_keywords=cfg.keywords.max_keywords,
                min_score=cfg.keywords.min_score,
            )
        db.close()

    elif args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            text = f.read()
    else:
        # stdin
        if sys.stdin.isatty():
            logger.error("Укажите --file, --pub-id или передайте текст через stdin")
            sys.exit(1)
        text = sys.stdin.read()

    if not text or len(text.strip()) < 100:
        logger.error("Текст слишком короткий (< 100 символов)")
        sys.exit(1)

    # CLI-ключевые слова (приоритет над БД)
    if args.keywords:
        keywords = _parse_keywords_string(args.keywords)

    # ── Загрузка модели ─────────────────────────────────────────
    tokenizer = load_tokenizer(cfg)
    model = load_model(cfg)

    # ── Генерация ───────────────────────────────────────────────
    logger.info("Генерация реферата (keywords=%s)...", "ON" if use_keywords else "OFF")

    result = generate_summary(
        model, tokenizer, text, keywords, cfg,
        use_keywords=use_keywords,
    )

    # ── Вывод ───────────────────────────────────────────────────
    output_lines = [
        f"=== Реферат ({result.generated_length} сим., prompt: {result.prompt_tokens} tok) ===",
        "",
        result.text,
        "",
    ]
    if result.keywords_used:
        output_lines.append(f"--- Ключевые слова: {result.keywords_used}")

    output_text = "\n".join(output_lines)
    print(output_text)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(result.text)
        logger.info("Реферат сохранён: %s", args.output)


if __name__ == "__main__":
    main()
