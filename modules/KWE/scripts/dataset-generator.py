#!/usr/bin/env python3
"""
Dataset Generator for Keyword Extraction Training

Creates a unified JSON dataset from:
- Source texts and abstracts from SQLite database (cyberleninka.db)
- Extracted keywords from KWE results (JSON files)

Matching: JSON doc_id <-> database slug

Output format:
{
    "doc_id": "article-slug",
    "text": "...",
    "target-summary": "...",
    "keywords": [
        {"surface_form": "...", "score": 0.8041},
        ...
    ]
}

Использование:

SQLite режим (по умолчанию):
# Базовый запуск - совмещает JSON из ./results с базой cyberleninka.db
python dataset-generator.py --db ./cyberleninka.db --results-dir ./results -o dataset.json

# С оригинальными авторскими ключевыми словами из БД
python dataset-generator.py --include-original-keywords -o dataset.json

# Ограничить top-K ключевых слов
python dataset-generator.py --top-k 20 -o dataset.json

Файловый режим (legacy):
python dataset-generator.py --source files --texts-dir ../DATA/texts --abstracts-dir ../DATA/abstracts

Логика работы (SQLite mode):

./results/*.json          →  извлечённые КС (doc_id = имя файла)
        ↓ match by slug
cyberleninka.db           →  full_text, abstract, title, keywords
        ↓
    dataset.json          →  объединённый датасет

Формат вывода:

{
"doc_id": "article-slug",
"title": "Название статьи",
"text": "Полный текст...",
"target-summary": "Аннотация...",
"keywords": [
    {"surface_form": "машинное обучение", "score": 0.8523},
    ...
],
"keywords_original": "авторские, ключевые, слова"  // опционально
}
"""

import json
import os
import sqlite3
import argparse
from pathlib import Path
from typing import Optional, List, Dict, Tuple
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DatabaseSource:
    """SQLite database source for articles"""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.conn = None

    def connect(self):
        """Open database connection"""
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database not found: {self.db_path}")
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        logger.info(f"Connected to database: {self.db_path}")

    def close(self):
        """Close database connection"""
        if self.conn:
            self.conn.close()
            self.conn = None

    def get_article_by_slug(self, slug: str) -> Optional[Dict]:
        """
        Get article data by slug.

        Returns:
            Dict with 'text', 'abstract', 'title', 'keywords_original' or None
        """
        if not self.conn:
            self.connect()

        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT slug, title, abstract, keywords, full_text
            FROM articles
            WHERE slug = ?
        """, (slug,))

        row = cursor.fetchone()
        if row:
            return {
                'slug': row['slug'],
                'title': row['title'],
                'abstract': row['abstract'],
                'keywords_original': row['keywords'],
                'text': row['full_text']
            }
        return None

    def get_all_slugs(self) -> List[str]:
        """Get all article slugs from database"""
        if not self.conn:
            self.connect()

        cursor = self.conn.cursor()
        cursor.execute("SELECT slug FROM articles WHERE full_text IS NOT NULL")
        return [row['slug'] for row in cursor.fetchall()]

    def get_stats(self) -> Dict:
        """Get database statistics"""
        if not self.conn:
            self.connect()

        cursor = self.conn.cursor()
        stats = {}

        cursor.execute("SELECT COUNT(*) FROM articles")
        stats['total_articles'] = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM articles WHERE full_text IS NOT NULL")
        stats['with_text'] = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM articles WHERE abstract IS NOT NULL")
        stats['with_abstract'] = cursor.fetchone()[0]

        return stats


def find_keywords_file(doc_id: str, results_dir: Path) -> Optional[Path]:
    """
    Find keywords file for a given doc_id.
    Tries patterns: {doc_id}.json
    """
    path = results_dir / f"{doc_id}.json"
    if path.exists():
        return path
    return None


def extract_keywords_simplified(keywords_data: dict, top_k: Optional[int] = None) -> list:
    """
    Extract simplified keyword list from KWE output.

    Args:
        keywords_data: Full KWE output JSON
        top_k: Limit number of keywords (None = all)

    Returns:
        List of {"surface_form": ..., "score": ...}
    """
    keywords = keywords_data.get('keywords', [])

    simplified = []
    for kw in keywords:
        simplified.append({
            "surface_form": kw.get('surface_form', kw.get('normalized_surface_form', '')),
            "score": round(kw.get('score', 0.0), 4)
        })

    if top_k:
        simplified = simplified[:top_k]

    return simplified


def generate_dataset_from_db(
    db_source: DatabaseSource,
    results_dir: Path,
    output_path: Path,
    top_k_keywords: Optional[int] = None,
    include_original_keywords: bool = False
) -> dict:
    """
    Generate unified dataset by matching JSON results with database.

    Args:
        db_source: Database source instance
        results_dir: Directory with KWE results (JSON files)
        output_path: Output JSON file path
        top_k_keywords: Limit keywords per document
        include_original_keywords: Include original author keywords from DB

    Returns:
        Statistics dict
    """
    stats = {
        "total_json_files": 0,
        "matched_in_db": 0,
        "with_abstract": 0,
        "with_text": 0,
        "complete_records": 0,
        "not_found_in_db": [],
        "empty_text": []
    }

    dataset = []

    # Find all JSON result files
    json_files = sorted(results_dir.glob("*.json"))
    stats["total_json_files"] = len(json_files)

    logger.info(f"Found {len(json_files)} JSON result files in {results_dir}")

    for json_path in json_files:
        doc_id = json_path.stem  # filename without extension (this is the slug)

        # Read keywords from JSON
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                kw_data = json.load(f)
            keywords = extract_keywords_simplified(kw_data, top_k_keywords)
        except Exception as e:
            logger.warning(f"Could not read keywords {json_path}: {e}")
            continue

        # Find article in database by slug
        article = db_source.get_article_by_slug(doc_id)

        if not article:
            logger.debug(f"Article not found in DB: {doc_id}")
            stats["not_found_in_db"].append(doc_id)
            continue

        stats["matched_in_db"] += 1

        # Check text availability
        text = article.get('text', '')
        if not text or not text.strip():
            stats["empty_text"].append(doc_id)
            continue

        stats["with_text"] += 1

        # Build record
        record = {
            "doc_id": doc_id,
            "title": article.get('title', ''),
            "text": text.strip(),
        }

        # Add abstract if available
        abstract = article.get('abstract', '')
        if abstract and abstract.strip():
            record["target-summary"] = abstract.strip()
            stats["with_abstract"] += 1

        # Add extracted keywords
        if keywords:
            record["keywords"] = keywords

        # Optionally add original author keywords
        if include_original_keywords:
            orig_kw = article.get('keywords_original', '')
            if orig_kw and orig_kw.strip():
                record["keywords_original"] = orig_kw.strip()

        # Track complete records (has text, abstract, and keywords)
        if abstract and keywords:
            stats["complete_records"] += 1

        dataset.append(record)

    # Sort by doc_id for consistency
    dataset.sort(key=lambda x: x["doc_id"])

    # Write output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)

    logger.info(f"Dataset written to {output_path}")

    return stats


def generate_dataset_from_files(
    texts_dir: Path,
    abstracts_dir: Path,
    results_dir: Path,
    output_path: Path,
    top_k_keywords: Optional[int] = None,
    text_pattern: str = "*.txt"
) -> dict:
    """
    Generate unified dataset from source directories (legacy mode).

    Args:
        texts_dir: Directory with source texts
        abstracts_dir: Directory with abstracts/summaries
        results_dir: Directory with KWE results (JSON)
        output_path: Output JSON file path
        top_k_keywords: Limit keywords per document
        text_pattern: Glob pattern for text files

    Returns:
        Statistics dict
    """
    stats = {
        "total_texts": 0,
        "matched_abstracts": 0,
        "matched_keywords": 0,
        "complete_records": 0,
        "skipped": []
    }

    dataset = []

    # Find all text files
    text_files = sorted(texts_dir.glob(text_pattern))
    stats["total_texts"] = len(text_files)

    logger.info(f"Found {len(text_files)} text files in {texts_dir}")

    for text_path in text_files:
        doc_id = text_path.stem

        # Read source text
        try:
            text = read_text_file(text_path)
        except Exception as e:
            logger.warning(f"Could not read {text_path}: {e}")
            stats["skipped"].append({"doc_id": doc_id, "reason": f"text read error: {e}"})
            continue

        # Find and read abstract
        abstract_path = find_abstract_file(doc_id, abstracts_dir)
        abstract = None
        if abstract_path:
            try:
                abstract = read_text_file(abstract_path)
                stats["matched_abstracts"] += 1
            except Exception as e:
                logger.warning(f"Could not read abstract {abstract_path}: {e}")

        # Find and read keywords
        keywords_path = find_keywords_file(doc_id, results_dir)
        keywords = []
        if keywords_path:
            try:
                with open(keywords_path, 'r', encoding='utf-8') as f:
                    kw_data = json.load(f)
                keywords = extract_keywords_simplified(kw_data, top_k_keywords)
                stats["matched_keywords"] += 1
            except Exception as e:
                logger.warning(f"Could not read keywords {keywords_path}: {e}")

        # Build record
        record = {
            "doc_id": doc_id,
            "text": text,
        }

        if abstract:
            record["target-summary"] = abstract

        if keywords:
            record["keywords"] = keywords

        if abstract and keywords:
            stats["complete_records"] += 1

        dataset.append(record)

    # Sort by doc_id
    dataset.sort(key=lambda x: x["doc_id"])

    # Write output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)

    logger.info(f"Dataset written to {output_path}")

    return stats


def find_abstract_file(doc_id: str, abstracts_dir: Path) -> Optional[Path]:
    """Find abstract file for a given doc_id."""
    patterns = [
        f"{doc_id}_abstract.txt",
        f"{doc_id}.txt",
    ]

    for pattern in patterns:
        path = abstracts_dir / pattern
        if path.exists():
            return path

    return None


def read_text_file(path: Path) -> str:
    """Read text file with proper encoding handling."""
    encodings = ['utf-8', 'cp1251', 'latin-1']

    for encoding in encodings:
        try:
            with open(path, 'r', encoding=encoding) as f:
                return f.read().strip()
        except UnicodeDecodeError:
            continue

    raise ValueError(f"Could not read file {path} with any known encoding")


def main():
    parser = argparse.ArgumentParser(
        description="Generate training dataset for keyword extraction"
    )

    # Source mode
    parser.add_argument(
        "--source",
        type=str,
        choices=["files", "sqlite"],
        default="sqlite",
        help="Data source: 'files' (from directories) or 'sqlite' (from database)"
    )

    # SQLite options
    parser.add_argument(
        "--db",
        type=Path,
        default=Path("./cyberleninka.db"),
        help="Path to SQLite database (for sqlite mode)"
    )

    parser.add_argument(
        "--include-original-keywords",
        action="store_true",
        help="Include original author keywords from database"
    )

    # File-based options (legacy)
    parser.add_argument(
        "--texts-dir",
        type=Path,
        default=Path("../DATA/texts"),
        help="Directory with source text files (for files mode)"
    )

    parser.add_argument(
        "--abstracts-dir",
        type=Path,
        default=Path("../DATA/abstracts"),
        help="Directory with abstract/summary files (for files mode)"
    )

    # Common options
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("./results"),
        help="Directory with KWE results (JSON files)"
    )

    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=Path("./dataset.json"),
        help="Output dataset file path"
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Limit keywords per document (default: all)"
    )

    parser.add_argument(
        "--pattern",
        type=str,
        default="*.txt",
        help="Glob pattern for text files (default: *.txt, for files mode)"
    )

    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Verbose output"
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Validate results directory
    if not args.results_dir.exists():
        logger.error(f"Results directory not found: {args.results_dir}")
        return 1

    if args.source == "sqlite":
        # SQLite mode
        if not args.db.exists():
            logger.error(f"Database not found: {args.db}")
            return 1

        db_source = DatabaseSource(args.db)
        db_source.connect()

        # Show DB stats
        db_stats = db_source.get_stats()
        logger.info(f"Database stats: {db_stats}")

        stats = generate_dataset_from_db(
            db_source=db_source,
            results_dir=args.results_dir,
            output_path=args.output,
            top_k_keywords=args.top_k,
            include_original_keywords=args.include_original_keywords
        )

        db_source.close()

        print(f"\nDataset generation complete (SQLite mode)!")
        print(f"  JSON files processed: {stats['total_json_files']}")
        print(f"  Matched in database:  {stats['matched_in_db']}")
        print(f"  With text:            {stats['with_text']}")
        print(f"  With abstract:        {stats['with_abstract']}")
        print(f"  Complete records:     {stats['complete_records']}")

        if stats['not_found_in_db']:
            print(f"  Not found in DB:      {len(stats['not_found_in_db'])}")

    else:
        # Files mode (legacy)
        if not args.texts_dir.exists():
            logger.error(f"Texts directory not found: {args.texts_dir}")
            return 1

        if not args.abstracts_dir.exists():
            logger.warning(f"Abstracts directory not found: {args.abstracts_dir}")

        stats = generate_dataset_from_files(
            texts_dir=args.texts_dir,
            abstracts_dir=args.abstracts_dir,
            results_dir=args.results_dir,
            output_path=args.output,
            top_k_keywords=args.top_k,
            text_pattern=args.pattern
        )

        print(f"\nDataset generation complete (files mode)!")
        print(f"  Total texts:      {stats['total_texts']}")
        print(f"  With abstracts:   {stats['matched_abstracts']}")
        print(f"  With keywords:    {stats['matched_keywords']}")
        print(f"  Complete records: {stats['complete_records']}")

    print(f"\nOutput: {args.output}")

    return 0


if __name__ == "__main__":
    exit(main())
