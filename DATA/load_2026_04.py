"""
Загрузка датасета DATA/2026-04_PDF/ (полные тексты PDF + метаданные CSV) в PostgreSQL.

Перед первым запуском применить миграцию:
    psql ... -f migrations/2026_04_extend_abstract_types.sql

Использование:
    python3 load_2026_04.py
    python3 load_2026_04.py --dsn "postgresql://user:1234@localhost:5534/articles"
    python3 load_2026_04.py --data-dir /path/to/2026-04_PDF
    python3 load_2026_04.py --limit 50          # для отладки
    python3 load_2026_04.py --reset-progress    # начать заново
"""

import argparse
import csv
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable, Optional

import fitz  # PyMuPDF

from db import Database


SOURCE_LABEL = "rj_2026_04"
DEFAULT_DATA_DIR = Path(__file__).parent / "2026-04_PDF"
PROGRESS_FILE = Path(__file__).parent / "load_2026_04_progress.json"
SKIPPED_LOG = Path(__file__).parent / "load_2026_04_skipped.txt"

# Минимальная длина «нормального» извлечённого PDF-текста.
# Если меньше — считаем PDF сканированным/битым и пропускаем.
MIN_PDF_TEXT_LEN = 200


# ----------------------------------------------------------------------
# Парсинг XML-полей
# ----------------------------------------------------------------------
def _parse_xml_rows(xml_str: Optional[str]) -> list[dict]:
    """В CSV в XML-полях лежит последовательность тегов <row .../> без корня.
    Оборачиваем в <rows> и парсим."""
    if not xml_str:
        return []
    xml_str = xml_str.strip()
    if not xml_str or xml_str.upper() == "NULL":
        return []
    try:
        root = ET.fromstring(f"<rows>{xml_str}</rows>")
    except ET.ParseError:
        return []
    return [dict(el.attrib) for el in root.findall("row")]


def extract_first_grnti(xml_str: Optional[str]) -> Optional[str]:
    rows = _parse_xml_rows(xml_str)
    for r in rows:
        code = r.get("grnti3") or r.get("code2")
        if code:
            return code
    return None


def extract_keywords_from_xml(xml_str: Optional[str]) -> list[str]:
    return [r["kw"].strip() for r in _parse_xml_rows(xml_str)
            if r.get("kw") and r["kw"].strip()]


def split_author_keywords(raw: Optional[str]) -> list[str]:
    if not raw:
        return []
    parts = re.split(r"[;,]\s*|\n+", raw)
    return [p.strip() for p in parts if p.strip()]


def extract_abstracts_from_xml(xml_str: Optional[str]) -> list[str]:
    """Возвращает список текстов рефератов (поле ref_txt) — для abstract_main_xml
    и abstracts_other_xml."""
    return [r["ref_txt"].strip() for r in _parse_xml_rows(xml_str)
            if r.get("ref_txt") and r["ref_txt"].strip()]


# ----------------------------------------------------------------------
# PDF
# ----------------------------------------------------------------------
def build_pdf_index(data_dir: Path) -> dict[str, Path]:
    """Один проход по SID2SUBSCR/, маппинг id_bo -> путь к PDF."""
    root = data_dir / "SID2SUBSCR"
    index: dict[str, Path] = {}
    if not root.is_dir():
        print(f"WARN: каталог {root} не найден", file=sys.stderr)
        return index
    for pdf in root.rglob("*.pdf"):
        index[pdf.stem] = pdf
    return index


_NUL_RE = re.compile(r"\x00")


def strip_nul(s: Optional[str]) -> Optional[str]:
    """PostgreSQL не хранит NUL-байты в TEXT-полях — убираем их."""
    if s is None:
        return None
    return _NUL_RE.sub("", s)


def extract_pdf_text(path: Path) -> str:
    parts: list[str] = []
    with fitz.open(path) as doc:
        for page in doc:
            parts.append(page.get_text("text"))
    return strip_nul("\n".join(parts)).strip()


# ----------------------------------------------------------------------
# Прогресс
# ----------------------------------------------------------------------
def load_progress() -> set[str]:
    if not PROGRESS_FILE.exists():
        return set()
    try:
        return set(json.loads(PROGRESS_FILE.read_text(encoding="utf-8")))
    except Exception:
        return set()


def save_progress(done: set[str]) -> None:
    PROGRESS_FILE.write_text(
        json.dumps(sorted(done), ensure_ascii=False),
        encoding="utf-8",
    )


def log_skipped(id_bo: str, reason: str) -> None:
    with SKIPPED_LOG.open("a", encoding="utf-8") as f:
        f.write(f"{id_bo}\t{reason}\n")


# ----------------------------------------------------------------------
# Чтение CSV
# ----------------------------------------------------------------------
def iter_csv_rows(data_dir: Path) -> Iterable[dict]:
    for csv_path in sorted(data_dir.glob("*.csv")):
        with csv_path.open("r", encoding="cp1251", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                row["_csv_file"] = csv_path.name
                yield row


# ----------------------------------------------------------------------
# Основная загрузка
# ----------------------------------------------------------------------
def process_row(
    db: Database,
    row: dict,
    pdf_index: dict[str, Path],
) -> Optional[str]:
    """Загружает одну публикацию. Возвращает строку с причиной пропуска
    или None при успехе."""
    id_bo = (row.get("id_bo") or "").strip()
    if not id_bo:
        return "no id_bo"

    title = strip_nul((row.get("title") or "")).strip()
    if not title:
        return "no title"

    pdf_path = pdf_index.get(id_bo)
    if pdf_path is None:
        return "no pdf"

    try:
        full_text = extract_pdf_text(pdf_path)
    except Exception as e:
        return f"pdf error: {e}"

    if len(full_text) < MIN_PDF_TEXT_LEN:
        return f"pdf text too short ({len(full_text)} chars)"

    tag = extract_first_grnti(row.get("grnti_xml"))

    pub_id = db.add_publication(
        title=title,
        full_text=full_text,
        tag=tag,
        source=SOURCE_LABEL,
    )

    # --- Рефераты ---
    author_abs = strip_nul((row.get("author_abstract") or "")).strip()
    if author_abs:
        db.add_abstract(pub_id, "author", author_abs)

    for text in extract_abstracts_from_xml(row.get("abstract_main_xml")):
        db.add_abstract(pub_id, "abstract_main_xml", strip_nul(text))

    for text in extract_abstracts_from_xml(row.get("abstracts_other_xml")):
        db.add_abstract(pub_id, "abstracts_other_xml", strip_nul(text))

    # --- Ключевые слова: авторские + присвоенные в РЖ (из XML) ---
    words = split_author_keywords(row.get("author_keywords"))
    words.extend(extract_keywords_from_xml(row.get("keywords_xml")))
    # Дедуп с сохранением порядка
    seen: set[str] = set()
    uniq = []
    for w in words:
        w = strip_nul(w).strip()
        if not w:
            continue
        key = w.lower()
        if key not in seen:
            seen.add(key)
            uniq.append(w)
    if uniq:
        db.add_author_keywords(pub_id, uniq)

    return None


def main():
    parser = argparse.ArgumentParser(description="Загрузка 2026-04_PDF в PostgreSQL")
    parser.add_argument("--dsn", default=None, help="DSN подключения к PostgreSQL")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help="Путь к каталогу 2026-04_PDF")
    parser.add_argument("--limit", type=int, default=None,
                        help="Обработать не более N строк (для отладки)")
    parser.add_argument("--reset-progress", action="store_true",
                        help="Удалить файл прогресса перед запуском")
    args = parser.parse_args()

    if args.reset_progress and PROGRESS_FILE.exists():
        PROGRESS_FILE.unlink()
        print(f"Файл прогресса {PROGRESS_FILE.name} удалён")

    print(f"Сканирую PDF в {args.data_dir / 'SID2SUBSCR'} ...")
    pdf_index = build_pdf_index(args.data_dir)
    print(f"  Найдено PDF: {len(pdf_index)}")

    done = load_progress()
    print(f"  Уже загружено ранее: {len(done)}")

    db = Database(args.dsn) if args.dsn else Database()

    loaded = 0
    skipped = 0
    try:
        for row in iter_csv_rows(args.data_dir):
            id_bo = (row.get("id_bo") or "").strip()
            if not id_bo or id_bo in done:
                continue

            reason = process_row(db, row, pdf_index)
            if reason:
                skipped += 1
                log_skipped(id_bo, reason)
                if skipped % 100 == 0:
                    print(f"  SKIP {id_bo}: {reason} (всего skipped={skipped})")
            else:
                done.add(id_bo)
                loaded += 1
                if loaded % 50 == 0:
                    save_progress(done)
                    print(f"  ... загружено {loaded}, пропущено {skipped}")

            if args.limit and (loaded + skipped) >= args.limit:
                break
    finally:
        save_progress(done)
        db.close()

    print(f"\nГотово: загружено {loaded}, пропущено {skipped}")
    print(f"Прогресс: {PROGRESS_FILE.name}")
    print(f"Пропуски: {SKIPPED_LOG.name}")


if __name__ == "__main__":
    main()
