"""test_ingest.py — разбор и очистка PDF (И0), без записи в БД.

Запуск (WSL, venv .auref):
    ./.auref/bin/python data/tests/test_ingest.py

Синтетические тесты (очистка, дедуп, колонтитулы, заголовок) выполняются всегда.
Тесты на реальных PDF пропускаются, если корпус ``data/2026-04_PDF`` отсутствует.
"""

from __future__ import annotations

import sys
from pathlib import Path

_DATA_DIR = Path(__file__).resolve().parents[1]     # data/
if str(_DATA_DIR) not in sys.path:
    sys.path.insert(0, str(_DATA_DIR))

import ingest  # noqa: E402
from ingest import (clean_document, content_hash, extract_document,  # noqa: E402
                    strip_references)

_CORPUS = _DATA_DIR / "2026-04_PDF" / "SID2SUBSCR"
# PDF с таблицей на стр.3 (проверено вручную) — если есть, тестируем таблицы.
_TABLE_PDF = _CORPUS / "B" / "2026" / "B23381186292.pdf"


# ── Синтетика: очистка ────────────────────────────────────────────────
def test_strip_references_cuts_tail():
    body = "Введение. " + "Основной текст статьи. " * 40
    src = body + "\nСписок литературы\n1. Иванов И. И. Работа. 2020.\n2. Петров."
    out = strip_references(src)
    assert "Список литературы" not in out
    assert "Иванов" not in out
    assert out.startswith("Введение")


def test_strip_references_keeps_midtext_mention():
    # Упоминание в первой половине не должно резать документ.
    src = ("Литература\n" + "рано, это не конец. " * 5
           + "далее большой основной текст. " * 60)
    out = strip_references(src)
    assert len(out) > 0.9 * len(src), "ложное срабатывание в начале документа"


def test_strip_references_english():
    body = "Introduction. " + "Body of the paper. " * 40
    src = body + "\nReferences\n[1] Smith J. Paper. 2019."
    out = strip_references(src)
    assert "References" not in out and "Smith" not in out


def test_clean_document_removes_page_numbers_keeps_tables():
    src = "Текст статьи.\n42\n| A | B |\n|---|---|\n| 1 | 2 |\n\n\n\nещё текст.\n7"
    out = clean_document(src)
    assert "| A | B |" in out and "|---|---|" in out    # таблица сохранена
    lines = [ln for ln in out.splitlines() if ln.strip()]
    assert "42" not in lines and "7" not in lines        # номера страниц сняты


def test_clean_document_service_markers():
    src = "УДК 004.8\nОсновной текст.\nDOI: 10.1234/abc\nЕщё текст."
    out = clean_document(src)
    assert "УДК" not in out and "DOI" not in out
    assert "Основной текст." in out


# ── Синтетика: дедуп ──────────────────────────────────────────────────
def test_content_hash_stable_and_normalizing():
    a = content_hash("Привет   мир")
    b = content_hash("привет мир")             # регистр + пробелы нормализуются
    c = content_hash("Другой текст")
    assert a == b and a != c
    assert len(a) == 40                        # sha1 hex


# ── Синтетика: колонтитулы и заголовок ────────────────────────────────
def test_strip_running_headers():
    header = "Вестник науки № 3 (2026)"
    pages = [f"{header}\nСодержимое страницы {i}.\n{i}" for i in range(1, 7)]
    cleaned = ingest._strip_running_headers(pages)
    joined = "\n".join(cleaned)
    assert header not in joined
    assert "Содержимое страницы 3." in joined   # тело сохранено


def test_guess_title_fallbacks():
    # Мусорный заголовок метаданных, нет layout → первая осмысленная строка.
    t = ingest._guess_title("Microsoft Word - article.doc", None,
                            "Заглавие научной статьи о рефератах\nдалее текст", "a.pdf")
    assert t == "Заглавие научной статьи о рефератах"
    # layout-заголовок (крупный шрифт) приоритетнее строки текста.
    t2 = ingest._guess_title("", "Настоящее заглавие статьи",
                             "УДК 004\nвторостепенная строка", "a.pdf")
    assert t2 == "Настоящее заглавие статьи"
    # Служебная первая строка пропускается.
    t3 = ingest._guess_title("", None, "УДК 621.315\nНормальное заглавие статьи", "a.pdf")
    assert t3 == "Нормальное заглавие статьи"
    # Нет метаданных, layout и текста → имя файла.
    assert ingest._guess_title("", None, "", "myfile.pdf") == "myfile"


# ── Реальные PDF (skip без корпуса) ───────────────────────────────────
def test_real_pdf_extraction():
    if not _CORPUS.is_dir():
        print("SKIP test_real_pdf_extraction: корпус 2026-04_PDF отсутствует")
        return
    pdfs = list(_CORPUS.rglob("*.pdf"))[:1]
    if not pdfs:
        print("SKIP test_real_pdf_extraction: PDF не найдены")
        return
    doc = extract_document(pdfs[0])
    assert doc.n_pages > 0
    assert doc.n_chars > 0
    assert doc.title
    assert content_hash(doc.text)


def test_real_pdf_inline_tables():
    if not _TABLE_PDF.exists():
        print("SKIP test_real_pdf_inline_tables: эталонный PDF с таблицей отсутствует")
        return
    with_tables = extract_document(_TABLE_PDF, with_tables=True)
    assert with_tables.has_tables
    # Markdown-таблица: строка-разделитель заголовка «|---|».
    assert "|---" in with_tables.text
    without = extract_document(_TABLE_PDF, with_tables=False)
    assert not without.has_tables
    # Очистка сохраняет таблицу.
    assert "|---" in clean_document(with_tables.text)


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"PASS  {test.__name__}")
        except Exception as exc:                       # noqa: BLE001
            failed += 1
            print(f"FAIL  {test.__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
