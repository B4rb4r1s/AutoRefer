"""ingest.py — извлечение и очистка текста PDF для загрузки в корпус.

Лёгкий путь (без GROBID/OCR): текстовый слой PDF извлекается PyMuPDF (fitz),
таблицы вставляются на свои места **разметкой Markdown** (родной
``Table.to_markdown()``) — так они сохраняются прямо в тексте и пригодны для
KWE (термины) и KGS (реферат). Сканы и битые PDF отбраковываются по минимальной
длине (без распознавания). Модуль — часть слоя ``data/`` (рядом с ``db.py`` и
``preprocessing.py``); используется и порталом (фоновая загрузка), и из CLI.

Функции чистые (парсинг/очистка) и **не пишут в БД** — запись выполняет
вызывающий слой через ``db.add_publication``.

Основное:
    extract_document(src, with_tables=True) -> ParsedDoc   # PDF → текст + метаданные
    clean_document(text) -> str                            # очистка (ссылки, колонтитулы)
    content_hash(text) -> str                              # дедупликация
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import fitz  # PyMuPDF

try:
    from preprocessing import TextCleaner            # слой data/ на sys.path
except ImportError:  # pragma: no cover - подстраховка при нестандартном импорте
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from preprocessing import TextCleaner

# Короче — считаем PDF сканом/битым (как в load_2026_04.py). Без OCR в v1.
MIN_TEXT_LEN = 200

# Одиночные суррогаты (\ud800–\udfff) PyMuPDF извлекает из PDF со сложными
# шрифтами (греческие/математические/физические символы): их НЕЛЬЗЯ ни
# закодировать в UTF-8, ни хранить в PostgreSQL. Заменяем на U+FFFD (�) —
# storable и видимый маркер проблемного места. C0-контролы (кроме \t\n\r) —
# убираем. См. content_hash / запись в БД.
_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_REPLACEMENT = "�"


@dataclass
class ParsedDoc:
    """Результат разбора одного PDF (без записи в БД)."""
    text: str                       # извлечённый текст с инлайн-таблицами (Markdown)
    title: str
    n_pages: int
    n_chars: int
    has_tables: bool
    is_scanned: bool                # текст короче MIN_TEXT_LEN — вероятно, скан
    problem_chars: int = 0          # число нераспознанных символов (�) — маркер артефактов
    source_path: Optional[str] = None
    warnings: list = field(default_factory=list)


# ────────────────────────────────────────────────────────────────────────
# Извлечение текста
# ────────────────────────────────────────────────────────────────────────

def _sanitize(s: Optional[str]) -> str:
    """Сделать текст пригодным для UTF-8 и PostgreSQL.

    Одиночные суррогаты → U+FFFD (иначе `.encode('utf-8')` и запись в БД падают);
    прочие управляющие C0-символы (кроме \\t \\n \\r) — убираем. Возвращает
    очищенную строку; счётчик проблемных символов считает вызывающий по числу
    U+FFFD (``str.count``).
    """
    if not s:
        return ""
    s = _SURROGATE_RE.sub(_REPLACEMENT, s)
    return _CTRL_RE.sub("", s)


def _open(src: Union[str, Path, bytes, bytearray]) -> fitz.Document:
    if isinstance(src, (bytes, bytearray)):
        return fitz.open(stream=bytes(src), filetype="pdf")
    return fitz.open(str(src))


def _page_text(page: "fitz.Page", with_tables: bool) -> tuple[str, bool]:
    """Текст страницы в порядке чтения; при with_tables таблицы → Markdown.

    Без таблиц (или если их нет) — штатный ``get_text('text')`` (сам учитывает
    колонки). На страницах с таблицами страница режется на горизонтальные
    полосы: текст НАД таблицей (клип — тоже с колоночным порядком) → Markdown
    таблицы → текст ПОД ней. Так таблица встаёт на своё место, а порядок чтения
    в двухколоночной вёрстке не ломается.
    """
    if not with_tables:
        return page.get_text("text"), False

    try:
        tables = list(page.find_tables().tables)
    except Exception:                                  # noqa: BLE001
        return page.get_text("text"), False
    if not tables:
        return page.get_text("text"), False

    tbl_items: list[tuple["fitz.Rect", str]] = []
    for tbl in tables:
        try:
            md = tbl.to_markdown().strip()
        except Exception:                              # noqa: BLE001
            continue
        if md:
            tbl_items.append((fitz.Rect(tbl.bbox), md))
    if not tbl_items:                                  # таблицы не разметились
        return page.get_text("text"), False

    tbl_items.sort(key=lambda it: it[0].y0)
    width, height = page.rect.width, page.rect.height
    parts: list[str] = []
    prev_y = 0.0
    for rect, md in tbl_items:
        if rect.y0 - prev_y > 1:                        # полоса текста над таблицей
            above = page.get_text("text", clip=fitz.Rect(0, prev_y, width, rect.y0))
            if above.strip():
                parts.append(above.strip())
        parts.append(md)
        prev_y = max(prev_y, rect.y1)
    if height - prev_y > 1:                             # текст под последней таблицей
        below = page.get_text("text", clip=fitz.Rect(0, prev_y, width, height))
        if below.strip():
            parts.append(below.strip())

    return "\n".join(parts), True


def _strip_running_headers(pages: list[str]) -> list[str]:
    """Убрать повторяющиеся колонтитулы (первая/последняя строка страниц).

    Кандидаты — короткие крайние строки; удаляются, если встречаются как
    крайние минимум на 40 % страниц (и не реже 3). Номера страниц (каждый
    уникален) сюда не попадают — их снимает clean_document.
    """
    if len(pages) < 3:
        return pages

    per_page = [[ln.strip() for ln in p.splitlines()] for p in pages]
    freq: Counter = Counter()
    for lines in per_page:
        nonempty = [ln for ln in lines if ln]
        if not nonempty:
            continue
        for edge in {nonempty[0], nonempty[-1]}:
            if 0 < len(edge) <= 90:
                freq[edge] += 1

    threshold = max(3, int(0.4 * len(pages)))
    headers = {ln for ln, c in freq.items() if c >= threshold}
    if not headers:
        return pages
    return ["\n".join(ln for ln in lines if ln not in headers) for lines in per_page]


# Служебные префиксы строк, не являющихся заголовком.
_SERVICE_TITLE_RE = re.compile(r"(?i)^(УДК|ББК|ГРНТИ|DOI|e-?ISSN|ISSN|ORCID|EDN)\b")
# Начало раздела: «3.», «2)» и т.п.
_SECTION_RE = re.compile(r"^\s*\d+\s*[.)]\s")


def _is_bad_title_line(line: str) -> bool:
    """Строка непохожа на заголовок статьи (служебная, раздел, «мусор»)."""
    s = line.strip()
    if not (8 <= len(s) <= 300):
        return True
    if _SERVICE_TITLE_RE.match(s) or _SECTION_RE.match(s):
        return True
    letters = sum(ch.isalpha() for ch in s)
    return letters < 0.5 * len(s)          # преимущественно цифры/пунктуация


def _title_from_layout(doc: "fitz.Document") -> Optional[str]:
    """Заголовок как текст крупнейшего шрифта на первой странице.

    В научных статьях заглавие обычно набрано самым крупным кеглем. Берём
    спаны максимального размера в порядке чтения; отбрасываем служебные строки.
    """
    if doc.page_count == 0:
        return None
    try:
        data = doc[0].get_text("dict")
    except Exception:                                  # noqa: BLE001
        return None

    spans = []
    for block in data.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                txt = span.get("text", "").strip()
                if txt:
                    spans.append((round(span.get("size", 0), 1),
                                  span["bbox"][1], span["bbox"][0], txt))
    if not spans:
        return None

    max_size = max(s[0] for s in spans)
    big = [s for s in spans if s[0] >= max_size - 0.5]
    big.sort(key=lambda s: (round(s[1], 1), s[2]))     # порядок чтения
    candidate = re.sub(r"\s+", " ", " ".join(s[3] for s in big)).strip()
    return None if _is_bad_title_line(candidate) else candidate[:300]


def _guess_title(meta_title: Optional[str], layout_title: Optional[str],
                 text: str, filename: Optional[str]) -> str:
    """Заголовок: метаданные PDF → крупнейший шрифт → первая осмысленная строка."""
    t = (meta_title or "").strip()
    low = t.lower()
    meta_bad = (
        len(t) < 5
        or low.endswith((".pdf", ".doc", ".docx"))
        or low.startswith("microsoft word") or low.startswith("untitled")
    )
    if not meta_bad and not _is_bad_title_line(t):
        return t[:300]
    if layout_title:
        return layout_title
    for line in text.splitlines():
        if not _is_bad_title_line(line):
            return line.strip()[:300]
    stem = Path(filename).stem if filename else ""
    return (stem or "Без названия")[:300]


def extract_document(
    src: Union[str, Path, bytes, bytearray],
    *,
    with_tables: bool = True,
    filename: Optional[str] = None,
) -> ParsedDoc:
    """Разобрать один PDF → :class:`ParsedDoc` (без записи в БД).

    ``src`` — путь или байты (загрузка через браузер). ``filename`` — имя для
    эвристики заголовка/логов при передаче байтами.
    """
    warnings: list[str] = []
    path_str = None if isinstance(src, (bytes, bytearray)) else str(src)
    if filename is None and path_str is not None:
        filename = Path(path_str).name

    doc = _open(src)
    try:
        page_texts: list[str] = []
        any_table = False
        for page in doc:
            text, had_table = _page_text(page, with_tables)
            any_table = any_table or had_table
            page_texts.append(text)
        meta_title = (doc.metadata or {}).get("title")
        layout_title = _title_from_layout(doc)
        n_pages = doc.page_count
    finally:
        doc.close()

    page_texts = _strip_running_headers(page_texts)
    raw = _sanitize("\n".join(page_texts)).strip()

    title = _guess_title(meta_title, layout_title, raw, filename)
    is_scanned = len(raw) < MIN_TEXT_LEN
    if is_scanned:
        warnings.append(f"текст короче {MIN_TEXT_LEN} символов — возможно скан")
    problem_chars = raw.count(_REPLACEMENT)
    if problem_chars:
        warnings.append(f"нераспознанных символов: {problem_chars} "
                        "(сложные шрифты — проверьте текст перед записью)")

    return ParsedDoc(
        text=raw,
        title=title,
        n_pages=n_pages,
        n_chars=len(raw),
        has_tables=any_table,
        is_scanned=is_scanned,
        problem_chars=problem_chars,
        source_path=path_str,
        warnings=warnings,
    )


# ────────────────────────────────────────────────────────────────────────
# Очистка
# ────────────────────────────────────────────────────────────────────────

# Заголовки раздела литературы (русские + английские), строкой целиком.
_REF_HEADINGS = [
    r"список\s+использованны?х\s+источников",
    r"список\s+литературы",
    r"список\s+источников",
    r"библиографический\s+список",
    r"библиография",
    r"references",
    r"reference\s+list",
    r"bibliography",
    r"литература",            # одиночное — только в хвосте документа (см. ниже)
]
_REF_RE = re.compile(
    r"(?im)^[ \t]*(?:%s)[ \t.:]*$" % "|".join(_REF_HEADINGS))

_PAGENUM_RE = re.compile(r"(?m)^[ \t]*\d{1,4}[ \t]*$")


def strip_references(text: str) -> str:
    """Отрезать хвост от заголовка списка литературы (если он в конце текста).

    Берётся ПОСЛЕДНЕЕ совпадение, начинающееся не ранее середины документа
    (защита от ложного срабатывания на упоминании в теле). Если подходящего
    заголовка нет — текст не меняется.
    """
    if not text:
        return text
    matches = list(_REF_RE.finditer(text))
    if not matches:
        return text
    half = len(text) * 0.5
    tail = [m for m in matches if m.start() >= half]
    if not tail:
        return text
    return text[: tail[-1].start()].rstrip()


# Перенос слова по дефису на конце строки (soft-wrap): буква + дефис/мягкий
# перенос + \n + СТРОЧНАЯ буква → склейка без дефиса. Верстальный перенос
# снимается; редкий компаундный дефис на конце строки — приемлемая потеря.
_DEHYPHEN_RE = re.compile(r"([А-Яа-яЁёA-Za-z])[-­]\n[ \t]*([а-яёa-z])")
# Ограничители склейки — знаки конца предложения / ввода списка. Скобки и
# кавычки НЕ включаем: они закрываются в середине предложения (напр.
# «SI (500 мкм) с учётом …»), иначе перенос после них не сольётся.
_SENT_END = ".!?:…"
_STARTS_LOWER = re.compile(r"[а-яёa-z]")


def _dehyphenate(text: str) -> str:
    return _DEHYPHEN_RE.sub(r"\1\2", text)


def _should_join(prev: str, cur: str) -> bool:
    """Строку ``cur`` присоединить к ``prev`` пробелом (продолжение предложения)?

    Только для прозаических строк: prev не кончается знаком конца предложения,
    cur начинается со строчной буквы. Блоки markdown-таблиц (`|…`) не трогаем.
    """
    p, c = prev.strip(), cur.strip()
    if not p or not c:
        return False
    if p[0] == "|" or c[0] == "|":
        return False
    if p[-1] in _SENT_END:
        return False
    return bool(_STARTS_LOWER.match(c))


def _reflow(text: str) -> str:
    """Слить одиночные переводы строк внутри предложения в пробел.

    Абзацы (пустые строки) и таблицы сохраняются — см. ``_should_join``.
    """
    out: list[str] = []
    for line in text.split("\n"):
        line = line.rstrip()
        if out and _should_join(out[-1], line):
            out[-1] = out[-1].rstrip() + " " + line.lstrip()
        else:
            out.append(line)
    return "\n".join(out)


def clean_document(text: str, *, remove_references: bool = True) -> str:
    """Очистить извлечённый текст: переносы, колонтитулы, ссылки, базовая чистка.

    Порядок: номера страниц → снятие переносов по дефису → мягкий реформат
    (построчную разбивку PDF сливаем в связный текст, абзацы и таблицы храним) →
    (опц.) отрезать список литературы → ``TextCleaner`` (BOM, УДК/DOI/ISSN,
    схлопывание пробелов). Инлайн-таблицы (Markdown) сохраняются.
    """
    if not text:
        return ""
    text = _PAGENUM_RE.sub("", text)
    text = _dehyphenate(text)
    text = _reflow(text)
    if remove_references:
        text = strip_references(text)
    return TextCleaner().clean(text)


# ────────────────────────────────────────────────────────────────────────
# Дедупликация
# ────────────────────────────────────────────────────────────────────────

def content_hash(text: str) -> str:
    """Стабильный хэш содержимого (нормализованные пробелы, регистр) для дедупа.

    ``errors='ignore'`` — страховка: даже если в текст просочился одиночный
    суррогат (в обход ``_sanitize``), хэш не упадёт (см. краш на сервере).
    """
    norm = re.sub(r"\s+", " ", text or "").strip().lower()
    return hashlib.sha1(norm.encode("utf-8", "ignore")).hexdigest()


# ────────────────────────────────────────────────────────────────────────
# CLI (только разбор — в БД НЕ пишет)
# ────────────────────────────────────────────────────────────────────────

def _iter_pdfs(path: Path):
    if path.is_dir():
        yield from sorted(path.rglob("*.pdf"))
    elif path.suffix.lower() == ".pdf":
        yield path


def main() -> int:
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="Разбор PDF (текст + инлайн-таблицы + очистка). В БД не пишет.")
    parser.add_argument("path", type=Path, help="PDF-файл или каталог с PDF")
    parser.add_argument("--no-tables", action="store_true",
                        help="не извлекать таблицы (быстрее)")
    parser.add_argument("--no-clean", action="store_true",
                        help="показать сырой текст без очистки")
    parser.add_argument("--out", type=Path, default=None,
                        help="каталог для сохранения .txt (иначе только сводка)")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    pdfs = list(_iter_pdfs(args.path))
    if args.limit:
        pdfs = pdfs[: args.limit]
    if not pdfs:
        print("PDF не найдены")
        return 1

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)

    summary = []
    for pdf in pdfs:
        try:
            doc = extract_document(pdf, with_tables=not args.no_tables)
        except Exception as exc:                       # noqa: BLE001
            print(f"SKIP {pdf.name}: {exc}")
            continue
        text = doc.text if args.no_clean else clean_document(doc.text)
        summary.append({
            "file": pdf.name, "title": doc.title, "pages": doc.n_pages,
            "chars": len(text), "tables": doc.has_tables,
            "scanned": doc.is_scanned, "hash": content_hash(text)[:12],
        })
        print(f"{'СКАН ' if doc.is_scanned else '     '}"
              f"{doc.n_pages:>3}с {len(text):>7}симв "
              f"{'таб ' if doc.has_tables else '    '} {doc.title[:70]}")
        if args.out:
            (args.out / (pdf.stem + ".txt")).write_text(text, encoding="utf-8")

    if args.out:
        (args.out / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nРазобрано: {len(summary)} из {len(pdfs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
