"""ingest.py — оркестрация загрузки PDF в корпус (фаза И1).

Двухфазный поток (решение согласовано): **предпросмотр → подтверждение**.

- ``preview_batch`` — разобрать все PDF партии (лёгкий модуль ``data/ingest.py``:
  текстовый слой + инлайн-таблицы Markdown + очистка), сложить извлечённый текст
  в стейджинг на диск, а метаданные (заголовок, число символов, таблицы/скан,
  дубль) — в манифест (``portal_runs.result``). В БД корпус НЕ пишется.
- ``commit_batch`` — по выбору оператора (с правкой заголовков/source/tag)
  прочитать стейджинг и записать выбранные документы в ``publications``
  (дедуп по content_hash), создав ``ingest_item`` на каждый.

Сам разбор — в ``data/ingest.py`` (слой данных); здесь только оркестрация,
стейджинг и запись в БД. Порядок разбора идёт в фоне со статусом в БД.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

# Импорт .db кладёт каталог data/ на sys.path (поиск вверх по дереву), после
# чего доступен лёгкий модуль разбора data/ingest.py.
from . import db as _db_bootstrap  # noqa: F401
import ingest as pdf                                   # data/ingest.py

logger = logging.getLogger("portal.ingest")


class IngestCancelled(Exception):
    """Партия отменена оператором во время предпросмотра."""


def batch_dir(staging_root: Path, run_id: int) -> Path:
    return Path(staging_root) / f"batch_{run_id}"


def read_item_text(run_id: int, idx: int, manifest: list, staging_root: Path):
    """Полный ОЧИЩЕННЫЙ текст одного документа партии из стейджинга (для правки).

    Возвращает ``None``, если документа нет в манифесте или стейджинг утерян.
    Очистка — та же, что при коммите (переносы, реформат, ссылки); оператор
    видит и правит именно то, что ляжет в ``clean_text``.
    """
    entry = next((e for e in manifest if e.get("idx") == idx), None)
    if entry is None or not entry.get("staged"):
        return None
    path = batch_dir(staging_root, run_id) / entry["staged"]
    if not path.exists():
        return None
    return pdf.clean_document(path.read_text(encoding="utf-8"))


# ────────────────────────────────────────────────────────────────────────
# Предпросмотр: разбор → стейджинг → манифест (без записи в корпус)
# ────────────────────────────────────────────────────────────────────────

def preview_batch(
    db,
    run_id: int,
    sources: list[tuple[str, str]],          # [(путь_к_pdf, имя_файла)]
    staging_root: Path,
    *,
    with_tables: bool = True,
) -> None:
    """Разобрать партию PDF, сложить текст в стейджинг, манифест — в run.result."""
    db.start_run(run_id)
    out_dir = batch_dir(staging_root, run_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    total = len(sources)
    manifest: list[dict] = []
    seen_hashes: set[str] = set()

    for index, (path, filename) in enumerate(sources):
        if db.get_run_status(run_id) == "cancelled":
            logger.info("Загрузка %d отменена на файле %d/%d", run_id, index, total)
            _cleanup_raw(out_dir)
            return

        entry = {"idx": index, "filename": filename, "staged": None}
        try:
            doc = pdf.extract_document(path, with_tables=with_tables,
                                       filename=filename)
        except Exception as exc:                        # noqa: BLE001
            entry.update(error=f"{type(exc).__name__}: {exc}", ok=False)
            manifest.append(entry)
            _progress(db, run_id, total, index + 1)
            continue

        clean = pdf.clean_document(doc.text)
        digest = pdf.content_hash(doc.text)
        staged = out_dir / f"{index}.txt"
        staged.write_text(doc.text, encoding="utf-8")   # сырой извлечённый текст

        entry.update(
            ok=True,
            title=doc.title,
            n_pages=doc.n_pages,
            n_chars=len(clean),
            has_tables=doc.has_tables,
            is_scanned=doc.is_scanned,
            problem_chars=doc.problem_chars,
            hash=digest,
            dup_in_batch=digest in seen_hashes,
            preview=clean[:400],
            staged=staged.name,
        )
        seen_hashes.add(digest)
        manifest.append(entry)
        _progress(db, run_id, total, index + 1)

    # Дедуп по БД — одним запросом на всю партию.
    hashes = [e["hash"] for e in manifest if e.get("ok")]
    present = db.hashes_present(hashes) if hashes else set()
    for e in manifest:
        e["dup_in_db"] = bool(e.get("ok")) and e.get("hash") in present

    _cleanup_raw(out_dir)                                # исходные .pdf больше не нужны
    ok = sum(1 for e in manifest if e.get("ok"))
    db.finish_run(run_id, {
        "phase": "previewed", "total": total, "parsed": ok,
        "failed": total - ok, "with_tables": with_tables,
        "manifest": manifest,
    })
    logger.info("Загрузка %d: предпросмотр готов — разобрано %d/%d", run_id, ok, total)


def _progress(db, run_id, total, done) -> None:
    db.update_progress(run_id, {"phase": "parsing", "total": total, "parsed": done})


def _cleanup_raw(out_dir: Path) -> None:
    """Удалить исходные .pdf из стейджинга (текст .txt остаётся до коммита)."""
    raw = out_dir / "raw"
    if raw.is_dir():
        for f in raw.glob("*"):
            try:
                f.unlink()
            except OSError:
                pass
        try:
            raw.rmdir()
        except OSError:
            pass


# ────────────────────────────────────────────────────────────────────────
# Подтверждение: стейджинг → publications (+ ingest_item на документ)
# ────────────────────────────────────────────────────────────────────────

def commit_batch(
    db,
    run_id: int,
    *,
    source: str,
    tag: Optional[str],
    selection: dict[int, dict],              # idx -> {include: bool, title: str|None}
    staging_root: Path,
) -> dict:
    """Записать выбранные документы партии в корпус. Возвращает сводку.

    Дубли (``dup_in_db``/``dup_in_batch``) и не выбранные оператором документы
    пропускаются. На каждый записанный/пропущенный документ — ``ingest_item``.
    Идемпотентно: повторный коммит пропустит уже записанные (по content_hash).
    """
    run = db.get_run(run_id)
    if run is None or run["kind"] != "ingest":
        raise ValueError(f"партия загрузки {run_id} не найдена")
    manifest = (run.get("result") or {}).get("manifest") or []
    out_dir = batch_dir(staging_root, run_id)

    committed = skipped = failed = 0
    committed_ids: list[int] = []
    batch_hashes: set[str] = set()

    for entry in manifest:
        idx = entry["idx"]
        sel = selection.get(idx, {})
        include = sel.get("include", not (entry.get("dup_in_db")
                                          or entry.get("dup_in_batch")))
        if not entry.get("ok") or not include:
            skipped += 1
            continue

        digest = entry.get("hash")
        # Свежая проверка дубля (на случай параллельной/повторной загрузки).
        if digest in batch_hashes or (digest and db.hashes_present([digest])):
            skipped += 1
            _add_item(db, run_id, entry, source, tag, status="skipped",
                      note="дубль")
            continue

        staged = out_dir / (entry.get("staged") or f"{idx}.txt")
        if not staged.exists():
            failed += 1
            _add_item(db, run_id, entry, source, tag, status="error",
                      note="стейджинг утерян (перезапуск портала?)")
            continue

        raw_text = staged.read_text(encoding="utf-8")
        # Правленый оператором текст (полный предпросмотр) → clean_text как есть;
        # иначе — штатная очистка. full_text всегда сырой (провенанс), hash — по
        # сырому (дедуп стабилен независимо от правок).
        edited = sel.get("text")
        clean_text = edited if edited is not None else pdf.clean_document(raw_text)
        title = (sel.get("title") or entry.get("title") or entry["filename"]).strip()
        try:
            pub_id = db.add_ingested_publication(
                title=title, full_text=raw_text, clean_text=clean_text,
                source=source, tag=tag, content_hash=digest)
        except Exception as exc:                        # noqa: BLE001
            failed += 1
            _add_item(db, run_id, entry, source, tag, status="error",
                      note=f"{type(exc).__name__}: {exc}")
            continue

        committed += 1
        committed_ids.append(pub_id)
        batch_hashes.add(digest)
        _add_item(db, run_id, entry, source, tag, status="done",
                  publication_id=pub_id)

    summary = {"committed": committed, "skipped": skipped, "failed": failed,
               "publication_ids": committed_ids, "source": source, "tag": tag}
    db.set_result(run_id, {**(run.get("result") or {}), "commit": summary})
    if committed:                                       # стейджинг больше не нужен
        _cleanup_batch(out_dir)
    logger.info("Загрузка %d: записано %d, пропущено %d, ошибок %d",
                run_id, committed, skipped, failed)
    return summary


def _add_item(db, parent_id, entry, source, tag, *, status, publication_id=None,
              note=None) -> None:
    config = {"filename": entry.get("filename"), "title": entry.get("title"),
              "source": source, "tag": tag, "hash": entry.get("hash")}
    item_id = db.create_run("ingest_item", config,
                            publication_id=publication_id, parent_id=parent_id)
    result = {"n_chars": entry.get("n_chars"), "has_tables": entry.get("has_tables"),
              "is_scanned": entry.get("is_scanned"), "note": note}
    if status == "done":
        db.finish_run(item_id, result)
    elif status == "error":
        db.fail_run(item_id, note or "ошибка", result=result)
    else:                                               # skipped
        db.start_run(item_id)
        db.cancel_run(item_id)
        db.set_result(item_id, result)


def _cleanup_batch(out_dir: Path) -> None:
    if out_dir.is_dir():
        for f in out_dir.glob("*"):
            try:
                f.unlink()
            except OSError:
                pass
        try:
            out_dir.rmdir()
        except OSError:
            pass
