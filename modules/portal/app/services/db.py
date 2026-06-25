"""Тонкая обёртка над DATA/db.py для портала.

Загружает модуль через importlib.util, чтобы не модифицировать sys.path
и не конфликтовать с другими файлами `db.py` в проекте (например, TSM/db.py).
"""
from __future__ import annotations

import importlib.util
import logging
import os
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_DATA_PATH = Path(os.getenv("DATA_PATH", "/app/data"))

_Database = None
_AVAILABLE = False
_db_instance = None


def _try_load() -> None:
    global _Database, _AVAILABLE
    target = _DATA_PATH / "db.py"
    if not target.exists():
        logger.warning("DATA/db.py не найден по пути %s", target)
        return
    try:
        spec = importlib.util.spec_from_file_location(
            "_autorefer_data_db", str(target),
        )
        if spec is None or spec.loader is None:
            return
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _Database = mod.Database
        _AVAILABLE = True
    except Exception as e:  # noqa: BLE001
        logger.warning("Не удалось загрузить DATA/db.py: %s", e)


_try_load()


def is_available() -> bool:
    return _AVAILABLE


def get_db():
    """Возвращает singleton Database (ленивая инициализация)."""
    global _db_instance
    if not _AVAILABLE:
        raise RuntimeError("DATA/db.py не подключён к порталу")
    if _db_instance is None:
        from app.config import settings
        _db_instance = _Database(settings.db_dsn)
    return _db_instance


# ----- High-level helpers, нужные порталу --------------------------------


def add_publication(title: str, full_text: str, clean_text: str | None = None,
                    tag: str | None = None, source: str | None = None) -> int:
    return get_db().add_publication(
        title=title, full_text=full_text, clean_text=clean_text, tag=tag, source=source,
    )


def add_extracted_keywords(pub_id: int, method: str, keywords: list[tuple[str, float]]) -> int:
    db = get_db()
    method_id = db.add_extraction_method(method)
    db.add_extracted_keywords(pub_id, method_id, keywords)
    return method_id


def add_machine_abstract(
    pub_id: int,
    text: str,
    model_name: str,
    model_version: str | None = None,
    keywords_config: dict | None = None,
) -> int:
    db = get_db()
    model_id = db.add_model(model_name, version=model_version)
    return db.add_abstract(
        pub_id, abstract_type="machine", text=text,
        model_id=model_id, keywords_config=keywords_config,
    )


def add_metric(pub_id: int, abstract_id: int, comparison_type: str,
               metric_name: str, metric_value: float,
               compared_with_abstract_id: int | None = None) -> int:
    return get_db().add_metric(
        pub_id, abstract_id, comparison_type, metric_name, metric_value,
        compared_with_abstract_id=compared_with_abstract_id,
    )


def list_recent_publications(limit: int = 50) -> list[dict]:
    """Последние публикации (по убыванию id)."""
    db = get_db()
    with db.cursor(commit=False) as cur:
        cur.execute(
            """
            SELECT p.id, p.title, p.tag, p.source, p.created_at,
                   (SELECT count(*) FROM abstracts a
                      WHERE a.publication_id = p.id AND a.abstract_type = 'machine') AS machine_count
            FROM publications p
            ORDER BY p.id DESC
            LIMIT %s
            """,
            (limit,),
        )
        return cur.fetchall()


def get_publication(pub_id: int) -> dict | None:
    return get_db().get_publication(pub_id)


def get_abstracts(pub_id: int) -> list[dict]:
    return get_db().get_abstracts(pub_id)


def get_metrics(pub_id: int) -> list[dict]:
    return get_db().get_metrics(pub_id)


def delete_publication(pub_id: int) -> None:
    """Каскадное удаление публикации (БД должна иметь ON DELETE CASCADE
    для связанных таблиц; иначе чистим вручную)."""
    db = get_db()
    with db.cursor() as cur:
        cur.execute("DELETE FROM similarity_metrics WHERE publication_id = %s", (pub_id,))
        cur.execute("DELETE FROM abstracts WHERE publication_id = %s", (pub_id,))
        cur.execute("DELETE FROM publication_keywords WHERE publication_id = %s", (pub_id,))
        cur.execute("DELETE FROM publications WHERE id = %s", (pub_id,))


def delete_all_portal_publications(tag: str = "portal") -> int:
    """Удаление всех публикаций, созданных порталом (tag='portal').

    Возвращает количество удалённых записей.
    """
    db = get_db()
    with db.cursor() as cur:
        cur.execute("SELECT id FROM publications WHERE tag = %s", (tag,))
        ids = [row["id"] for row in cur.fetchall()]
    for pid in ids:
        delete_publication(pid)
    return len(ids)
