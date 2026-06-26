"""
db_reader.py — Обёртка над data/db.py для нужд KGS.

Читает публикации и ключевые слова, записывает сгенерированные рефераты.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Optional

# Ищем каталог data вверх по дереву — устойчиво к раскладкам (локальная
# modules/KGS/... + корень repo/data; контейнерная flat /app + /app/data).
_here = Path(__file__).resolve()
_data_dir = next(
    (str(p / "data") for p in _here.parents if (p / "data" / "db.py").exists()),
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "data")),
)
if _data_dir not in sys.path:
    sys.path.insert(0, _data_dir)

try:
    from db import Database
except ImportError:
    raise ImportError(
        f"Не удалось импортировать Database из {_data_dir}/db.py. "
        "Убедитесь, что файл существует и psycopg установлен."
    )

logger = logging.getLogger(__name__)


class KGSDatabase:
    """Обёртка над Database для задач KGS."""

    def __init__(self, dsn: str):
        self.db = Database(dsn)

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------------
    # Чтение публикаций
    # ------------------------------------------------------------------
    def iter_publications(
        self,
        source: Optional[str] = None,
        tag: Optional[str] = None,
    ):
        """Итератор публикаций с фильтрацией.

        Yields dict: id, title, full_text, clean_text, tag, source
        """
        yield from self.db.iter_publications_filtered(source=source, tag=tag)

    def count_publications(
        self,
        source: Optional[str] = None,
        tag: Optional[str] = None,
    ) -> int:
        return self.db.count_publications_filtered(source=source, tag=tag)

    def get_publication(self, publication_id: int) -> Optional[dict]:
        return self.db.get_publication(publication_id)

    def get_text(self, pub: dict) -> str:
        """Возвращает clean_text если есть, иначе full_text."""
        return pub.get("clean_text") or pub.get("full_text", "")

    # ------------------------------------------------------------------
    # Ключевые слова
    # ------------------------------------------------------------------
    def get_keywords_for_prompt(
        self,
        publication_id: int,
        kw_source: str = "author",
        extraction_method: Optional[str] = None,
        max_keywords: int = 20,
        min_score: float = 0.0,
    ) -> list[dict]:
        """Возвращает ключевые слова в формате, совместимом с prompt.py.

        Returns list of {"word": str, "weight": float | None}
        """
        all_kw = self.db.get_keywords(publication_id, source=kw_source)

        # Фильтр по методу извлечения (для extracted)
        if kw_source == "extracted" and extraction_method:
            all_kw = [kw for kw in all_kw if kw.get("method") == extraction_method]

        # Фильтр по минимальному весу
        if min_score > 0:
            all_kw = [
                kw for kw in all_kw
                if kw.get("weight") is not None and kw["weight"] >= min_score
            ]

        # Сортировка по весу (убывание), авторские (weight=None) идут первыми
        all_kw.sort(
            key=lambda x: x.get("weight") if x.get("weight") is not None else 999,
            reverse=True,
        )

        return all_kw[:max_keywords]

    # ------------------------------------------------------------------
    # Модели и рефераты
    # ------------------------------------------------------------------
    def get_or_create_model(
        self,
        name: str,
        version: Optional[str] = None,
        description: Optional[str] = None,
        parameters: Optional[dict] = None,
    ) -> int:
        return self.db.add_model(
            name=name,
            version=version,
            description=description,
            parameters=parameters,
        )

    def get_existing_abstracts(
        self,
        publication_id: int,
        model_id: int,
    ) -> list[dict]:
        """Возвращает машинные рефераты для данной публикации и модели."""
        abstracts = self.db.get_abstracts(publication_id, abstract_type="machine")
        return [a for a in abstracts if a.get("model_id") == model_id]

    def save_abstract(
        self,
        publication_id: int,
        text: str,
        model_id: int,
        keywords_config: Optional[dict] = None,
    ) -> int:
        return self.db.add_abstract(
            publication_id=publication_id,
            abstract_type="machine",
            text=text,
            model_id=model_id,
            keywords_config=keywords_config,
        )

    def delete_abstracts(self, abstract_ids: list[int]):
        """Удаляет рефераты по ID."""
        with self.db.cursor() as cur:
            for abs_id in abstract_ids:
                cur.execute("DELETE FROM abstracts WHERE id = %s", (abs_id,))

    # ------------------------------------------------------------------
    # Extraction methods (для выбора в CLI)
    # ------------------------------------------------------------------
    def list_extraction_methods(self) -> list[dict]:
        """Возвращает список всех методов извлечения ключевых слов."""
        with self.db.cursor(commit=False) as cur:
            cur.execute("SELECT id, name, description FROM extraction_methods ORDER BY id")
            return cur.fetchall()
