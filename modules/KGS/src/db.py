"""db.py — запись рефератов KGS в общую БД (строго по DB_DSN) + экспорт траекторий.

Бриф §7: KGS пишет РЕФЕРАТЫ (машинные, с привязкой к модели и конфигурации
терминов) и сведения о прогоне; МЕТРИКИ пишет TSM, не KGS. Финальный r*
(best-so-far) сохраняется в существующую таблицу ``abstracts`` (тип 'machine'),
а θ/Q/причина останова/флаги — в JSONB ``keywords_config``. Полная траектория
итераций экспортируется в JSON-файл (runs/) — портал-агностично, схему БД не
трогаем до появления схемы портала (решение Ф0).

ВАЖНО (как в TSM): НЕ переиспускаем ``data/db.py`` (там соединение сначала
пробует живую удалённую БД). KGS открывает соединение СТРОГО по ``settings.db_dsn``,
переиспользуя лишь СХЕМУ (``models`` / ``abstracts``).
"""

from __future__ import annotations

import json
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb


class AbstractWriter:
    """Тонкий слой записи машинных рефератов в общую БД по фиксированному DSN."""

    def __init__(self, dsn: str):
        if not dsn:
            raise ValueError(
                "DB_DSN не задан — запись реферата невозможна. Передавайте "
                "publication_id только при настроенной БД."
            )
        self.dsn = dsn

    @contextmanager
    def _cursor(self):
        conn = psycopg.connect(self.dsn, row_factory=dict_row)
        try:
            cur = conn.cursor()
            yield cur
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def get_or_create_model(
        self, name: str, version: Optional[str] = None,
        parameters: Optional[dict] = None,
    ) -> int:
        """Upsert в ``models`` (та же конвенция, что data/db.py)."""
        with self._cursor() as cur:
            cur.execute(
                """
                INSERT INTO models (name, version, description, parameters)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (name, version) DO UPDATE SET name = EXCLUDED.name
                RETURNING id
                """,
                (name, version, None, Jsonb(parameters) if parameters else None),
            )
            return cur.fetchone()["id"]

    def add_machine_abstract(
        self, publication_id: int, text: str, model_id: Optional[int],
        keywords_config: Optional[dict] = None, *, aspect: Optional[str] = None,
    ) -> int:
        """Записать машинный реферат (тип 'machine') в ``abstracts``."""
        columns = "publication_id, abstract_type, text, model_id, keywords_config"
        values = "%s, 'machine', %s, %s, %s"
        params = (publication_id, text, model_id,
                  Jsonb(keywords_config) if keywords_config else None)
        if aspect is not None:
            columns += ", aspect"
            values += ", %s"
            params += (aspect,)
        with self._cursor() as cur:
            cur.execute(
                f"INSERT INTO abstracts ({columns}) VALUES ({values}) RETURNING id",
                params,
            )
            return cur.fetchone()["id"]

    def finalize_accounting(self, abstract_id: int, accounting: dict) -> None:
        """TSM needs the committed abstract ID before its persistence call."""
        with self._cursor() as cur:
            cur.execute(
                """UPDATE abstracts SET keywords_config = keywords_config || %s
                   WHERE id = %s AND abstract_type = 'machine'
                     AND keywords_config->>'accounting_stage' = 'before_tsm_persist'""",
                (Jsonb({"accounting": accounting, "accounting_stage": "final"}), abstract_id))
            if cur.rowcount != 1:
                raise RuntimeError(f"Cannot finalize accounting for abstract {abstract_id}")

    def write_best(
        self, publication_id: int, model_name: str, best_summary: str,
        keywords_config: dict, model_version: Optional[str] = None, *,
        aspect: Optional[str] = None,
    ) -> int:
        """Сохранить r* (best-so-far): модель + машинный реферат. Возвращает abstract_id."""
        model_id = self.get_or_create_model(model_name, model_version)
        return self.add_machine_abstract(
            publication_id, best_summary, model_id, keywords_config, aspect=aspect,
        )


def get_writer(dsn: Optional[str]) -> Optional[AbstractWriter]:
    """Вернуть писатель рефератов, если DB_DSN настроен, иначе None."""
    if not dsn:
        return None
    return AbstractWriter(dsn)


def export_trajectory(
    payload: dict, runs_dir: Path, run_id: Optional[str] = None,
) -> Path:
    """Записать полную траекторию H в JSON-файл (бриф §7, §12.4).

    Портал-агностичный формат = ``IterateResponse.model_dump(by_alias=True)``
    (единый источник истины — schemas). Возвращает путь к файлу. Не требует БД.
    """
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    if run_id is None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"{ts}_{uuid.uuid4().hex[:8]}"
    out_path = runs_dir / f"run_{run_id}.json"
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    return out_path
