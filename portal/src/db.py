"""db.py — доступ портала к общей БД (бриф §8) + слой прогонов portal_runs.

Общий слой ``data/db.py`` находится поиском каталога ``data/`` вверх по дереву
(паттерн KWE) и переиспользуется НАПРЯМУЮ — портал добавляет только таблицу
своих прогонов. ВАЖНО (решение Gate Ф0): DSN — СТРОГО из настроек (``DB_DSN``);
авторежим ``Database()`` (remote-first до живой исследовательской БД) порталом
не используется.

Схема прогонов — ``data/migrations/2026_07_portal_runs.sql`` (единственный
источник DDL); ``ensure_schema()`` применяет её идемпотентно на старте.
"""

from __future__ import annotations

import functools
import logging
import sys
from pathlib import Path
from typing import Any, Optional

import psycopg
from psycopg.types.json import Jsonb

logger = logging.getLogger("portal.db")


def _find_data_dir() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "data"
        if (candidate / "db.py").exists():
            return candidate
    raise ImportError(
        "Каталог data/ с db.py не найден вверх по дереву от " + str(here))


_DATA_DIR = _find_data_dir()
if str(_DATA_DIR) not in sys.path:
    sys.path.insert(0, str(_DATA_DIR))

from db import Database  # noqa: E402

# DDL прогонов портала — применяются по порядку (создание таблицы → расширения).
PORTAL_MIGRATIONS = [
    _DATA_DIR / "migrations" / "2026_07_portal_runs.sql",
    _DATA_DIR / "migrations" / "2026_07_portal_study.sql",
]

_RUN_COLUMNS = ("id, kind, parent_id, status, publication_id, config, result, "
                "progress, error, created_at, started_at, finished_at")

# Обрыв соединения: сервер закрыл простаивающее соединение, перезапустился или
# пропала сеть. Отличается от ошибок данных (те повторять бессмысленно).
_CONNECTION_ERRORS = (psycopg.OperationalError, psycopg.InterfaceError)


def _resilient(method):
    """Повторить операцию один раз на свежем соединении при обрыве прежнего.

    Фоновая задача исследования живёт часами и держит одно соединение psycopg;
    postgres успевает закрыть его по таймауту (или сервер перезапускают). Без
    повтора первый же запрос после обрыва ронял всю задачу. Каждый метод ниже —
    один самодостаточный запрос, поэтому повтор безопасен; при обрыве прежняя
    транзакция гарантированно не зафиксирована.
    """
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except _CONNECTION_ERRORS as exc:
            logger.warning("Соединение с БД потеряно (%s) — переподключаюсь и "
                           "повторяю %s", type(exc).__name__, method.__name__)
            self.reset_connection()
            return method(self, *args, **kwargs)
    return wrapper


class PortalDB(Database):
    """Общий слой data/db.py + CRUD прогонов портала. Только строгий DSN.

    Все операции защищены от обрыва соединения (`_resilient`) — иначе длинные
    исследования падали бы целиком из-за одного разорванного соединения.
    """

    def __init__(self, dsn: str):
        if not dsn:
            raise RuntimeError(
                "DB_DSN не задан — работа портала с БД невозможна "
                "(решение Gate: строгий DSN, без remote-first).")
        super().__init__(dsn)

    # ── Служебное ────────────────────────────────────────────────────────
    def reset_connection(self) -> None:
        """Закрыть испорченное соединение; следующий доступ откроет новое."""
        try:
            if self._conn is not None and not self._conn.closed:
                self._conn.close()
        except Exception:                              # noqa: BLE001
            pass                                        # соединение уже мертво
        self._conn = None

    @_resilient
    def ping(self) -> None:
        with self.cursor(commit=False) as cur:
            cur.execute("SELECT 1")

    def ensure_schema(self) -> None:
        """Идемпотентно применить DDL прогонов портала (все миграции по порядку).

        Отдельное autocommit-соединение: файлы содержат собственные BEGIN/COMMIT
        (стиль data/migrations), внутри обычной транзакции они дали бы вложенный
        BEGIN. Все миграции идемпотентны (IF NOT EXISTS / DROP IF EXISTS).
        """
        with psycopg.connect(self.dsn, autocommit=True) as conn:
            for path in PORTAL_MIGRATIONS:
                conn.execute(path.read_text(encoding="utf-8"))

    @_resilient
    def mark_interrupted(self) -> int:
        """Пометить повисшие после перезапуска задачи (pending/running)."""
        with self.cursor() as cur:
            cur.execute(
                """
                UPDATE portal_runs SET status = 'interrupted',
                       finished_at = CURRENT_TIMESTAMP
                WHERE status IN ('pending', 'running')
                RETURNING id
                """)
            return len(cur.fetchall())

    # ── CRUD прогонов ────────────────────────────────────────────────────
    @_resilient
    def create_run(
        self,
        kind: str,
        config: dict,
        publication_id: Optional[int] = None,
        parent_id: Optional[int] = None,
    ) -> int:
        with self.cursor() as cur:
            cur.execute(
                """
                INSERT INTO portal_runs (kind, parent_id, publication_id, config)
                VALUES (%s, %s, %s, %s)
                RETURNING id
                """,
                (kind, parent_id, publication_id, Jsonb(config)),
            )
            return cur.fetchone()["id"]

    @_resilient
    def start_run(self, run_id: int) -> None:
        with self.cursor() as cur:
            cur.execute(
                """
                UPDATE portal_runs
                SET status = 'running', started_at = CURRENT_TIMESTAMP
                WHERE id = %s
                """,
                (run_id,),
            )

    @_resilient
    def update_progress(self, run_id: int, progress: dict) -> None:
        with self.cursor() as cur:
            cur.execute(
                "UPDATE portal_runs SET progress = %s WHERE id = %s",
                (Jsonb(progress), run_id),
            )

    @_resilient
    def set_run_publication(self, run_id: int, publication_id: int) -> None:
        """Привязать публикацию, созданную уже внутри прогона (новый текст)."""
        with self.cursor() as cur:
            cur.execute(
                "UPDATE portal_runs SET publication_id = %s WHERE id = %s",
                (publication_id, run_id),
            )

    @_resilient
    def finish_run(self, run_id: int, result: dict) -> None:
        with self.cursor() as cur:
            cur.execute(
                """
                UPDATE portal_runs
                SET status = 'done', result = %s, finished_at = CURRENT_TIMESTAMP
                WHERE id = %s
                """,
                (Jsonb(result), run_id),
            )

    @_resilient
    def set_result(self, run_id: int, result: dict) -> None:
        """Записать result, НЕ трогая статус (для отменённых экспериментов:
        частичный итог сохраняется, статус остаётся cancelled)."""
        with self.cursor() as cur:
            cur.execute(
                "UPDATE portal_runs SET result = %s WHERE id = %s",
                (Jsonb(result), run_id),
            )

    @_resilient
    def fail_run(self, run_id: int, error: str,
                 result: Optional[dict] = None) -> None:
        with self.cursor() as cur:
            cur.execute(
                """
                UPDATE portal_runs
                SET status = 'error', error = %s, result = coalesce(%s, result),
                    finished_at = CURRENT_TIMESTAMP
                WHERE id = %s
                """,
                (error, Jsonb(result) if result is not None else None, run_id),
            )

    @_resilient
    def cancel_run(self, run_id: int) -> bool:
        """Мягкая отмена: только для незавершённых; True — статус изменён.

        Исполнитель проверяет статус на границе документа/итерации и
        останавливается, увидев cancelled.
        """
        with self.cursor() as cur:
            cur.execute(
                """
                UPDATE portal_runs
                SET status = 'cancelled', finished_at = CURRENT_TIMESTAMP
                WHERE id = %s AND status IN ('pending', 'running')
                RETURNING id
                """,
                (run_id,),
            )
            return cur.fetchone() is not None

    @_resilient
    def get_run(self, run_id: int) -> Optional[dict]:
        with self.cursor(commit=False) as cur:
            cur.execute(
                f"SELECT {_RUN_COLUMNS} FROM portal_runs WHERE id = %s",
                (run_id,),
            )
            return cur.fetchone()

    @_resilient
    def get_run_status(self, run_id: int) -> Optional[str]:
        """Лёгкая проверка статуса (для мягкой отмены в цикле исполнителя)."""
        with self.cursor(commit=False) as cur:
            cur.execute("SELECT status FROM portal_runs WHERE id = %s", (run_id,))
            row = cur.fetchone()
            return row["status"] if row else None

    @_resilient
    def list_runs(
        self,
        kind: Optional[str] = None,
        status: Optional[str] = None,
        parent_id: Optional[int] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[int, list[dict]]:
        """Список прогонов (новые сверху) + общее число под фильтром."""
        conditions, params = [], []  # type: ignore[var-annotated]
        if kind is not None:
            conditions.append("kind = %s")
            params.append(kind)
        if status is not None:
            conditions.append("status = %s")
            params.append(status)
        if parent_id is not None:
            conditions.append("parent_id = %s")
            params.append(parent_id)
        where = ("WHERE " + " AND ".join(conditions)) if conditions else ""

        with self.cursor(commit=False) as cur:
            cur.execute(f"SELECT count(*) AS cnt FROM portal_runs {where}", params)
            total = cur.fetchone()["cnt"]
            cur.execute(
                f"""
                SELECT {_RUN_COLUMNS} FROM portal_runs {where}
                ORDER BY id DESC LIMIT %s OFFSET %s
                """,
                params + [limit, offset],
            )
            return total, cur.fetchall()

    # ── Операции общего слоя data/db.py — с той же защитой от обрыва ──────
    # Переопределяем не логику, а только устойчивость: тела остаются в data/db.py
    # (единственный источник схемы), портал лишь оборачивает их повтором.
    get_publication = _resilient(Database.get_publication)
    add_publication = _resilient(Database.add_publication)
    add_extraction_method = _resilient(Database.add_extraction_method)
    add_extracted_keywords = _resilient(Database.add_extracted_keywords)
    list_publications = _resilient(Database.list_publications)
    count_publications_filtered = _resilient(Database.count_publications_filtered)
    get_keywords = _resilient(Database.get_keywords)
    get_abstracts = _resilient(Database.get_abstracts)
    get_metrics = _resilient(Database.get_metrics)


def run_row_to_info(row: dict) -> dict:
    """Строка portal_runs → словарь по форме schemas.RunInfo."""
    def _ts(value: Any) -> Optional[str]:
        return value.isoformat() if value is not None else None

    return {
        "run_id": row["id"],
        "kind": row["kind"],
        "status": row["status"],
        "parent_id": row["parent_id"],
        "publication_id": row["publication_id"],
        "config": row["config"],
        "result": row["result"],
        "progress": row["progress"],
        "error": row["error"],
        "created_at": _ts(row["created_at"]),
        "started_at": _ts(row["started_at"]),
        "finished_at": _ts(row["finished_at"]),
    }
