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

    # ── Обзор и уборка данных (страница «Данные») ────────────────────────
    # ВАЖНО: ограничения удаления зашиты в САМ SQL (`source = 'portal'`,
    # `abstract_type = 'machine'`), а не только в слое API. Исследовательский
    # корпус и авторские рефераты недостижимы для удаления через портал даже
    # при ошибке вызывающего кода.

    @_resilient
    def overview(self) -> dict:
        """Счётчики по таблицам общей БД (для страницы «Данные»)."""
        def grouped(sql: str) -> dict:
            cur.execute(sql)
            return {(r["key"] if r["key"] is not None else "—"): r["cnt"]
                    for r in cur.fetchall()}

        with self.cursor(commit=False) as cur:
            runs = {}
            cur.execute("SELECT kind, status, count(*) AS cnt FROM portal_runs "
                        "GROUP BY kind, status ORDER BY kind, status")
            for row in cur.fetchall():
                runs.setdefault(row["kind"], {})[row["status"]] = row["cnt"]
            return {
                "runs": runs,
                "publications": grouped(
                    "SELECT source AS key, count(*) AS cnt FROM publications "
                    "GROUP BY source ORDER BY source"),
                "abstracts": grouped(
                    "SELECT abstract_type AS key, count(*) AS cnt FROM abstracts "
                    "GROUP BY abstract_type ORDER BY abstract_type"),
                "metrics": grouped(
                    "SELECT comparison_type AS key, count(*) AS cnt "
                    "FROM similarity_metrics GROUP BY comparison_type"),
                "keywords": grouped(
                    "SELECT source AS key, count(*) AS cnt FROM publication_keywords "
                    "GROUP BY source"),
            }

    @_resilient
    def collect_run_tree(self, run_ids: list[int]) -> list[dict]:
        """Выбранные прогоны ВМЕСТЕ с потомками (study → experiment → item).

        Удаление каскадное (parent_id ON DELETE CASCADE), поэтому предпросмотр
        обязан показывать полное дерево — иначе оператор не увидит, что снесёт
        сотни элементов, выбрав одно исследование.
        """
        if not run_ids:
            return []
        with self.cursor(commit=False) as cur:
            cur.execute(
                """
                WITH RECURSIVE tree AS (
                    SELECT id, kind, status, parent_id, result
                    FROM portal_runs WHERE id = ANY(%s)
                  UNION ALL
                    SELECT r.id, r.kind, r.status, r.parent_id, r.result
                    FROM portal_runs r JOIN tree t ON r.parent_id = t.id
                )
                SELECT id, kind, status, result FROM tree
                """,
                (run_ids,),
            )
            return cur.fetchall()

    @_resilient
    def count_machine_abstracts(self, abstract_ids: list[int]) -> tuple[int, int]:
        """Сколько МАШИННЫХ рефератов и их метрик заденет удаление."""
        if not abstract_ids:
            return 0, 0
        with self.cursor(commit=False) as cur:
            cur.execute(
                "SELECT count(*) AS cnt FROM abstracts "
                "WHERE id = ANY(%s) AND abstract_type = 'machine'",
                (abstract_ids,))
            abstracts = cur.fetchone()["cnt"]
            cur.execute(
                """
                SELECT count(*) AS cnt FROM similarity_metrics
                WHERE abstract_id IN (SELECT id FROM abstracts
                                      WHERE id = ANY(%s) AND abstract_type = 'machine')
                   OR compared_with_abstract_id IN (SELECT id FROM abstracts
                                      WHERE id = ANY(%s) AND abstract_type = 'machine')
                """,
                (abstract_ids, abstract_ids))
            metrics = cur.fetchone()["cnt"]
        return abstracts, metrics

    @_resilient
    def delete_runs(self, run_ids: list[int]) -> int:
        """Удалить прогоны (потомки уходят каскадом). Данные КГС/ТСМ не трогаем."""
        if not run_ids:
            return 0
        with self.cursor() as cur:
            cur.execute("DELETE FROM portal_runs WHERE id = ANY(%s) RETURNING id",
                        (run_ids,))
            return len(cur.fetchall())

    @_resilient
    def delete_machine_abstracts(self, abstract_ids: list[int]) -> int:
        """Удалить ТОЛЬКО машинные рефераты; метрики уходят каскадом.

        Условие `abstract_type = 'machine'` — в SQL: авторские рефераты (эталон
        калибровки и исследования) удалить через портал невозможно.
        """
        if not abstract_ids:
            return 0
        with self.cursor() as cur:
            cur.execute(
                "DELETE FROM abstracts WHERE id = ANY(%s) "
                "AND abstract_type = 'machine' RETURNING id",
                (abstract_ids,))
            return len(cur.fetchall())

    @_resilient
    def count_portal_publications(self, publication_ids: list[int]) -> dict:
        """Предпросмотр удаления публикаций портала: что именно уйдёт каскадом."""
        if not publication_ids:
            return {"publications": 0, "abstracts": 0, "metrics": 0, "keywords": 0,
                    "protected": 0}
        with self.cursor(commit=False) as cur:
            cur.execute(
                "SELECT count(*) AS cnt FROM publications "
                "WHERE id = ANY(%s) AND source = 'portal'", (publication_ids,))
            pubs = cur.fetchone()["cnt"]
            cur.execute(
                "SELECT count(*) AS cnt FROM publications "
                "WHERE id = ANY(%s) AND (source IS DISTINCT FROM 'portal')",
                (publication_ids,))
            protected = cur.fetchone()["cnt"]
            cur.execute(
                "SELECT count(*) AS cnt FROM abstracts WHERE publication_id IN "
                "(SELECT id FROM publications WHERE id = ANY(%s) AND source = 'portal')",
                (publication_ids,))
            abstracts = cur.fetchone()["cnt"]
            cur.execute(
                "SELECT count(*) AS cnt FROM similarity_metrics WHERE publication_id IN "
                "(SELECT id FROM publications WHERE id = ANY(%s) AND source = 'portal')",
                (publication_ids,))
            metrics = cur.fetchone()["cnt"]
            cur.execute(
                "SELECT count(*) AS cnt FROM publication_keywords WHERE publication_id IN "
                "(SELECT id FROM publications WHERE id = ANY(%s) AND source = 'portal')",
                (publication_ids,))
            keywords = cur.fetchone()["cnt"]
        return {"publications": pubs, "abstracts": abstracts, "metrics": metrics,
                "keywords": keywords, "protected": protected}

    @_resilient
    def delete_portal_publications(self, publication_ids: list[int]) -> int:
        """Удалить публикации, созданные ПОРТАЛОМ (source='portal').

        Условие `source = 'portal'` — в SQL: корпус исследования (480/17k и др.)
        через портал не удаляется ни при каких условиях. Термины, рефераты и
        метрики этих публикаций уходят каскадом (FK ON DELETE CASCADE).
        """
        if not publication_ids:
            return 0
        with self.cursor() as cur:
            cur.execute(
                "DELETE FROM publications WHERE id = ANY(%s) AND source = 'portal' "
                "RETURNING id", (publication_ids,))
            return len(cur.fetchall())

    @_resilient
    def publication_card(self, publication_id: int, abstracts_limit: int = 20,
                         keywords_per_method: int = 50) -> Optional[dict]:
        """Карточка документа с ЛИМИТАМИ и полными счётчиками.

        Документ корпуса накапливает результаты всех прогонов: у активно
        используемых — сотни машинных рефератов и тысячи метрик. Отдавать их
        целиком нельзя (мегабайты ответа и десятки тысяч узлов DOM), поэтому:
        рефераты — свежие сверху с ограничением, метрики — ТОЛЬКО показанных
        рефератов (иначе таблица не соотносится с тем, что видно), извлечённые
        термины — топ по весу внутри каждого метода (они ранжированы, важен
        верх списка). Авторские КС отдаются целиком — их единицы.
        """
        with self.cursor(commit=False) as cur:
            cur.execute("SELECT * FROM publications WHERE id = %s",
                        (publication_id,))
            pub = cur.fetchone()
            if pub is None:
                return None

            cur.execute(
                """
                SELECT a.id, a.abstract_type, a.text, a.keywords_config,
                       a.created_at, m.name AS model_name, m.version AS model_version
                FROM abstracts a LEFT JOIN models m ON m.id = a.model_id
                WHERE a.publication_id = %s
                ORDER BY a.created_at DESC NULLS LAST, a.id DESC
                LIMIT %s
                """,
                (publication_id, abstracts_limit))
            abstracts = cur.fetchall()
            shown_ids = [a["id"] for a in abstracts]

            cur.execute(
                """
                SELECT comparison_type, metric_name, metric_value, abstract_id,
                       compared_with_abstract_id
                FROM similarity_metrics
                WHERE publication_id = %s AND abstract_id = ANY(%s)
                ORDER BY abstract_id, comparison_type, metric_name
                """,
                (publication_id, shown_ids or [0]))
            metrics = cur.fetchall()

            cur.execute(
                """
                WITH ranked AS (
                    SELECT k.word, pk.source, pk.weight, em.name AS method,
                           row_number() OVER (PARTITION BY pk.extraction_method_id
                                              ORDER BY pk.weight DESC NULLS LAST) AS rn
                    FROM publication_keywords pk
                    JOIN keywords k ON k.id = pk.keyword_id
                    LEFT JOIN extraction_methods em ON em.id = pk.extraction_method_id
                    WHERE pk.publication_id = %s
                )
                SELECT word, source, weight, method FROM ranked
                WHERE source = 'author' OR rn <= %s
                ORDER BY source, weight DESC NULLS LAST
                """,
                (publication_id, keywords_per_method))
            keywords = cur.fetchall()

            cur.execute(
                """
                SELECT
                  (SELECT count(*) FROM abstracts WHERE publication_id = %(p)s)
                      AS abstracts_total,
                  (SELECT count(*) FROM similarity_metrics WHERE publication_id = %(p)s)
                      AS metrics_total,
                  (SELECT count(*) FROM publication_keywords WHERE publication_id = %(p)s)
                      AS keywords_total
                """,
                {"p": publication_id})
            totals = cur.fetchone()

        return {"publication": pub, "abstracts": abstracts, "metrics": metrics,
                "keywords": keywords, **totals}

    @_resilient
    def list_runs_by_ids(self, run_ids: list[int]) -> list[dict]:
        """Полные строки выбранных прогонов (для экспорта выделенного)."""
        if not run_ids:
            return []
        with self.cursor(commit=False) as cur:
            cur.execute(
                f"SELECT {_RUN_COLUMNS} FROM portal_runs WHERE id = ANY(%s) "
                "ORDER BY id", (run_ids,))
            return cur.fetchall()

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
