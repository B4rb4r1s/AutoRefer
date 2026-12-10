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
import random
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
    _DATA_DIR / "migrations" / "2026_07_expert_validation.sql",
    _DATA_DIR / "migrations" / "2026_07_portal_ingest.sql",
    _DATA_DIR / "migrations" / "2026_07_expert_ranking.sql",
    _DATA_DIR / "migrations" / "2026_07_expert_full.sql",
    _DATA_DIR / "migrations" / "2026_11_aspect_abstracts.sql",
    _DATA_DIR / "migrations" / "2026_12_portal_user_config.sql",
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
    def get_user_config(self) -> Optional[dict]:
        """Прочитать общую конфигурацию пользовательского интерфейса."""
        with self.cursor(commit=False) as cur:
            cur.execute("SELECT config, updated_at FROM portal_user_config WHERE singleton")
            return cur.fetchone()

    @_resilient
    def save_user_config(self, config: dict) -> dict:
        """Опубликовать конфигурацию для новых прогонов одним запросом."""
        with self.cursor() as cur:
            cur.execute(
                """
                INSERT INTO portal_user_config (singleton, config) VALUES (TRUE, %s)
                ON CONFLICT (singleton) DO UPDATE
                    SET config = EXCLUDED.config, updated_at = CURRENT_TIMESTAMP
                RETURNING config, updated_at
                """,
                (Jsonb(config),),
            )
            return cur.fetchone()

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

    # ── Загрузка документов в корпус (фича ingest) ──────────────────────
    @_resilient
    def hashes_present(self, hashes: list[str]) -> set:
        """Какие из content_hash уже есть в publications (дедуп загрузки)."""
        if not hashes:
            return set()
        with self.cursor(commit=False) as cur:
            cur.execute(
                "SELECT content_hash FROM publications "
                "WHERE content_hash = ANY(%s)", (list(hashes),))
            return {r["content_hash"] for r in cur.fetchall()}

    @_resilient
    def add_ingested_publication(
        self,
        title: str,
        full_text: str,
        clean_text: Optional[str],
        source: Optional[str],
        tag: Optional[str],
        content_hash: Optional[str],
    ) -> int:
        """INSERT публикации с content_hash одним запросом (для загрузки PDF)."""
        with self.cursor() as cur:
            cur.execute(
                """
                INSERT INTO publications
                    (title, full_text, clean_text, tag, source, content_hash)
                VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (title, full_text, clean_text, tag, source, content_hash),
            )
            return cur.fetchone()["id"]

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
    def history_index(self, kind: Optional[str], status: Optional[str],
                      page: int, page_size: int) -> list[dict]:
        """Метаданные версий без текстов, промптов и траекторий генерации."""
        conditions, params = [], []
        for column, value in (("r.kind", kind), ("r.status", status)):
            if value is not None:
                conditions.append(f"{column} = %s")
                params.append(value)
        where = "WHERE " + " AND ".join(conditions) if conditions else ""
        with self.cursor(commit=False) as cur:
            cur.execute(f"""
                WITH members AS MATERIALIZED (
                    SELECT r.id, CASE
                        WHEN r.kind NOT IN ('single', 'experiment_item') OR r.publication_id IS NULL
                            THEN 'r' || r.id
                        WHEN p.source = 'portal' AND p.full_text <> ''
                            THEN 't' || encode(sha256(convert_to(p.full_text, 'UTF8')), 'hex')
                        ELSE 'p' || r.publication_id END AS article_key
                    FROM portal_runs r LEFT JOIN publications p ON p.id = r.publication_id
                    {where}
                ), page_groups AS (
                    SELECT article_key, count(*) OVER () AS group_count
                    FROM members GROUP BY article_key ORDER BY max(id) DESC
                    LIMIT %s OFFSET %s
                )
                SELECT r.id AS run_id, r.kind, r.status, r.created_at, r.publication_id,
                       p.title, g.article_key, g.group_count,
                       r.config->>'model' AS model,
                       r.config->'theta0'->>'target_words' AS target_words,
                       jsonb_build_object('class', r.result->'class', 'q', r.result->'q',
                           'aspects', (SELECT jsonb_agg(jsonb_build_object(
                               'aspect', a->'aspect', 'class', a->'class', 'q', a->'q'))
                               FROM jsonb_array_elements(CASE WHEN
                                   jsonb_typeof(r.result->'aspects') = 'array'
                                   THEN r.result->'aspects' ELSE '[]'::jsonb END) a)
                       ) AS result,
                       (coalesce(r.result->>'summary', '') <> '' OR EXISTS (
                           SELECT 1 FROM jsonb_array_elements(CASE WHEN
                               jsonb_typeof(r.result->'aspects') = 'array'
                               THEN r.result->'aspects' ELSE '[]'::jsonb END) a
                           WHERE coalesce(a->>'summary', '') <> ''
                       )) AS has_summary
                FROM page_groups g JOIN members m USING (article_key)
                JOIN portal_runs r ON r.id = m.id
                LEFT JOIN publications p ON p.id = r.publication_id
                ORDER BY r.id DESC
            """, [*params, page_size, (page - 1) * page_size])
            return cur.fetchall()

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
    def overview(self, include_coverage: bool = False) -> dict:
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
            overview = {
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
            if include_coverage:
                cur.execute(
                    """
                    SELECT p.source, count(*) FILTER (WHERE a.publication_id IS NOT NULL)
                               AS with_abstracts,
                           count(*) FILTER (WHERE a.publication_id IS NULL)
                               AS without_abstracts
                    FROM publications p
                    LEFT JOIN (
                        SELECT DISTINCT publication_id
                        FROM abstracts WHERE abstract_type = 'machine'
                    ) a ON a.publication_id = p.id
                    GROUP BY p.source ORDER BY p.source
                    """)
                overview["coverage"] = cur.fetchall()
            return overview

    @_resilient
    def publication_catalog_filters(self) -> dict:
        with self.cursor(commit=False) as cur:
            cur.execute("SELECT DISTINCT source FROM publications "
                        "WHERE source <> '' ORDER BY source")
            sources = [row["source"] for row in cur.fetchall()]
            cur.execute("SELECT DISTINCT tag FROM publications "
                        "WHERE tag <> '' ORDER BY tag")
            return {"sources": sources, "tags": [row["tag"] for row in cur.fetchall()]}

    @_resilient
    def publication_catalog(self, query: str, source: Optional[str], tag: Optional[str],
                            has_abstracts: Optional[bool], sort: str,
                            limit: int, offset: int) -> dict:
        conditions = []
        params = []
        machine = ("SELECT 1 FROM abstracts a WHERE a.publication_id = p.id "
                   "AND a.abstract_type = 'machine'")
        if query:
            conditions.append("(strpos(lower(p.title), lower(%s)) > 0 OR p.id::text = %s)")
            params.extend((query, query.removeprefix("#")))
        if source:
            conditions.append("p.source = %s")
            params.append(source)
        if tag:
            conditions.append("p.tag = %s")
            params.append(tag)
        if has_abstracts is not None:
            conditions.append(f"{'EXISTS' if has_abstracts else 'NOT EXISTS'} ({machine})")
        where = "WHERE " + " AND ".join(conditions) if conditions else ""
        order = {"newest": "p.id DESC", "title": "lower(p.title), p.id"}[sort]

        with self.cursor(commit=False) as cur:
            cur.execute(f"SELECT count(*) AS total FROM publications p {where}", params)
            total = cur.fetchone()["total"]
            cur.execute(
                f"""
                SELECT p.id, p.title, p.source, p.tag,
                       (SELECT count(*) FROM abstracts a
                        WHERE a.publication_id = p.id AND a.abstract_type = 'machine')
                           AS machine_abstracts_count
                FROM publications p
                {where}
                ORDER BY {order}
                LIMIT %s OFFSET %s
                """,
                [*params, limit, offset])
            return {"total": total, "items": cur.fetchall()}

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
                         keywords_per_method: int = 50, abstracts_offset: int = 0,
                         include_runs: bool = False) -> Optional[dict]:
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
                SELECT a.id, a.abstract_type, a.text, a.aspect, a.keywords_config,
                       a.created_at, m.name AS model_name, m.version AS model_version
                FROM abstracts a LEFT JOIN models m ON m.id = a.model_id
                WHERE a.publication_id = %s
                ORDER BY a.created_at DESC NULLS LAST, a.id DESC
                LIMIT %s OFFSET %s
                """,
                (publication_id, abstracts_limit, abstracts_offset))
            abstracts = cur.fetchall()
            shown_ids = [a["id"] for a in abstracts]
            machine_ids = [str(a["id"]) for a in abstracts if a["abstract_type"] == "machine"]
            if include_runs and machine_ids:
                cur.execute(
                    """
                    SELECT DISTINCT ON (entry->>'abstract_id')
                           entry->>'abstract_id' AS abstract_id, r.id AS run_id,
                           entry->'q' AS q, entry->>'class' AS diagnostic_class
                    FROM portal_runs r
                    CROSS JOIN LATERAL jsonb_array_elements(
                        CASE WHEN jsonb_typeof(r.result->'aspects') = 'array'
                             THEN r.result->'aspects'
                             ELSE jsonb_build_array(r.result) END
                    ) e(entry)
                    WHERE r.publication_id = %s
                      AND entry->>'abstract_id' = ANY(%s)
                    ORDER BY entry->>'abstract_id', r.id DESC
                    """,
                    (publication_id, machine_ids))
                runs = {run["abstract_id"]: run for run in cur.fetchall()}
                for abstract in abstracts:
                    abstract.update(runs.get(str(abstract["id"]), {}))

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

    # ────────────────────────────────────────────────────────────────────
    # Экспертная валидация метрики (§ 4.3.4)
    # ────────────────────────────────────────────────────────────────────

    # Прогоны-элементы конкретного факторного исследования (§9): элементы
    # (experiment_item) лежат под экспериментами-конфигурациями, а те — под
    # исследованием. Ограничивает экспертный пул ровно выходами одного study.
    _STUDY_ITEM_RUNS = (
        "r.parent_id IN (SELECT id FROM portal_runs "
        "WHERE parent_id = %s AND kind = 'experiment')")
    # Публикации, входящие в исследование (для авторских якорей в scope study).
    _STUDY_PUBLICATIONS = (
        "p.id IN (SELECT DISTINCT publication_id FROM portal_runs "
        "WHERE parent_id IN (SELECT id FROM portal_runs "
        "WHERE parent_id = %s AND kind = 'experiment') "
        "AND publication_id IS NOT NULL)")

    @_resilient
    def expert_sampling_pool(self, source: Optional[str] = None,
                             study_id: Optional[int] = None,
                             limit: int = 100_000) -> list[dict]:
        """Пул машинных рефератов с готовым диагнозом — основа для отбора.

        Берём завершённые прогоны портала: их результат уже содержит класс, Q,
        вектор z и модель, поэтому повторная диагностика не нужна. Один реферат
        (abstract_id) попадает в пул один раз — берётся последний прогон.

        ``study_id`` — ограничить пул выходами одного факторного исследования
        (§9): его документы и рефераты моделей этого прогона, без примеси
        соседних/прошлых прогонов того же источника.
        """
        conditions = ["r.status = 'done'",
                      "r.result ? 'abstract_id'",
                      "r.result->>'abstract_id' IS NOT NULL",
                      "r.result->>'class' IS NOT NULL"]
        params: list = []
        if study_id is not None:
            conditions.append(self._STUDY_ITEM_RUNS)
            params.append(study_id)
        if source:
            conditions.append("p.source = %s")
            params.append(source)
        where = " AND ".join(conditions)

        with self.cursor(commit=False) as cur:
            cur.execute(
                f"""
                SELECT DISTINCT ON ((r.result->>'abstract_id')::int)
                       (r.result->>'abstract_id')::int AS abstract_id,
                       r.publication_id,
                       r.id                            AS run_id,
                       r.result->>'class'              AS stratum,
                       (r.result->>'q')::float         AS q,
                       r.result->'z'                   AS z,
                       r.result->>'model'              AS model,
                       r.config->>'backend'            AS backend
                FROM portal_runs r
                LEFT JOIN publications p ON p.id = r.publication_id
                WHERE {where}
                ORDER BY (r.result->>'abstract_id')::int, r.id DESC
                LIMIT %s
                """,
                params + [limit],
            )
            return cur.fetchall()

    @_resilient
    def expert_author_pool(self, source: Optional[str] = None,
                           study_id: Optional[int] = None,
                           limit: int = 100_000) -> list[dict]:
        """Авторские рефераты корпуса — кандидаты в опорные якоря.

        ``study_id`` — только публикации, входящие в это исследование.
        """
        conditions = ["a.abstract_type = 'author'", "length(trim(a.text)) > 0"]
        params: list = []
        if study_id is not None:
            conditions.append(self._STUDY_PUBLICATIONS)
            params.append(study_id)
        if source:
            conditions.append("p.source = %s")
            params.append(source)
        where = " AND ".join(conditions)

        with self.cursor(commit=False) as cur:
            cur.execute(
                f"""
                SELECT a.id AS abstract_id, a.publication_id,
                       NULL::int AS run_id, NULL::text AS stratum,
                       NULL::float AS q, NULL::jsonb AS z,
                       'author'::text AS model, NULL::text AS backend
                FROM abstracts a
                JOIN publications p ON p.id = a.publication_id
                WHERE {where}
                ORDER BY a.id
                LIMIT %s
                """,
                params + [limit],
            )
            return cur.fetchall()

    @_resilient
    def create_expert_study(self, label: Optional[str], design: dict,
                            kind: str = "rating") -> int:
        with self.cursor() as cur:
            cur.execute(
                "INSERT INTO expert_studies (label, design, kind) "
                "VALUES (%s, %s, %s) RETURNING id",
                (label, Jsonb(design), kind))
            return cur.fetchone()["id"]

    @_resilient
    def add_expert_items(self, study_id: int, items: list[dict]) -> list[int]:
        """Записать позиции выборки; возвращает их id в порядке отбора."""
        if not items:
            return []
        with self.cursor() as cur:
            ids = []
            for item in items:
                cur.execute(
                    """
                    INSERT INTO expert_items
                        (study_id, abstract_id, publication_id, run_id,
                         role, stratum, diagnosis)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (study_id, abstract_id) DO NOTHING
                    RETURNING id
                    """,
                    (study_id, item["abstract_id"], item.get("publication_id"),
                     item.get("run_id"), item["role"], item.get("stratum"),
                     Jsonb({"class": item.get("stratum"), "q": item.get("q"),
                            "z": item.get("z"), "model": item.get("model"),
                            "backend": item.get("backend")})),
                )
                row = cur.fetchone()
                if row:
                    ids.append(row["id"])
            return ids

    @_resilient
    def add_experts(self, study_id: int, codes: list[str],
                    orders: dict[str, list[int]]) -> list[dict]:
        """Создать экспертов исследования с их порядком предъявления."""
        with self.cursor() as cur:
            created = []
            for code in codes:
                cur.execute(
                    """
                    INSERT INTO experts (study_id, code, item_order)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (study_id, code) DO UPDATE
                        SET item_order = EXCLUDED.item_order
                    RETURNING id, code
                    """,
                    (study_id, code, Jsonb(orders.get(code, []))),
                )
                created.append(cur.fetchone())
            return created

    @_resilient
    def get_expert_study(self, study_id: int) -> Optional[dict]:
        with self.cursor(commit=False) as cur:
            cur.execute(
                "SELECT id, label, status, kind, design, created_at, closed_at "
                "FROM expert_studies WHERE id = %s", (study_id,))
            return cur.fetchone()

    @_resilient
    def list_expert_studies(self, limit: int = 100) -> list[dict]:
        """Исследования со сводкой: сколько позиций, экспертов, оценок."""
        with self.cursor(commit=False) as cur:
            cur.execute(
                """
                SELECT s.id, s.label, s.status, s.kind, s.design,
                       s.created_at, s.closed_at,
                       (SELECT count(*) FROM expert_items i WHERE i.study_id = s.id)
                           AS items_count,
                       (SELECT count(*) FROM experts e WHERE e.study_id = s.id)
                           AS experts_count,
                       -- Оценок: rating-оценки + ranking-упорядочения (по виду
                       -- заполнено что-то одно, поэтому сумма корректна).
                       ((SELECT count(*) FROM expert_ratings r
                            JOIN experts e2 ON e2.id = r.expert_id
                            WHERE e2.study_id = s.id)
                        + (SELECT count(*) FROM expert_rankings rk
                            JOIN experts e3 ON e3.id = rk.expert_id
                            WHERE e3.study_id = s.id)) AS ratings_count
                FROM expert_studies s
                ORDER BY s.id DESC
                LIMIT %s
                """, (limit,))
            return cur.fetchall()

    @_resilient
    def list_expert_items(self, study_id: int) -> list[dict]:
        """Позиции выборки с диагнозом — для анализа и провенанса (не эксперту).

        Профиль берётся из конфигурации породившего прогона: диагноз считался
        именно им, и анализ должен опираться на тот же профиль.
        """
        with self.cursor(commit=False) as cur:
            cur.execute(
                """
                SELECT i.id, i.abstract_id, i.publication_id, i.run_id,
                       i.role, i.stratum, i.diagnosis,
                       r.config->>'profile_id' AS profile_id
                FROM expert_items i
                LEFT JOIN portal_runs r ON r.id = i.run_id
                WHERE i.study_id = %s
                ORDER BY i.id
                """, (study_id,))
            return cur.fetchall()

    @_resilient
    def list_experts(self, study_id: int) -> list[dict]:
        with self.cursor(commit=False) as cur:
            cur.execute(
                """
                SELECT e.id, e.code, e.item_order,
                       ((SELECT count(*) FROM expert_ratings r
                         WHERE r.expert_id = e.id)
                        + (SELECT count(*) FROM expert_rankings rk
                           WHERE rk.expert_id = e.id)) AS rated
                FROM experts e WHERE e.study_id = %s ORDER BY e.code
                """, (study_id,))
            return cur.fetchall()

    @_resilient
    def expert_worklist(self, study_id: int, expert_code: str) -> list[dict]:
        """Анонимизированные позиции для оценивания в порядке этого эксперта.

        Отдаются ТОЛЬКО тексты (оригинал и реферат) и уже проставленные самим
        экспертом оценки. Ни модель, ни метод, ни автоматическая оценка не
        возвращаются — оценивание слепое.
        """
        with self.cursor(commit=False) as cur:
            cur.execute(
                """
                SELECT i.id AS item_id,
                       coalesce(p.clean_text, p.full_text) AS original_text,
                       p.title AS publication_title,
                       a.text AS summary_text,
                       r.coherence, r.consistency, r.fluency, r.relevance,
                       r.defects, r.comment
                FROM expert_items i
                JOIN experts e ON e.study_id = i.study_id AND e.code = %s
                JOIN abstracts a ON a.id = i.abstract_id
                LEFT JOIN publications p ON p.id = i.publication_id
                LEFT JOIN expert_ratings r
                       ON r.item_id = i.id AND r.expert_id = e.id
                WHERE i.study_id = %s
                """, (expert_code, study_id))
            rows = cur.fetchall()

        order = self.expert_order_of(study_id, expert_code)
        position = {item_id: idx for idx, item_id in enumerate(order)}
        rows.sort(key=lambda r: position.get(r["item_id"], 10**9))
        return rows

    @_resilient
    def expert_order_of(self, study_id: int, expert_code: str) -> list[int]:
        with self.cursor(commit=False) as cur:
            cur.execute(
                "SELECT item_order FROM experts WHERE study_id = %s AND code = %s",
                (study_id, expert_code))
            row = cur.fetchone()
            return list(row["item_order"] or []) if row else []

    @_resilient
    def save_expert_rating(self, study_id: int, expert_code: str, item_id: int,
                           scores: dict, defects: list, comment: Optional[str]
                           ) -> bool:
        """Сохранить/обновить оценку позиции экспертом (idempotent upsert)."""
        with self.cursor() as cur:
            cur.execute(
                "SELECT id FROM experts WHERE study_id = %s AND code = %s",
                (study_id, expert_code))
            expert = cur.fetchone()
            if expert is None:
                return False
            cur.execute(
                "SELECT 1 FROM expert_items WHERE id = %s AND study_id = %s",
                (item_id, study_id))
            if cur.fetchone() is None:
                return False

            cur.execute(
                """
                INSERT INTO expert_ratings
                    (item_id, expert_id, coherence, consistency, fluency,
                     relevance, defects, comment)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (item_id, expert_id) DO UPDATE SET
                    coherence = EXCLUDED.coherence,
                    consistency = EXCLUDED.consistency,
                    fluency = EXCLUDED.fluency,
                    relevance = EXCLUDED.relevance,
                    defects = EXCLUDED.defects,
                    comment = EXCLUDED.comment,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (item_id, expert["id"], scores.get("coherence"),
                 scores.get("consistency"), scores.get("fluency"),
                 scores.get("relevance"), Jsonb(list(defects or [])), comment),
            )
            return True

    @_resilient
    def expert_ratings(self, study_id: int) -> list[dict]:
        """Все оценки исследования вместе с диагнозом — вход для анализа TSM."""
        with self.cursor(commit=False) as cur:
            cur.execute(
                """
                SELECT i.id AS item_id, i.abstract_id, i.publication_id,
                       i.role, i.stratum, i.diagnosis,
                       e.code AS expert_code,
                       r.coherence, r.consistency, r.fluency, r.relevance,
                       r.defects, r.comment
                FROM expert_items i
                JOIN experts e ON e.study_id = i.study_id
                LEFT JOIN expert_ratings r
                       ON r.item_id = i.id AND r.expert_id = e.id
                WHERE i.study_id = %s
                ORDER BY i.id, e.code
                """, (study_id,))
            return cur.fetchall()

    @_resilient
    def set_expert_study_status(self, study_id: int, status: str) -> bool:
        with self.cursor() as cur:
            cur.execute(
                """
                UPDATE expert_studies
                SET status = %s,
                    closed_at = CASE WHEN %s = 'closed'
                                     THEN CURRENT_TIMESTAMP ELSE NULL END
                WHERE id = %s RETURNING id
                """, (status, status, study_id))
            return cur.fetchone() is not None

    # ── Ранжирование (kind='ranking') ────────────────────────────────────

    @_resilient
    def ranking_pool(self, source: Optional[str] = None,
                     study_id: Optional[int] = None,
                     limit: int = 100_000) -> list[dict]:
        """Кандидаты для ранжирования: машинные рефераты с диагнозом, по одному
        на (документ, модель).

        Единица ranking — документ с несколькими рефератами РАЗНЫХ моделей.
        Если модель прогоняли не раз, берётся последний прогон (max run_id).
        Группировку по документам и отбор делает expert.build_ranking_sample.

        ``study_id`` — ограничить кандидатов выходами одного факторного
        исследования (§9): на документ попадут ровно модели этого прогона.
        """
        conditions = ["r.status = 'done'",
                      "r.result->>'abstract_id' IS NOT NULL",
                      "r.result->>'class' IS NOT NULL",
                      "r.publication_id IS NOT NULL"]
        params: list = []
        if study_id is not None:
            conditions.append(self._STUDY_ITEM_RUNS)
            params.append(study_id)
        if source:
            conditions.append("p.source = %s")
            params.append(source)
        where = " AND ".join(conditions)
        with self.cursor(commit=False) as cur:
            cur.execute(
                f"""
                SELECT DISTINCT ON (r.publication_id, r.result->>'model')
                       (r.result->>'abstract_id')::int AS abstract_id,
                       r.publication_id,
                       r.id                            AS run_id,
                       r.result->>'class'              AS stratum,
                       (r.result->>'q')::float         AS q,
                       r.result->'z'                   AS z,
                       r.result->>'model'              AS model,
                       r.config->>'backend'            AS backend,
                       r.config->>'profile_id'         AS profile_id
                FROM portal_runs r
                LEFT JOIN publications p ON p.id = r.publication_id
                WHERE {where}
                ORDER BY r.publication_id, r.result->>'model', r.id DESC
                LIMIT %s
                """, params + [limit])
            return cur.fetchall()

    @_resilient
    def add_ranking_items(self, study_id: int,
                          documents: list[dict]) -> list[int]:
        """Записать позиции-документы и их кандидатов; вернуть id позиций.

        ``documents`` — [{publication_id, candidates:[{abstract_id, run_id,
        model, q, z, class, backend}]}]; кандидатам присваивается slot по
        порядку. Диагноз кандидата хранится, но эксперту не отдаётся.
        """
        item_ids = []
        with self.cursor() as cur:
            for doc in documents:
                cur.execute(
                    """
                    INSERT INTO expert_items
                        (study_id, abstract_id, publication_id, role)
                    VALUES (%s, NULL, %s, 'ranking')
                    RETURNING id
                    """, (study_id, doc["publication_id"]))
                item_id = cur.fetchone()["id"]
                item_ids.append(item_id)
                for slot, cand in enumerate(doc["candidates"]):
                    cur.execute(
                        """
                        INSERT INTO expert_candidates
                            (item_id, abstract_id, slot, run_id, diagnosis)
                        VALUES (%s, %s, %s, %s, %s)
                        """,
                        (item_id, cand["abstract_id"], slot, cand.get("run_id"),
                         Jsonb({"class": cand.get("stratum") or cand.get("class"),
                                "q": cand.get("q"), "z": cand.get("z"),
                                "model": cand.get("model"),
                                "backend": cand.get("backend"),
                                "profile_id": cand.get("profile_id")})))
        return item_ids

    @_resilient
    def ranking_worklist(self, study_id: int, expert_code: str) -> list[dict]:
        """Документы с наборами рефератов для ранжирования (слепо).

        Кандидаты отдаются БЕЗ модели/диагноза, помеченные только своим id и
        каноническим slot; порядок предъявления — свой у эксперта (перестановка
        по expert_order_of). Уже сохранённые ранги подставляются.
        """
        with self.cursor(commit=False) as cur:
            cur.execute(
                """
                SELECT i.id AS item_id, p.title AS publication_title,
                       coalesce(p.clean_text, p.full_text) AS original_text,
                       rk.ranks, rk.comment
                FROM expert_items i
                JOIN experts e ON e.study_id = i.study_id AND e.code = %s
                LEFT JOIN publications p ON p.id = i.publication_id
                LEFT JOIN expert_rankings rk
                       ON rk.item_id = i.id AND rk.expert_id = e.id
                WHERE i.study_id = %s
                """, (expert_code, study_id))
            items = {row["item_id"]: {**row, "candidates": []}
                     for row in cur.fetchall()}
            if items:
                cur.execute(
                    """
                    SELECT c.id AS cand_id, c.item_id, c.slot, a.text AS summary_text
                    FROM expert_candidates c
                    JOIN abstracts a ON a.id = c.abstract_id
                    WHERE c.item_id = ANY(%s)
                    ORDER BY c.item_id, c.slot
                    """, (list(items),))
                for row in cur.fetchall():
                    if row["item_id"] in items:
                        items[row["item_id"]]["candidates"].append({
                            "cand_id": row["cand_id"], "slot": row["slot"],
                            "summary_text": row["summary_text"]})

        order = self.expert_order_of(study_id, expert_code)
        position = {item_id: idx for idx, item_id in enumerate(order)}
        result = sorted(items.values(),
                        key=lambda r: position.get(r["item_id"], 10**9))
        # Свой порядок предъявления кандидатов внутри документа (слепота).
        for row in result:
            shuffled = list(row["candidates"])
            random.Random(f"{study_id}:{expert_code}:{row['item_id']}").shuffle(shuffled)
            row["candidates"] = shuffled
        return result

    @_resilient
    def save_expert_ranking(self, study_id: int, expert_code: str, item_id: int,
                            ranks: dict, comment: Optional[str]) -> bool:
        """Сохранить/обновить упорядочение набора экспертом (idempotent).

        ``ranks`` — {cand_id: ранг}; принимаются только кандидаты этой позиции.
        """
        with self.cursor() as cur:
            cur.execute(
                "SELECT id FROM experts WHERE study_id = %s AND code = %s",
                (study_id, expert_code))
            expert = cur.fetchone()
            if expert is None:
                return False
            cur.execute(
                "SELECT 1 FROM expert_items WHERE id = %s AND study_id = %s",
                (item_id, study_id))
            if cur.fetchone() is None:
                return False
            cur.execute(
                "SELECT id FROM expert_candidates WHERE item_id = %s", (item_id,))
            valid = {row["id"] for row in cur.fetchall()}
            clean = {str(cid): int(rank) for cid, rank in ranks.items()
                     if int(cid) in valid and rank is not None}

            cur.execute(
                """
                INSERT INTO expert_rankings (item_id, expert_id, ranks, comment)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (item_id, expert_id) DO UPDATE SET
                    ranks = EXCLUDED.ranks, comment = EXCLUDED.comment,
                    updated_at = CURRENT_TIMESTAMP
                """, (item_id, expert["id"], Jsonb(clean), comment))
            return True

    @_resilient
    def ranking_data(self, study_id: int) -> list[dict]:
        """Позиции ranking с кандидатами (диагноз) и рангами экспертов — для анализа."""
        with self.cursor(commit=False) as cur:
            cur.execute(
                """
                SELECT c.id AS cand_id, c.item_id, c.abstract_id, c.diagnosis,
                       i.publication_id
                FROM expert_candidates c
                JOIN expert_items i ON i.id = c.item_id
                WHERE i.study_id = %s ORDER BY c.item_id, c.slot
                """, (study_id,))
            items: dict = {}
            for row in cur.fetchall():
                item = items.setdefault(row["item_id"], {
                    "item_id": row["item_id"],
                    "publication_id": row["publication_id"],
                    "candidates": [], "rankings": []})
                item["candidates"].append({
                    "cand_id": row["cand_id"], "abstract_id": row["abstract_id"],
                    "diagnosis": row["diagnosis"] or {}})

            cur.execute(
                """
                SELECT rk.item_id, e.code AS expert_code, rk.ranks
                FROM expert_rankings rk
                JOIN experts e ON e.id = rk.expert_id
                WHERE e.study_id = %s
                """, (study_id,))
            for row in cur.fetchall():
                if row["item_id"] in items:
                    items[row["item_id"]]["rankings"].append({
                        "expert": row["expert_code"], "ranks": row["ranks"] or {}})
        return list(items.values())

    @_resilient
    def delete_expert_study(self, study_id: int) -> bool:
        with self.cursor() as cur:
            cur.execute("DELETE FROM expert_studies WHERE id = %s RETURNING id",
                        (study_id,))
            return cur.fetchone() is not None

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
