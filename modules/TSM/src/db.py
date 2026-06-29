"""db.py — запись базовых метрик TSM в общую БД, строго по DB_DSN.

ВАЖНО (заметка Gate): мы НЕ переиспользуем ``data/db.py`` ``Database.conn`` —
он сначала всегда пробует живую удалённую БД (``10.36.60.78``, connect_timeout=3)
и только при ошибке откатывается на DSN. Чтобы исключить случайную запись в
живую исследовательскую БД, TSM открывает собственное соединение строго по
``settings.db_dsn``. Переиспользуем лишь СХЕМУ (``similarity_metrics``) и
конвенцию имён метрик.

В Ф0 слой подключён, но против живой БД не гоняется (см. tests).
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Optional

import psycopg
from psycopg.rows import dict_row

from .config import settings
from .schemas import RawMetrics

# Тип сравнения (бриф §6): ОТ–СР (диагностика) и ОТ–АР (калибровка).
COMPARISON_DIAGNOSIS = "text_vs_machine"   # ОТ–СР
COMPARISON_CALIBRATION = "text_vs_author"  # ОТ–АР


class MetricsWriter:
    """Тонкий слой записи метрик в ``similarity_metrics`` по фиксированному DSN."""

    def __init__(self, dsn: str):
        if not dsn:
            raise ValueError(
                "DB_DSN не задан — запись метрик невозможна. "
                "Передайте publication_id+abstract_id только при настроенной БД."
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

    def add_metric(
        self,
        publication_id: int,
        abstract_id: int,
        comparison_type: str,
        metric_name: str,
        metric_value: float,
        compared_with_abstract_id: Optional[int] = None,
    ) -> int:
        """Один upsert в similarity_metrics (та же конвенция, что data/db.py)."""
        sql = """
            INSERT INTO similarity_metrics
                (publication_id, abstract_id, comparison_type,
                 compared_with_abstract_id, metric_name, metric_value)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (publication_id, abstract_id, comparison_type,
                         compared_with_abstract_id, metric_name)
            DO UPDATE SET metric_value = EXCLUDED.metric_value,
                         calculated_at = CURRENT_TIMESTAMP
            RETURNING id
        """
        with self._cursor() as cur:
            cur.execute(
                sql,
                (publication_id, abstract_id, comparison_type,
                 compared_with_abstract_id, metric_name, metric_value),
            )
            return cur.fetchone()["id"]

    def write_base_metrics(
        self,
        publication_id: int,
        abstract_id: int,
        metrics: RawMetrics,
        comparison_type: str = COMPARISON_DIAGNOSIS,
    ) -> None:
        """Записать три базовые метрики (lex/sem/comp) с каноническими именами."""
        self.add_metric(publication_id, abstract_id, comparison_type,
                        settings.metric_name_lex, metrics.lex)
        self.add_metric(publication_id, abstract_id, comparison_type,
                        settings.metric_name_sem, metrics.sem)
        self.add_metric(publication_id, abstract_id, comparison_type,
                        settings.metric_name_comp, metrics.comp)


def get_writer() -> Optional[MetricsWriter]:
    """Вернуть писатель метрик, если DB_DSN настроен, иначе None."""
    if not settings.db_dsn:
        return None
    return MetricsWriter(settings.db_dsn)


def read_calibration_pairs(dsn: str, source: str, tag: Optional[str] = None) -> list[dict]:
    """Прочитать пары ОТ–АР (оригинал + авторский реферат) для калибровки.

    Строго по DSN (без remote-first). Возвращает список словарей с ключами
    publication_id, abstract_id, original_text (clean_text|full_text), summary_text.
    """
    if not dsn:
        raise ValueError("DB_DSN не задан — чтение калибровочной выборки невозможно")
    where = ["p.source = %s", "a.abstract_type = 'author'"]
    params: list = [source]
    if tag:
        where.append("p.tag = %s")
        params.append(tag)
    sql = f"""
        SELECT p.id AS publication_id,
               a.id AS abstract_id,
               COALESCE(p.clean_text, p.full_text) AS original_text,
               a.text AS summary_text
        FROM publications p
        JOIN abstracts a ON a.publication_id = p.id
        WHERE {' AND '.join(where)}
        ORDER BY p.id
    """
    conn = psycopg.connect(dsn, row_factory=dict_row)
    try:
        cur = conn.cursor()
        cur.execute(sql, params)
        return cur.fetchall()
    finally:
        conn.close()
