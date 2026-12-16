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
        compression_unit: Optional[str] = None,
    ) -> None:
        """Записать три базовые метрики (lex/sem/comp) с каноническими именами."""
        self.add_metric(publication_id, abstract_id, comparison_type,
                        settings.metric_name_lex, metrics.lex)
        self.add_metric(publication_id, abstract_id, comparison_type,
                        settings.metric_name_sem, metrics.sem)
        self.add_metric(publication_id, abstract_id, comparison_type,
                        f"compression_ratio_{compression_unit or settings.compression_unit}", metrics.comp)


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
        SELECT p.id AS publication_id, p.tag,
               a.id AS abstract_id,
               COALESCE(p.clean_text, p.full_text) AS original_text,
               a.text AS summary_text
        FROM publications p
        JOIN abstracts a ON a.publication_id = p.id
        WHERE {' AND '.join(where)}
        ORDER BY p.id, a.id
    """
    conn = psycopg.connect(dsn, row_factory=dict_row)
    try:
        cur = conn.cursor()
        cur.execute(sql, params)
        return cur.fetchall()
    finally:
        conn.close()


def read_metrics_for_abstracts(dsn: str, abstract_ids: list[int]) -> dict:
    """Сохранённые базовые метрики по рефератам (для экспертной валидации).

    Возвращает {abstract_id: {metric_name: value}}. Повторная диагностика не
    нужна: BERTScore уже посчитан при прогоне и лежит в similarity_metrics —
    достаточно взять его и нормализовать по профилю. Тип сравнения не
    фильтруется: у машинных рефератов это `text_vs_machine`, у авторских —
    `text_vs_author`; при нескольких записях берётся последняя по времени.
    """
    if not dsn:
        raise ValueError("DB_DSN не задан — чтение метрик невозможно")
    if not abstract_ids:
        return {}
    sql = """
        SELECT DISTINCT ON (abstract_id, metric_name)
               abstract_id, metric_name, metric_value
        FROM similarity_metrics
        WHERE abstract_id = ANY(%s)
        ORDER BY abstract_id, metric_name, calculated_at DESC NULLS LAST, id DESC
    """
    conn = psycopg.connect(dsn, row_factory=dict_row)
    try:
        cur = conn.cursor()
        cur.execute(sql, (list(abstract_ids),))
        result: dict = {}
        for row in cur.fetchall():
            result.setdefault(row["abstract_id"], {})[row["metric_name"]] = \
                row["metric_value"]
        return result
    finally:
        conn.close()


def read_document_texts(dsn: str, publication_id: int) -> dict:
    """Тексты документа: оригинал + все рефераты (автор/машина) с метками моделей.

    Возвращает {title, original, abstracts:[{type, label, text}]}. DSN-strict.
    """
    conn = psycopg.connect(dsn, row_factory=dict_row)
    try:
        cur = conn.cursor()
        cur.execute("SELECT title, COALESCE(clean_text, full_text) AS original "
                    "FROM publications WHERE id = %s", (publication_id,))
        pub = cur.fetchone() or {}
        cur.execute("""
            SELECT a.abstract_type, a.text, m.name, m.version
            FROM abstracts a
            LEFT JOIN models m ON m.id = a.model_id
            WHERE a.publication_id = %s
            ORDER BY a.abstract_type, m.name
        """, (publication_id,))
        rows = cur.fetchall()
    finally:
        conn.close()
    abstracts = []
    for r in rows:
        if r["abstract_type"] == "author":
            label = "АР (авторский)"
        elif r["name"]:
            ver = r["version"] or ""
            label = f"{r['name']}::{ver}" if ver else r["name"]
        else:
            label = r["abstract_type"]
        abstracts.append({"type": r["abstract_type"], "label": label,
                          "text": r["text"] or ""})
    return {"title": pub.get("title") or "", "original": pub.get("original") or "",
            "abstracts": abstracts}


# ── Чтение готовых метрик для дашборда (DSN-strict) ───────────────────────

def list_metric_names(dsn: str, source: str, tag: Optional[str] = None) -> set[str]:
    """Имена метрик, посчитанные для выборки (для меню переключения в UI)."""
    where = ["p.source = %s"]
    params: list = [source]
    if tag:
        where.append("p.tag = %s")
        params.append(tag)
    sql = f"""
        SELECT DISTINCT sm.metric_name
        FROM similarity_metrics sm
        JOIN publications p ON p.id = sm.publication_id
        WHERE {' AND '.join(where)}
    """
    conn = psycopg.connect(dsn, row_factory=dict_row)
    try:
        cur = conn.cursor()
        cur.execute(sql, params)
        return {r["metric_name"] for r in cur.fetchall()}
    finally:
        conn.close()


def list_models(dsn: str, source: str, tag: Optional[str] = None) -> list[dict]:
    """Модели с машинными рефератами в выборке: {name, version, label}."""
    where = ["p.source = %s", "a.abstract_type = 'machine'"]
    params: list = [source]
    if tag:
        where.append("p.tag = %s")
        params.append(tag)
    sql = f"""
        SELECT DISTINCT m.name, m.version
        FROM abstracts a
        JOIN publications p ON p.id = a.publication_id
        JOIN models m ON m.id = a.model_id
        WHERE {' AND '.join(where)}
        ORDER BY m.name, m.version
    """
    conn = psycopg.connect(dsn, row_factory=dict_row)
    try:
        cur = conn.cursor()
        cur.execute(sql, params)
        rows = cur.fetchall()
    finally:
        conn.close()
    out = []
    for r in rows:
        ver = r["version"] or ""
        label = f"{r['name']}::{ver}" if ver else r["name"]
        out.append({"name": r["name"], "version": ver, "label": label})
    return out


def read_metrics_dataframe(
    dsn: str, source: str, lex_name: str, sem_name: str, comp_name: str,
    tag: Optional[str] = None, models: Optional[list[str]] = None,
):
    """Готовые метрики из БД → DataFrame для дашборда.

    Колонки: doc_id, model, comparison ∈ {OT-AR, OT-SR}, lexical, semantic,
    compression_ratio. OT-AR — авторские рефераты (model='reference'),
    OT-SR — машинные по моделям. Строго по DSN.
    """
    import pandas as pd  # локальный импорт: тяжёлая зависимость только для дашборда

    names = [lex_name, sem_name, comp_name]
    key = {lex_name: "lexical", sem_name: "semantic", comp_name: "compression_ratio"}
    triple = ["lexical", "semantic", "compression_ratio"]

    where = ["p.source = %s"]
    params: list = [source]
    if tag:
        where.append("p.tag = %s")
        params.append(tag)
    cond = " AND ".join(where)

    sql_oa = f"""
        SELECT p.id AS publication_id, a.id AS abstract_id, sm.metric_name, sm.metric_value
        FROM publications p
        JOIN abstracts a ON a.publication_id = p.id AND a.abstract_type = 'author'
        JOIN similarity_metrics sm ON sm.abstract_id = a.id
             AND sm.comparison_type = 'text_vs_author'
        WHERE {cond} AND sm.metric_name = ANY(%s)
        ORDER BY a.id DESC, sm.calculated_at DESC NULLS LAST, sm.id DESC
    """
    sql_sr = f"""
        SELECT p.id AS publication_id, a.id AS abstract_id, m.name AS model_name, m.version AS model_version,
               sm.metric_name, sm.metric_value
        FROM publications p
        JOIN abstracts a ON a.publication_id = p.id AND a.abstract_type = 'machine'
        JOIN similarity_metrics sm ON sm.abstract_id = a.id
             AND sm.comparison_type = 'text_vs_machine'
        LEFT JOIN models m ON m.id = a.model_id
        WHERE {cond} AND sm.metric_name = ANY(%s)
        ORDER BY a.id DESC, sm.calculated_at DESC NULLS LAST, sm.id DESC
    """
    conn = psycopg.connect(dsn, row_factory=dict_row)
    try:
        cur = conn.cursor()
        cur.execute(sql_oa, (*params, names))
        oa_rows = cur.fetchall()
        cur.execute(sql_sr, (*params, names))
        sr_rows = cur.fetchall()
    finally:
        conn.close()

    frames = []

    if oa_rows:
        oa = pd.DataFrame(oa_rows)
        oa["mkey"] = oa["metric_name"].map(key)
        pv = oa.pivot_table(index=["publication_id", "abstract_id"], columns="mkey", sort=False,
                            values="metric_value", aggfunc="first")
        pv = pv.dropna(subset=[c for c in triple if c in pv.columns])
        # Select one latest complete abstract per document, never mix its axes.
        pv = pv.reset_index("abstract_id", drop=True)
        for pub, r in pv[~pv.index.duplicated()].iterrows():
            if all(c in pv.columns for c in triple):
                frames.append({"doc_id": int(pub), "model": "reference",
                               "comparison": "OT-AR",
                               "lexical": float(r["lexical"]),
                               "semantic": float(r["semantic"]),
                               "compression_ratio": float(r["compression_ratio"])})

    if sr_rows:
        sr = pd.DataFrame(sr_rows)
        sr["model"] = sr.apply(
            lambda x: f"{x['model_name']}::{x['model_version']}"
            if x["model_version"] else x["model_name"], axis=1)
        sr["mkey"] = sr["metric_name"].map(key)
        pv = sr.pivot_table(index=["publication_id", "model", "abstract_id"], columns="mkey", sort=False,
                            values="metric_value", aggfunc="first")
        pv = pv.dropna(subset=[c for c in triple if c in pv.columns])
        pv = pv.reset_index("abstract_id", drop=True)
        for (pub, mdl), r in pv[~pv.index.duplicated()].iterrows():
            if models is not None and mdl not in models:
                continue
            if all(c in pv.columns for c in triple):
                frames.append({"doc_id": int(pub), "model": mdl,
                               "comparison": "OT-SR",
                               "lexical": float(r["lexical"]),
                               "semantic": float(r["semantic"]),
                               "compression_ratio": float(r["compression_ratio"])})

    return pd.DataFrame(frames, columns=["doc_id", "model", "comparison",
                                         "lexical", "semantic", "compression_ratio"])


def read_text_pairs(dsn: str, source: str, abstract_type: str,
                    tag: Optional[str] = None) -> list[dict]:
    """Пары (оригинал, реферат) для пересчёта метрик (DSN-strict).

    abstract_type: 'author' (→ ОТ–АР) или 'machine' (→ ОТ–СР). Возвращает
    publication_id, abstract_id, original_text, summary_text.
    """
    if abstract_type not in ("author", "machine"):
        raise ValueError("abstract_type должен быть 'author' или 'machine'")
    where = ["p.source = %s", "a.abstract_type = %s"]
    params: list = [source, abstract_type]
    if tag:
        where.append("p.tag = %s")
        params.append(tag)
    sql = f"""
        SELECT p.id AS publication_id, a.id AS abstract_id, a.id AS abstract_id,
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
