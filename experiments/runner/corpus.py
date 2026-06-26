"""Загрузка корпуса для прогонов.

dummy-режим: маленький встроенный синтетический корпус (для валидации движка
без БД/GPU). real-режим: выборка из БД по тэгу '480' (заглушка — поднимается
автором на сервере, где доступна БД).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CorpusDoc:
    doc_id: str
    text: str
    author_abstract: str | None = None  # для reference-based стендов; Q его не требует


_DUMMY_DOCS = [
    CorpusDoc(
        doc_id="dummy-1",
        text=("Исследована каталитическая активность наночастиц золота в реакции "
              "окисления монооксида углерода. Показана зависимость от размера частиц "
              "и носителя. Предложен механизм процесса на основе спектральных данных."),
        author_abstract="Изучена активность наночастиц золота в окислении CO; "
                        "выявлена размерная зависимость и предложен механизм.",
    ),
    CorpusDoc(
        doc_id="dummy-2",
        text=("Разработан алгоритм извлечения ключевых терминов из научных текстов "
              "на русском языке на основе обхода дерева синтаксических зависимостей "
              "и многофакторного ранжирования. Приведены результаты оценки качества."),
        author_abstract="Предложен алгоритм извлечения терминов по дереву зависимостей "
                        "с многофакторным ранжированием; дана оценка качества.",
    ),
]


def load_corpus_from_db(source: str = "480", limit: int | None = None,
                        subset: list[int] | None = None) -> list[CorpusDoc]:
    """Читает корпус из БД (data/db.py) по полю source (официальный набор '480').

    Использует Database.iter_publications_with_abstracts(source, only_dirty=False):
    публикации + авторские рефераты. Только чтение (без записи). DSN — из env
    DB_DSN либо дефолт Database() (remote→local fallback).
    """
    import os
    import sys
    from pathlib import Path

    here = Path(__file__).resolve()
    data_dir = next((p / "data" for p in here.parents if (p / "data" / "db.py").exists()), None)
    if data_dir is None:
        raise RuntimeError("Не найден data/db.py — невозможно прочитать корпус из БД.")
    if str(data_dir) not in sys.path:
        sys.path.insert(0, str(data_dir))
    from db import Database  # type: ignore

    dsn = os.getenv("DB_DSN")
    db = Database(dsn) if dsn else Database()
    subset_set = set(subset) if subset else None

    docs: list[CorpusDoc] = []
    for row in db.iter_publications_with_abstracts(source=source, only_dirty=False):
        pid = row["id"]
        if subset_set is not None and pid not in subset_set:
            continue
        text = (row.get("full_text") or "").strip()
        if not text:
            continue
        docs.append(CorpusDoc(doc_id=str(pid), text=text,
                              author_abstract=row.get("author_abstract")))
        if limit and len(docs) >= limit:
            break
    return docs


def load_corpus(dummy: bool, limit: int | None = None,
                corpus_tag: str = "480",
                subset: list[int] | None = None) -> list[CorpusDoc]:
    """Возвращает список документов корпуса.

    dummy=True → встроенный синтетический корпус (2 документа, для CPU-валидации).
    dummy=False → реальный корпус из БД по source=corpus_tag (нужна живая БД).
    """
    if dummy:
        docs = list(_DUMMY_DOCS)
        return docs[:limit] if limit else docs
    return load_corpus_from_db(source=corpus_tag, limit=limit, subset=subset)
