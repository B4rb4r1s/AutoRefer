"""expert.py — отбор выборки для экспертной валидации метрики (§ 4.3.4).

Назначение раздела — показать, что автоматическая оценка согласуется с
человеческим суждением. Дизайн выборки состоит из трёх частей:

- **случайное ядро** — несмещённая случайная подвыборка; именно на нём считаются
  ранговые корреляции (стратификация уплощает распределение Q и смещает ρ —
  range restriction, поэтому корреляции на стратифицированной части считаются
  только как проверка устойчивости);
- **добор редких классов** — гарантирует представленность каждого встречающегося
  диагностического класса (для таблицы «класс × названный экспертом дефект»);
  внутри страты выбор балансируется по моделям, чтобы ни одна не доминировала;
- **якорные случаи** — авторские рефераты и предельные (вырожденные) машинные;
  задают экспертам опору шкалы и проверяют согласие на крайних случаях.

Все размеры настраиваются; при заданном ``total`` базовые доли (70/20/10)
масштабируются пропорционально методом наибольшего остатка (70/20/10 → 56/16/8
при total=80). Чисто стратифицированный режим — ядро 0.

Отбор детерминирован по ``seed``: повторный запуск с теми же параметрами даёт ту
же выборку (провенанс). Порядок предъявления — своя перестановка у каждого
эксперта. Диагноз (класс, Q, z, модель) сохраняется рядом с позицией, но
эксперту не показывается — оценивание слепое.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Iterable, Optional

# Четыре критерия — батарея мета-оценки метрик реферирования (SummEval).
# Формулировки живут в дизайне исследования и правятся без изменения кода;
# ключи соответствуют колонкам expert_ratings.
DEFAULT_CRITERIA = [
    {"key": "coherence",   "title": "Связность изложения"},
    {"key": "consistency", "title": "Фактологическая согласованность с документом"},
    {"key": "fluency",     "title": "Беглость (языковая правильность)"},
    {"key": "relevance",   "title": "Релевантность содержания"},
]

# Чек-лист дефектов, привязанный к диагностическим классам. Эксперт отмечает
# дефекты, НЕ зная классов, — это и делает таблицу «класс × дефект» честной
# проверкой диагностической способности метрики.
DEFAULT_DEFECTS = [
    {"code": "copying",       "class": "c2", "title": "дословное копирование фрагментов оригинала"},
    {"code": "meaning_loss",  "class": "c3", "title": "потеряны существенные положения оригинала"},
    {"code": "no_terms",      "class": "c4", "title": "не использована терминология оригинала"},
    {"code": "too_long",      "class": "c5", "title": "избыточный объём, «вода»"},
    {"code": "too_short",     "class": "c6", "title": "слишком краток, содержание не раскрыто"},
    {"code": "hallucination", "class": "c7", "title": "утверждения, которых нет в оригинале"},
]

# Базовые доли частей выборки (ядро / добор страт / якоря).
BASE_PROPORTIONS = (70, 20, 10)


# ────────────────────────────────────────────────────────────────────────
# Размеры частей выборки
# ────────────────────────────────────────────────────────────────────────

def resolve_sizes(core: int, strata: int, anchors: int,
                  total: Optional[int] = None) -> tuple[int, int, int]:
    """Итоговые размеры частей выборки.

    Без ``total`` берутся заданные значения как есть. С ``total`` — заданные
    значения трактуются как пропорции и масштабируются до суммы ``total``
    методом наибольшего остатка (70/20/10 при total=80 → 56/16/8).
    """
    parts = [max(0, int(core)), max(0, int(strata)), max(0, int(anchors))]
    current = sum(parts)
    if total is None or current == 0 or int(total) == current:
        return tuple(parts)                            # type: ignore[return-value]

    total = max(0, int(total))
    exact = [p * total / current for p in parts]
    result = [int(x) for x in exact]
    # Остаток раздаём частям с наибольшей дробной долей (наибольший остаток).
    remainder = total - sum(result)
    order = sorted(range(3), key=lambda i: exact[i] - result[i], reverse=True)
    for i in order[:remainder]:
        result[i] += 1
    return tuple(result)                               # type: ignore[return-value]


# ────────────────────────────────────────────────────────────────────────
# Отбор выборки
# ────────────────────────────────────────────────────────────────────────

def build_sample(
    pool: list[dict],
    author_pool: list[dict],
    *,
    core: int = BASE_PROPORTIONS[0],
    strata: int = BASE_PROPORTIONS[1],
    anchors: int = BASE_PROPORTIONS[2],
    total: Optional[int] = None,
    min_per_class: int = 10,
    seed: int = 0,
    full: bool = False,
) -> list[dict]:
    """Собрать выборку: случайное ядро + добор редких классов + якоря.

    ``pool`` — машинные рефераты с готовым диагнозом (строки из
    `db.expert_sampling_pool`); ``author_pool`` — авторские рефераты корпуса.
    Возвращает список позиций с полями role/stratum/abstract_id/… в порядке
    отбора; дубли по abstract_id исключены.

    ``full`` — взять ВЕСЬ пул без сэмплирования и якорей (роль ``full``):
    удобно для небольшого исследования, где эксперт оценивает все рефераты
    прогона целиком. ``author_pool`` и размеры частей при этом не используются.
    """
    if full:
        seen: set[int] = set()
        items = []
        for row in pool:
            aid = row["abstract_id"]
            if aid in seen:
                continue
            seen.add(aid)
            items.append(dict(row, role="full"))
        return items

    core_n, strata_n, anchors_n = resolve_sizes(core, strata, anchors, total)
    rng = random.Random(seed)

    taken: set[int] = set()
    items: list[dict] = []

    # 1. Ядро — чистая случайная выборка БЕЗ балансировки: любое выравнивание
    #    здесь сместило бы оценку корреляции.
    core_items = _sample(pool, core_n, rng, taken)
    items += [dict(row, role="core") for row in core_items]

    # 2. Добор редких классов (с балансировкой по моделям внутри страты).
    strata_items = _fill_strata(pool, strata_n, min_per_class, rng, taken,
                                already=core_items)
    items += [dict(row, role="strata") for row in strata_items]

    # 3. Якоря: половина — авторские рефераты, половина — предельные машинные.
    author_n = anchors_n // 2
    degenerate_n = anchors_n - author_n
    items += [dict(row, role="anchor_author")
              for row in _sample(author_pool, author_n, rng, taken)]
    items += [dict(row, role="anchor_degenerate")
              for row in _extremes(pool, degenerate_n, taken)]
    return items


def _sample(rows: Iterable[dict], count: int, rng: random.Random,
            taken: set[int]) -> list[dict]:
    """Случайная выборка без повторов среди ещё не взятых рефератов."""
    available = [r for r in rows if r["abstract_id"] not in taken]
    picked = rng.sample(available, min(count, len(available)))
    taken.update(r["abstract_id"] for r in picked)
    return picked


def _fill_strata(pool: list[dict], quota: int, min_per_class: int,
                 rng: random.Random, taken: set[int],
                 already: list[dict]) -> list[dict]:
    """Добрать редкие классы до ``min_per_class``, балансируя по моделям.

    Приоритет — класс с наибольшим дефицитом (учитывается то, что уже попало в
    ядро). Внутри класса берётся кандидат наименее представленной модели, чтобы
    ни одна модель не доминировала в страте.
    """
    if quota <= 0:
        return []

    have = Counter(r.get("stratum") for r in already)
    by_class: dict[str, list[dict]] = defaultdict(list)
    for row in pool:
        if row["abstract_id"] not in taken and row.get("stratum"):
            by_class[row["stratum"]].append(row)
    for rows in by_class.values():
        rng.shuffle(rows)

    picked: list[dict] = []
    picked_by_class: Counter = Counter()
    while len(picked) < quota and by_class:
        deficits = {cls: min_per_class - have[cls] - picked_by_class[cls]
                    for cls in by_class}
        candidates = {c: d for c, d in deficits.items() if d > 0}
        if not candidates:
            break
        # Наибольший дефицит; при равенстве — по имени класса (детерминизм).
        cls = min(candidates, key=lambda c: (-candidates[c], c))
        row = _take_balanced(by_class[cls], picked, cls)
        if row is None:
            by_class.pop(cls)
            continue
        picked.append(row)
        picked_by_class[cls] += 1
        taken.add(row["abstract_id"])
    return picked


def _take_balanced(rows: list[dict], picked: list[dict],
                   stratum: str) -> Optional[dict]:
    """Взять кандидата наименее представленной модели внутри страты."""
    if not rows:
        return None
    used = Counter(p.get("model") for p in picked if p.get("stratum") == stratum)
    best_index = min(range(len(rows)), key=lambda i: used[rows[i].get("model")])
    return rows.pop(best_index)


def _extremes(pool: list[dict], count: int, taken: set[int]) -> list[dict]:
    """Предельные (вырожденные) случаи — наибольшее отклонение по осям.

    Берём максимум модуля z по трём осям: такие рефераты заведомо плохи и
    служат нижней опорой шкалы для эксперта.
    """
    if count <= 0:
        return []
    available = [r for r in pool if r["abstract_id"] not in taken]
    available.sort(key=lambda r: (-_max_abs_z(r), r["abstract_id"]))
    picked = available[:count]
    taken.update(r["abstract_id"] for r in picked)
    return picked


def _max_abs_z(row: dict) -> float:
    z = row.get("z") or {}
    values = [abs(v) for v in (z.get("lex"), z.get("sem"), z.get("comp"))
              if isinstance(v, (int, float))]
    return max(values) if values else 0.0


# ────────────────────────────────────────────────────────────────────────
# Порядок предъявления
# ────────────────────────────────────────────────────────────────────────

def build_ranking_sample(
    pool: list[dict], *, documents: int = 30, per_document: Optional[int] = None,
    distinct_models: bool = True, seed: int = 0, full: bool = False,
) -> list[dict]:
    """Набор документов с рефератами для ранжирования (§ 4.3.4, ranking).

    Единица — документ с несколькими рефератами РАЗНЫХ моделей: ранжирование
    сравнивает системы, а не случайные повторы одной модели. ``pool`` — строки
    `db.ranking_pool` (уже по одному на (документ, модель)).

    - в набор идут документы, где ≥2 разных моделей;
    - ``documents`` — сколько документов взять (случайно по seed);
    - ``per_document`` — сколько рефератов на документ (None = все доступные;
      N = случайно N из доступных по seed).

    ``full`` — взять ВСЕ пригодные документы и ВСЕ их рефераты (без выбора
    подвыборки): для полного ранжирования небольшого исследования целиком.

    Возвращает [{publication_id, candidates:[referaты…]}] в порядке отбора.
    """
    rng = random.Random(seed)

    by_doc: dict = {}
    for row in pool:
        by_doc.setdefault(row["publication_id"], []).append(row)

    # Документы, пригодные для ранжирования: ≥2 кандидатов, а при distinct_models
    # — ≥2 РАЗНЫХ моделей (pool и так даёт по одному на модель, но перестрахуемся).
    eligible = []
    for pub_id, cands in by_doc.items():
        if distinct_models:
            seen, unique = set(), []
            for c in cands:
                if c.get("model") not in seen:
                    seen.add(c.get("model"))
                    unique.append(c)
            cands = unique
        if len(cands) >= 2:
            eligible.append((pub_id, cands))

    eligible.sort(key=lambda t: t[0])          # детерминизм до перемешивания
    if full:
        chosen = eligible                      # все документы, все рефераты
    else:
        rng.shuffle(eligible)
        chosen = eligible[:documents]

    result = []
    for pub_id, cands in chosen:
        picked = list(cands)
        if not full and per_document is not None and per_document < len(picked):
            picked = rng.sample(picked, per_document)
        # Не меньше двух: набор из одного реферата ранжировать нельзя.
        if len(picked) < 2:
            continue
        result.append({"publication_id": pub_id, "candidates": picked})
    return result


def ranking_sample_stats(documents: list[dict]) -> dict:
    """Сводка ranking-выборки для предпросмотра и провенанса."""
    sizes = [len(d["candidates"]) for d in documents]
    models: Counter = Counter()
    for doc in documents:
        for cand in doc["candidates"]:
            if cand.get("model"):
                models[cand["model"]] += 1
    return {
        "documents": len(documents),
        "candidates_total": sum(sizes),
        "avg_per_document": round(sum(sizes) / len(sizes), 2) if sizes else 0,
        "min_per_document": min(sizes) if sizes else 0,
        "max_per_document": max(sizes) if sizes else 0,
        "by_model": dict(models),
    }


def expert_order(item_ids: list[int], seed: int, code: str) -> list[int]:
    """Своя перестановка позиций для эксперта (детерминирована seed+кодом)."""
    order = list(item_ids)
    random.Random(f"{seed}:{code}").shuffle(order)
    return order


def sample_stats(items: list[dict]) -> dict:
    """Сводка отобранной выборки (для предпросмотра и провенанса)."""
    return {
        "total": len(items),
        "by_role": dict(Counter(i["role"] for i in items)),
        "by_class": dict(Counter(i.get("stratum") for i in items
                                 if i.get("stratum"))),
        "by_model": dict(Counter(i.get("model") for i in items
                                 if i.get("model"))),
    }
