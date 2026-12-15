"""validation.py — экспертная валидация метрики (§ 4.3.4).

Отвечает на вопрос «с чем сравнивать метрику»: сравниваются не метрики между
собой, а **степень их согласия с человеческим суждением**. Здесь только
математика — данные (оценки экспертов и состав выборки) приходят снаружи,
автоматические оценки считаются ядром `q_kernel` по калибровочному профилю.

Три таблицы раздела:

- **4.x.1 — согласие экспертов.** α Криппендорфа и ICC(2,k) по каждому критерию.
  Без надёжности самих экспертных оценок корреляция с ними бессмысленна.
- **4.x.2 — согласованность метрик с экспертной оценкой (главная).** Ранговые
  корреляции Q, её компонент, ROUGE-L и BERTScore с критериями эксперта.
  Первично считается на **случайном ядре** выборки: стратификация и якоря
  меняют разброс метрики и смещают ρ (range restriction / расширение диапазона).
  Утверждение «Q не хуже ROUGE» проверяется тестом Уильямса для **зависимых**
  корреляций — два ρ на одной выборке нельзя сравнивать по отдельности.
- **4.x.3 — соответствие классов экспертным замечаниям.** Улавливает ли
  классификация тот недостаток, который называет человек.

Важная оговорка, которая должна попасть в текст работы: ROUGE-L и BERTScore —
это те же самые сырые метрики, из которых строится Q (оси s_lex и s_sem).
Сравнение показывает не «Q против независимых метрик», а вклад калибровки и
нелинейного преобразования в согласие с экспертом.
"""

from __future__ import annotations

import math
from typing import Iterable, Optional, Sequence

import numpy as np
from scipy import stats

# Критерии оценивания (батарея SummEval) + усреднённая оценка.
CRITERIA = ("coherence", "consistency", "fluency", "relevance")
MEAN_CRITERION = "mean"

# Порядок строк таблицы 4.x.2: интегральная метрика, её компоненты, базовые.
METRIC_KEYS = ("Q", "q_lex", "q_sem", "q_comp", "q_align", "ROUGE-L", "BERTScore")
BASELINE_KEYS = ("ROUGE-L", "BERTScore")

# Метрики, по значению которых ранжируются рефераты внутри документа (ranking).
# Все монотонно растут с «пригодностью», поэтому больший ранг = лучший реферат.
RANKING_METRICS = ("Q", "q_lex", "q_sem", "q_comp", "q_align", "ROUGE-L", "BERTScore")


# ────────────────────────────────────────────────────────────────────────
# Согласие экспертов (таблица 4.x.1)
# ────────────────────────────────────────────────────────────────────────

def _delta_matrix(values: Sequence[float], counts: np.ndarray,
                  level: str) -> np.ndarray:
    """Матрица различий δ² для α Криппендорфа."""
    size = len(values)
    delta = np.zeros((size, size))
    if level == "interval":
        arr = np.asarray(values, dtype=float)
        return (arr[:, None] - arr[None, :]) ** 2
    # Порядковая шкала: расстояние учитывает частоты промежуточных значений.
    cum = np.cumsum(counts)
    for a in range(size):
        for b in range(size):
            lo, hi = (a, b) if a <= b else (b, a)
            total = cum[hi] - (cum[lo - 1] if lo > 0 else 0.0)
            diff = total - (counts[a] + counts[b]) / 2.0
            delta[a, b] = diff * diff
    return delta


def krippendorff_alpha(units: Iterable[Sequence[Optional[float]]],
                       level: str = "ordinal") -> Optional[float]:
    """α Криппендорфа по матрице «позиция × эксперт» (пропуски допустимы).

    α = 1 − D_наблюдаемое / D_ожидаемое; 1 — полное согласие, 0 — уровень
    случайного. Работает при неполных данных, поэтому подходит, когда часть
    позиций оценена не всеми экспертами.
    """
    pairable = [[v for v in unit if v is not None] for unit in units]
    pairable = [u for u in pairable if len(u) >= 2]
    if not pairable:
        return None

    values = sorted({v for unit in pairable for v in unit})
    if len(values) < 2:
        return 1.0                      # все оценки совпали — согласие полное
    index = {v: i for i, v in enumerate(values)}

    observed = np.zeros((len(values), len(values)))
    for unit in pairable:
        m = len(unit)
        for a in range(m):
            for b in range(m):
                if a != b:
                    observed[index[unit[a]], index[unit[b]]] += 1.0 / (m - 1)

    counts = observed.sum(axis=1)
    total = counts.sum()
    if total < 2:
        return None

    delta = _delta_matrix(values, counts, level)
    d_observed = float((observed * delta).sum())
    d_expected = float((np.outer(counts, counts) * delta).sum())
    if d_expected == 0:
        return 1.0
    return 1.0 - (total - 1.0) * d_observed / d_expected


def icc(matrix: Sequence[Sequence[float]]) -> Optional[dict]:
    """ICC(2,1) и ICC(2,k) — двухфакторная модель со случайными эффектами.

    Абсолютное согласие: учитывается и систематический сдвиг оценщика.
    Требует полной матрицы «позиция × эксперт» (строки с пропусками
    отбрасываются вызывающим кодом).
    """
    x = np.asarray(matrix, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2:
        return None
    n, k = x.shape
    grand = x.mean()
    ss_rows = k * ((x.mean(axis=1) - grand) ** 2).sum()
    ss_cols = n * ((x.mean(axis=0) - grand) ** 2).sum()
    ss_total = ((x - grand) ** 2).sum()
    ss_error = ss_total - ss_rows - ss_cols

    ms_rows = ss_rows / (n - 1)
    ms_cols = ss_cols / (k - 1)
    ms_error = ss_error / ((n - 1) * (k - 1))

    denom_single = ms_rows + (k - 1) * ms_error + k * (ms_cols - ms_error) / n
    denom_mean = ms_rows + (ms_cols - ms_error) / n
    if denom_single == 0 or denom_mean == 0:
        return None
    return {
        "icc_single": float((ms_rows - ms_error) / denom_single),
        "icc_mean": float((ms_rows - ms_error) / denom_mean),
        "n_items": int(n), "n_raters": int(k),
    }


# ────────────────────────────────────────────────────────────────────────
# Корреляции (таблица 4.x.2)
# ────────────────────────────────────────────────────────────────────────

def rank_correlation(x: Sequence[float], y: Sequence[float],
                     method: str = "spearman") -> tuple[Optional[float], Optional[float]]:
    """Ранговая корреляция и её p-значение (Спирмен либо Кендалл)."""
    a, b = np.asarray(x, float), np.asarray(y, float)
    if len(a) < 3 or np.all(a == a[0]) or np.all(b == b[0]):
        return None, None
    if method == "kendall":
        res = stats.kendalltau(a, b)
    else:
        res = stats.spearmanr(a, b)
    rho, p = float(res[0]), float(res[1])
    if math.isnan(rho):
        return None, None
    return rho, p


def bootstrap_ci(x: Sequence[float], y: Sequence[float], method: str = "spearman",
                 n_boot: int = 2000, seed: int = 0,
                 level: float = 0.95) -> Optional[tuple[float, float]]:
    """Перцентильный бутстрэп-ДИ корреляции.

    При малой выборке (а экспертных оценок всегда мало) интервал информативнее
    p-значения: он показывает точность оценки, а не только факт значимости.
    """
    a, b = np.asarray(x, float), np.asarray(y, float)
    n = len(a)
    if n < 4 or n_boot <= 0:      # n_boot=0 — способ отключить ДИ (быстрый расчёт)
        return None
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        rho, _p = rank_correlation(a[idx], b[idx], method)
        if rho is not None:
            values.append(rho)
    # Слишком много вырожденных пересэмплов (мало уникальных значений) —
    # интервал был бы недостоверен.
    if len(values) < max(1, n_boot // 10):
        return None
    lo = float(np.percentile(values, 100 * (1 - level) / 2))
    hi = float(np.percentile(values, 100 * (1 + level) / 2))
    return lo, hi


def benjamini_hochberg(pvalues: Sequence[Optional[float]]) -> list[Optional[float]]:
    """Поправка на множественность (FDR): матрица метрика × критерий — десятки
    проверок, без поправки часть «значимых» связей будет случайной."""
    indexed = [(i, p) for i, p in enumerate(pvalues) if p is not None]
    if not indexed:
        return [None] * len(pvalues)
    indexed.sort(key=lambda t: t[1])
    m = len(indexed)
    adjusted: list[Optional[float]] = [None] * len(pvalues)
    running = 1.0
    for rank in range(m - 1, -1, -1):
        i, p = indexed[rank]
        running = min(running, p * m / (rank + 1))
        adjusted[i] = min(running, 1.0)
    return adjusted


def williams_test(r_target: float, r_other: float, r_between: float,
                  n: int) -> Optional[dict]:
    """Тест Уильямса: значимо ли различаются ДВЕ ЗАВИСИМЫЕ корреляции.

    ``r_target`` = corr(эксперт, Q), ``r_other`` = corr(эксперт, базовая
    метрика), ``r_between`` = corr(Q, базовая метрика). Обе корреляции
    посчитаны на одной выборке и сами скоррелированы, поэтому сравнивать их
    по отдельности нельзя — это и есть проверка утверждения «Q не хуже ROUGE».
    """
    if n < 5:
        return None
    k = (1 - r_target ** 2 - r_other ** 2 - r_between ** 2
         + 2 * r_target * r_other * r_between)
    denom = (2 * k * (n - 1) / (n - 3)
             + ((r_target + r_other) ** 2 / 4) * (1 - r_between) ** 3)
    if denom <= 0:
        return None
    t = (r_target - r_other) * math.sqrt((n - 1) * (1 + r_between) / denom)
    df = n - 3
    p = float(2 * (1 - stats.t.cdf(abs(t), df)))
    return {"difference": float(r_target - r_other), "t": float(t),
            "df": int(df), "p_value": p}


# ────────────────────────────────────────────────────────────────────────
# Сборка таблиц
# ────────────────────────────────────────────────────────────────────────

def _expert_matrix(items: Sequence[dict], ratings: Sequence[dict],
                   experts: Sequence[str], criterion: str) -> list[list]:
    """Матрица «позиция × эксперт» по одному критерию (None — нет оценки)."""
    by_key = {(r["item_id"], r["expert"]): r for r in ratings}
    matrix = []
    for item in items:
        row = []
        for code in experts:
            rating = by_key.get((item["item_id"], code))
            row.append(_criterion_value(rating, criterion) if rating else None)
        matrix.append(row)
    return matrix


def _criterion_value(rating: Optional[dict], criterion: str) -> Optional[float]:
    if rating is None:
        return None
    if criterion == MEAN_CRITERION:
        values = [rating.get(c) for c in CRITERIA]
        values = [v for v in values if v is not None]
        return float(np.mean(values)) if len(values) == len(CRITERIA) else None
    value = rating.get(criterion)
    return None if value is None else float(value)


def agreement_table(items: Sequence[dict], ratings: Sequence[dict],
                    experts: Sequence[str]) -> list[dict]:
    """Таблица 4.x.1: надёжность экспертных оценок по каждому критерию."""
    rows = []
    for criterion in (*CRITERIA, MEAN_CRITERION):
        matrix = _expert_matrix(items, ratings, experts, criterion)
        # Усреднённая оценка непрерывна — для неё интервальная шкала различий.
        level = "interval" if criterion == MEAN_CRITERION else "ordinal"
        alpha = krippendorff_alpha(matrix, level=level)
        complete = [row for row in matrix if all(v is not None for v in row)]
        icc_stats = icc(complete) if len(complete) >= 2 else None
        rows.append({
            "criterion": criterion,
            "alpha": alpha,
            "alpha_level": level,
            "icc_single": icc_stats["icc_single"] if icc_stats else None,
            "icc_mean": icc_stats["icc_mean"] if icc_stats else None,
            "n_complete": len(complete),
            "n_raters": len(experts),
            "interpretation": _interpret_alpha(alpha),
        })
    return rows


def _interpret_alpha(alpha: Optional[float]) -> str:
    """Общепринятые ориентиры Криппендорфа для содержательного анализа."""
    if alpha is None:
        return "нет данных"
    if alpha >= 0.800:
        return "надёжно"
    if alpha >= 0.667:
        return "приемлемо для предварительных выводов"
    return "недостаточно"


def _mean_scores(items: Sequence[dict], ratings: Sequence[dict]) -> dict:
    """Средняя по экспертам оценка каждой позиции по каждому критерию."""
    per_item: dict = {}
    for item in items:
        per_item[item["item_id"]] = {c: [] for c in (*CRITERIA, MEAN_CRITERION)}
    for rating in ratings:
        bucket = per_item.get(rating["item_id"])
        if bucket is None:
            continue
        for criterion in (*CRITERIA, MEAN_CRITERION):
            value = _criterion_value(rating, criterion)
            if value is not None:
                bucket[criterion].append(value)
    return {item_id: {c: (float(np.mean(v)) if v else None)
                      for c, v in buckets.items()}
            for item_id, buckets in per_item.items()}


def correlation_table(items: Sequence[dict], ratings: Sequence[dict],
                      method: str = "spearman", n_boot: int = 2000,
                      seed: int = 0) -> dict:
    """Таблица 4.x.2: согласие автоматических оценок с суждением эксперта."""
    means = _mean_scores(items, ratings)
    criteria = (*CRITERIA, MEAN_CRITERION)

    cells, flat_p = [], []
    for metric in METRIC_KEYS:
        for criterion in criteria:
            xs, ys = [], []
            for item in items:
                auto = (item.get("auto") or {}).get(metric)
                human = means.get(item["item_id"], {}).get(criterion)
                if auto is not None and human is not None:
                    xs.append(auto)
                    ys.append(human)
            rho, p = rank_correlation(xs, ys, method)
            ci = (bootstrap_ci(xs, ys, method, n_boot=n_boot, seed=seed)
                  if rho is not None else None)
            cells.append({"metric": metric, "criterion": criterion, "rho": rho,
                          "p_value": p, "ci_low": ci[0] if ci else None,
                          "ci_high": ci[1] if ci else None, "n": len(xs)})
            flat_p.append(p)

    for cell, adjusted in zip(cells, benjamini_hochberg(flat_p)):
        cell["p_adjusted"] = adjusted

    return {"method": method, "cells": cells,
            "comparisons": _baseline_comparisons(items, means, method)}


def _baseline_comparisons(items: Sequence[dict], means: dict,
                          method: str) -> list[dict]:
    """Q против базовых метрик по согласию с усреднённой оценкой эксперта."""
    results = []
    for baseline in BASELINE_KEYS:
        q_values, base_values, human = [], [], []
        for item in items:
            auto = item.get("auto") or {}
            score = means.get(item["item_id"], {}).get(MEAN_CRITERION)
            if auto.get("Q") is not None and auto.get(baseline) is not None \
                    and score is not None:
                q_values.append(auto["Q"])
                base_values.append(auto[baseline])
                human.append(score)
        r_q, _ = rank_correlation(q_values, human, method)
        r_base, _ = rank_correlation(base_values, human, method)
        r_between, _ = rank_correlation(q_values, base_values, method)
        if None in (r_q, r_base, r_between):
            continue
        test = williams_test(r_q, r_base, r_between, len(human))
        results.append({"baseline": baseline, "rho_q": r_q,
                        "rho_baseline": r_base, "rho_between": r_between,
                        "n": len(human), "williams": test})
    return results


def defect_table(items: Sequence[dict], ratings: Sequence[dict],
                 defect_map: dict, vote: str = "majority") -> dict:
    """Таблица 4.x.3: класс диагноза против названного экспертом недостатка.

    ``vote`` — как сводить мнения экспертов: ``majority`` (недостаток отмечен
    большинством) либо ``any`` (хотя бы одним). Точность — доля позиций класса,
    где отмечен «свой» недостаток; полнота — доля позиций с этим недостатком,
    попавших в свой класс.
    """
    by_item: dict = {}
    for rating in ratings:
        by_item.setdefault(rating["item_id"], []).append(rating)

    marked: dict = {}
    for item in items:
        votes: dict = {}
        raters = by_item.get(item["item_id"], [])
        for rating in raters:
            for code in (rating.get("defects") or []):
                votes[code] = votes.get(code, 0) + 1
        threshold = 1 if vote == "any" else max(1, math.ceil(len(raters) / 2))
        marked[item["item_id"]] = {code for code, count in votes.items()
                                   if count >= threshold and raters}

    defect_codes = sorted(defect_map)
    own_defect = {cls: code for code, cls in defect_map.items()}

    classes = sorted({item.get("class") for item in items if item.get("class")})
    rows = []
    for cls in classes:
        in_class = [i for i in items if i.get("class") == cls]
        shares = {}
        for code in defect_codes:
            hits = sum(1 for i in in_class if code in marked[i["item_id"]])
            shares[code] = hits / len(in_class) if in_class else None
        code = own_defect.get(cls)
        precision = shares.get(code) if code else None
        recall = None
        if code:
            with_defect = [i for i in items if code in marked[i["item_id"]]]
            if with_defect:
                recall = sum(1 for i in with_defect
                             if i.get("class") == cls) / len(with_defect)
        rows.append({"class": cls, "n": len(in_class), "shares": shares,
                     "own_defect": code, "precision": precision,
                     "recall": recall})
    return {"vote": vote, "defects": defect_codes, "rows": rows}


def scatter_points(items: Sequence[dict], ratings: Sequence[dict]) -> list[dict]:
    """Точки для диаграммы рассеяния «экспертная оценка × Q».

    Возвращаются сами данные рисунка, а не изображение: из них диаграмма
    строится где угодно (портал, дашборд TSM, ноутбук), и они же выгружаются
    в CSV — рисунок Главы 4 всегда воспроизводим из чисел.
    """
    means = _mean_scores(items, ratings)
    points = []
    for item in items:
        auto = item.get("auto") or {}
        human = means.get(item["item_id"], {}).get(MEAN_CRITERION)
        if auto.get("Q") is None or human is None:
            continue
        points.append({
            "item_id": item["item_id"], "class": item.get("class"),
            "role": item.get("role"), "q": auto["Q"], "expert_mean": human,
            "rouge_l": auto.get("ROUGE-L"), "bertscore": auto.get("BERTScore"),
        })
    return points


def analyze(items: Sequence[dict], ratings: Sequence[dict],
            experts: Sequence[str], defect_map: dict, *,
            scope: str = "core", method: str = "spearman",
            vote: str = "majority", n_boot: int = 2000,
            seed: int = 0) -> dict:
    """Собрать три таблицы раздела 4.3.4.

    ``scope`` управляет выборкой для корреляций: ``core`` — только случайное
    ядро (несмещённая оценка ρ), ``all`` — вся выборка (проверка устойчивости;
    страты и якоря расширяют диапазон и завышают корреляцию).
    """
    scored = [i for i in items if i["item_id"] in {r["item_id"] for r in ratings}]
    correlation_items = ([i for i in scored if i.get("role") == "core"]
                         if scope == "core" else scored)

    notes = []
    if scope == "core":
        notes.append("Корреляции посчитаны на случайном ядре выборки: "
                     "стратификация и якоря смещают ρ.")
    else:
        notes.append("Корреляции посчитаны на всей выборке: страты и якоря "
                     "расширяют диапазон и завышают ρ (проверка устойчивости).")
    notes.append("ROUGE-L и BERTScore — те же сырые метрики, из которых "
                 "строится Q; сравнение показывает вклад калибровки и "
                 "нелинейного преобразования, а не независимость источников.")
    if len(correlation_items) < 30:
        notes.append(f"Объём для корреляций мал (n={len(correlation_items)}): "
                     "опирайтесь на доверительные интервалы, а не на p-значения.")

    return {
        "agreement": agreement_table(scored, ratings, experts),
        "correlations": correlation_table(correlation_items, ratings,
                                          method=method, n_boot=n_boot, seed=seed),
        "defects": defect_table(scored, ratings, defect_map, vote=vote),
        # Точки — по ВСЕЙ оценённой выборке: на рисунке видно и ядро, и якоря
        # (роль указана у каждой точки, поэтому их можно различить).
        "points": scatter_points(scored, ratings),
        "scope": scope,
        "n_items_total": len(scored),
        "n_items_correlated": len(correlation_items),
        "experts": list(experts),
        "notes": notes,
    }


# ────────────────────────────────────────────────────────────────────────
# Ранжирование рефератов (kind='ranking')
#
# Единица — документ с несколькими рефератами; величина — совпадение ПОРЯДКА
# предпочтений эксперта и порядка по метрике ВНУТРИ документа, усреднённое по
# документам. Это ближе к сравнению систем реферирования, чем абсолютные оценки.
# ────────────────────────────────────────────────────────────────────────

def _rmean(xs) -> Optional[float]:
    return round(float(np.mean(xs)), 4) if len(xs) else None


def kendall_w(rank_rows: Sequence[Sequence[float]]) -> Optional[float]:
    """Коэффициент конкордации Кендалла W по матрице «эксперт × объект».

    Согласованность рангов нескольких экспертов: 1 — полное согласие, 0 —
    независимые ранжирования. С поправкой на связанные ранги. Определён при
    ≥2 экспертах и ≥2 объектах.
    """
    m = np.asarray(rank_rows, dtype=float)
    if m.ndim != 2 or m.shape[0] < 2 or m.shape[1] < 2:
        return None
    p, n = m.shape                       # p экспертов, n объектов
    # Dense/competition ranks for ties need midranks before the W correction.
    if not np.isfinite(m).all():
        return None
    m = stats.rankdata(m, axis=1, method="average")
    col_sums = m.sum(axis=0)
    s = float(((col_sums - col_sums.mean()) ** 2).sum())
    correction = 0.0                     # поправка на связи: T = Σ(t³ − t)
    for row in m:
        _, counts = np.unique(row, return_counts=True)
        correction += float(((counts ** 3) - counts).sum())
    denom = p ** 2 * (n ** 3 - n) - p * correction
    if denom <= 0:
        return None
    return max(0.0, min(1.0, 12.0 * s / denom))


def _value_quality_ranks(values: Sequence[float]) -> list[float]:
    """Ранги качества по значениям метрики (1 — лучший = наибольшее значение);
    связанным значениям — средний ранг (как ничья у эксперта)."""
    return list(stats.rankdata([-v for v in values], method="average"))


def _consensus_ranks(rankings: Sequence[dict], cand_ids: Sequence[int]) -> dict:
    """Консенсус экспертов: средний ранг каждого кандидата (1 — лучший)."""
    consensus = {}
    for cid in cand_ids:
        key = str(cid)
        ranks = [r["ranks"].get(key) for r in rankings
                 if r.get("ranks") and r["ranks"].get(key) is not None]
        if ranks:
            consensus[cid] = float(np.mean(ranks))
    return consensus


def _expert_rank_matrix(rankings: Sequence[dict], cand_ids: Sequence[int]):
    """Матрица «эксперт × кандидат» рангов (только эксперты, оценившие всех)."""
    rows = []
    for r in rankings:
        ranks = r.get("ranks") or {}
        if all(str(cid) in ranks for cid in cand_ids):
            rows.append([ranks[str(cid)] for cid in cand_ids])
    return rows


def ranking_analyze(documents: Sequence[dict], *, method: str = "spearman",
                    n_boot: int = 2000, seed: int = 0) -> dict:
    """Согласованность метрик с экспертным ранжированием (§ 4.3.4, ranking).

    ``documents`` — [{item_id, candidates:[{cand_id, auto:{Q,…,ROUGE-L,BERTScore}}],
    rankings:[{expert, ranks:{cand_id: ранг}}]}]. Автоматические оценки уже
    посчитаны (их подставляет TSM-эндпоинт из БД + профиль).
    """
    experts = sorted({r["expert"] for d in documents for r in d.get("rankings", [])})

    w_values = []                        # согласие экспертов — W на документ
    for doc in documents:
        cand_ids = [c["cand_id"] for c in doc["candidates"]]
        w = kendall_w(_expert_rank_matrix(doc.get("rankings", []), cand_ids))
        if w is not None:
            w_values.append(w)

    metrics = [_ranking_metric_row(documents, metric, method, n_boot, seed)
               for metric in RANKING_METRICS]

    n_ranked = sum(1 for d in documents if d.get("rankings"))
    notes = [
        "Величина считается ВНУТРИ каждого документа (порядок предпочтений) и "
        "усредняется по документам — это сравнение систем, а не абсолютных оценок.",
        "ρ Спирмена определён при ≥3 рефератах в документе; попарная точность "
        "работает и для пар из двух рефератов и устойчивее при малых наборах.",
        "ROUGE-L и BERTScore — те же сырые метрики, из которых строится Q; "
        "сравнение показывает вклад калибровки, а не независимость источников.",
    ]
    if n_ranked < 15:
        notes.append(f"Документов с ранжированием мало (n={n_ranked}): "
                     "опирайтесь на доверительные интервалы, а не на p-значения.")

    return {
        "kind": "ranking",
        "n_documents": len(documents),
        "n_documents_ranked": n_ranked,
        "experts": experts,
        "agreement": {"kendall_w_mean": _rmean(w_values),
                      "n_documents": len(w_values),
                      "interpretation": _interpret_w(_rmean(w_values))},
        "metrics": metrics,
        "method": method,
        "notes": notes,
    }


def _interpret_w(w: Optional[float]) -> str:
    if w is None:
        return "нет данных (нужно ≥2 эксперта)"
    if w >= 0.7:
        return "высокое согласие экспертов"
    if w >= 0.5:
        return "умеренное согласие"
    return "слабое согласие"


def _ranking_metric_row(documents: Sequence[dict], metric: str, method: str,
                        n_boot: int, seed: int) -> dict:
    """Строка таблицы: как метрика воспроизводит порядок эксперта."""
    per_doc_rho, agree, total = [], 0, 0
    for doc in documents:
        rho, ok, pairs = _document_agreement(doc, metric, method)
        if rho is not None:
            per_doc_rho.append(rho)
        agree += ok
        total += pairs
    ci = _ranking_bootstrap(documents, metric, method, n_boot, seed)
    return {
        "metric": metric,
        "mean_rho": _rmean(per_doc_rho),
        "n_docs_rho": len(per_doc_rho),
        "pairwise_accuracy": round(agree / total, 4) if total else None,
        "n_pairs": total,
        "ci_low": ci[0] if ci else None,
        "ci_high": ci[1] if ci else None,
    }


def _document_agreement(doc: dict, metric: str,
                        method: str) -> tuple[Optional[float], int, int]:
    """Для одного документа: (ρ порядка [или None], согласных пар, всего пар)."""
    rankings = doc.get("rankings") or []
    cands = [c for c in doc["candidates"]
             if (c.get("auto") or {}).get(metric) is not None]
    consensus = _consensus_ranks(rankings, [c["cand_id"] for c in cands])
    usable = [c for c in cands if c["cand_id"] in consensus]
    if len(usable) < 2:
        return None, 0, 0

    values = [c["auto"][metric] for c in usable]
    exp_ranks = [consensus[c["cand_id"]] for c in usable]

    rho = None                           # порядок при ≥3 рефератах
    if len(usable) >= 3 and len(set(values)) > 1 and len(set(exp_ranks)) > 1:
        metric_ranks = _value_quality_ranks(values)
        r = (stats.kendalltau(metric_ranks, exp_ranks) if method == "kendall"
             else stats.spearmanr(metric_ranks, exp_ranks))
        rho = None if math.isnan(float(r[0])) else float(r[0])

    agree = total = 0                    # попарная точность (ничьи исключены)
    for i in range(len(usable)):
        for j in range(i + 1, len(usable)):
            exp_diff = exp_ranks[i] - exp_ranks[j]     # меньше ранг = лучше
            val_diff = values[i] - values[j]           # больше значение = лучше
            if exp_diff == 0 or val_diff == 0:
                continue
            total += 1
            if (exp_diff < 0) == (val_diff > 0):
                agree += 1
    return rho, agree, total


def _ranking_bootstrap(documents: Sequence[dict], metric: str, method: str,
                       n_boot: int, seed: int) -> Optional[tuple[float, float]]:
    """Бутстрэп-ДИ попарной точности ресэмплом ДОКУМЕНТОВ (единиц наблюдения)."""
    docs = [d for d in documents if d.get("rankings")]
    if n_boot <= 0 or len(docs) < 4:
        return None
    rng = np.random.default_rng(seed)
    vals, n = [], len(docs)
    for _ in range(n_boot):
        agree = total = 0
        for k in rng.integers(0, n, n):
            _rho, ok, pairs = _document_agreement(docs[int(k)], metric, method)
            agree += ok
            total += pairs
        if total:
            vals.append(agree / total)
    if len(vals) < max(1, n_boot // 10):
        return None
    return (round(float(np.percentile(vals, 2.5)), 4),
            round(float(np.percentile(vals, 97.5)), 4))
