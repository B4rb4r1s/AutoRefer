"""test_validation.py — статистика экспертной валидации (§ 4.3.4).

Запуск (WSL, venv .auref; plain-скрипт, как остальные тесты TSM):
    ./.auref/bin/python modules/TSM/tests/test_validation.py

Проверяются не «не падает», а ЧИСЛА: α Криппендорфа сверяется с расчётом,
выполненным вручную по определению; ICC — с каноническими значениями
Shrout & Fleiss (1979); поправка Бенджамини–Хохберга и тест Уильямса — с
аналитически предсказуемыми случаями.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

_TSM_ROOT = Path(__file__).resolve().parents[1]  # modules/TSM
if str(_TSM_ROOT) not in sys.path:
    sys.path.insert(0, str(_TSM_ROOT))

from src.validation import (analyze, agreement_table, benjamini_hochberg,  # noqa: E402
                            bootstrap_ci, correlation_table, defect_table,
                            icc, kendall_w, krippendorff_alpha,
                            rank_correlation, ranking_analyze, williams_test)


def _close(a, b, tol=1e-6):
    return a is not None and abs(a - b) <= tol


# ── α Криппендорфа ────────────────────────────────────────────────────────

def test_alpha_perfect_agreement():
    units = [[3, 3], [4, 4], [1, 1], [5, 5]]
    assert _close(krippendorff_alpha(units), 1.0), krippendorff_alpha(units)


def test_alpha_hand_computed_ordinal():
    """Сверка с расчётом вручную по определению.

    Данные: [1,1], [2,2], [3,3], [1,2]. Матрица совпадений даёт n₁=3, n₂=3,
    n₃=2, n=8; порядковые различия δ²(1,2)=9, δ²(1,3)=30.25, δ²(2,3)=6.25.
    D_набл = 2·1·9 = 18; D_ожид = 2·(9·9) + 2·(6·30.25) + 2·(6·6.25) = 600.
    α = 1 − (n−1)·D_набл / D_ожид = 1 − 7·18/600 = 0.79.
    """
    units = [[1, 1], [2, 2], [3, 3], [1, 2]]
    alpha = krippendorff_alpha(units, level="ordinal")
    assert _close(alpha, 0.79, 1e-9), alpha


def test_alpha_systematic_disagreement_is_negative():
    # Эксперты последовательно противоположны — согласие хуже случайного.
    units = [[1, 5], [2, 4], [4, 2], [5, 1]]
    alpha = krippendorff_alpha(units)
    assert alpha is not None and alpha < 0, alpha


def test_alpha_handles_missing_values():
    units = [[3, 3, None], [4, None, 4], [2, 2, 2], [None, 5, 5]]
    alpha = krippendorff_alpha(units)
    assert _close(alpha, 1.0), alpha


def test_alpha_invariant_to_order():
    units = [[1, 2], [3, 3], [5, 4], [2, 2]]
    a = krippendorff_alpha(units)
    b = krippendorff_alpha(list(reversed(units)))
    c = krippendorff_alpha([list(reversed(u)) for u in units])
    assert _close(a, b) and _close(a, c), (a, b, c)


# ── ICC ───────────────────────────────────────────────────────────────────

def test_icc_shrout_fleiss_reference():
    """Канонический набор Shrout & Fleiss (1979): ICC(2,1)=0.290, ICC(2,4)=0.620."""
    data = [[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8],
            [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]]
    result = icc(data)
    assert result is not None
    assert _close(result["icc_single"], 0.290, 0.002), result["icc_single"]
    assert _close(result["icc_mean"], 0.620, 0.002), result["icc_mean"]
    assert result["n_items"] == 6 and result["n_raters"] == 4


def test_icc_perfect_agreement_is_one():
    data = [[1, 1], [3, 3], [5, 5], [2, 2]]
    result = icc(data)
    assert _close(result["icc_single"], 1.0, 1e-9), result


# ── Поправка на множественность ───────────────────────────────────────────

def test_benjamini_hochberg_known_values():
    assert [round(v, 6) for v in benjamini_hochberg([0.01, 0.02, 0.03, 0.04, 0.05])] \
        == [0.05, 0.05, 0.05, 0.05, 0.05]
    assert [round(v, 6) for v in benjamini_hochberg([0.001, 0.5])] == [0.002, 0.5]


def test_benjamini_hochberg_monotone_and_capped():
    adjusted = benjamini_hochberg([0.9, 0.8, 0.7])
    assert all(v <= 1.0 for v in adjusted)
    # Порядок сохраняется: большему p соответствует не меньшее скорректированное.
    assert adjusted[0] >= adjusted[1] >= adjusted[2]


def test_benjamini_hochberg_keeps_none():
    assert benjamini_hochberg([None, 0.01, None]) [0] is None


# ── Тест Уильямса (зависимые корреляции) ──────────────────────────────────

def test_williams_no_difference_is_insignificant():
    result = williams_test(0.5, 0.5, 0.8, n=60)
    assert _close(result["difference"], 0.0)
    assert _close(result["t"], 0.0) and result["p_value"] > 0.99


def test_williams_detects_advantage():
    # Q согласуется с экспертом заметно лучше базовой метрики.
    result = williams_test(0.65, 0.25, 0.7, n=60)
    assert result["t"] > 0 and result["p_value"] < 0.05, result
    assert result["df"] == 57


def test_williams_symmetric_sign():
    a = williams_test(0.65, 0.25, 0.7, n=60)
    b = williams_test(0.25, 0.65, 0.7, n=60)
    assert _close(a["t"], -b["t"], 1e-9)


# ── Корреляции ────────────────────────────────────────────────────────────

def test_rank_correlation_monotone():
    rho, p = rank_correlation([1, 2, 3, 4, 5], [2, 4, 6, 8, 10])
    assert _close(rho, 1.0) and p < 0.05
    rho, _ = rank_correlation([1, 2, 3, 4, 5], [10, 8, 6, 4, 2])
    assert _close(rho, -1.0)


def test_rank_correlation_constant_returns_none():
    rho, p = rank_correlation([1, 1, 1, 1], [1, 2, 3, 4])
    assert rho is None and p is None


def test_bootstrap_ci_brackets_estimate():
    xs = list(range(20))
    ys = [x + (1 if x % 3 else -1) for x in xs]
    rho, _ = rank_correlation(xs, ys)
    ci = bootstrap_ci(xs, ys, n_boot=400, seed=1)
    assert ci is not None and ci[0] <= rho <= ci[1], (ci, rho)


# ── Сборка таблиц ─────────────────────────────────────────────────────────

def _items(n=12):
    """Позиции, где Q монотонно связано с «качеством», а класс чередуется.

    Базовые метрики намеренно НЕ являются точной функцией Q: при |r|=1 между
    сравниваемыми метриками тест зависимых корреляций вырождается (знаменатель
    обращается в ноль) — в реальных данных такого не бывает.
    """
    items = []
    for i in range(n):
        jitter = 0.04 if i % 3 == 0 else 0.0
        items.append({
            "item_id": i + 1, "role": "core" if i < 8 else "strata",
            "class": "c1" if i % 2 == 0 else "c2",
            "auto": {"Q": 0.05 * i, "q_lex": 0.04 * i, "q_sem": 0.03 * i,
                     "q_comp": 0.5, "q_align": 0.02 * i,
                     "ROUGE-L": 0.01 * i + jitter,
                     "BERTScore": 0.5 - 0.01 * i + jitter},
        })
    return items


def _ratings(items, experts=("Э1", "Э2")):
    """Эксперты согласованно оценивают тем выше, чем выше Q."""
    ratings = []
    for i, item in enumerate(items):
        score = min(5, 1 + i // 3)
        for shift, code in enumerate(experts):
            value = max(1, min(5, score + (1 if shift and i % 4 == 0 else 0)))
            ratings.append({
                "item_id": item["item_id"], "expert": code,
                "coherence": value, "consistency": value,
                "fluency": value, "relevance": value,
                "defects": ["copying"] if item["class"] == "c2" else [],
            })
    return ratings


def test_agreement_table_shape_and_values():
    items = _items()
    rows = agreement_table(items, _ratings(items), ["Э1", "Э2"])
    assert [r["criterion"] for r in rows] == \
        ["coherence", "consistency", "fluency", "relevance", "mean"]
    assert all(r["n_raters"] == 2 for r in rows)
    assert all(r["alpha"] is not None for r in rows)
    # Эксперты почти согласны — α высокая.
    assert rows[0]["alpha"] > 0.6, rows[0]
    assert rows[-1]["alpha_level"] == "interval"


def test_correlation_table_finds_monotone_link():
    items = _items()
    table = correlation_table(items, _ratings(items), n_boot=200)
    q_mean = next(c for c in table["cells"]
                  if c["metric"] == "Q" and c["criterion"] == "mean")
    assert q_mean["rho"] > 0.9, q_mean
    assert q_mean["ci_low"] is not None and q_mean["p_adjusted"] is not None
    # BERTScore в фикстуре убывает — корреляция сильная отрицательная.
    bert = next(c for c in table["cells"]
                if c["metric"] == "BERTScore" and c["criterion"] == "mean")
    assert bert["rho"] < -0.7, bert
    # Сравнение Q с базовыми метриками — тест зависимых корреляций.
    assert {c["baseline"] for c in table["comparisons"]} == {"ROUGE-L", "BERTScore"}
    versus_bert = next(c for c in table["comparisons"]
                       if c["baseline"] == "BERTScore")
    assert versus_bert["williams"]["difference"] > 0


def test_defect_table_precision_recall():
    items = _items()
    ratings = _ratings(items)
    table = defect_table(items, ratings, {"copying": "c2"}, vote="majority")
    row_c2 = next(r for r in table["rows"] if r["class"] == "c2")
    row_c1 = next(r for r in table["rows"] if r["class"] == "c1")
    # «Копирование» отмечено ровно у позиций класса c2.
    assert _close(row_c2["precision"], 1.0) and _close(row_c2["recall"], 1.0)
    assert _close(row_c1["shares"]["copying"], 0.0)


def test_defect_vote_threshold():
    items = _items(4)
    # Недостаток отмечает только один эксперт из двух.
    ratings = []
    for item in items:
        ratings.append({"item_id": item["item_id"], "expert": "Э1",
                        "coherence": 3, "consistency": 3, "fluency": 3,
                        "relevance": 3, "defects": ["copying"]})
        ratings.append({"item_id": item["item_id"], "expert": "Э2",
                        "coherence": 3, "consistency": 3, "fluency": 3,
                        "relevance": 3, "defects": []})
    any_vote = defect_table(items, ratings, {"copying": "c2"}, vote="any")
    majority = defect_table(items, ratings, {"copying": "c2"}, vote="majority")
    assert any_vote["rows"][0]["shares"]["copying"] == 1.0
    # Большинство из двух — это один голос (ceil(2/2)=1), отметка засчитана.
    assert majority["rows"][0]["shares"]["copying"] == 1.0


def test_scatter_points_carry_figure_data():
    items = _items()
    result = analyze(items, _ratings(items), ["Э1", "Э2"], {"copying": "c2"},
                     scope="core", n_boot=0)
    points = result["points"]
    # Точки — по всей оценённой выборке, с ролью и классом у каждой.
    assert len(points) == len(items)
    first = points[0]
    assert {"item_id", "class", "role", "q", "expert_mean"} <= set(first)
    assert {p["role"] for p in points} == {"core", "strata"}
    # Значения согласованы с исходными данными.
    assert all(1 <= p["expert_mean"] <= 5 for p in points)
    assert all(p["q"] is not None for p in points)


def test_analyze_scope_core_vs_all():
    items = _items()
    ratings = _ratings(items)
    core = analyze(items, ratings, ["Э1", "Э2"], {"copying": "c2"},
                   scope="core", n_boot=100)
    every = analyze(items, ratings, ["Э1", "Э2"], {"copying": "c2"},
                    scope="all", n_boot=100)
    assert core["n_items_correlated"] == 8      # только ядро
    assert every["n_items_correlated"] == 12    # вся выборка
    assert core["n_items_total"] == 12
    assert any("ядре" in n for n in core["notes"])
    assert any("ROUGE-L и BERTScore" in n for n in core["notes"])
    assert core["agreement"] and core["correlations"]["cells"] and core["defects"]["rows"]


# ── Ранжирование (kind='ranking') ─────────────────────────────────────────

def test_kendall_w_perfect_and_none():
    # Два эксперта дают одинаковый порядок 4 объектов — полное согласие.
    assert _close(kendall_w([[1, 2, 3, 4], [1, 2, 3, 4]]), 1.0)
    # Встречный порядок при двух экспертах → W = 0 (суммы рангов равны).
    assert _close(kendall_w([[1, 2, 3, 4], [4, 3, 2, 1]]), 0.0)
    # Недостаточно данных.
    assert kendall_w([[1, 2, 3]]) is None


def test_kendall_w_hand_value():
    """Три эксперта, объекты B<A<C у всех, но с перестановкой у третьего.

    Ранги (объекты A,B,C): Э1 [2,1,3], Э2 [2,1,3], Э3 [1,2,3].
    Суммы рангов: A=5, B=4, C=9; среднее 6; S=(5-6)²+(4-6)²+(9-6)²=1+4+9=14.
    W = 12·14 / (3²·(3³−3)) = 168 / (9·24) = 168/216 = 0.7778.
    """
    w = kendall_w([[2, 1, 3], [2, 1, 3], [1, 2, 3]])
    assert _close(w, 0.777778, 1e-5), w


def _ranking_docs(metric_matches_expert=True):
    """Три документа по три реферата; Q согласовано (или нет) с экспертом."""
    docs = []
    for d in range(3):
        cands = []
        for slot in range(3):
            # Q убывает со slot; «истинно лучший» — slot 0.
            q = 0.9 - 0.2 * slot
            cands.append({"cand_id": d * 10 + slot,
                          "auto": {"Q": q, "ROUGE-L": q if metric_matches_expert else 1 - q,
                                   "BERTScore": 0.5}})
        # Эксперты ранжируют по slot (1 — лучший), т.е. согласны с Q.
        r1 = {str(d * 10 + s): s + 1 for s in range(3)}
        r2 = {str(d * 10 + s): s + 1 for s in range(3)}
        docs.append({"item_id": d, "candidates": cands,
                     "rankings": [{"expert": "Э1", "ranks": r1},
                                  {"expert": "Э2", "ranks": r2}]})
    return docs


def test_ranking_analyze_perfect_agreement():
    result = ranking_analyze(_ranking_docs(True), n_boot=0)
    assert result["kind"] == "ranking"
    assert result["n_documents"] == 3 and result["n_documents_ranked"] == 3
    assert result["experts"] == ["Э1", "Э2"]
    # Эксперты дают одинаковый порядок → W = 1.
    assert _close(result["agreement"]["kendall_w_mean"], 1.0)
    q_row = next(m for m in result["metrics"] if m["metric"] == "Q")
    # Q полностью воспроизводит порядок эксперта.
    assert _close(q_row["mean_rho"], 1.0) and q_row["pairwise_accuracy"] == 1.0
    assert q_row["n_pairs"] == 9          # 3 документа × 3 пары


def test_ranking_analyze_disagreement():
    result = ranking_analyze(_ranking_docs(metric_matches_expert=False), n_boot=0)
    rouge = next(m for m in result["metrics"] if m["metric"] == "ROUGE-L")
    # ROUGE в фикстуре обратна эксперту → согласие рушится.
    assert rouge["pairwise_accuracy"] == 0.0
    assert rouge["mean_rho"] < 0


def test_ranking_pairwise_handles_pairs_of_two():
    # Документы по ДВА реферата: ρ Спирмена не определён, но точность считается.
    docs = [{"item_id": 0,
             "candidates": [{"cand_id": 1, "auto": {"Q": 0.8}},
                            {"cand_id": 2, "auto": {"Q": 0.4}}],
             "rankings": [{"expert": "Э1", "ranks": {"1": 1, "2": 2}}]}]
    result = ranking_analyze(docs, n_boot=0)
    q_row = next(m for m in result["metrics"] if m["metric"] == "Q")
    assert q_row["mean_rho"] is None           # пар из двух — ρ не определён
    assert q_row["pairwise_accuracy"] == 1.0 and q_row["n_pairs"] == 1


def test_ranking_ties_excluded_from_pairs():
    # Эксперт признал два реферата равными (ничья) — пара исключается.
    docs = [{"item_id": 0,
             "candidates": [{"cand_id": 1, "auto": {"Q": 0.8}},
                            {"cand_id": 2, "auto": {"Q": 0.4}},
                            {"cand_id": 3, "auto": {"Q": 0.6}}],
             "rankings": [{"expert": "Э1", "ranks": {"1": 1, "2": 1, "3": 2}}]}]
    result = ranking_analyze(docs, n_boot=0)
    q_row = next(m for m in result["metrics"] if m["metric"] == "Q")
    # Пары (1,2) ничья у эксперта — исключена; остаются (1,3) и (2,3) = 2 пары.
    assert q_row["n_pairs"] == 2


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"PASS  {test.__name__}")
        except Exception as exc:                       # noqa: BLE001
            failed += 1
            print(f"FAIL  {test.__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
