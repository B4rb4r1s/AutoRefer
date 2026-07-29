"""test_expert.py — отбор выборки для экспертной валидации (§ 4.3.4).

Запуск (WSL, venv .auref; plain-скрипт или pytest):
    ./.auref/bin/python portal/tests/test_expert.py

Логика отбора чистая (без БД и сети): проверяются размеры частей с
пропорциональным масштабированием, случайность ядра, добор редких классов с
балансировкой по моделям, якоря, детерминизм по seed и порядок предъявления.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

_PORTAL_ROOT = Path(__file__).resolve().parents[1]  # portal/
if str(_PORTAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_PORTAL_ROOT))

from src.expert import (BASE_PROPORTIONS, DEFAULT_DEFECTS,  # noqa: E402
                        build_sample, expert_order, resolve_sizes, sample_stats)

# Синтетический пул: c1 доминирует, c5/c6 редкие — как в реальном корпусе.
_CLASS_PLAN = [("c1", 120), ("c2", 40), ("c3", 25), ("c4", 15), ("c5", 6), ("c6", 4)]
_MODELS = ["m1", "m2", "m3"]


def _pool() -> list[dict]:
    rows, abstract_id = [], 1000
    for cls, count in _CLASS_PLAN:
        for i in range(count):
            rows.append({
                "abstract_id": abstract_id, "publication_id": 500 + abstract_id,
                "run_id": abstract_id, "stratum": cls, "q": 0.8,
                "z": {"lex": 0.5, "sem": -0.5, "comp": 0.2},
                "model": _MODELS[i % len(_MODELS)], "backend": "ollama",
            })
            abstract_id += 1
    # Несколько заведомо предельных случаев (кандидаты в вырожденные якоря).
    for k in range(3):
        rows.append({
            "abstract_id": 9000 + k, "publication_id": 9500 + k, "run_id": 9000 + k,
            "stratum": "c3", "q": 0.05,
            "z": {"lex": -1.0, "sem": -6.0 - k, "comp": 0.1},
            "model": "mBART", "backend": "transformers",
        })
    return rows


def _authors() -> list[dict]:
    return [{"abstract_id": 20000 + i, "publication_id": 500 + i, "run_id": None,
             "stratum": None, "q": None, "z": None, "model": "author",
             "backend": None} for i in range(30)]


# ── Размеры частей выборки ────────────────────────────────────────────────

def test_sizes_without_total_kept_as_is():
    assert resolve_sizes(70, 20, 10) == (70, 20, 10)
    assert resolve_sizes(50, 20, 10) == (50, 20, 10)


def test_sizes_scaled_proportionally():
    # Базовые 70/20/10 при общем объёме 80 → 56/16/8 (пример из обсуждения).
    assert resolve_sizes(*BASE_PROPORTIONS, total=80) == (56, 16, 8)
    assert resolve_sizes(*BASE_PROPORTIONS, total=100) == (70, 20, 10)
    assert resolve_sizes(*BASE_PROPORTIONS, total=90) == (63, 18, 9)


def test_sizes_remainder_distributed_and_total_exact():
    for total in range(10, 120):
        parts = resolve_sizes(*BASE_PROPORTIONS, total=total)
        assert sum(parts) == total, (total, parts)


def test_pure_stratified_mode():
    # Ядро 0 — «чисто стратифицированный» режим.
    assert resolve_sizes(0, 20, 10) == (0, 20, 10)
    assert resolve_sizes(0, 20, 10, total=60) == (0, 40, 20)


# ── Отбор выборки ─────────────────────────────────────────────────────────

def test_sample_sizes_and_roles():
    items = build_sample(_pool(), _authors(), core=50, strata=20, anchors=10, seed=7)
    roles = Counter(i["role"] for i in items)
    assert roles["core"] == 50
    assert roles["strata"] == 20
    assert roles["anchor_author"] == 5 and roles["anchor_degenerate"] == 5
    assert len(items) == 80
    # Без повторов: один реферат не может попасть в выборку дважды.
    ids = [i["abstract_id"] for i in items]
    assert len(set(ids)) == len(ids)


def test_core_is_random_not_balanced():
    """Ядро — несмещённая случайная выборка: доли классов близки к корпусным."""
    items = build_sample(_pool(), _authors(), core=100, strata=0, anchors=0, seed=1)
    core_classes = Counter(i["stratum"] for i in items if i["role"] == "core")
    # c1 составляет ~57% пула и должен доминировать и в ядре (никакого
    # выравнивания), но не быть единственным.
    assert core_classes["c1"] > core_classes["c2"] > 0
    assert core_classes["c1"] / sum(core_classes.values()) > 0.4


def test_strata_fills_rare_classes():
    items = build_sample(_pool(), _authors(), core=10, strata=20, anchors=0,
                         min_per_class=10, seed=3)
    counts = Counter(i["stratum"] for i in items if i["role"] in ("core", "strata"))
    # Редкие классы добраны до предела наличия в пуле (c5 — 6, c6 — 4).
    assert counts["c5"] >= 5 and counts["c6"] >= 3
    # Добор не выбирает больше, чем есть в пуле.
    assert counts["c6"] <= 4


def test_strata_balances_models():
    """Внутри страты ни одна модель не должна доминировать."""
    items = build_sample(_pool(), _authors(), core=0, strata=24, anchors=0,
                         min_per_class=10, seed=5)
    strata = [i for i in items if i["role"] == "strata"]
    for cls in {i["stratum"] for i in strata}:
        models = Counter(i["model"] for i in strata if i["stratum"] == cls)
        if sum(models.values()) >= 3 and len(models) > 1:
            # Разница между самой частой и самой редкой моделью — не больше 1.
            assert max(models.values()) - min(models.values()) <= 1, (cls, models)


def test_degenerate_anchors_are_extreme():
    items = build_sample(_pool(), _authors(), core=10, strata=0, anchors=6, seed=11)
    degenerate = [i for i in items if i["role"] == "anchor_degenerate"]
    assert len(degenerate) == 3
    # Предельные случаи — с наибольшим |z| (в фикстуре это z_sem ≈ −6…−8).
    assert all(abs(i["z"]["sem"]) >= 6.0 for i in degenerate), degenerate


def test_author_anchors_from_author_pool():
    items = build_sample(_pool(), _authors(), core=10, strata=0, anchors=6, seed=11)
    authors = [i for i in items if i["role"] == "anchor_author"]
    assert len(authors) == 3
    assert all(i["model"] == "author" for i in authors)
    assert all(i["abstract_id"] >= 20000 for i in authors)


def test_sampling_is_deterministic_by_seed():
    a = build_sample(_pool(), _authors(), core=30, strata=10, anchors=6, seed=42)
    b = build_sample(_pool(), _authors(), core=30, strata=10, anchors=6, seed=42)
    c = build_sample(_pool(), _authors(), core=30, strata=10, anchors=6, seed=43)
    ids = lambda s: [i["abstract_id"] for i in s]      # noqa: E731
    assert ids(a) == ids(b), "тот же seed обязан давать ту же выборку"
    assert ids(a) != ids(c), "разный seed должен давать другую выборку"


def test_sample_smaller_than_request_when_pool_short():
    small = _pool()[:5]
    items = build_sample(small, _authors()[:2], core=50, strata=20, anchors=4, seed=1)
    assert len(items) <= 5 + 2


def test_sample_stats_summary():
    items = build_sample(_pool(), _authors(), core=40, strata=15, anchors=10, seed=9)
    stats = sample_stats(items)
    assert stats["total"] == len(items)
    assert stats["by_role"]["core"] == 40
    assert sum(stats["by_class"].values()) > 0


# ── Полный режим (анкета по всему исследованию) ───────────────────────────

def test_full_mode_takes_entire_pool():
    pool = _pool()
    items = build_sample(pool, _authors(), full=True)
    # Все машинные рефераты как позиции роли «full»; якоря/страты не берутся.
    assert len(items) == len(pool)
    assert {i["role"] for i in items} == {"full"}
    assert {i["abstract_id"] for i in items} == {r["abstract_id"] for r in pool}


def test_full_mode_dedups_by_abstract():
    pool = _pool()
    dup = dict(pool[0])                       # тот же abstract_id второй раз
    items = build_sample(pool + [dup], [], full=True)
    assert len(items) == len(pool)            # дубль исключён


# ── Порядок предъявления ──────────────────────────────────────────────────

def test_expert_order_differs_and_is_deterministic():
    item_ids = list(range(1, 41))
    a1 = expert_order(item_ids, seed=5, code="Э1")
    a2 = expert_order(item_ids, seed=5, code="Э1")
    b = expert_order(item_ids, seed=5, code="Э2")
    assert a1 == a2, "порядок эксперта воспроизводим"
    assert a1 != b, "у разных экспертов свой порядок предъявления"
    assert sorted(a1) == item_ids and sorted(b) == item_ids
    assert a1 != item_ids, "порядок должен отличаться от исходного"


def test_defect_checklist_covers_diagnostic_classes():
    classes = {d["class"] for d in DEFAULT_DEFECTS}
    assert {"c2", "c3", "c4", "c5", "c6", "c7"} <= classes
    assert all(d["code"] and d["title"] for d in DEFAULT_DEFECTS)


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
