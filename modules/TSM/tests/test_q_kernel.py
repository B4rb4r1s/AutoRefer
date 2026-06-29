"""test_q_kernel.py — приёмка логического ядра (бриф §2).

Запуск (plain-скрипт, нужен только numpy/scipy; torch не требуется):
    ./.auref/bin/python modules/TSM/tests/test_q_kernel.py

Проверяет приёмку §2: Q=1 при z=0; симметрия при h=1 и асимметрия при h>1
(z=+2,h=2 ⇒ эффективное |g|≈1, т.е. штраф как |z|=1); уравнение порога даёт
ровно два корня; классификация однозначна и совпадает с таблицей классов.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

_TSM_ROOT = Path(__file__).resolve().parents[1]
if str(_TSM_ROOT) not in sys.path:
    sys.path.insert(0, str(_TSM_ROOT))

from src import q_kernel as qk  # noqa: E402

BETA = 2.0
H_LEX, H_SEM, H_COMP = 1.0, 2.0, 1.5


def test_q_equals_one_at_zero():
    q, comp = qk.quality(0.0, 0.0, 0.0, H_LEX, H_SEM, H_COMP, BETA)
    assert abs(q - 1.0) < 1e-12, q
    for v in comp.values():
        assert abs(v - 1.0) < 1e-12


def test_symmetry_at_h1():
    for z in (0.3, 1.0, 2.5, 4.0):
        assert abs(qk.g(z, 1.0, BETA) - z) < 1e-12
        assert abs(qk.phi(z, 1.0, BETA) - qk.phi(-z, 1.0, BETA)) < 1e-12


def test_asymmetry_at_h2():
    # Положительная полуось мягче: Φ(+2) > Φ(−2).
    assert qk.phi(2.0, 2.0, BETA) > qk.phi(-2.0, 2.0, BETA)
    # Приёмка §2: z=+2 при h=2 ⇒ эффективное |g|≈1 ⇒ штраф как при |z|=1.
    assert abs(qk.g(2.0, 2.0, BETA) - 1.0) < 0.02, qk.g(2.0, 2.0, BETA)
    assert abs(qk.phi(2.0, 2.0, BETA) - math.exp(-0.5)) < 0.01


def test_align_zero_when_lex_equals_sem():
    # q_align зависит от разности g(z_lex)−g(z_sem); при равных осях = 1.
    comp = qk.component_scores(1.3, 1.3, 0.0, 1.0, 1.0, H_COMP, BETA)
    assert abs(comp["q_align"] - 1.0) < 1e-12
    # Копирующий паттерн (z_lex>z_sem) штрафуется: q_align < 1.
    comp2 = qk.component_scores(2.0, 0.0, 0.0, H_LEX, H_SEM, H_COMP, BETA)
    assert comp2["q_align"] < 1.0


def test_threshold_two_roots_symmetric():
    q_thr = 0.6
    lo, hi = qk.solve_nu_bounds(1.0, BETA, q_thr)
    assert lo > 0 and hi > 0
    assert abs(lo - hi) < 1e-9, (lo, hi)  # симметрично при h=1
    assert abs(qk.phi(+hi, 1.0, BETA) - q_thr) < 1e-9
    assert abs(qk.phi(-lo, 1.0, BETA) - q_thr) < 1e-9
    assert abs(lo - math.sqrt(-2.0 * math.log(q_thr))) < 1e-9


def test_threshold_two_roots_asymmetric():
    q_thr = 0.6
    lo, hi = qk.solve_nu_bounds(2.0, BETA, q_thr)
    assert lo > 0 and hi > 0
    assert hi > lo, (lo, hi)  # положительная граница дальше (мягче штраф)
    assert abs(qk.phi(+hi, 2.0, BETA) - q_thr) < 1e-9
    assert abs(qk.phi(-lo, 2.0, BETA) - q_thr) < 1e-9


# Симметричные единичные границы — удобно для проверки таблицы классов.
NU = {
    "lex": {"lo": 1.0, "hi": 1.0},
    "sem": {"lo": 1.0, "hi": 1.0},
    "comp": {"lo": 1.0, "hi": 1.0},
}


def test_classification_table():
    cases = {
        "c1": (0.5, 0.5, 0.5),    # целевая зона
        "c5": (0.0, 0.0, 2.0),    # z_comp > +ν_comp_hi
        "c6": (0.0, 0.0, -2.0),   # z_comp < −ν_comp_lo
        "c3": (0.0, -2.0, 0.0),   # z_sem  < −ν_sem_lo
        "c2": (2.0, 0.0, 0.0),    # z_lex  > +ν_lex_hi
        "c4": (-2.0, 0.0, 0.0),   # z_lex  < −ν_lex_lo
        "c7": (0.0, 2.0, 0.0),    # z_sem  > +ν_sem_hi
    }
    for expected, (zl, zs, zc) in cases.items():
        got = qk.classify(zl, zs, zc, NU)
        assert got == expected, f"{expected}: ожидался {expected}, получен {got}"


def test_classification_priority():
    # Приоритет: избыточность по сжатию (rule 1) бьёт всё остальное.
    assert qk.classify(2.0, -2.0, 2.0, NU) == "c5"
    # Семантическая неполнота (rule 3) бьёт лексическое копирование (rule 4).
    assert qk.classify(2.0, -2.0, 0.0, NU) == "c3"


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {t.__name__}: {exc!r}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
