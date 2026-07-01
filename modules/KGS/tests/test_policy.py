"""test_policy.py — тесты корректирующей политики π Ф3 (без модели/TSM).

Запуск (plain-скрипт):
    ./.auref/bin/python modules/KGS/tests/test_policy.py

Проверяет таблицу класс→действие (c1…c7), адаптивные шаги, механизмы
устойчивости (осцилляция → смягчение, застой → смена формата, сброс c7) и
гарантию θ ∈ Θ (clamp).
"""

from __future__ import annotations

import sys
from pathlib import Path

_KGS_ROOT = Path(__file__).resolve().parents[1]  # modules/KGS
if str(_KGS_ROOT) not in sys.path:
    sys.path.insert(0, str(_KGS_ROOT))

from src.config import settings  # noqa: E402
from src.policy import apply_policy, clamp_theta, safe_theta  # noqa: E402
from src.schemas import Theta, ZScores  # noqa: E402


def _z(lex=0.0, sem=0.0, comp=0.0) -> ZScores:
    return ZScores(lex=lex, sem=sem, comp=comp)


def _in_theta_space(t: Theta) -> bool:
    if not (settings.k_min <= t.k <= settings.k_max):
        return False
    if not (settings.tau_min <= t.temperature <= settings.tau_max):
        return False
    if t.target_words is not None:
        lo = max(int(settings.s0 * settings.target_words_min_factor),
                 settings.target_words_floor)
        hi = int(settings.s0 * settings.target_words_max_factor)
        if not (lo <= t.target_words <= hi):
            return False
    return True


def test_c1_is_noop():
    t = Theta()
    assert apply_policy(t, "c1", _z()) == t


def test_c2_copying():
    t = apply_policy(Theta(), "c2", _z(lex=1.0))
    assert t.instruction == "INSTR_PARAPHRASE"
    assert t.k < 15 and t.temperature > 0.3   # снизить k, повысить τ


def test_c3_sem_incomplete():
    t = apply_policy(Theta(), "c3", _z(sem=-1.0))
    assert t.instruction == "INSTR_TERMS" and t.fmt == "FMT_GLOSSARY"
    assert t.k > 15


def test_c4_lex_incomplete():
    t = apply_policy(Theta(target_words=150), "c4", _z(lex=-1.0))
    assert t.instruction == "INSTR_PRESERVE" and t.fmt == "FMT_VERBATIM"
    assert t.k > 15 and t.target_words > 150 and t.temperature < 0.3


def test_c5_redundant():
    t = apply_policy(Theta(target_words=150), "c5", _z(comp=1.5))
    assert t.instruction == "INSTR_CONCISE"
    assert t.target_words < 150 and t.k < 15


def test_c6_incomplete():
    t = apply_policy(Theta(target_words=150), "c6", _z(comp=-1.5))
    assert t.instruction == "INSTR_EXPAND"
    assert t.target_words > 150 and t.k > 15


def test_c7_reset_to_safe():
    t = apply_policy(
        Theta(instruction="INSTR_TERMS", fmt="FMT_GLOSSARY", k=25, temperature=0.7,
              target_words=250),
        "c7", _z(sem=2.0),
    )
    s = safe_theta()
    assert (t.instruction, t.fmt, t.k, t.temperature, t.target_words) == (
        s.instruction, s.fmt, s.k, s.temperature, s.target_words)


def test_c7_rotate_on_repeat():
    # Из θ_safe при повторном c7 — ротация формата (не остаётся FMT_LIST).
    t = apply_policy(Theta(), "c7", _z(sem=2.0), class_history=["c7"])
    assert t.fmt == "FMT_INSTRUCTION" and abs(t.temperature - 0.4) < 1e-6


def test_oscillation_softens_step():
    no_osc = apply_policy(Theta(), "c3", _z(sem=-1.0), class_history=[])
    osc = apply_policy(Theta(), "c3", _z(sem=-1.0), class_history=["c2"])  # пара (c2,c3)
    assert osc.k < no_osc.k   # смягчённый Δk при осцилляции


def test_stuck_alternates_format():
    # Повтор c4 (застой) при fmt=FMT_VERBATIM → переключение на FMT_GLOSSARY.
    t = apply_policy(Theta(fmt="FMT_VERBATIM"), "c4", _z(lex=-1.0), class_history=["c4"])
    assert t.fmt == "FMT_GLOSSARY"


def test_clamp_guarantee_all_classes():
    for cls in ("c2", "c3", "c4", "c5", "c6", "c7"):
        t = apply_policy(Theta(target_words=150), cls, _z(lex=5, sem=-5, comp=5))
        assert _in_theta_space(t), f"{cls}: θ вне Θ: {t}"


def test_clamp_theta_corridor():
    assert clamp_theta(Theta(target_words=50)).target_words == 75
    assert clamp_theta(Theta(target_words=10000)).target_words == 300
    assert clamp_theta(Theta(target_words=150)).target_words == 150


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
