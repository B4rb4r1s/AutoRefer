"""test_loop.py — тесты итерационного цикла Ф3 (на заглушках, без GPU/TSM).

Запуск (plain-скрипт):
    ./.auref/bin/python modules/KGS/tests/test_loop.py

Проверяет цикл end-to-end на DummyGenerator/RecordingGenerator и управляемой
заглушке TSM (ScriptedTSM): однопроходный режим, best-so-far, условия останова
(c1 / T_max / стагнация / stuck-θ), флаги use_keywords и revise (E5), форму ответа.
"""

from __future__ import annotations

import sys
from pathlib import Path

_KGS_ROOT = Path(__file__).resolve().parents[1]  # modules/KGS
if str(_KGS_ROOT) not in sys.path:
    sys.path.insert(0, str(_KGS_ROOT))

import src.loop as loopmod  # noqa: E402
from src.generator import DummyGenerator  # noqa: E402
from src.loop import (  # noqa: E402
    STOP_SINGLE_PASS,
    STOP_STAGNATION,
    STOP_STUCK_THETA,
    STOP_T_MAX,
    STOP_TARGET,
    run_loop,
)
from src.modes import ResolvedRun  # noqa: E402
from src.schemas import RunPrompts, Theta, ZScores  # noqa: E402
from src.tsm_client import DiagnoseResult  # noqa: E402


class ScriptedTSM:
    """Заглушка TSM с заданной последовательностью (class, q) — повторяет последний."""

    def __init__(self, steps):
        self.steps = steps
        self.i = 0
        self.target_words_seen = []                  # цель на каждой диагностике

    def diagnose(self, original_text, summary_text, profile_id,
                 publication_id=None, abstract_id=None,
                 target_words=None) -> DiagnoseResult:
        self.last_target_words = target_words        # для проверки проброса цели
        self.target_words_seen.append(target_words)
        cls, q = self.steps[min(self.i, len(self.steps) - 1)]
        self.i += 1
        return DiagnoseResult(z=ZScores(lex=0.0, sem=0.0, comp=0.0), diag_class=cls, q=q)


class RecordingGenerator:
    """Генератор, запоминающий переданные messages (для проверки промптов)."""

    id = "rec"
    backend = "dummy"

    def __init__(self):
        self.calls = []

    def generate(self, messages, decoding) -> str:
        self.calls.append(messages)
        return "Русский реферат достаточной длины про метод и результаты."


def _run(**over) -> ResolvedRun:
    base = dict(
        original_text="Документ про метод и результаты.", profile_id="p",
        theta0=Theta(), t_max=5, use_keywords=True, use_feedback=True,
        revise=False, keywords=["kw0", "kw1", "kw2"],
    )
    base.update(over)
    return ResolvedRun(**base)


def test_single_pass():
    resp = run_loop(DummyGenerator(), ScriptedTSM([("c3", 0.5)]), _run(use_feedback=False))
    assert resp.total_iterations == 1
    assert resp.stop_reason == STOP_T_MAX
    assert resp.best_iteration == 0
    assert resp.best_summary == resp.trajectory[0].summary_text
    assert resp.reached_target is False


def test_iterative_best_so_far():
    tsm = ScriptedTSM([("c3", 0.2), ("c3", 0.5), ("c3", 0.9), ("c3", 0.4), ("c3", 0.3)])
    resp = run_loop(DummyGenerator(), tsm, _run())
    assert resp.total_iterations == 5
    assert resp.stop_reason == STOP_T_MAX
    assert abs(resp.best_q - 0.9) < 1e-9 and resp.best_iteration == 2
    assert resp.best_summary == resp.trajectory[2].summary_text


def test_target_stop():
    resp = run_loop(DummyGenerator(), ScriptedTSM([("c2", 0.4), ("c1", 0.95)]), _run())
    assert resp.stop_reason == STOP_TARGET
    assert resp.reached_target is True
    assert resp.total_iterations == 2 and resp.best_iteration == 1


def test_english_single_pass_no_diagnosis():
    # lang=en: один проход, TSM НЕ вызывается, диагноз (класс/Q/z) пуст.
    tsm = ScriptedTSM([("c1", 0.9)])
    resp = run_loop(DummyGenerator(), tsm,
                    _run(lang="en", diagnose=False, use_feedback=False))
    assert resp.total_iterations == 1
    assert resp.stop_reason == STOP_SINGLE_PASS
    assert resp.best_q is None and resp.reached_target is None
    rec = resp.trajectory[0]
    assert rec.diag_class is None and rec.q is None and rec.z is None
    assert tsm.i == 0, "TSM /diagnose не должен вызываться при lang=en"
    assert resp.resolved["lang"] == "en" and resp.resolved["diagnose"] is False
    assert resp.best_summary == rec.summary_text


def test_target_words_forwarded_to_tsm():
    # Заданная оператором цель доходит до TSM (нормировка сжатия от цели, а не
    # от корпусного среднего): реферат короче цели → «избыточное сжатие».
    tsm = ScriptedTSM([("c1", 0.95)])
    run_loop(DummyGenerator(), tsm,
             _run(use_feedback=False, theta0=Theta(target_words=250)))
    assert tsm.last_target_words == 250
    # Без явной цели — не подставляем (TSM останется на корпусном среднем).
    tsm2 = ScriptedTSM([("c1", 0.95)])
    run_loop(DummyGenerator(), tsm2, _run(use_feedback=False))
    assert tsm2.last_target_words is None


def test_eval_target_is_original_not_drifted():
    # Политика раздувает target_words для ГЕНЕРАЦИИ, но ОЦЕНКА (Q/класс) всегда
    # идёт от ИСХОДНОЙ цели оператора (θ₀), а не от уплывшего theta.target_words.
    def _inflating(theta, cls, z, hist, **kwargs):
        return theta.model_copy(update={"target_words": (theta.target_words or 0) + 100})
    orig = loopmod.apply_policy
    loopmod.apply_policy = _inflating
    try:
        tsm = ScriptedTSM([("c6", 0.2), ("c6", 0.5)])
        run_loop(DummyGenerator(), tsm, _run(t_max=2, theta0=Theta(target_words=300)))
    finally:
        loopmod.apply_policy = orig
    # θ уплыла (300→400→…), но каждая диагностика — относительно исходных 300.
    assert len(tsm.target_words_seen) >= 2
    assert set(tsm.target_words_seen) == {300}, tsm.target_words_seen


def test_stagnation_stop():
    tsm = ScriptedTSM([("c3", 0.5)] * 6)   # плоский Q
    resp = run_loop(DummyGenerator(), tsm, _run())
    assert resp.stop_reason == STOP_STAGNATION
    assert resp.total_iterations == 4      # окно 3: срабатывает на t=3


def test_stuck_theta_stop():
    # Политика-идентичность → θ не меняется, revise=False → останов stuck.
    orig = loopmod.apply_policy
    loopmod.apply_policy = lambda theta, *a, **k: theta
    try:
        resp = run_loop(DummyGenerator(), ScriptedTSM([("c3", 0.5)] * 5), _run())
    finally:
        loopmod.apply_policy = orig
    assert resp.stop_reason == STOP_STUCK_THETA
    assert resp.total_iterations == 1


def test_use_keywords_false_omits_terms():
    gen = RecordingGenerator()
    run_loop(gen, ScriptedTSM([("c3", 0.5)]), _run(use_feedback=False, use_keywords=False))
    user = gen.calls[0][1]["content"]
    assert "kw0" not in user and "Ключевые термины" not in user


def test_revise_passes_previous_draft():
    gen = RecordingGenerator()
    run_loop(gen, ScriptedTSM([("c5", 0.4), ("c5", 0.4)]), _run(revise=True, t_max=2))
    assert len(gen.calls) == 2
    # На итерации 1 использован шаблон ревизии (виден черновик).
    assert "черновик" in gen.calls[1][1]["content"].lower()
    assert "черновик" not in gen.calls[0][1]["content"].lower()


def test_revise_keeps_aspect_on_both_iterations():
    gen = RecordingGenerator()
    tsm = ScriptedTSM([("c5", 0.4), ("c5", 0.4)])
    prompts = RunPrompts(system="Системная инструкция.", user="Передай выводы в {target_words} словах.")
    run = _run(revise=True, t_max=2, aspect="поршневые двигатели", prompts=prompts)
    response = run_loop(gen, tsm, run)
    assert len(gen.calls) == 2
    for messages in gen.calls:
        assert messages[0]["content"].startswith("Системная инструкция.")
        assert "Передай выводы" in messages[1]["content"]
        assert "{target_words}" not in messages[1]["content"]
        assert 'Предметная область: "поршневые двигатели"' in messages[1]["content"]
        assert run.original_text in messages[1]["content"]
    assert "черновик" in gen.calls[1][1]["content"].lower()
    assert response.resolved["prompts"] == prompts.model_dump()


def test_response_shape_and_resolved():
    resp = run_loop(DummyGenerator(), ScriptedTSM([("c3", 0.5)]), _run(mode="E4"))
    assert resp.model == "dummy"
    assert resp.resolved["use_feedback"] is True and resp.resolved["mode"] == "E4"
    dumped = resp.model_dump(by_alias=True)
    assert dumped["trajectory"][0]["class"] == "c3"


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
