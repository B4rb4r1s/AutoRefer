"""Integration with scripted diagnostics, without model or network."""
from types import SimpleNamespace
from unittest.mock import Mock
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import settings
from src.generator import DummyGenerator
from src.loop import run_loop
from src.modes import resolve_run_config
from src.schemas import Theta, IterateRequest, ZScores
from src.selection import select_candidate
from src.tsm_client import DiagnoseResult, TSMError


def config(**kwargs):
    return resolve_run_config(IterateRequest(original_text="Текст", profile_id="p", mode="E4",
                                            keywords=list(map(str, range(30))), **kwargs))


def diagnoses(seq, scores=None):
    rows = []
    for i, c in enumerate(seq.split()):
        z = ZScores(lex=2 if c == "c2" else -2, sem=-2, comp=-2 if c == "c6" else 2)
        rows.append(DiagnoseResult(z, c, scores[i] if scores else .5, profile_revision="v1"))
    tsm = Mock()
    tsm.diagnose.side_effect = rows
    return tsm


def trace(seq, **opts):
    return run_loop(DummyGenerator(), diagnoses(seq + " c1"), config(**opts)).trajectory


@pytest.mark.parametrize("seq,expected", [
    ("c2 c2", [15, 5, 5]), ("c2 c3", [15, 5, 10]), ("c2 c4", [15, 5, 10]),
    ("c3 c2", [15, 25, 20]), ("c4 c2", [15, 25, 20]),
    ("c5 c6", [15, 5, 10]), ("c6 c5", [15, 25, 20])])
def test_control_history(seq, expected):
    path = trace(seq, theta0=Theta(target_words=150))
    assert [r.diag_class for r in path] == seq.split() + ["c1"]
    assert [r.theta.k for r in path] == expected
    if seq == "c2 c2":
        assert [r.theta.fmt for r in path] == ["FMT_LIST", "FMT_LIST", "FMT_INSTRUCTION"]
    if seq.startswith(("c5", "c6")):
        assert [r.theta.target_words for r in path] == (
            [150, 106, 128] if seq == "c5 c6" else [150, 194, 172])


@pytest.mark.parametrize("changed", [False, True])
def test_c7(changed):
    start = Theta(k=25, temperature=.7, target_words=220) if changed else Theta()
    path = trace("c7 c7", theta0=start)
    assert path[1].theta == (Theta() if changed else Theta(k=10, target_words=150))
    assert path[2].theta.fmt == ("FMT_INSTRUCTION" if changed else "FMT_WEIGHTED")
    assert path[2].theta.temperature == (.4 if changed else .5)


def test_control_target_overrides_and_db(monkeypatch):
    from src import api
    tsm = diagnoses("c7 c7 c1", [.95, .6, .7])
    start = Theta(target_words=450, instruction_text="Своя", user_template="Текст {target_words}",
                  format_template="Блок {keywords}")
    run = config(theta0=start, publication_id=1, selection_strategy="R1")
    gen = Mock(spec=DummyGenerator(), id="m", backend="dummy")
    gen.generate.side_effect = ["первый", "второй", "третий"]
    result = run_loop(gen, tsm, run)
    assert [r.theta.target_words for r in result.trajectory] == [300, None, 150]
    for call in gen.generate.call_args_list:
        system, user = call.args[0]
        assert system["content"] == "Своя" and "Блок 0" in user["content"]
        assert user["content"].startswith("Текст ")
    assert all(c.kwargs["target_words"] == 450 for c in tsm.diagnose.call_args_list)
    writer, persist = Mock(), Mock()
    monkeypatch.setattr(api.db, "get_writer", lambda _: writer)
    monkeypatch.setattr(api, "_tsm_client", persist)
    api._persist_best(run, result, gen)
    _, _, text, meta = writer.write_best.call_args.args
    assert (text, meta["q"], meta["class"], meta["best_q"]) == ("третий", .7, "c1", .95)
    assert persist.diagnose.call_args.kwargs["target_words"] == 450
    assert persist.diagnose.call_args.kwargs["expected_revision"] == "v1"


def test_ineffective_action_and_bounds():
    th = Theta(instruction="INSTR_TERMS", temperature=.1, k=25)
    r = run_loop(DummyGenerator(), diagnoses("c3"), config(use_keywords=False, theta0=th))
    assert r.stop_reason == "unchanged_request"
    assert r.trajectory[0].theta_changed and not r.trajectory[0].request_changed
    assert trace("c3", theta0=th)[1].theta.k == 30
    assert trace("c5", theta0=Theta(target_words=80))[1].theta.target_words == 75
    assert trace("c2", theta0=Theta(temperature=.8))[1].theta.temperature == .9
    assert trace("c6", theta0=Theta(target_words=295))[1].theta.target_words == 300


def test_strategy_has_no_control_effect():
    a, b = [run_loop(DummyGenerator(), diagnoses("c5 c6 c1", [.9, .8, .7]),
                     config(selection_strategy=s)) for s in ("R0", "R1")]
    assert a.best_iteration == b.best_iteration == a.selected_iteration == 0
    assert b.selected_iteration == 2 and b.selected_q == .7 and b.best_q == .9
    assert a.selected_class == "c5" and b.selected_class == a.last_class == "c1"
    assert a.stop_reason == b.stop_reason == "reached_target"
    assert a.ever_reached_target and a.reached_target and a.policy_version == b.policy_version
    assert [(r.theta, r.action) for r in a.trajectory] == [(r.theta, r.action) for r in b.trajectory]


def test_selection_ties_missing_and_fallback():
    def row(i, q, cls="c1", error=None):
        return SimpleNamespace(iteration=i, q=q, diag_class=cls, error=error)
    rows = [row(3, .9, "c3"), row(1, .9, "c2"), row(2, None),
            row(0, 1, error="failed"), row(4, float("nan"))]
    for strategy in ("R0", "R1"):
        assert select_candidate(rows, strategy).iteration == 1
        with pytest.raises(ValueError):
            select_candidate(rows[2:], strategy)
    rows.extend([row(9, .8), row(6, .8), row(5, .6)])
    assert select_candidate(rows, "R1").iteration == 6
    assert select_candidate(rows).iteration == 1
    r = run_loop(DummyGenerator(), None, config(lang="en", selection_strategy="R1"))
    assert r.selected_iteration == 0 and r.selected_summary and r.selected_q is None
    assert r.ever_reached_target is r.reached_target is r.last_class is None


@pytest.mark.parametrize("cls,threshold,limit,expected", [
    ("c1", .5, 2, "reached_target"), ("c5", .5, 2, "q_early_stop"),
    ("c5", None, 2, "t_max_reached"), ("c5", None, 3, "stagnation")])
def test_priority(cls, threshold, limit, expected):
    cfg = settings.model_copy(update=dict(stagnation_window=1, q_early_stop=threshold))
    r = run_loop(DummyGenerator(), diagnoses("c5 " + cls, [.499, .5]),
                 config(t_max=limit, theta0=Theta(target_words=90)), cfg)
    assert r.stop_reason == expected


def test_revision_and_invalid_q():
    tsm = diagnoses("c5 c1")
    rows = list(tsm.diagnose.side_effect)
    rows[1].profile_revision = "v2"
    tsm.diagnose.side_effect = rows
    with pytest.raises(TSMError) as err:
        run_loop(DummyGenerator(), tsm, config())
    assert len(err.value.trajectory) == 1
    assert tsm.diagnose.call_args.kwargs["expected_revision"] == "v1"
    for q in (None, float("nan"), 1.1):
        with pytest.raises(TSMError):
            run_loop(DummyGenerator(), diagnoses("c1", [q]), config())


def test_settings_and_custom_safe_profile():
    from src.config import Settings
    with pytest.raises(ValueError):
        Settings(k_min=20, k0=10)
    cfg = Settings(k0=20, tau0=.4, fmt0="FMT_GLOSSARY", instruction0="INSTR_TERMS")
    path = run_loop(DummyGenerator(), diagnoses("c7 c1"), config(theta0=Theta(k=5)), cfg).trajectory
    assert path[1].theta == Theta(k=20, temperature=.4, fmt="FMT_GLOSSARY", instruction="INSTR_TERMS")


@pytest.mark.parametrize("fails", [True, False])
def test_final_persist_log(monkeypatch, fails):
    from src import api
    writer, persist = Mock(), Mock()
    writer.write_best.return_value = 22
    if fails:
        persist.diagnose.side_effect = TSMError("unavailable")
    monkeypatch.setattr(api.db, "get_writer", lambda _: writer)
    monkeypatch.setattr(api, "_tsm_client", persist)
    gen, run = DummyGenerator(), config(publication_id=1)
    result = run_loop(gen, diagnoses("c1"), run)
    assert api._persist_best(run, result, gen) == 22
    preliminary = writer.write_best.call_args.args[3]
    assert preliminary["accounting_stage"] == "before_tsm_persist"
    writer.finalize_accounting.assert_called_once_with(22, result.accounting)
    log = result.accounting
    assert log["service_requests"] == len(log["services"]) == preliminary["accounting"]["service_requests"] + 1
    event = log["services"][-1]
    assert event["service"] == "tsm/persist" and event["seconds"] >= 0
    assert event.get("error") == ("TSMError" if fails else None)
