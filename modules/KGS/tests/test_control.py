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


def test_ineffective_action_and_bounds():
    th = Theta(instruction="INSTR_TERMS", temperature=.1, k=25)
    r = run_loop(DummyGenerator(), diagnoses("c3"), config(use_keywords=False, theta0=th))
    assert r.stop_reason == "unchanged_request"
    assert r.trajectory[0].theta_changed and not r.trajectory[0].request_changed
    assert trace("c3", theta0=th)[1].theta.k == 30
    assert trace("c5", theta0=Theta(target_words=80))[1].theta.target_words == 75
    assert trace("c2", theta0=Theta(temperature=.8))[1].theta.temperature == .9
    assert trace("c6", theta0=Theta(target_words=295))[1].theta.target_words == 300
