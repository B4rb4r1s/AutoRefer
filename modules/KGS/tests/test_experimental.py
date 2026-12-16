"""Paired budgets with mocked HTTP and TSM. No live services."""
from unittest.mock import Mock

import httpx
import pytest

from test_control import config, diagnoses
from test_dispatch import ollama
from src.accounting import BudgetExceeded
from src.comparison import ARMS, run_comparison
from src.config import settings
from src.generator import OllamaGenerator
from src.modes import MODE_PRESETS
from src.schemas import Theta


def experiment(monkeypatch, seq="c5 c6 c1", budget=5, cfg=settings, responses=None, **kw):
    post = Mock(side_effect=responses or [ollama() for _ in range(13)])
    monkeypatch.setattr(httpx, "post", post)
    gen = OllamaGenerator(cfg, "offline")
    run = config(num_ctx=1024, seed=19, **kw)
    run.keywords = ["СЕКРЕТНЫЙ_ТЕРМИН"]
    run.revise = True
    tsm = diagnoses(seq + " c4" * 13, [.9, .8, .7] + [.65] * 26)
    result = run_comparison(gen, tsm, run, budget, cfg)
    calls = [c.kwargs["json"] for c in post.call_args_list]
    assert len(calls) == result["physical"] == 1 + 3 * (budget - 1)
    assert result["charged"] == 3 * budget and result["saved"] == 2
    assert tsm.diagnose.call_count == result["services"]
    assert "СЕКРЕТНЫЙ_ТЕРМИН" not in str(calls)
    return result, calls


def inputs(branch):
    return [(r["message_hash"], r["parameters"], r["seed"]) for r in branch["accounting"]["attempts"]]


def test_common_draw_freeze_and_selection(monkeypatch):
    assert set(MODE_PRESETS) == {"E1", "E2", "E3", "E4", "E5"}
    result, calls = experiment(monkeypatch, theta0=Theta(target_words=150), selection_strategy="R1")
    assert len({c["options"]["seed"] for c in calls}) == 13
    e, bon, rand = [result["branches"][k] for k in ARMS]
    assert inputs(e)[0] == inputs(bon)[0] == inputs(rand)[0]
    assert all(v["trajectory"][0]["summary_text"] == e["trajectory"][0]["summary_text"]
               for v in (bon, rand))
    assert e["stop"] == "reached_target" and e["frozen_at"] == 2
    assert [r["theta"]["target_words"] for r in e["trajectory"]] == [150, 106, 128, 128, 128]
    assert all(row[:2] == inputs(e)[2][:2] for row in inputs(e)[2:])
    assert all(row[:2] == inputs(bon)[0][:2] for row in inputs(bon))
    assert result["slices"][2]["E3*"]["iteration"] == 0
    assert result["slices"][3]["E3*"]["iteration"] == 2
    assert result["slices"][5]["E3*"]["hit"]
    assert result["selections"]["R1"] == result["slices"]
    assert result["selections"]["R0"][5]["E3*"]["iteration"] == 0
    assert not result["selections"]["R0"][5]["E3*"]["hit"]
    assert all(len(arm["trajectory"]) == 5 for arm in (e, bon, rand))


@pytest.mark.parametrize("b", [2, 3])
def test_prefix_is_standalone(monkeypatch, b):
    full, _ = experiment(monkeypatch, seq="c5 c6 c2 c3 c1")
    short, _ = experiment(monkeypatch, seq="c5 c6 c2 c3 c1", budget=b)
    assert full["slice_costs"][b]["physical"] == short["physical"]
    assert short["slices"][b] == full["slices"][b]
    for name in ARMS:
        a, z = (r["branches"][name] for r in (short, full))
        assert inputs(a) == inputs(z)[:b]
        assert [x["action"] for x in a["trajectory"]] == [x["action"] for x in z["trajectory"][:b]]


def test_rand_blind_to_class_scores_stops_and_errors(monkeypatch):
    def get(**opts):
        branch = experiment(monkeypatch, **opts)[0]["branches"]["RAND"]
        assert all(r["request_changed"] for r in branch["trajectory"][:-1])
        return inputs(branch), [r["action"] for r in branch["trajectory"]]
    expected = get(seq="c1" + " c1" * 12)
    assert get(seq="c7" + " c2" * 12, cfg=settings.model_copy(update={"q_early_stop": .1})) == expected
    assert get(responses=[httpx.ReadTimeout("timeout")] * 13) == expected


@pytest.mark.parametrize("opts,reason,index", [
    ({"q_early_stop": .8}, "q_early_stop", 0),
    ({"stagnation_window": 1}, "stagnation", 1),
])
def test_freeze_is_absorbing(monkeypatch, opts, reason, index):
    branch = experiment(monkeypatch, cfg=settings.model_copy(update=opts))[0]["branches"]["E3*"]
    assert branch["stop"] == reason and branch["frozen_at"] == index
    assert all(x[:2] == inputs(branch)[index][:2] for x in inputs(branch)[index:])


def test_failed_draws_count_no_hidden_retries(monkeypatch):
    result, calls = experiment(monkeypatch, budget=3, responses=[
        ollama("", "length"), httpx.ReadTimeout("slow"), ollama("!"),
        ollama(), ollama(), ollama(), ollama()])
    assert result["slices"][3]["E3*"] == dict(iteration=None, q=None, hit=False, invalid=3)
    assert result["slices"][3]["BON"]["invalid"] == 1
    assert result["services"] == 4
    assert len({c["options"]["num_predict"] for c in calls[:5]}) == 1
    with pytest.raises(BudgetExceeded):
        experiment(monkeypatch, max_generation_requests=4)


def test_rejected_feature_never_changes_bon_or_spawns_fallback(monkeypatch):
    result, calls = experiment(monkeypatch, responses=[httpx.Response(400, text="think")] * 13)
    assert all(c["think"] == calls[0]["think"] for c in calls)
    assert result["branches"]["BON"]["accounting"]["unsupported_parameters"] == ["think"]
    assert result["slices"][5]["BON"]["invalid"] == 5


def test_freeze_at_ineffective_action_and_logical_cap(monkeypatch):
    result, _ = experiment(monkeypatch, seq="c3", theta0=Theta(instruction="INSTR_TERMS",
                                                               temperature=.1, k=25))
    assert result["branches"]["E3*"]["stop"] == "unchanged_request"
    result, _ = experiment(monkeypatch, t_max=2)
    for name in ("E3*", "RAND"):
        branch = result["branches"][name]
        assert branch["frozen_at"] == 1
        assert all(row[:2] == inputs(branch)[1][:2] for row in inputs(branch)[1:])


@pytest.mark.parametrize("at,arm", [(0, "shared"), (1, "E3*"), (5, "BON"), (9, "RAND")])
@pytest.mark.parametrize("field", ["profile_revision", "encoder"])
def test_profile_violation_aborts_all(monkeypatch, at, arm, field):
    gen = OllamaGenerator(settings, "offline")
    post = Mock(side_effect=[ollama() for _ in range(13)])
    monkeypatch.setattr(httpx, "post", post)
    tsm = diagnoses("c1 " * 13, [.8]*13)
    rows = list(tsm.diagnose.side_effect)
    for row in rows:
        row.encoder = "enc"
    setattr(rows[at], field, "v2")
    tsm.diagnose.side_effect = rows
    run = config(num_ctx=1024, expected_revision="v1", expected_encoder="enc")
    result = run_comparison(gen, tsm, run)
    assert result["status"] == "protocol_violation" and result["failed_arm"] == arm
    assert result["physical"] == result["services"] == post.call_count == at + 1
    assert result["failures"] == result["assigned"] == 1
    assert not result["selections"] and not result["comparable"]
    assert result["branches"][arm]["accounting"]["attempts"][-1]["rejected"] == "profile_conflict"
    assert all(c.kwargs["expected_revision"] == "v1" for c in tsm.diagnose.call_args_list)


def test_tsm_transport_and_409(monkeypatch):
    from src.tsm_client import HttpTSMClient, ProfileConflict, TSMError
    from src.generator import DummyGenerator
    client = HttpTSMClient("http://mock")
    post = Mock(return_value=httpx.Response(409, text="revision"))
    monkeypatch.setattr(httpx, "post", post)
    with pytest.raises(ProfileConflict):
        client.diagnose("a", "b", "p")
    assert run_comparison(DummyGenerator(), client, config())["physical"] == 1
    post.side_effect = httpx.ReadTimeout("offline")
    r = run_comparison(DummyGenerator(), client, config())
    assert r["physical"] == 13 and r["status"] == "unscored" and r["failures"] == 1
    tsm = diagnoses("c1 " * 12)
    tsm.diagnose.side_effect = [TSMError("timeout"), *tsm.diagnose.side_effect]
    r = run_comparison(DummyGenerator(), tsm, config(expected_revision="v1"))
    assert r["status"] == "done" and r["slices"][5]["BON"]["invalid"] == 1
