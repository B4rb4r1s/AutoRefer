"""Count actual HTTP calls, independent of validation and decoding retries."""
from unittest.mock import Mock

import httpx
import pytest

from test_control import config, diagnoses
from src.accounting import BudgetExceeded, GenerationError
from src.config import settings
from src.generator import OllamaGenerator, OpenAICompatGenerator
from src.loop import run_loop

OK = "Краткий реферат на русском языке о работе и результатах."


def ollama(text=OK, finish="stop"):
    return httpx.Response(200, json={"message": {"content": text}, "done_reason": finish,
                                     "prompt_eval_count": 12, "eval_count": 8})


def remote(text=OK, finish="stop"):
    return httpx.Response(200, json={"choices": [{"message": {"content": text},
                                                 "finish_reason": finish}],
                                     "usage": {"prompt_tokens_details": {"cached_tokens": 10}}})


@pytest.mark.parametrize("cls,answer,flag", [
    (OllamaGenerator, ollama, "think"), (OpenAICompatGenerator, remote, "reasoning")])
def test_seeds_retry_fallback_timeout_language_and_length(monkeypatch, cls, answer, flag):
    def execute(repeat=3, document="текст", model="m"):
        gen = cls(settings, model)
        post = Mock(side_effect=[
            httpx.ReadTimeout("timeout"), httpx.Response(400, text=flag),
            answer("", "length"), answer("this response is in the wrong language"),
            answer(), answer()])
        monkeypatch.setattr(httpx, "post", post)
        run = config(num_ctx=1024, repeat=repeat, seed=7, max_generation_requests=6)
        run.original_text = document
        result = run_loop(gen, diagnoses("c5 c1"), run)
        report = result.accounting
        assert report["generation_requests"] == post.call_count == 6
        assert report["service_requests"] == result.total_iterations == 2
        rows = report["attempts"]
        assert [r["reason"] for r in rows] == [
            "initial", "retry_ReadTimeout", "without_" + flag,
            "length_escalation", "language_retry", "feedback"]
        assert rows[0]["completion_tokens"] is None and rows[0]["error"] == "ReadTimeout"
        assert rows[2]["finish_reason"] == "length"
        assert rows[3]["message_hash"] != rows[4]["message_hash"]
        assert all(r["seconds"] >= 0 and r["profile_revision"] == "v1" for r in rows)
        payloads = [c.kwargs["json"] for c in post.call_args_list]
        seeds = [p.get("options", p)["seed"] for p in payloads]
        assert len(set(seeds)) == 6 and seeds == [r["seed"] for r in rows]
        assert all(flag not in p for p in payloads[2:])
        if cls is OllamaGenerator:
            assert rows[-1]["completion_tokens"] == 8
            assert rows[-1]["available_tokens"] == 1012 and rows[-1]["total_tokens"] == 20
            assert rows[3]["parameters"]["num_predict"] == 2 * rows[2]["parameters"]["num_predict"]
        else:
            assert rows[-1]["cache_hit"] and rows[-1]["cached_tokens"] == 10
            assert rows[3]["parameters"]["max_tokens"] == 2 * rows[2]["parameters"]["max_tokens"]
        return seeds
    seeds = execute()
    assert execute() == seeds
    assert all(other != seeds for other in (execute(4), execute(document="иной"), execute(model="b")))


@pytest.mark.parametrize("budget", [0, 1, 2])
def test_hard_limit_inside_fallback_and_escalation(monkeypatch, budget):
    post = Mock(side_effect=[httpx.Response(400, text="think"), ollama("", "length"), ollama()])
    monkeypatch.setattr(httpx, "post", post)
    with pytest.raises(BudgetExceeded) as error:
        run_loop(OllamaGenerator(settings), diagnoses("c1"),
                 config(num_ctx=1024, max_generation_requests=budget))
    assert post.call_count == error.value.accounting["generation_requests"] == budget
    assert not error.value.trajectory


def test_service_call_and_budget_after_success(monkeypatch):
    post = Mock(side_effect=[httpx.Response(200, json={"model_info": {"m.context_length": 2048}}),
                             ollama(), ollama("", "length")])
    monkeypatch.setattr(httpx, "post", post)
    cfg = settings.model_copy(update={"max_generation_requests": 2})
    r = run_loop(OllamaGenerator(cfg), diagnoses("c5"), config(max_generation_requests=3), cfg)
    assert r.stop_reason == "request_budget" and r.selected_summary == OK
    assert r.total_iterations == 1 and r.accounting["generation_requests"] == 2
    assert post.call_count == 3 and r.accounting["context_cache_hits"] == 1
    assert [s["service"] for s in r.accounting["services"]] == ["ollama/show", "tsm/diagnose"]


def test_retry_exhaustion_and_unsupported_seed(monkeypatch):
    gen = OpenAICompatGenerator(settings)
    gen.max_retries = 1
    post = Mock(side_effect=[remote("а"), remote("б")])
    monkeypatch.setattr(httpx, "post", post)
    with pytest.raises(GenerationError) as error:
        run_loop(gen, diagnoses("c1"), config())
    assert error.value.accounting["generation_requests"] == 2
    post.side_effect = [httpx.Response(422, text="unsupported seed"), remote(), remote("а"), remote("б")]
    r = run_loop(gen, diagnoses("c5"), config())
    assert "seed" not in post.call_args.kwargs["json"]
    assert r.accounting["unsupported_parameters"] == ["seed"]
    assert r.accounting["generation_requests"] == 4 and r.total_iterations == 1
    assert r.stop_reason == "generation_failed" and r.selected_summary == OK


def test_tsm_invalid_json_retains_cost(monkeypatch):
    from src.tsm_client import HttpTSMClient, TSMError
    post = Mock(side_effect=[ollama(), httpx.Response(200, text="invalid")])
    monkeypatch.setattr(httpx, "post", post)
    with pytest.raises(TSMError) as err:
        run_loop(OllamaGenerator(settings), HttpTSMClient("http://mock"), config(num_ctx=1024))
    assert err.value.accounting["generation_requests"] == 1
    assert err.value.accounting["service_requests"] == 1
