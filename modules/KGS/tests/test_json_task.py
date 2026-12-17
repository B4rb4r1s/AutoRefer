"""Public structural feedback and private evaluation are deliberately separate."""
from unittest.mock import Mock

import httpx
import pytest
from pydantic import ValidationError

from test_dispatch import ollama, remote
from src.accounting import digest
from src.api_score import score
from src.api_task import ApiTask, diagnose, run_api_task
from src.config import settings
from src.generator import OllamaGenerator, OpenAICompatGenerator


SCHEMA = dict(type="object", required=["n"], additionalProperties=False,
              properties={"n": {"type": "integer"}, "tags": {"type": "array", "items": {"type": "string"}}})
TASK = ApiTask(id="A", description="Set count", instruction="Use two units", parameters=SCHEMA)


@pytest.mark.parametrize("text,label", [
    ("{", "invalid_json"), ("null", "wrong_type"), ("{}", "missing_field"),
    ('{"n":"2"}', "wrong_type"), ('{"n":true}', "wrong_type"),
    ('{"n":2,"tags":[1]}', "wrong_type"), ('{"n":2,"m":0}', "extra_field"),
    ('{"n":NaN}', "invalid_json"), ('{"n":1,"n":2}', "invalid_json"),
    ('```json\n{"n":2}\n```', "invalid_json"), ('{"n":5}', "valid"),
])
def test_diagnostics(text, label):
    assert diagnose(text, SCHEMA)[0] == label


def refs(expected):
    return {"A": dict(task_hash=digest(TASK.model_dump()), expected=expected)}


@pytest.mark.parametrize("cls,answer", [(OllamaGenerator, ollama), (OpenAICompatGenerator, remote)])
def test_short_json_retry_and_sealed_gold(monkeypatch, cls, answer):
    post = Mock(side_effect=[answer("{"), answer("{}"), answer('{"n":2}')])
    monkeypatch.setattr(httpx, "post", post)
    result = run_api_task(cls(settings, "offline"), TASK, strategy="R1")
    assert result["selected_iteration"] == 2 and result["stop"] == "valid"
    assert result["accounting"]["generation_requests"] == post.call_count == 3
    assert result["accounting"]["service_requests"] == 0
    assert [r["diagnosis"] for r in result["trajectory"]] == ["invalid_json", "missing_field", "valid"]
    assert all(r["request_changed"] for r in result["trajectory"][:2])
    assert score([result], refs({"n": 2}))["exact"] == 1
    assert score([result], refs({"n": 87654321}))["exact"] == 0
    assert "87654321" not in repr(post.call_args_list) + repr(result)
    with pytest.raises(ValidationError):
        ApiTask(**TASK.model_dump(), expected={"n": 87654321})


def test_valid_but_wrong_values_are_final(monkeypatch):
    post = Mock(return_value=ollama('{"tags":["<think>value</think>"],"n":1}'))
    monkeypatch.setattr(httpx, "post", post)
    result = run_api_task(OllamaGenerator(settings), TASK)
    assert post.call_count == 1 and result["selected_iteration"] == 0
    assert score([result], refs({"n": 1, "tags": ["<think>value</think>"]}))["exact"] == 1
    assert score([result], refs({"n": True, "tags": ["<think>value</think>"]}))["exact"] == 0


def test_errors_and_missing_tasks_stay_in_denominator(monkeypatch):
    post = Mock(side_effect=[httpx.ReadTimeout("slow"), ollama("", "length"),
                             httpx.Response(400, text="think")])
    monkeypatch.setattr(httpx, "post", post)
    result = run_api_task(OllamaGenerator(settings), TASK)
    assert result["selected_iteration"] is None and post.call_count == 3
    assert len({c.kwargs["json"]["options"]["seed"] for c in post.call_args_list}) == 3
    ref = refs({"n": 1})
    stats = score([result], {**ref, "missing": ref["A"]})
    assert stats["attempts"] == stats["diagnoses"]["transport_error"] == 3
    assert stats["tasks"] == 2 and stats["missing_runs"] == 1 and stats["accuracy"] == 0
    with pytest.raises(ValueError):
        score([result, result], ref)


def test_wrong_type_fallback_and_invalid_budget(monkeypatch):
    post = Mock(side_effect=[ollama("{}"), ollama('{"n":false}'), ollama("{")])
    monkeypatch.setattr(httpx, "post", post)
    gen = OllamaGenerator(settings)
    result = run_api_task(gen, TASK)
    assert result["selected_iteration"] == 0
    assert score([result], refs({"n": 0}))["accuracy"] == 0
    with pytest.raises(ValueError):
        run_api_task(gen, TASK, budget=4)
    assert post.call_count == 3


def test_reject_answer_defaults_and_external_references():
    for field in ({"type": "integer", "default": 2}, {"$ref": "https://example.invalid/x"}):
        with pytest.raises(ValidationError):
            ApiTask(**{**TASK.model_dump(), "parameters": {**SCHEMA, "properties": {"n": field}}})


def test_manifest_replay_and_tampering(monkeypatch):
    from copy import deepcopy
    from src.api_task import Series
    tasks = [TASK.model_copy(update={"id": key}) for key in "ABC"]
    references = {t.id: dict(task_hash=digest(t.model_dump()), expected={"n": 2}) for t in tasks}
    plan = Series.plan(tasks, "ollama", "offline", "R1", 42, 3, 2)
    post = Mock(side_effect=[httpx.ReadTimeout("slow"), ollama('{"n":2}'), ollama("{}"), ollama("{")])
    monkeypatch.setattr(httpx, "post", post)
    results = [run_api_task(OllamaGenerator(settings, "offline"), t, strategy="R1",
                            seed=42, repeat=3, budget=2) for t in tasks[:2]]
    def audit(rows):
        return score(rows, references, tasks=tasks, manifest=plan)
    missing_version = plan.model_dump(exclude={"policy_version"})
    with pytest.raises(ValueError, match="policy_version"):
        score(results, references, tasks=tasks, manifest=missing_version)
    report = audit(results)
    assert report["first_to_selected"]["exact"] == report["first_to_selected"]["schema"] == {
        "00": 2, "01": 1, "10": 0, "11": 0}
    assert (report["syntactically_valid"], report["structurally_valid"], report["exact"]) == (2, 1, 1)
    assert report["transport_errors"] == report["missing_runs"] == 1
    for path, corrupt in [
        (["model"], "another"), (["backend"], "scripted"), (["selection_strategy"], "R0"),
        (["policy_version"], "old"), (["selected_iteration"], 0), (["stop"], "budget"),
        (["trajectory", 1, "text"], "oops"), (["trajectory", 1, "text"], '{"n":3}'),
        (["trajectory", 0, "diagnosis"], "valid"), (["trajectory", 1, "iteration"], 3),
        (["accounting", "seed_base"], 0), (["accounting", "request_limit"], 1),
        (["accounting", "repeat"], 2), (["accounting", "generation_requests"], 1),
        (["accounting", "attempts", 1, "seconds"], -1),
        (["accounting", "attempts", 1, "parameters"], {}),
        (["accounting", "attempts", 1, "seed"], 0), (["accounting", "attempts"], []),
    ]:
        rows = deepcopy(results)
        parent = rows[0]
        for field in path[:-1]:
            parent = parent[field]
        parent[path[-1]] = corrupt
        with pytest.raises(ValueError, match="A:"):
            audit(rows)
    assert post.call_count == 4
