"""Generate API arguments. Only the public task and schema enter the cycle."""
from typing import Literal
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
import json

from jsonschema import Draft202012Validator, SchemaError
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .accounting import digest
from .config import settings
from .draws import draw, new_ledger
from .engine import Cycle, Decision
from .selection import Strategy

VERSION = "api-json-v1"


def _public_schema(schema):
    # Closed, local subset. No reference resolution, examples or default answers.
    if not isinstance(schema, dict):
        raise ValueError("Expected an API schema object")
    kind = schema.get("type")
    keywords = {"type", "description"}
    if kind == "object":
        keywords.update(("properties", "required", "additionalProperties"))
    if kind == "array":
        keywords.add("items")
    if schema.keys() - keywords:
        raise ValueError("Unsupported API schema keyword")
    if kind == "object":
        props = schema.get("properties")
        if not isinstance(props, dict) or schema.get("additionalProperties") is not False:
            raise ValueError("Expected a closed object schema")
        if set(schema.get("required", [])) - props.keys():
            raise ValueError("Unknown required field")
        for value in props.values():
            _public_schema(value)
    elif kind == "array":
        _public_schema(schema.get("items"))
    elif kind not in ("string", "boolean", "integer", "number", "null"):
        raise ValueError("Expected a single JSON type")


class ApiTask(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    instruction: str = Field(min_length=1)
    parameters: dict

    @field_validator("parameters")
    @classmethod
    def validate_parameters(cls, value):
        if value.get("type") != "object":
            raise ValueError("Expected an object schema")
        try:
            Draft202012Validator.check_schema(value)
        except SchemaError as exc:
            raise ValueError("Invalid API schema") from exc
        _public_schema(value)
        return value


class Series(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    policy_version: Literal[VERSION]
    model: str = Field(min_length=1)
    backend: Literal["ollama", "openrouter", "scripted"]
    selection_strategy: Strategy
    seed_base: int
    repeat: int = Field(ge=0)
    budget: int = Field(ge=1, le=3)
    task_hashes: dict[str, str] = Field(min_length=1)

    @classmethod
    def plan(cls, tasks, backend, model, strategy, seed, repeat, budget):
        hashes = {task.id: digest(task.model_dump()) for task in tasks}
        if len(hashes) != len(tasks):
            raise ValueError("Duplicate public ID")
        return cls(policy_version=VERSION, backend=backend, model=model, selection_strategy=strategy,
                   seed_base=seed, repeat=repeat, budget=budget, task_hashes=hashes)


def _unique_pairs(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate key")
    return obj


def _nonfinite(token):
    raise ValueError(token)


def parse(text):
    return json.loads(text, object_pairs_hook=_unique_pairs, parse_constant=_nonfinite,
                      parse_float=Decimal)


def diagnose(text, schema):
    try:
        value = parse(text)
        errors = list(Draft202012Validator(schema).iter_errors(value))
    except (ValueError, RecursionError, InvalidOperation):
        return "invalid_json", 0.0
    if errors:
        reasons = {e.validator for e in errors}
        for rule, label in (("required", "missing_field"), ("type", "wrong_type"),
                            ("additionalProperties", "extra_field")):
            if rule in reasons:
                return label, .5
        raise RuntimeError(f"Unexpected schema validators {reasons}")
    return "valid", 1.0


@dataclass
class ApiStep:
    iteration: int
    text: str
    diagnosis: str
    q: float | None
    gen_seconds: float
    action: str = ""
    theta_changed: bool | None = None
    request_changed: bool | None = None


_HINT = {
    "invalid_json": "Return one JSON object only. Use double quotes and unique keys.",
    "missing_field": "Include every required field, including nested fields.",
    "wrong_type": "Follow each field type. Do not quote numbers or booleans.",
    "extra_field": "Remove fields that are not in the API schema.",
}


def run_api_task(generator, task: ApiTask, *, budget=3, seed=0, repeat=0,
                 strategy: Strategy = "R0", cfg=settings):
    if type(budget) is not int or not 1 <= budget <= 3 or strategy not in ("R0", "R1"):
        raise ValueError("Expected 1–3 draws and R0 or R1")
    public = task.model_dump()
    ledger = new_ledger(generator, public, budget, cfg, repeat=repeat, seed=seed, verbatim=True)
    body = json.dumps(task.model_dump(exclude={"id"}), sort_keys=True, ensure_ascii=False)

    def request(hints, previous):
        messages = [
            {"role": "system", "content": "Return only a JSON object of API arguments."},
            {"role": "user", "content": "\n".join((body, *hints))},
        ]
        return messages, dict(cfg.decoding_params(cfg.tau0), think=False, num_ctx=4096)

    def evaluate(i, state, draw_result, seconds, records):
        ledger.attempts[i]["response_hash"] = digest(draw_result.text)
        code, q = (("transport_error", None) if draw_result.error
                   else diagnose(draw_result.text, task.parameters))
        return ApiStep(i, draw_result.text, code, q, seconds)

    def correct(records):
        if records[-1].diagnosis == "transport_error":
            return Decision(None, "retry", retry=True)
        hints = tuple(_HINT[r.diagnosis] for r in records if r.diagnosis in _HINT)
        return Decision(hints, records[-1].diagnosis)

    def admissible(row):
        return row.diagnosis == "valid"

    cycle = Cycle(request, lambda i, req: draw(generator, ledger, i, req, "api_retry"),
                  evaluate, lambda rows, last: "valid" if admissible(rows[-1]) else None,
                  correct, admissible)
    records = []
    end = cycle.run((), budget, records)
    selected = cycle.select(records, strategy) if any(r.q is not None for r in records) else None
    return dict(id=task.id, task_hash=digest(public), policy_version=VERSION,
                model=generator.id, backend=generator.backend, selection_strategy=strategy,
                selected_iteration=selected.iteration if selected else None, stop=end.reason,
                trajectory=[asdict(r) for r in records], accounting=ledger.report())
