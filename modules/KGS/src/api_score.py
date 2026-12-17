"""Offline evaluation only. Keep the hidden reference out of generation."""
from collections import Counter
from decimal import Decimal, InvalidOperation
from math import isfinite

from .api_task import ApiTask, Series, parse, run_api_task
from .accounting import digest
from .config import settings


def same_value(left, right):
    if type(left) in (int, float, Decimal) and type(right) in (int, float, Decimal):
        return Decimal(str(left)) == Decimal(str(right))
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same_value(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(same_value(a, b) for a, b in zip(left, right))
    return left == right


def matches(step, expected):
    if not step or step["diagnosis"] != "valid":
        return False
    try:
        return same_value(parse(step["text"]), expected)
    except (ValueError, RecursionError, InvalidOperation):
        return False


def _check(actual, expected, fields):
    for field in fields:
        value = actual[field]
        if (not same_value(value, expected[field])
                or type(expected[field]) is int and type(value) is not int):
            raise ValueError(f"{field} mismatch")


def _verify(result, task, plan):
    """Replay the public cycle on recorded draws only. No provider or reference."""
    log, rows = result["accounting"], result["trajectory"]
    attempts = log["attempts"]
    if not 1 <= len(rows) == len(attempts) <= plan.budget:
        raise ValueError("trajectory / dispatch count")
    rejected = set()
    for i, (row, attempt) in enumerate(zip(rows, attempts)):
        for seconds in (row["gen_seconds"], attempt["seconds"]):
            if type(seconds) not in (int, float, Decimal) or not isfinite(seconds) or seconds < 0:
                raise ValueError(f"invalid duration at {i}")
        if (not isinstance(attempt["parameters"], dict)
                or not same_value(attempt["parameters"], attempts[0]["parameters"])):
            raise ValueError(f"changed decoding at {i}")
        if "unsupported" in attempt:
            rejected.add(attempt["unsupported"])
        if not isinstance(row["text"], str):
            raise ValueError(f"text at {i}")
        if "error" in attempt:
            if row["text"] or not isinstance(attempt["error"], str) or not attempt["error"]:
                raise ValueError(f"transport error at {i}")
        elif attempt.get("status", 200) != 200:
            raise ValueError(f"HTTP status at {i}")

    if log["unsupported_parameters"] != sorted(rejected):
        raise ValueError("unsupported_parameters mismatch")

    class Recorded:
        id, backend = plan.model, plan.backend
        index = 0

        def generate(self, messages, decoding):
            i = self.index
            self.index += 1
            if i >= len(rows):
                raise ValueError("incomplete")
            if "error" in attempts[i]:
                raise TimeoutError
            return rows[i]["text"]

    wanted = run_api_task(Recorded(), task, budget=plan.budget, seed=plan.seed_base,
                          repeat=plan.repeat, strategy=plan.selection_strategy,
                          cfg=settings.model_copy(update={"max_generation_requests": None}))
    _check(result, wanted, ("id", "task_hash", "policy_version", "backend", "model",
                            "selection_strategy", "selected_iteration", "stop"))
    _check(log, wanted["accounting"], ("generation_requests", "service_requests", "services",
                                      "request_limit", "seed_base", "repeat", "document_hash"))
    for i, row in enumerate(rows):
        _check(row, wanted["trajectory"][i], ("iteration", "diagnosis", "q", "action",
                                              "theta_changed", "request_changed"))
        _check(attempts[i], wanted["accounting"]["attempts"][i],
               ("attempt", "iteration", "reason", "model", "backend", "message_hash",
                "seed", "planned_seed", "response_hash"))


def score(results, references, *, manifest=None, tasks=None):
    """Use manifest and public tasks together. Two positional arguments retain legacy scoring."""
    if not references:
        raise ValueError("No tasks")
    if (manifest is None) != (tasks is None):
        raise ValueError("Expected manifest and public tasks")
    if manifest is not None:
        plan = Series.model_validate(manifest)
        public = {t.id: t for t in tasks}
        if len(public) != len(tasks):
            duplicates = Counter(t.id for t in tasks)
            raise ValueError(f"Duplicate public ID {next(k for k, n in duplicates.items() if n > 1)}")
        for key in set(public) | set(plan.task_hashes) | set(references):
            if (key not in public or key not in references or
                    digest(public[key].model_dump()) != plan.task_hashes.get(key) or
                    references[key].get("task_hash") != plan.task_hashes.get(key)):
                raise ValueError(f"{key}: public task / manifest / reference mismatch")
    by_id = {}
    for number, result in enumerate(results, 1):
        key = result.get("id") if isinstance(result, dict) else None
        if not isinstance(key, str) or key in by_id or key not in references:
            raise ValueError(f"row {number}, {key}: duplicate or unknown task")
        try:
            if result["task_hash"] != references[key]["task_hash"]:
                raise ValueError("Public task differs from the scored version")
            if manifest is not None:
                _verify(result, public[key], plan)
        except (KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError(f"{key}: {exc}") from exc
        by_id[key] = result
    syntax = attempts = exact_draws = 0
    diagnoses = Counter()
    paired = {name: dict.fromkeys(("00", "01", "10", "11"), 0) for name in ("schema", "exact")}
    for key, reference in references.items():
        result = by_id.get(key, {})
        rows = result.get("trajectory", [])
        attempts += len(rows)
        diagnoses.update(r["diagnosis"] for r in rows)
        exact_draws += sum(matches(r, reference["expected"]) for r in rows)
        selected = next((r for r in rows if r["iteration"] == result["selected_iteration"]), None)
        first = rows[0] if rows else None
        syntax += int(bool(selected and selected["diagnosis"] not in ("invalid_json", "transport_error")))
        for name, check in (("schema", lambda r: bool(r and r["diagnosis"] == "valid")),
                            ("exact", lambda r: matches(r, reference["expected"]))):
            paired[name][f"{int(check(first))}{int(check(selected))}"] += 1
    valid = paired["schema"]["01"] + paired["schema"]["11"]
    correct = paired["exact"]["01"] + paired["exact"]["11"]
    return dict(tasks=len(references), missing_runs=len(references) - len(by_id),
                strict=manifest is not None, syntactically_valid=syntax,
                structurally_valid=valid, exact=correct, accuracy=correct / len(references),
                first_to_selected=paired, transport_errors=diagnoses["transport_error"],
                attempts=attempts, exact_attempts=exact_draws, diagnoses=dict(diagnoses))


def lines(path, public=False):
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            value = parse(line)
            yield ApiTask.model_validate(value) if public else value
        except ValueError as exc:
            raise ValueError(f"{path}, row {number}: {exc}") from exc


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--public", type=Path)
    parser.add_argument("--legacy", action="store_true", help="Trust archived diagnoses")
    args = parser.parse_args()
    if args.legacy == bool(args.manifest or args.public) or bool(args.manifest) != bool(args.public):
        parser.error("Use --manifest and --public together or specify --legacy")
    references = parse(args.references.read_text(encoding="utf-8"))
    options = {} if args.legacy else dict(manifest=parse(args.manifest.read_text(encoding="utf-8")),
                                          tasks=list(lines(args.public, True)))
    print(json.dumps(score(lines(args.results), references, **options), indent=2))
