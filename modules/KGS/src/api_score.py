"""Offline evaluation only. Keep the hidden reference out of generation."""
from collections import Counter
from decimal import Decimal, InvalidOperation

from .api_task import parse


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


def score(results, references):
    """One vote per assigned task, even for empty runs or missing output."""
    by_id = {}
    for result in results:
        key = result["id"]
        if key in by_id or key not in references:
            raise ValueError("Duplicate or unknown task")
        if result["task_hash"] != references[key]["task_hash"]:
            raise ValueError("Public task differs from the scored version")
        by_id[key] = result
    if not references:
        raise ValueError("No tasks")
    valid = correct = attempts = exact_draws = 0
    diagnoses = Counter()
    for key, reference in references.items():
        result = by_id.get(key, {})
        rows = result.get("trajectory", [])
        attempts += len(rows)
        diagnoses.update(r["diagnosis"] for r in rows)
        exact_draws += sum(matches(r, reference["expected"]) for r in rows)
        selected = next((r for r in rows if r["iteration"] == result["selected_iteration"]), None)
        valid += int(bool(selected and selected["diagnosis"] == "valid"))
        correct += matches(selected, reference["expected"])
    return dict(tasks=len(references), missing_runs=len(references) - len(by_id),
                structurally_valid=valid, exact=correct, accuracy=correct / len(references),
                attempts=attempts, exact_attempts=exact_draws, diagnoses=dict(diagnoses))


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("references", type=Path)
    args = parser.parse_args()
    references = parse(args.references.read_text(encoding="utf-8"))
    results = [parse(line) for line in args.results.read_text(encoding="utf-8").splitlines()]
    print(json.dumps(score(results, references), indent=2))
