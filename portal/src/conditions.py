"""Experimental unit = effective condition × document × repeat."""
from collections import defaultdict
from hashlib import sha256
import json


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def condition(cfg, result):
    """No clock, output quality, document, prompt hash or random draw in the condition."""
    effective = result.get("resolved") or {}
    fields = {k: v for k, v in cfg.items() if k not in
              ("repeat", "preset", "expected_revision", "expected_encoder") and v is not None}
    for key in ("profile_id", "model", "backend", "seed", "think", "num_ctx", "t_max",
                "max_generation_requests", "q_early_stop", "stagnation_eps", "stagnation_window",
                "theta0", "operator_target_words", "aspect", "prompts"):
        if effective.get(key) is not None:
            fields[key] = effective[key]
    for key in ("model", "backend", "profile_id"):
        if not fields.get(key) and result.get(key):
            fields[key] = result[key]
    for k, fallback in (("profile_revision", cfg.get("expected_revision")),
                        ("encoder", cfg.get("expected_encoder")),
                        ("policy_version", "legacy"), ("selection_strategy", "R0")):
        fields[k] = result.get(k) or effective.get(k) or fields.get(k) or fallback
    ledger = result.get("accounting") or {}
    for key, source in (("seed", "seed_base"), ("max_generation_requests", "request_limit")):
        if ledger.get(source) is not None:
            fields[key] = ledger[source]
    if not fields.get("use_keywords"):
        fields.pop("terms", None)
        if fields.get("theta0"):
            fields["theta0"] = {k: v for k, v in fields["theta0"].items()
                                if k not in ("k", "fmt", "format_template")}
    if not fields.get("use_feedback"):
        fields["t_max"] = 1
        fields["revise"] = False
    return fields


def describe(items):
    """Attach failed attempts to a uniquely identified experiment when possible."""
    known = defaultdict(set)
    rows = []
    for item in items:
        cfg, result = item.get("config") or {}, item.get("result") or {}
        fields = condition(cfg, result)
        key = (item.get("parent_id"), canonical(condition(cfg, {})))
        if item["status"] == "done":
            known[key].add(canonical(fields))
        rows.append((item, fields, key))
    for item, fields, key in rows:
        options = known[key]
        if item["status"] != "done" and len(options) == 1:
            candidate = json.loads(next(iter(options)))
            if all(not fields.get(k) or fields[k] == candidate.get(k)
                   for k in ("profile_revision", "encoder")):
                fields = candidate
        text = canonical(fields)
        repeat = (item.get("config") or {}).get("repeat", 0)
        yield item, fields, dict(condition_id=sha256(text.encode()).hexdigest()[:20],
                                 condition_json=text, repeat_index=repeat)


def latest(items):
    cells = {}
    for item, fields, meta in describe(items):
        key = (meta["condition_id"], item["publication_id"], meta["repeat_index"])
        if key not in cells or cells[key][0]["id"] < item["id"]:
            cells[key] = item, fields, meta
    return cells.values()
