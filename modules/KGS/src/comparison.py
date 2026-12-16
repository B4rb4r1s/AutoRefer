"""Paired, term-free control experiments, separate from the E1–E5 presets."""
from copy import deepcopy
from dataclasses import replace
from random import Random

from .accounting import digest
from .config import settings
from .draws import draw, new_ledger
from .engine import Decision
from .loop import POLICY_VERSION, summary_cycle
from .natural_text import rejection
from .policy import apply_policy
from .schemas import IterationRecord, ZScores
from .tsm_client import ProfileConflict, TSMError

BUDGETS = (2, 3, 5)
ARMS = ("E3*", "BON", "RAND")
VERSION = "paired-v1"


def random_plan(initial, cycle, cfg, key):
    """Plan all RAND actions before any response or diagnosis is available."""
    rng = Random(digest([VERSION, "actions", key]))
    unit = ZScores(lex=1, sem=1, comp=1)
    state = initial
    plan = []
    for _ in range(max(BUDGETS)):
        current = cycle.effective(cycle.request(state, None))
        options = {}
        # Nominal policy actions, never actual deviations, histories or labels.
        for code in ("c2", "c3", "c4", "c5", "c6", "c7"):
            proposal = apply_policy(state, code, unit, [], settings=cfg)
            effective = cycle.effective(cycle.request(proposal, None))
            if effective != current:
                options.setdefault(digest(effective), (code, proposal))
        if not options:
            plan.append(None)
            break
        code, state = rng.choice(list(options.values()))
        plan.append(Decision(state, f"RAND {code} p=1/{len(options)}"))
    return plan


def _arm_cycle(name, generator, tsm, run, cfg, ledger, plan, reference):
    base = summary_cycle(generator, tsm, run, cfg, ledger)

    def evaluate(i, state, output, seconds, records):
        problem = rejection(output.text, run.lang, cfg.gen_min_chars, cfg.gen_lang_min_ratio)
        error = output.error or (problem[0] if problem else None)
        if not error:
            try:
                # A shared first draw can itself be invalid. Pin the first observed
                # profile for all arms, independently of which draw produced it.
                record = base.diagnose(i, state, output.text, seconds, reference)
                if not reference:
                    reference.append(record)
                ledger.revision = record.profile_revision
                ledger.attempts[-1]["profile_revision"] = ledger.revision
                return record
            except ProfileConflict:
                ledger.attempts[-1]["rejected"] = "profile_conflict"
                raise
            except TSMError:
                error = "diagnosis_failed"
        ledger.attempts[-1]["rejected"] = error
        return IterationRecord(iteration=i, theta=state, summary_text=output.text,
                               seconds=seconds, gen_seconds=seconds)

    def signal(records, terminal):
        i = len(records) - 1
        if name == "BON":
            return "constant"
        if name == "RAND":
            if i + 1 >= run.t_max:
                return "t_max_reached"
            return None if plan[i] else "no_feasible_action"
        valid = [r for r in records if r.q is not None]
        if records[-1].q is None:
            return "t_max_reached" if i + 1 >= run.t_max else None
        return base.signal(valid, terminal)

    def policy(records):
        if name == "RAND":
            return plan[len(records) - 1]
        if records[-1].q is None:
            return Decision(records[-1].theta, "retry", retry=True)
        return base.policy([r for r in records if r.q is not None])

    return replace(base, generate=lambda i, req: draw(generator, ledger, i, req, name),
                   diagnose=evaluate, policy=policy, signal=signal)


def run_comparison(generator, tsm, run, budget=5, cfg=settings):
    """One document and repeat. Each arm is charged for its copy of draw zero."""
    if type(budget) is not int or budget not in BUDGETS or not run.diagnose or not run.profile_id:
        raise ValueError("Нужны бюджет 2, 3 или 5 и профиль диагностики")
    if generator.backend == "transformers":
        raise ValueError("Для парного опыта требуется поддержка seed")
    run = replace(run, mode="E3", use_keywords=False, keywords=[], use_feedback=True, revise=False)
    initial = run.theta0
    shared = new_ledger(generator, run.original_text, budget, cfg, profile=run.profile_id,
                        limit=run.max_generation_requests, seed=run.seed, repeat=run.repeat)
    key = [shared.seed, shared.document, shared.model, shared.repeat]
    plan = random_plan(initial, summary_cycle(generator, tsm, run, cfg, shared), cfg, key)
    reference, first = [], []
    common = _arm_cycle("E3*", generator, tsm, run, cfg, shared, plan, reference)
    branches = {}
    shared.revision = run.expected_revision

    def violation(exc, arm, ledger, records):
        # Store the colliding dispatch even though no valid observation was added.
        branches[arm] = dict(trajectory=[r.model_dump(by_alias=True) for r in records],
                             accounting=ledger.report(), stop="profile_conflict")
        copies = len(branches) - 1
        charged = sum(v["accounting"]["generation_requests"] for v in branches.values())
        services = sum(v["accounting"]["service_requests"] for v in branches.values())
        return dict(version=VERSION, policy_version=POLICY_VERSION, budget=budget,
                    status="protocol_violation", assigned=1, failures=1, comparable=False,
                    error=str(exc), failed_arm=arm, profile_id=run.profile_id,
                    expected_revision=run.expected_revision or shared.revision,
                    expected_encoder=run.expected_encoder, selection_strategy=run.selection_strategy,
                    physical=charged-copies, charged=charged, saved=copies,
                    services=services-copies*len(shared.services), branches=branches,
                    slices={}, selections={})

    try:
        common.run(initial, 1, first)
    except ProfileConflict as exc:
        return violation(exc, "shared", shared, first)
    selections = {rule: {b: {} for b in BUDGETS if b <= budget} for rule in ("R0", "R1")}
    slices = selections[run.selection_strategy]
    for arm_index, name in enumerate(ARMS):
        ledger = deepcopy(shared)
        ledger.seed_offset = arm_index * max(BUDGETS)
        ledger.revision = reference[0].profile_revision if reference else None
        cycle = _arm_cycle(name, generator, tsm, run, cfg, ledger, plan, reference)
        records = []
        try:
            end = cycle.run(initial, budget, records, fixed=True, first=first[0])
        except ProfileConflict as exc:
            return violation(exc, name, ledger, records)
        branches[name] = dict(trajectory=[r.model_dump(by_alias=True) for r in records],
                              accounting=ledger.report(), stop=end.reason,
                              frozen_at=end.iteration if end.reason != "budget" else None)
        for b in slices:
            prefix = records[:b]
            invalid = sum(r.q is None for r in prefix)
            for rule, results in selections.items():
                selected = cycle.select(prefix, rule) if invalid < b else None
                results[b][name] = dict(iteration=selected.iteration if selected else None,
                                        q=selected.q if selected else None,
                                        hit=bool(selected and cycle.admissible(selected)),
                                        invalid=invalid)
    charged = sum(v["accounting"]["generation_requests"] for v in branches.values())
    saved = (len(ARMS) - 1) * len(shared.attempts)
    services = sum(v["accounting"]["service_requests"] for v in branches.values())
    comparable = all(v["iteration"] is not None for v in slices[budget].values())
    return dict(version=VERSION, policy_version=POLICY_VERSION, budget=budget,
                assigned=1, failures=int(not comparable), comparable=comparable,
                status="done" if comparable else "unscored", profile_id=run.profile_id,
                expected_revision=run.expected_revision or (reference[0].profile_revision if reference else None),
                selection_strategy=run.selection_strategy, t_max=run.t_max,
                operator_target_words=run.operator_target_words or initial.target_words,
                q_early_stop=cfg.q_early_stop, stagnation_window=cfg.stagnation_window,
                stagnation_eps=cfg.stagnation_eps, charged=charged, saved=saved,
                physical=charged - saved, services=services - (len(ARMS) - 1) * len(shared.services),
                slice_costs={b: dict(charged=b * len(ARMS), physical=b * len(ARMS) - saved,
                                     saved=saved) for b in slices},
                branches=branches, slices=slices, selections=selections)
