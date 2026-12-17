"""Offline one-step replay. Run from repository root with python -m analysis.replay_kgs."""
from pathlib import Path
import math
import json
from modules.TSM.src.q_kernel import classify, quality
from .ch4lib.stats import paired_audit
from .holdout import SNAPSHOT, PROFILE, verified_profile, study_cells, with_metrics
from modules.TSM.src.service import diagnose_from_metrics
import pandas as pd
from modules.KGS.src.policy import apply_policy
from modules.KGS.src.schemas import IterationRecord, Theta, ZScores
from modules.KGS.src.selection import select_candidate
from modules.KGS.src.prompt import build_prompt
from modules.KGS.src.loop import _decoding_for

def equal_q(a, b):
    return math.isclose(a, b, rel_tol=0.0, abs_tol=1e-12)


def check_archive(snapshot=SNAPSHOT, profile_path=PROFILE):
    """The three archived profiles use common h and beta. Verify selected raw scores separately."""
    profile = verified_profile(snapshot, profile_path)
    counts = json.loads((snapshot / "manifest.json").read_text())["counts"]
    items = pd.read_parquet(snapshot / "items.parquet")
    done = items[items.status == "done"]
    steps = pd.read_parquet(snapshot / "trajectories.parquet")
    if (len(items) != counts["items"] or len(done) != counts["items_done"]
            or not items.run_id.is_unique or len(steps) != counts["trajectory_rows"]
            or steps.duplicated(["run_id", "iteration"]).any()
            or not steps.run_id.isin(done.run_id).all()):
        raise ValueError("Inconsistent archive counts or run IDs")
    steps = steps.merge(done[["run_id", "profile_id"]], on="run_id", validate="m:1")
    hp = profile.hyperparams
    nu = {axis: bound.model_dump() for axis, bound in profile.nu.items()}
    max_error = 0.
    for table in (done, steps):
        for row in table.to_dict("records"):
            z = [row["z_" + k] for k in ("lex", "sem", "comp")]
            q, _ = quality(*z, hp.h_lex, hp.h_sem, hp.h_comp, hp.beta)
            if (not equal_q(q, row["q"]) or
                    row["profile_id"] == profile.profile_id and classify(*z, nu) != row["class"]):
                raise ValueError(f"Kernel mismatch for run {row['run_id']}")
            max_error = max(max_error, abs(q - row["q"]))
    selected = with_metrics(snapshot, done[done.profile_id == profile.profile_id])
    for row in selected.to_dict("records"):
        z, cls, q, _ = diagnose_from_metrics(profile, row["s_lex"], row["s_sem"], row["s_comp"])
        if (cls != row["class"] or not equal_q(q, row["q"]) or any(
                not equal_q(value, row["z_"+axis]) for axis, value in z.model_dump().items())):
            raise ValueError(f"Raw metric mismatch for abstract {row['abstract_id']}")
    return dict(final_q=len(done), step_q=len(steps), max_error=max_error, raw=len(selected),
                step_classes=int(steps.profile_id.eq(profile.profile_id).sum()))


def records(group):
    for row in group.sort_values("iteration").to_dict("records"):
        theta = {k[6:]: None if pd.isna(v) else v for k, v in row.items() if k.startswith("theta_")}
        yield IterationRecord(iteration=row["iteration"], theta=Theta(**theta),
                              z=ZScores(**{k: row["z_"+k] for k in ("lex", "sem", "comp")}),
                              diag_class=row["class"], q=row["q"], summary_text="")


def replay(snapshot=SNAPSHOT, profile_path=PROFILE):
    profile = verified_profile(snapshot, profile_path)
    items = study_cells(snapshot, profile)
    items = items[items["mode"].isin(["E3", "E4"]) & items.status.eq("done")]
    experiments = pd.read_csv(snapshot / "experiments.csv").set_index("exp_id")
    for exp in items.exp_id.unique():
        cfg = json.loads(experiments.loc[exp, "config_json"])
        if any(cfg.get(k) for k in ("revise", "theta0", "prompts", "aspect")):
            raise ValueError(f"Unexpected prompt customization in experiment {exp}")
    groups = pd.read_parquet(snapshot / "trajectories.parquet").groupby("run_id")
    for item in items.to_dict("records"):
        rid = item["run_id"]
        path = list(records(groups.get_group(rid)))
        if [r.iteration for r in path] != list(range(int(item["iterations"]))):
            raise ValueError(f"Incomplete trajectory {rid}")
        for r in path:
            # Exercise the live kernel with archived z (no re-encoding).
            metrics = [getattr(profile.mu, a) + getattr(r.z, a) * getattr(profile.sigma, a)
                       for a in ("lex", "sem", "comp")]
            _, cls, score, _ = diagnose_from_metrics(profile, *metrics)
            if cls != r.diag_class or not equal_q(score, r.q):
                raise ValueError(f"Kernel mismatch {rid}/{r.iteration}")
        r0, r1 = (select_candidate(path, rule) for rule in ("R0", "R1"))
        if r0.diag_class != item["class"] or not equal_q(r0.q, item["q"]):
            raise ValueError(f"R0 mismatch {rid}")
        # Same document and ordered terms on both sides. Only term count is
        # needed for registry templates and top-k slicing in this study.
        count = int(item["n_keywords"]) if item["use_keywords"] else 0
        terms = [f"term{i}" for i in range(count)]
        alternative = [f"термин номер {i}" for i in range(count)]
        changed, prompts, decoding, no_op = [], [], [], []
        for i, (cur, nxt) in enumerate(zip(path, path[1:])):
            prev = [r.diag_class for r in path[:i]]
            old, new = (apply_policy(cur.theta, cur.diag_class, cur.z, h)
                        for h in (prev + [cur.diag_class], prev))
            if old != nxt.theta:
                raise ValueError(f"Archive mismatch {rid}/{i}: {old} vs {nxt.theta}")
            if (build_prompt(cur.theta, "doc", terms) == build_prompt(new, "doc", terms)
                    and _decoding_for(cur.theta) == _decoding_for(new)):
                no_op.append(i)
            if old != new:
                changed.append(i)
                prompt_changed = build_prompt(old, "doc", terms) != build_prompt(new, "doc", terms)
                if prompt_changed != (build_prompt(old, "документ", alternative)
                                      != build_prompt(new, "документ", alternative)):
                    raise ValueError(f"Content-dependent comparison {rid}/{i}")
                if prompt_changed:
                    prompts.append(i)
                if _decoding_for(old) != _decoding_for(new):
                    decoding.append(i)
        yield dict(run_id=rid, mode=item["mode"], transitions=len(path)-1,
                   theta=changed, prompt=prompts, decoding=decoding, no_op=no_op,
                   first_divergence=min(changed + no_op, default=None),
                   inputs=sorted(set(prompts + decoding)),
                   class_r0=r0.diag_class, class_r1=r1.diag_class, q0=r0.q, q1=r1.q,
                   i0=r0.iteration, i1=r1.iteration, delta=r1.q-r0.q)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", help="Run-level audit, zero-based transition indices")
    parser.add_argument("--differences", help="CSV of runs with a changed decision or selection")
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--profile", type=Path, default=PROFILE)
    args = parser.parse_args()
    print(check_archive(args.snapshot, args.profile))
    cells = study_cells(args.snapshot, verified_profile(args.snapshot, args.profile))
    print(json.dumps(paired_audit(cells), indent=2))
    df = pd.DataFrame(replay(args.snapshot, args.profile))
    df["first_divergence"] = df["first_divergence"].astype("Int64")
    if args.differences:
        df[df.first_divergence.notna() | (df.i0 != df.i1)].to_csv(args.differences, index=False)
    if args.csv:
        df.to_csv(args.csv, index=False)
    for mode, g in df.groupby("mode"):
        print(mode, len(g), g.transitions.sum())
        for col in ("theta", "prompt", "decoding", "inputs", "no_op"):
            print(col, g[col].map(bool).sum(), g[col].map(len).sum())
        print(pd.crosstab(g.class_r0, g.class_r1))
        print(g[["q0", "q1", "delta"]].mean(), g.delta.describe())
        print(g.delta[g.delta != 0].describe())
