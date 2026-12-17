"""Reclassify the archived R0 outputs, without regeneration or writing the archive."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

from .ch4lib.data import CANON_MODEL_MAP
from modules.TSM.src.calibration import build_profile, iterative_3sigma
from modules.TSM.src.holdout import counts, split
from modules.TSM.src.profile import CalibrationProfile
from modules.TSM.src.service import diagnose_from_metrics

SNAPSHOT = Path(__file__).parent / "results/snapshot"
PROFILE = Path(__file__).resolve().parents[1] / "modules/TSM/profiles/calib-480-v15-rRl.json"
METRICS = ["s_lex", "s_sem", "s_comp"]


def verified_profile(snapshot, path):
    manifest = json.loads((snapshot / "manifest.json").read_text())
    raw = path.read_bytes()
    profile = CalibrationProfile.model_validate_json(raw)
    expected = manifest["profile_files_sha256_16"][profile.profile_id + ".json"]
    if len(expected) != 16 or sha256(raw).hexdigest()[:16] != expected:
        raise ValueError(f"Profile SHA-256 mismatch: {path}")
    return profile


def study_cells(snapshot, profile):
    items = pd.read_parquet(snapshot / "items.parquet")
    subset = items[(items.study_id == 26226) & (items.profile_id == profile.profile_id)
                   & (~items.use_keywords | items.terms_method.eq("dep_tree"))].copy()
    ids = set(range(1, 101))
    if (set(subset.publication_id) != ids or len(subset) != 2000
            or set(subset["mode"]) != {"E1", "E2", "E3", "E4"}
            or set(subset.model) != set(CANON_MODEL_MAP) or not subset.run_id.is_unique
            or subset.duplicated(["publication_id", "model", "mode"]).any()
            or subset[["model", "publication_id", "mode"]].isna().any().any()
            or not subset.use_keywords.eq(subset["mode"].isin(["E2", "E4"])).all()):
        raise ValueError("Unexpected 26226 sample or duplicate cell")
    return subset


def with_metrics(snapshot, items):
    raw = pd.read_parquet(snapshot / "raw_metrics.parquet")
    result = items.merge(raw.dropna(subset=["abstract_id"]), on="abstract_id",
                         how="left", validate="m:1")
    if result[METRICS].isna().any().any():
        raise ValueError("Missing selected abstract metrics")
    return result


def sensitivity(snapshot=SNAPSHOT, profile_path=PROFILE):
    old = verified_profile(snapshot, profile_path)
    items = study_cells(snapshot, old)
    pairs = pd.read_parquet(snapshot / "calibration_pairs.parquet").sort_values("publication_id")
    pubs = pd.read_csv(snapshot / "publications.csv").rename(columns={"id": "publication_id"})
    pairs = pairs.merge(pubs[["publication_id", "tag"]], validate="1:1", how="left")
    if pairs.tag.isna().any() or set(pairs.publication_id) != set(pubs.publication_id):
        raise ValueError("Calibration/publication mismatch")
    keep, _ = iterative_3sigma(pairs[METRICS].to_numpy())
    retained = pairs[keep]
    if (set(pairs[~keep].publication_id) != set(old.meta.outliers["ids"])
            or not (pairs.is_outlier == ~keep).all()):
        raise ValueError("Archived 3σ mask mismatch")
    ids = sorted(map(int, items.publication_id.unique()))
    train, plan = split(pairs.to_dict("records"), test_ids=ids)
    x = pd.DataFrame(train)[METRICS].to_numpy()
    new = build_profile("sensitivity-26226", x, sample_ids=plan["train_ids"],
                        encoder=old.metric_convention.encoder, kfold=5, fold_seed=0, bootstrap=0,
                        **old.hyperparams.model_dump())
    kept = [row for row, ok in zip(train, iterative_3sigma(x)[0]) if ok]
    report = dict(profile_sha256=sha256(profile_path.read_bytes()).hexdigest(),
                  test=plan["test_topics"], source=counts(pairs.to_dict("records")),
                  retained=counts(retained.to_dict("records")),
                  overlap=len(plan["overlap_before"]), overlap_kept=len(set(retained.publication_id) & set(ids)),
                  train=plan["train_topics"], kept=counts(kept), text_check="unavailable",
                  mu=new.mu.model_dump(), sigma=new.sigma.model_dump(), thresholds=new.thresholds.model_dump(),
                  issued={})
    for mode, group in with_metrics(snapshot, items[items.status == "done"]).groupby("mode"):
        classes = [diagnose_from_metrics(new, *row)[1] for row in group[METRICS].itertuples(index=False)]
        report["issued"][mode] = [len(group), int(group["class"].eq("c1").sum()), classes.count("c1")]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--profile", type=Path, default=PROFILE)
    args = parser.parse_args()
    print(json.dumps(sensitivity(args.snapshot, args.profile), indent=2))
