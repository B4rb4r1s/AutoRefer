import numpy as np
import pandas as pd
import pytest

from analysis.ch4lib import stats
from analysis.replay_kgs import SNAPSHOT, replay


def test_complete_pairs_and_holm():
    d = pd.DataFrame(dict(publication_id=[1, 2, 1], arm=["a", "a", "b"], q=[1, .9, .8]))
    assert list(stats.paired_frame(d, "arm", "a", "b").index) == [1]
    assert stats.paired_frame(d, "arm", "a", "missing").empty
    with pytest.raises(ValueError):
        stats.paired_frame(pd.concat([d, d]), "arm", "a", "b")
    assert stats.wilcoxon_paired([.4, np.nan, .8], [.4, .7, np.inf])["n_pairs"] == 1
    with pytest.raises(ValueError):
        stats.wilcoxon_paired([.4], [.5, .6])
    with pytest.raises(ValueError):
        stats.holm([.05, np.nan])
    assert stats.holm([.01, .04, .03]) == pytest.approx([.03, .06, .06])


@pytest.mark.skipif(not (SNAPSHOT / "items.parquet").exists(), reason="local snapshot unavailable")
def test_archive_replay():
    frame = pd.DataFrame(replay())
    assert frame.run_id.is_unique
    for mode, counts, means in [
            ("E3", (478, 511, 45, 42, 389, 409), (.811554, .809873)),
            ("E4", (454, 492, 71, 71, 348, 369), (.797262, .794600))]:
        g = frame[frame["mode"] == mode]
        assert (len(g), g.transitions.sum(), g.theta.map(bool).sum(), g.inputs.map(bool).sum(),
                g.class_r0.eq("c1").sum(), g.class_r1.eq("c1").sum()) == counts
        assert (g.q0.mean(), g.q1.mean()) == pytest.approx(means, abs=5e-7)
        assert (g.delta <= 0).all()


def test_epoch_and_dedup():
    from analysis.ch4lib.data import dedup_latest, DEDUP_KEYS
    from analysis.export_terms import fetch_result_keywords
    from unittest.mock import Mock
    df = pd.DataFrame([{**dict.fromkeys(DEDUP_KEYS, 1), "run_id": i, "selection_strategy": rule}
                       for i, rule in enumerate(["R0", "R0", "R1"])])
    assert dedup_latest(df)[0].run_id.tolist() == [1, 2]
    cur = Mock()
    cur.fetchall.return_value = [{"tm": "dep_tree", "publication_id": 1, "run_id": 42,
                                  "kw": [{"term": "пример"}]}]
    for legacy in (False, True):
        assert fetch_result_keywords(cur, legacy).run_id.tolist() == [42]
        sql, params = cur.execute.call_args.args
        assert "exp.parent_id = 26226" in sql and params[-1] is legacy


@pytest.mark.skipif(not (SNAPSHOT / "calibration_pairs.parquet").exists(), reason="local snapshot unavailable")
def test_holdout():
    from analysis.holdout import sensitivity
    d = sensitivity()
    assert d["test"] == {"chem": 60, "ecnm": 40}
    assert [d["overlap"], d["overlap_kept"]] == [100, 76]
    assert [sum(d[k].values()) for k in ("source", "retained", "train", "kept")] == [479, 412, 379, 325]
    assert d["issued"] == dict(E1=[488, 235, 182], E2=[478, 198, 157],
                               E3=[478, 389, 303], E4=[454, 348, 262])


def test_conditions_and_repeat_cells():
    import json
    from itertools import product
    from analysis.ch4lib.data import dedup_latest, require_single_condition
    from analysis.export_snapshot import attach_conditions
    configs = [dict(model="m", profile_id=p, t_max=t, repeat=i, use_feedback=True)
               for t, p, i in product([3, 5], ["a", "b"], [0, 1])]
    rows = pd.DataFrame([dict(exp_id=i, run_id=i, status="done", publication_id=1,
                              config_json=json.dumps(cfg), context_json="{}", model="m",
                              mode="E3", terms_key="—", profile_id=cfg["profile_id"])
                         for i, cfg in enumerate(configs + configs[:1])])
    cells, dropped = dedup_latest(attach_conditions(rows))
    assert dropped == 1 and set(cells.run_id) == set(range(1, 9))
    assert cells.condition_id.nunique() == 4 and len(cells) == 8
    with pytest.raises(ValueError):
        require_single_condition(cells)


def test_q_tolerance_and_model_keys():
    from analysis.replay_kgs import equal_q
    assert equal_q(.8, .8 + 5e-13)
    assert not equal_q(.8, .8000000001)
    data = pd.DataFrame(dict(publication_id=[1, 1, 1, 1], model=["a", "a", "b", "c"],
                             mode=["E1", "E3", "E1", "E3"], q=[.5, .6, .7, .8]))
    assert list(stats.paired_frame(data, "mode", "E1", "E3").index) == [(1, "a")]


@pytest.mark.skipif(not (SNAPSHOT / "items.parquet").exists(), reason="local snapshot unavailable")
def test_archive_metrics_and_pairs(tmp_path):
    from analysis.replay_kgs import check_archive, study_cells, verified_profile, PROFILE
    report = check_archive()
    assert [report[k] for k in ("final_q", "step_q", "raw", "step_classes")] == [30402, 31503, 9546, 9681]
    assert report["max_error"] <= 1e-12
    # Independent vector calculation for these archived h and beta only.
    for name in ("items", "trajectories"):
        df = pd.read_parquet(SNAPSHOT / (name + ".parquet")).dropna(subset=["q"])
        z = df[["z_lex", "z_sem", "z_comp"]].values
        g = z / (1 + np.array([0, 1, .5]) / (1 + np.exp(-2*z)))
        q = np.exp(-np.column_stack([g, g[:, 0] - g[:, 1]])**2 / 2).mean(axis=1)
        assert np.max(np.abs(q - df.q.to_numpy())) <= 1e-12
    changed = tmp_path / "altered.json"
    changed.write_bytes(PROFILE.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        verified_profile(SNAPSHOT, changed)
    cells = study_cells(SNAPSHOT, verified_profile(SNAPSHOT, PROFILE))
    paired = stats.paired_audit(cells)
    assert [paired["all_four"], paired["assigned"]] == [434, 500]
    assert [row["complete"] for row in paired["pairs"].values()] == [472, 446, 442]
    assert paired["pairs"]["E3/E4"]["delta_c1_failures_as_misses"] == pytest.approx(-.082)
    for mode, counts in [("E3", (10, 12)), ("E4", (20, 26))]:
        assert paired["modes"][mode]["errors_by_model"] == dict(zip(
            ("qwen3:4b-fp16", "qwen3:8b-fp16"), counts))
    with pytest.raises(ValueError):
        stats.paired_audit(pd.concat([cells, cells.head(1)]))


def test_notebook_cells_compile_without_writing():
    from analysis._build_nb import CELLS
    for i, (kind, source) in enumerate(CELLS):
        if kind == "code":
            compile(source, f"cell{i}", "exec")


@pytest.mark.skipif(not (SNAPSHOT / "items.parquet").exists(), reason="local snapshot unavailable")
def test_factorial_slice_and_notebook_means():
    from unittest.mock import Mock
    from analysis._build_nb import CELLS
    from analysis.ch4lib import data as D
    items = D.load_items()
    canon = D.slice_canonical(items)
    assert len(canon) == 6661 and set(canon.study_id) == set(D.CANONICAL_STUDIES)
    assert not canon.duplicated(D.DEDUP_KEYS).any()
    with pytest.raises(ValueError, match="Multiple conditions"):
        D.slice_canonical(items, study_ids=None)
    selected = items[items.study_id.isin(D.CANONICAL_STUDIES) & items.is_canon_model &
                     items.profile_id.isin(D.PROFILE_ALPHA)]
    assigned, _ = D.dedup_latest(D.apply_era_policy(selected)[0])
    D.require_single_condition(assigned)
    ns = dict(D=D, S=stats, pd=pd, ST=Mock(), keynums={}, canon=canon, assigned=assigned)
    for prefix in ("# Т3A", "# Т4A"):
        exec(next(s for k, s in CELLS if k == "code" and s.startswith(prefix)), ns)
    assert ns["audit"]["all_four"] == 434
    for name, expected in (("macro", .8165050505050505), ("pooled", 389/478)):
        assert ns[name].set_index("mode").loc["E3", "share_c1"] == pytest.approx(expected, abs=1e-14)
    assert ns["pooled4"].set_index("terms_method").loc["dep_tree", "share_c1"] == pytest.approx(348/454, abs=1e-14)
