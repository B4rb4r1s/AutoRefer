import csv
import json

import httpx
import pytest
from test_orchestrator import _setup, execute_run, RunConfig
from src.clients.kgs import HttpKGSClient
from src.results import runs_export_csv, study_item_rows, build_rows
from src.study import study_summary


def test_portal_r1_and_cost_export():
    db, kwe, _, rid, request = _setup(RunConfig(profile_id="p", selection_strategy="R1",
                                                max_generation_requests=4, seed=3, repeat=2))

    def answer(req):
        body = json.loads(req.content)
        assert body["selection_strategy"] == "R1" and body["max_generation_requests"] == 4
        assert body["seed"] == 3 and body["repeat"] == 2
        return httpx.Response(200, json={
            "best_summary": "old", "best_q": .9, "best_iteration": 0, "total_iterations": 2,
            "selected_summary": "chosen", "selected_q": .7, "selected_iteration": 1,
            "selected_class": "c1", "last_class": "c1", "ever_reached_target": True,
            "reached_target": True, "stop_reason": "reached_target",
            "selection_strategy": "R1", "policy_version": "kgs-v2",
            "trajectory": [{"iteration": 0, "class": "c5", "z": {"lex": .1}},
                           {"iteration": 1, "class": "c1", "z": {"lex": .8}}],
            "accounting": {"generation_requests": 3, "service_requests": 2}})

    client = HttpKGSClient("http://test", 2, transport=httpx.MockTransport(answer))
    execute_run(db, kwe, client, rid, request)
    item = db.runs[rid]
    result = item["result"]
    assert result["summary"] == "chosen" and result["z"]["lex"] == .8
    assert (result["q"], result["class"], result["best_q"]) == (.7, "c1", .9)
    exp = db.create_run("experiment", {}, parent_id=99)
    item.update(kind="experiment_item", parent_id=exp)
    for row in (study_item_rows(db, 99)[0], build_rows(db, exp)[0],
                next(csv.DictReader(runs_export_csv([item]).splitlines()))):
        assert int(row["generation_requests"]) == 3
        assert int(row["best_iteration"]) == 0 and int(row["selected_iteration"]) == 1
        assert row["selection_strategy"] == "R1"
    db.runs[100] = {**item, "result": {**result, "selection_strategy": "R0", "q": .9}}
    assert len(study_summary(db, 99)["rows"]) == 2


def test_failed_accounting_retained():
    db, kwe, _, rid, request = _setup()
    error = {"message": "budget", "accounting": {"generation_requests": 1},
             "stop_reason": "request_budget", "total_iterations": 0}
    client = HttpKGSClient("http://test", 2, transport=httpx.MockTransport(
        lambda req: httpx.Response(502, json={"detail": error})))
    execute_run(db, kwe, client, rid, request)
    assert db.runs[rid]["status"] == "error"
    assert db.runs[rid]["result"]["accounting"] == error["accounting"]


@pytest.mark.parametrize("theta", [{"temperature": 1}, {"k": 31}, {"target_words": 49}])
def test_portal_rejects_out_of_domain_theta(theta):
    with pytest.raises(ValueError):
        RunConfig(profile_id="p", theta0=theta)


def test_undiagnosed_share_is_unknown():
    from src.experiments import aggregate_items
    db, kwe, kgs, rid, request = _setup(RunConfig(lang="en"))
    execute_run(db, kwe, kgs, rid, request)
    exp = db.create_run("experiment", {}, parent_id=99)
    db.runs[rid].update(kind="experiment_item", parent_id=exp)
    for result in (aggregate_items(db, exp), study_summary(db, 99)["rows"][0]):
        assert result["share_c1"] is result["share_early_stop"] is None


def test_revision_for_series(monkeypatch):
    from src import api
    import pytest
    monkeypatch.setattr(api.settings, "tsm_dummy", False)
    monkeypatch.setattr(api.tsm_client, "profiles", lambda: [
        dict(profile_id="p", profile_revision="v1", test_ids=[1, 2]),
        dict(profile_id="q", profile_revision="v2")])
    grid = [dict(profile_id=k) for k in ("p", "q")]
    assert api._series_revisions(grid, [1]) == {"p": "v1", "q": "v2"}
    with pytest.raises(api.HTTPException):
        api._series_revisions(grid, [3])
