"""Integration with a disposable DB initialized by data/schema.sql. No provider calls."""
import os
from unittest.mock import patch

from fastapi.testclient import TestClient
import psycopg
import pytest


@pytest.mark.parametrize("fails", [False, True])
def test_http_and_persisted_log_match(fails, monkeypatch, tmp_path):
    dsn = os.environ["AUTOREFER_TEST_DSN"]
    monkeypatch.setenv("KGS_DUMMY", "true")
    monkeypatch.setenv("KGS_TSM_DUMMY", "true")
    from modules.KGS.src import api
    from modules.KGS.src.tsm_client import DummyTSMClient, TSMError

    class LocalTSM(DummyTSMClient):
        def diagnose(self, *args, **kwargs):
            if fails and kwargs.get("abstract_id"):
                raise TSMError("unavailable")
            return super().diagnose(*args, **kwargs)

    monkeypatch.setattr(api.settings, "db_dsn", dsn)
    monkeypatch.setattr(api, "_tsm_client", LocalTSM())
    with psycopg.connect(dsn, autocommit=True) as conn:
        text = "Текст для проверки журнала сохранения результатов."
        pub = conn.execute("INSERT INTO publications(title, full_text) VALUES ('test', %s) RETURNING id",
                           (text,)).fetchone()[0]
        with patch.object(api.db, "export_trajectory", return_value=tmp_path / "test.json"):
            response = TestClient(api.app).post("/iterate", json=dict(
                original_text=text, publication_id=pub, profile_id="p", use_feedback=False))
        assert response.status_code == 200, response.text
        result = response.json()
        metadata = conn.execute("SELECT keywords_config FROM abstracts WHERE id = %s",
                                (result["abstract_id"],)).fetchone()[0]
        assert metadata["accounting_stage"] == "final"
        assert metadata["accounting"] == result["accounting"]
        event = result["accounting"]["services"][-1]
        assert event["service"] == "tsm/persist" and ("error" in event) == fails


def test_snapshot_conditions_match_portal():
    from itertools import product
    from portal.src.db import PortalDB
    from portal.src.study import study_summary
    from analysis.export_snapshot import ITEMS_SQL, fetch_df, attach_conditions
    from analysis.ch4lib.data import dedup_latest

    dsn = os.environ["AUTOREFER_TEST_DSN"]
    db = PortalDB(dsn)
    db.ensure_schema()
    with psycopg.connect(dsn, autocommit=True) as conn:
        pub = conn.execute("INSERT INTO publications(title, full_text) VALUES ('grid', 'test') RETURNING id").fetchone()[0]
        study = db.create_run("study", {"selection": {"ids": [pub]}})
        for t, p, r in product((3, 5), ("a", "b"), range(2)):
            cfg = dict(t_max=t, profile_id=p, model="m", backend="dummy", use_feedback=True,
                       use_keywords=True, terms={"method": "dep_tree", "top_k": 10}, repeat=r)
            exp = db.create_run("experiment", cfg, parent_id=study)
            for q in ([.3, .9] if (t, p, r) == (3, "a", 0) else [.9]):
                item = db.create_run("experiment_item", cfg, publication_id=pub, parent_id=exp)
                db.finish_run(item, {"q": q, "class": "c1", "profile_revision": p+"v1"})
        data = attach_conditions(fetch_df(conn, ITEMS_SQL))
    snapshot, dropped = dedup_latest(data[data.study_id == study])
    summary = study_summary(db, study)
    assert dropped == summary["superseded"] == 1
    assert len(snapshot) == summary["items_done"] == 8
    assert set(snapshot.condition_id) == {row["condition_id"] for row in summary["rows"]}
    assert len(summary["rows"]) == 4 and all(row["mean_q"] == .9 for row in summary["rows"])
