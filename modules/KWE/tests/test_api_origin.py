"""Тесты API анализа вклада по origin (M1)."""
import sys
from pathlib import Path

from fastapi.testclient import TestClient

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

import src.app as app_module  # noqa: E402
from tests.test_origin_analysis import FakeOriginService, make_db  # noqa: E402

client = TestClient(app_module.app)


def _arm(monkeypatch, db):
    monkeypatch.setattr(app_module, "extraction_service", object())
    monkeypatch.setattr(app_module.origin_runner, "service_provider",
                        lambda: FakeOriginService())
    monkeypatch.setattr(app_module.origin_runner, "db_factory", lambda dsn: db)


def _wait(task_id):
    app_module.origin_runner.get(task_id)._thread.join(timeout=30)


def test_origin_full_cycle(monkeypatch):
    _arm(monkeypatch, make_db())
    resp = client.post("/origin-analysis", json={
        "source": "480", "match_modes": ["exact", "lemma"], "export": []})
    assert resp.status_code == 202
    tid = resp.json()["task_id"]
    _wait(tid)
    st = client.get(f"/origin-analysis/{tid}").json()
    assert st["status"] == "done"
    assert st["num_documents"] == 2
    assert [r["match_mode"] for r in st["results"]] == ["exact", "lemma"]
    gen = st["results"][0]["generative"]
    assert gen["exclusive"]["dep"] == 2
    assert tid in {t["task_id"] for t in client.get("/origin-analysis").json()["tasks"]}
    assert client.post(f"/origin-analysis/{tid}/cancel").status_code == 409


def test_origin_bad_mode(monkeypatch):
    _arm(monkeypatch, make_db())
    assert client.post("/origin-analysis", json={"match_modes": ["fuzzy"]}).status_code == 422


def test_origin_503_without_service():
    assert client.post("/origin-analysis", json={"source": "480"}).status_code == 503


def test_origin_not_found():
    assert client.get("/origin-analysis/nope").status_code == 404
