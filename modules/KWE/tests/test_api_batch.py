"""Тесты API пакетной обработки (Ф4): /batch и статусы.

TestClient без lifespan; БД подменяется через batch_runner.db_factory.
"""
import sys
from pathlib import Path

from fastapi.testclient import TestClient

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

import src.app as app_module  # noqa: E402
from tests.test_batch import FakeDatabase, make_pubs  # noqa: E402

client = TestClient(app_module.app)


def _wait(task_id: str):
    task = app_module.batch_runner.get(task_id)
    task._thread.join(timeout=60)
    assert not task._thread.is_alive()


def test_batch_endpoint_full_cycle(monkeypatch):
    fake = FakeDatabase(make_pubs(3))
    monkeypatch.setattr(app_module.batch_runner, "db_factory",
                        lambda dsn: fake)

    resp = client.post("/batch", json={
        "methods": ["yake"], "source": "480", "top_k": 5, "limit": 2,
    })
    assert resp.status_code == 202
    task_id = resp.json()["task_id"]
    _wait(task_id)

    status = client.get(f"/batch/{task_id}").json()
    assert status["status"] == "done"
    assert status["processed"] == 2
    assert status["methods_done"] == ["yake"]
    assert len(fake.extracted[1]) > 0

    # Задача видна в списке
    listing = client.get("/batch").json()
    assert task_id in {t["task_id"] for t in listing["tasks"]}

    # Отмена завершённой — 409
    resp = client.post(f"/batch/{task_id}/cancel")
    assert resp.status_code == 409


def test_batch_unknown_method_404():
    resp = client.post("/batch", json={"methods": ["no_such"]})
    assert resp.status_code == 404


def test_batch_unavailable_method_400():
    methods = client.get("/methods").json()["methods"]
    unavailable = [m["name"] for m in methods if not m["available"]]
    if not unavailable:
        import pytest
        pytest.skip("все методы доступны в этом окружении")
    resp = client.post("/batch", json={"methods": [unavailable[0]]})
    assert resp.status_code == 400


def test_batch_dep_tree_before_init_503():
    resp = client.post("/batch", json={"methods": ["dep_tree"]})
    assert resp.status_code == 503


def test_batch_status_not_found():
    assert client.get("/batch/nonexistent-id").status_code == 404
