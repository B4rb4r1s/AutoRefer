"""Тесты API абляции (§4): /ablation и статусы.

TestClient без lifespan; сервис/БД подменяются через ablation_runner.
"""
import sys
from pathlib import Path

from fastapi.testclient import TestClient

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

import src.app as app_module  # noqa: E402
from tests.test_ablation import FakeService, GOLD, make_db  # noqa: E402
from tests.test_batch import FakeDatabase, make_pubs  # noqa: E402

client = TestClient(app_module.app)


def _arm(monkeypatch, db):
    # обойти 503-гейт (сервис не инициализирован в TestClient) и подменить БД
    monkeypatch.setattr(app_module, "extraction_service", object())
    monkeypatch.setattr(app_module.ablation_runner, "service_provider",
                        lambda: FakeService())
    monkeypatch.setattr(app_module.ablation_runner, "db_factory",
                        lambda dsn: db)


def _wait(task_id):
    task = app_module.ablation_runner.get(task_id)
    task._thread.join(timeout=30)
    assert not task._thread.is_alive()


def test_ablation_full_cycle(monkeypatch):
    _arm(monkeypatch, make_db())
    resp = client.post("/ablation", json={"source": "480", "match_mode": "lemma",
                                          "k_values": [5], "export": []})
    assert resp.status_code == 202
    task_id = resp.json()["task_id"]
    _wait(task_id)

    st = client.get(f"/ablation/{task_id}").json()
    assert st["status"] == "done"
    assert st["num_documents"] == 3
    assert [r["method"] for r in st["results"]] == \
        ["Полная", "Без обхода дерева", "Без нормализации", "Только дерево"]

    assert task_id in {t["task_id"] for t in client.get("/ablation").json()["tasks"]}
    assert client.post(f"/ablation/{task_id}/cancel").status_code == 409


def test_ablation_custom_configs(monkeypatch):
    _arm(monkeypatch, make_db())
    resp = client.post("/ablation", json={
        "configs": [{"name": "полн"}, {"name": "без n-грамм", "use_ngram_candidates": False}],
        "source": "480", "k_values": [5], "export": [],
    })
    assert resp.status_code == 202
    _wait(resp.json()["task_id"])
    st = client.get(f"/ablation/{resp.json()['task_id']}").json()
    assert [r["method"] for r in st["results"]] == ["полн", "без n-грамм"]


def test_ablation_bad_match_mode(monkeypatch):
    _arm(monkeypatch, make_db())
    resp = client.post("/ablation", json={"match_mode": "fuzzy"})
    assert resp.status_code == 422


def test_ablation_503_without_service():
    # extraction_service None (нет monkeypatch) -> 503
    resp = client.post("/ablation", json={"source": "480"})
    assert resp.status_code == 503


def test_ablation_status_not_found():
    assert client.get("/ablation/nope").status_code == 404
