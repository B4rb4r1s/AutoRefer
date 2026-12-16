import sys
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.api import app
from src import model_storage as storage


def test_storage(monkeypatch):
    client = TestClient(app)
    assert 'href="/models"' in client.get("/tools").text
    assert "models.js" in client.get("/models").text
    monkeypatch.setattr(storage.settings, "kgs_dummy", False)
    monkeypatch.setattr(storage, "_jobs", {})
    path = "/api/model-storage/kgs"
    op = dict(action="download", name="demo")
    def send(url, **kwargs):
        assert kwargs["json"] == op
        assert client.post(path, json=op).status_code == 409
        return httpx.Response(502, json={"detail": "offline"})
    monkeypatch.setattr(httpx, "post", send)
    monkeypatch.setattr(httpx, "get", lambda url, **kw: httpx.Response(
        200, json={"installed": []}, request=httpx.Request("GET", url)))
    assert client.post(path, json=op).status_code == 202
    assert client.get(path).json()["job"]["error"] == "offline"
    assert client.get("/api/model-storage/other").status_code == 422
