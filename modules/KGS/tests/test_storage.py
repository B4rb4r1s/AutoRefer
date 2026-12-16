import sys
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.api import app, _gen_service


def test_storage(monkeypatch):
    monkeypatch.setattr(_gen_service, "dummy", False)
    monkeypatch.setattr(_gen_service, "_cache", {})
    names = []
    def tags(url, **kw):
        return httpx.Response(200, json={"models": [{"name": n} for n in names]},
                              request=httpx.Request("GET", url))
    def pull(url, json, **kw):
        names.append(json["name"])
        return httpx.Response(200, json={"status": "success"})
    def delete(method, url, json, **kw):
        assert method == "DELETE" and url.endswith("/api/delete")
        names.remove(json["model"])
        return httpx.Response(200, request=httpx.Request(method, url))
    monkeypatch.setattr(httpx, "get", tags)
    monkeypatch.setattr(httpx, "post", pull)
    monkeypatch.setattr(httpx, "request", delete)
    client = TestClient(app)
    path = "/model-storage"
    assert client.get(path).json()["installed"] == []
    for action, expected in [("download", ["demo:1"]), ("delete", [])]:
        assert client.post(path, json=dict(name="demo:1", action=action)).is_success
        assert client.get(path).json()["installed"] == expected
    assert not _gen_service._cache
