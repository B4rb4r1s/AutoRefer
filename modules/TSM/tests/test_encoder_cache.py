import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.encoder_cache import local_encoders


def test_only_complete_main_snapshot_is_listed(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    repo = tmp_path / "models--org--encoder"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs/main").write_text("current")
    snapshot = repo / "snapshots/current"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    (snapshot / "tokenizer.json").write_text("{}")
    (snapshot / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"a": "shard-a", "b": "shard-b"}
    }))
    (snapshot / "shard-a").write_bytes(b"a")
    (snapshot / "shard-b").symlink_to(repo / "missing")
    assert not local_encoders()
    (repo / "missing").write_bytes(b"b")
    assert local_encoders() == {"org/encoder"}
    (repo / "refs/main").write_text("another")
    assert not local_encoders()


def test_storage(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from fastapi.testclient import TestClient
    from src.api import app, settings

    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(settings, "profiles_dir", tmp_path)
    repo = tmp_path / "models--org--encoder"
    def download(name, cache_dir, allow_patterns):
        assert "model.safetensors" in allow_patterns
        assert "pytorch_model.bin" not in allow_patterns
        (repo / "refs").mkdir(parents=True)
        (repo / "refs/main").write_text("current")
        snapshot = repo / "snapshots/current"
        snapshot.mkdir(parents=True)
        for file in ("tokenizer.json", "model.safetensors", "config.json"):
            (snapshot / file).write_text("{}")
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        constants=SimpleNamespace(HF_HUB_OFFLINE=False), snapshot_download=download,
        HfApi=lambda: SimpleNamespace(list_repo_files=lambda name: ["model.safetensors"])))
    client = TestClient(app)
    path = "/model-storage"
    assert client.get(path).json()["installed"] == []
    for action, expected in [("download", ["org/encoder"]), ("delete", [])]:
        assert client.post(path, json=dict(name="org/encoder", action=action)).is_success
        assert client.get(path).json()["installed"] == expected
    assert not repo.exists()
    for name in ("../outside", "org--encoder", "/tmp/file"):
        assert client.post(path, json=dict(name=name, action="delete")).status_code == 422
