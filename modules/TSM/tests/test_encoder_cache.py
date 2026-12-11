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
