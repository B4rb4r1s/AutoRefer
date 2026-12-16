"""Regression checks for the filename/ID collision and calibration lifecycle."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import calibration
from src.config import settings
from src.profile import ProfileError, catalog, change_catalog, list_profiles, load_profile
from src.schemas import CalibrateRequest


def test_catalog_lifecycle(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "profiles_dir", tmp_path)
    monkeypatch.setattr(settings, "db_dsn", "test")
    monkeypatch.setattr(calibration.db, "get_writer", lambda: None)
    pairs = [dict(original_text="word " * (i + 2), summary_text="word", publication_id=i)
             for i in range(10)]
    monkeypatch.setattr(calibration.db, "read_calibration_pairs", lambda *args: pairs)
    monkeypatch.setattr(calibration, "bertscore_f1_batch", lambda *args, **kw: [0.5 + i/100 for i in range(10)])
    monkeypatch.setattr(calibration, "calibration_layers", lambda encoder: 3)
    monkeypatch.setattr(calibration, "rouge_l_precision", lambda orig, *args: 1 / len(orig))
    encoder = "test/encoder"
    change_catalog(tmp_path, "service", "add_encoder", encoder)
    request = CalibrateRequest(label="custom", encoder=encoder, kfold=0)
    profile = calibration.calibrate(request)
    assert profile.metric_convention.num_layers == 3
    assert profile.meta.parameters["encoder"] == encoder
    with pytest.raises(ValueError, match="ID уже занят"):
        calibration.calibrate(request)
    assert change_catalog(tmp_path, "service", "default", "custom")["default_profile"] == "custom"
    with pytest.raises(ProfileError):
        change_catalog(tmp_path, "service", "delete_profile", "custom")
    with pytest.raises(ProfileError):
        change_catalog(tmp_path, "service", "remove_encoder", encoder)

    updated = calibration.calibrate(CalibrateRequest(update_profile="custom", alpha=15))
    assert updated.metric_convention.encoder == encoder
    assert updated.meta.parameters["kfold"] == 0
    before = (tmp_path / "custom.json").read_bytes()
    with monkeypatch.context() as broken:
        broken.setattr(calibration.db, "read_calibration_pairs", lambda *args: [])
        with pytest.raises(ValueError, match="нет пар"):
            calibration.calibrate(CalibrateRequest(update_profile="custom"))
    assert (tmp_path / "custom.json").read_bytes() == before

    alias = tmp_path / "wrong.json"
    alias.write_bytes((tmp_path / "custom.json").read_bytes())
    assert "wrong" in catalog(tmp_path, "service")["issues"]
    assert [p.profile_id for p in list_profiles(tmp_path)] == ["custom"]
    with pytest.raises(ProfileError):
        load_profile(tmp_path, "wrong")

    calibration.calibrate(request.model_copy(update={"update_profile": "wrong", "alpha": 10}))
    assert load_profile(tmp_path, "wrong").hyperparams.alpha == 10
    change_catalog(tmp_path, "service", "default", "wrong")
    change_catalog(tmp_path, "service", "delete_profile", "custom")
    change_catalog(tmp_path, "service", "add_encoder", "unused")
    assert "unused" not in change_catalog(tmp_path, "service", "remove_encoder", "unused")["encoders"]


def test_service_encoder_is_independent_of_profile(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from src.api import app
    from src import metrics
    from src.profile import service_encoder
    from types import SimpleNamespace
    import numpy as np

    monkeypatch.setattr(settings, "profiles_dir", tmp_path)
    monkeypatch.setattr(settings, "encoder", "org/service")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    repo = tmp_path / "models--org--small"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs/main").write_text("current")
    snapshot = repo / "snapshots/current"
    snapshot.mkdir(parents=True)
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        (snapshot / name).write_text("{}")
    client = TestClient(app)

    def choose(name):
        return client.post("/profile-settings", params={"action": "default_encoder", "value": name})

    assert choose("org/missing").status_code == 400
    assert service_encoder() == "org/service"
    assert choose("org/small").json()["configured_encoder"] == "org/small"
    assert client.get("/model-storage").json()["default"] == "org/small"
    change_catalog(tmp_path, settings.encoder, "add_encoder", "other")
    assert service_encoder() == "org/small"
    seen = []

    def scorer(enc, *args):
        seen.append(enc)
        return SimpleNamespace(score=lambda *_: (None, None, np.array([0.75])))

    monkeypatch.setattr(metrics, "_get_scorer", scorer)
    metrics.bertscore_f1("test", "text")
    metrics.bertscore_f1("test", "text", encoder="org/profile")
    assert seen == ["org/small", "org/profile"]
    assert choose("").json()["configured_encoder"] == "org/service"
    assert service_encoder() == "org/service"


def test_freeze_before_scoring_and_no_writes(tmp_path, monkeypatch):
    import json
    from hashlib import sha256
    from src.holdout import split
    monkeypatch.setattr(settings, "profiles_dir", tmp_path)
    monkeypatch.setattr(settings, "db_dsn", "test")
    rows = [dict(publication_id=i, abstract_id=i, tag="a_1" if i <= 6 else "b",
                 original_text="слово " * i, summary_text="тест") for i in range(1, 13)]
    rows.append(dict(rows[0], publication_id=13, original_text=" СЛОВО  "))
    monkeypatch.setattr(calibration.db, "read_calibration_pairs", lambda *args: rows[::-1])
    monkeypatch.setattr(calibration.db, "get_writer", lambda: pytest.fail("archive write"))

    def encode(originals, summaries, **kwargs):
        assert len(list((tmp_path / "splits").glob("*.json"))) == 1
        assert originals == [row["original_text"] for row in rows[2:-1]]
        return [.4 + i/100 for i in range(len(originals))]

    monkeypatch.setattr(calibration, "bertscore_f1_batch", encode)
    monkeypatch.setattr(calibration, "calibration_layers", lambda _: 2)
    monkeypatch.setattr(calibration, "rouge_l_precision", lambda text, *args: 1 / len(text))
    profile = calibration.calibrate(CalibrateRequest(label="separate", test_ids=[1, 2], encoder="model"))
    plan = profile.meta.parameters["split"]
    assert plan["excluded_duplicates"] == [13] and not plan["overlap_train"] and not plan["overlap_kept"]
    saved = json.loads(next((tmp_path / "splits").glob("*.result.json")).read_text())
    assert saved["profile_sha256"] == sha256((tmp_path / "separate.json").read_bytes()).hexdigest()
    a, b = [split(x, test_size=4, seed=7)[1] for x in (rows, rows[::-1])]
    assert a == b and a["test_topics"] == {"a": 2, "b": 2}
    for invalid in ([1, 1], [1, 13], [14], []):
        with pytest.raises(ValueError):
            split(rows, test_ids=invalid)
    with pytest.raises(ValueError):
        calibration.calibrate(CalibrateRequest(update_profile="separate"))
