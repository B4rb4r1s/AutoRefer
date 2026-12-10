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
