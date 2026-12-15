import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import db, service
from test_calibration import _build, _sample


@pytest.mark.parametrize("unit,target", [("words", 2), ("chars", 2), ("words", None), ("chars", None)])
def test_compression_units(monkeypatch, unit, target):
    profile = _build(_sample(100))
    profile.metric_convention.compression_unit = unit
    monkeypatch.setattr(service.M, "rouge_l_precision", lambda *a: .4)
    monkeypatch.setattr(service.M, "bertscore_f1", lambda *a, **k: .6)
    src, summary = "а б в длинное", "а б"
    raw, z, *_ = service.diagnose_texts(profile, src, summary, target)
    expected = .5 if unit == "words" else len(summary) / len(src)
    mu = .5 if target else profile.mu.comp
    assert raw.comp == expected
    assert z.comp == pytest.approx((expected - mu) / profile.sigma.comp)
    writer = Mock()
    db.MetricsWriter.write_base_metrics(writer, 1, 2, raw, compression_unit=unit)
    assert writer.add_metric.call_args.args[-2:] == ("compression_ratio_" + unit, expected)


@pytest.mark.parametrize("unit,text,target", [
    ("chars", " ", None), ("words", "", 5), ("chars", "...", 5), ("words", "слово", 0)])
def test_zero_length(unit, text, target):
    with pytest.raises(service.InvalidLength):
        service.compression_target(text, unit, target)


def test_degenerate_calibration():
    for x in (_sample(1), np.full((6, 3), np.nan), _sample(5).reshape(3, 5)):
        with pytest.raises(ValueError):
            _build(x)
    with pytest.raises(ValueError):
        _build(_sample(5), kfold=3)
    with pytest.raises(ValueError):
        _build(_sample(6), sample_ids=[1])


def test_invalid_diagnosis_and_tied_ranks():
    from src import q_kernel, validation
    with pytest.raises(ValueError):
        q_kernel.classify(0, 0, float("nan"), {})
    with pytest.raises(ValueError):
        q_kernel.z_score(0, 1, -1)
    assert validation.kendall_w([[1, 1, 2], [1, 1, 2]]) == pytest.approx(1)
    assert validation.kendall_w([[1, 1, 1], [1, 1, 1]]) is None


def test_dashboard_cannot_combine_different_abstracts(monkeypatch):
    connection = Mock()
    monkeypatch.setattr(db.psycopg, "connect", lambda *a, **k: connection)
    rows = [dict(publication_id=1, model_name="m", model_version=None,
                 abstract_id=aid, metric_name=key, metric_value=value)
            for aid, key, value in [(3, "lex", .99), (2, "lex", .3),
                                    (2, "sem", .8), (2, "comp", .4), (1, "sem", .6)]]
    connection.cursor.return_value.fetchall.side_effect = [[], rows]
    df = db.read_metrics_dataframe("test", "480", "lex", "sem", "comp")
    assert len(df) == 1 and df.iloc[0].lexical == .3


def test_calibration_keeps_words_on_update(tmp_path, monkeypatch):
    from src import calibration as cal
    from src.schemas import CalibrateRequest
    monkeypatch.setattr(cal.settings, "profiles_dir", tmp_path)
    monkeypatch.setattr(cal.settings, "db_dsn", "mock")
    monkeypatch.setattr(cal.settings, "compression_unit", "words")
    monkeypatch.setattr(cal.db, "get_writer", lambda: None)
    pairs = [dict(original_text="длинное " * (i + 2), summary_text="а", publication_id=i)
             for i in range(10)]
    monkeypatch.setattr(cal.db, "read_calibration_pairs", lambda *args: pairs)
    monkeypatch.setattr(cal, "bertscore_f1_batch", lambda *a, **kw: [.5 + i/100 for i in range(10)])
    monkeypatch.setattr(cal, "calibration_layers", lambda _: 3)
    monkeypatch.setattr(cal, "rouge_l_precision", lambda orig, *a: 1 / len(orig))
    first = cal.calibrate(CalibrateRequest(label="word", encoder="encoder", kfold=0))
    monkeypatch.setattr(cal.settings, "compression_unit", "chars")
    second = cal.calibrate(CalibrateRequest(update_profile="word"))
    assert second.metric_convention.compression_unit == "words"
    assert first.mu.comp == second.mu.comp == pytest.approx(np.mean(1 / np.arange(2, 12)))
