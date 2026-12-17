"""End-to-end pilot with no access to private data or a live provider."""
from pathlib import Path
import sys
from unittest.mock import Mock

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.prepare_api_pilot import prepare
from src.api_score import score, lines
from src.api_task import parse
from src.pilot import pilot


def test_pilot(tmp_path, monkeypatch):
    folder = tmp_path / "pilot"
    prepare(folder)
    source = folder / "public.jsonl"
    gold = folder / "private" / "references.json"
    refs = parse(gold.read_text())
    gold.rename(tmp_path / "held_out.json")
    assert len(refs) == 50 and "expected" not in source.read_text()
    output = folder / "smoke.jsonl"
    result = pilot(source, output)
    assert result == dict(model="smoke", tasks=50, requests=150, limit=150)
    rows = [parse(line) for line in output.read_text().splitlines()]
    stats = score(rows, refs, manifest=parse((folder / "smoke.jsonl.manifest.json").read_text()),
                  tasks=list(lines(source, True)))
    assert stats["tasks"] == 50 and stats["exact"] == 0 and stats["structurally_valid"] == 10
    assert stats["diagnoses"] == {"invalid_json": 50, "missing_field": 90, "valid": 10}
    with pytest.raises(FileExistsError):
        pilot(source, output)

    post = Mock(side_effect=httpx.ReadTimeout("timeout"))
    monkeypatch.setattr(httpx, "post", post)
    pilot(source, folder / "timeouts.jsonl", model="one-model")
    assert post.call_count == 150
    assert {c.kwargs["json"]["model"] for c in post.call_args_list} == {"one-model"}
    with pytest.raises(ValueError):
        pilot(source, folder / "bad.jsonl", model="one-model", budget=4)
    source.write_text((source.read_text().splitlines()[0] + "\n") * 50)
    with pytest.raises(ValueError):
        pilot(source, folder / "duplicates.jsonl", model="one-model")
    assert post.call_count == 150
