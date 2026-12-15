"""Golden requests, TSM calls and complete responses at 0ddc8b7, excluding clocks."""
import os
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.accounting import digest
from src.config import Settings
from src.loop import run_loop
from src.modes import resolve_run_config
from src.schemas import IterateRequest, ZScores
from src.tsm_client import DiagnoseResult


@pytest.mark.parametrize("mode,expected", [
    ("E1", "e42bff45e187add1fb1e7359ebbe9c19c4e42f6a4b43da3b32bdb0a81e231729"),
    ("E2", "4b8abb9a9403b3702f959c02805832224487767980428303ae14e0d40b2eb395"),
    ("E3", "015ed68f55af8e92d34f0124d44fa0b40f8b2b52f5dde420c25e44fb0ca528cb"),
    ("E4", "a6729cc51a6f7e97fe04a6c181d36b54a8011bccd8f5a120bf6c36ba452c9b36"),
    ("E5", "b3319f868b8aa8644d37a873501c1dfa4e9456dced104840a5ac2fc217c7dfde"),
    ("en", "bb51a36eef8e9b91293665d537e31c754c67785db1593d8bc21048250ed3eb41"),
])
def test_original_modes(mode, expected, monkeypatch):
    for name in tuple(os.environ):
        if name.startswith("KGS_"):
            monkeypatch.delenv(name)
    cfg = Settings(_env_file=None)
    request = IterateRequest(
        original_text="Текст статьи", keywords=["алгоритм", "модель"],
        mode="E5" if mode == "en" else mode, profile_id="p", t_max=5,
        selection_strategy="R1", lang="en" if mode == "en" else "ru")
    run = resolve_run_config(request, cfg)
    gen = Mock(id="offline", backend="dummy", seed=0)
    gen.generate.side_effect = ["первый", "второй", "третий"]
    tsm = Mock()
    tsm.diagnose.side_effect = [
        DiagnoseResult(ZScores(lex=0, sem=0, comp=z), c, q, profile_revision="v1")
        for z, c, q in [(2, "c5", .9),
                         (-2, "c6", .6),
                         (0, "c1", .8)]]
    result = run_loop(gen, tsm, run, cfg).model_dump(by_alias=True)
    for row in result["trajectory"] + result["accounting"]["services"]:
        for key in ("gen_seconds", "diag_seconds", "seconds"):
            row.pop(key, None)
    calls = [[(c.args, c.kwargs) for c in f.call_args_list] for f in (gen.generate, tsm.diagnose)]
    actual = digest([calls, result])
    assert actual == expected
