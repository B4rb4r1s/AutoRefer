"""test_modes.py — тесты пресетов E1–E5 и resolve_run_config Ф4.

Запуск (plain-скрипт):
    ./.auref/bin/python modules/KGS/tests/test_modes.py

Проверяет разворачивание пресета в флаги, ручной override, вывод формата из
use_keywords, уважение явного θ0 (с clamp), t_max и проброс полей запроса.
"""

from __future__ import annotations

import sys
from pathlib import Path

_KGS_ROOT = Path(__file__).resolve().parents[1]  # modules/KGS
if str(_KGS_ROOT) not in sys.path:
    sys.path.insert(0, str(_KGS_ROOT))

from src.config import settings  # noqa: E402
from src.modes import resolve_run_config  # noqa: E402
from src.schemas import IterateRequest, Theta  # noqa: E402


def _req(**over) -> IterateRequest:
    base = dict(original_text="Документ.", profile_id="p")
    base.update(over)
    return IterateRequest(**base)


def test_preset_flags_and_format():
    cases = {
        "E1": (False, False, False, "FMT_NONE"),
        "E2": (True, False, False, "FMT_LIST"),
        "E3": (False, True, False, "FMT_NONE"),
        "E4": (True, True, False, "FMT_LIST"),
        "E5": (True, True, True, "FMT_LIST"),
    }
    for mode, (uk, uf, rv, fmt) in cases.items():
        r = resolve_run_config(_req(mode=mode))
        assert (r.use_keywords, r.use_feedback, r.revise) == (uk, uf, rv), mode
        assert r.theta0.fmt == fmt, mode
        assert r.mode == mode


def test_manual_override_beats_preset():
    # E1 (без КС), но вручную включаем КС → формат становится f0.
    r = resolve_run_config(_req(mode="E1", use_keywords=True))
    assert r.use_keywords is True
    assert r.theta0.fmt == settings.fmt0
    # E5, но вручную выключаем ревизию.
    r2 = resolve_run_config(_req(mode="E5", revise=False))
    assert r2.revise is False and r2.use_feedback is True


def test_default_without_mode():
    r = resolve_run_config(_req())
    assert (r.use_keywords, r.use_feedback, r.revise) == (True, True, False)
    assert r.theta0.fmt == "FMT_LIST"


def test_explicit_theta0_respected_and_clamped():
    r = resolve_run_config(_req(
        mode="E4",
        theta0=Theta(fmt="FMT_GLOSSARY", k=20, temperature=0.5, target_words=10000),
    ))
    assert r.theta0.fmt == "FMT_GLOSSARY"        # явный θ0 не переписан
    assert r.theta0.k == 20 and r.theta0.temperature == 0.5
    assert r.theta0.target_words == 300          # закламплено в коридор [75,300]


def test_t_max_default_and_explicit():
    assert resolve_run_config(_req()).t_max == settings.t_max
    assert resolve_run_config(_req(t_max=3)).t_max == 3


def test_passthrough_fields():
    r = resolve_run_config(_req(
        keywords=["a", "b"], model="qwen2.5:7b-instruct", backend="ollama",
        publication_id=42,
    ))
    assert r.original_text == "Документ." and r.profile_id == "p"
    assert r.keywords == ["a", "b"]
    assert r.model_id == "qwen2.5:7b-instruct" and r.backend == "ollama"
    assert r.publication_id == 42


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {t.__name__}: {exc!r}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
