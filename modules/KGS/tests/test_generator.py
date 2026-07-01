"""test_generator.py — тесты интерфейса генератора Ф1 (без torch/GPU).

Запуск (plain-скрипт, как test_contracts):
    ./.auref/bin/python modules/KGS/tests/test_generator.py

Проверяет чистую логику генератора без загрузки модели: расчёт лимитов длины из
θ.target_words, проверку языка/минимальной длины, обработку отказов генерации
(повтор с теми же параметрами, исключение → повтор, отказ после исчерпания),
DummyGenerator и GeneratorService (перечень моделей, ленивость). Реальная
модель/GPU валидируется автором на сервере (бриф §11).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["KGS_DUMMY"] = "true"   # службовый режим: dummy, без весов

_KGS_ROOT = Path(__file__).resolve().parents[1]  # modules/KGS
if str(_KGS_ROOT) not in sys.path:
    sys.path.insert(0, str(_KGS_ROOT))

from src.config import Settings, settings  # noqa: E402
from src.generator import (  # noqa: E402
    DummyGenerator,
    GenerationError,
    GeneratorService,
    TransformersGenerator,
    _cyrillic_ratio,
)


def test_cyrillic_ratio():
    assert _cyrillic_ratio("привет мир") > 0.9
    assert _cyrillic_ratio("hello world") == 0.0
    assert _cyrillic_ratio("") == 0.0


def test_resolve_length_from_target_words():
    g = TransformersGenerator(settings, "m")
    max_new, min_new = g._resolve_length({"target_words": 150})
    tpw, buf = settings.tokens_per_word, settings.length_buffer_words
    assert max_new == int((150 + buf) * tpw)
    assert min_new == max(1, int(max(0, 150 - buf) * tpw))
    assert max_new > min_new >= 1


def test_resolve_length_small_target_floor():
    g = TransformersGenerator(settings, "m")
    max_new, min_new = g._resolve_length({"target_words": 60})
    assert min_new >= 1 and max_new > min_new


def test_resolve_length_defaults_without_target():
    g = TransformersGenerator(settings, "m")
    max_new, min_new = g._resolve_length({"max_new_tokens": 123, "min_new_tokens": 7})
    assert (max_new, min_new) == (123, 7)


def test_is_acceptable():
    g = TransformersGenerator(settings, "m")
    assert g._is_acceptable("Это достаточно длинный русский реферат о методе.") is True
    assert g._is_acceptable("да") is False                     # слишком коротко
    assert g._is_acceptable(
        "This is a sufficiently long english text about the method."
    ) is False                                                 # не целевой язык


def test_generate_retries_then_succeeds():
    calls = {"n": 0}
    ok = "Это приемлемый русский реферат достаточной длины о методе и результатах."

    class FakeGen(TransformersGenerator):
        def _raw_generate(self, messages, decoding):
            calls["n"] += 1
            return ["", "да", ok][min(calls["n"] - 1, 2)]

    g = FakeGen(settings, "m")
    g.max_retries = 2  # 3 попытки
    out = g.generate([{"role": "user", "content": "x"}], {})
    assert out == ok
    assert calls["n"] == 3


def test_generate_exception_then_retry():
    state = {"i": 0}
    ok = "Нормальный русский реферат достаточной длины про результаты работы."

    class FakeGen(TransformersGenerator):
        def _raw_generate(self, messages, decoding):
            state["i"] += 1
            if state["i"] == 1:
                raise RuntimeError("timeout")   # тайм-аут → повтор без расхода итерации
            return ok

    g = FakeGen(settings, "m")
    g.max_retries = 2
    assert g.generate([{"role": "user", "content": "x"}], {}) == ok


def test_generate_raises_after_retries():
    class FakeGen(TransformersGenerator):
        def _raw_generate(self, messages, decoding):
            return ""   # всегда отказ

    g = FakeGen(settings, "m")
    g.max_retries = 1
    try:
        g.generate([{"role": "user", "content": "x"}], {})
    except GenerationError:
        pass
    else:
        raise AssertionError("ожидался GenerationError после исчерпания повторов")


def test_dummy_generator_length():
    txt = DummyGenerator().generate([{"role": "user", "content": "x"}], {"target_words": 30})
    assert len(txt.split()) == 30


def test_generator_service_dummy():
    svc = GeneratorService(settings)   # settings.dummy=True
    assert svc.default_model == "dummy"
    gen = svc.ensure()
    assert gen.backend == "dummy"
    assert len(gen.generate([{"role": "user", "content": "x"}], {"target_words": 25}).split()) == 25
    assert any(m["id"] == "dummy" and m["loaded"] for m in svc.list())


def test_generator_service_real_lists_lazily():
    os.environ["KGS_DUMMY"] = "false"
    try:
        s_real = Settings()
    finally:
        os.environ["KGS_DUMMY"] = "true"
    svc = GeneratorService(s_real)
    listed = svc.list()
    ids = [m["id"] for m in listed]
    assert s_real.model_name in ids
    # Ленивость: ничего не загружено, backend — transformers.
    assert all(m["loaded"] is False for m in listed)
    assert all(m["backend"] == "transformers" for m in listed)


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
