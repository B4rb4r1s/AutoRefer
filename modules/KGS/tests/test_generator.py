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
    OllamaGenerator,
    TransformersGenerator,
    _cyrillic_ratio,
)


def _settings_with(**env) -> Settings:
    """Собрать Settings с временными env-переменными (и вернуть окружение назад)."""
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update({k: str(v) for k, v in env.items()})
    try:
        return Settings()
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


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


def test_generate_retries_with_requested_language():
    ru = "Это достаточно длинный русский реферат о методе."
    en = "This is a sufficiently long english text about the method."
    calls = []

    class FakeGen(TransformersGenerator):
        def _raw_generate(self, messages, decoding):
            calls.append(messages)
            return (en, ru)[len(calls) - 1]

    gen = FakeGen(settings, "m")
    messages = [{"role": "user", "content": "Исходный текст."}]
    assert gen.generate(messages, {}) == ru
    assert calls[0] == messages
    assert "на русском языке" in calls[1][-1]["content"]
    assert messages[-1]["content"] == "Исходный текст."
    calls.clear()
    assert gen.generate(messages, {"lang": "en"}) == en
    gen.max_retries = 0
    calls.clear()
    try:
        gen.generate(messages, {"lang": "ru"})
    except GenerationError as exc:
        assert "transformers/m" in str(exc)
        assert "проверка языка ru" in str(exc)
        assert en not in str(exc)
    else:
        raise AssertionError("ожидался отказ из-за языка")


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
    svc = GeneratorService(_settings_with(KGS_DUMMY="true"))
    assert svc.default_model == "dummy"
    gen = svc.ensure()
    assert gen.backend == "dummy"
    assert len(gen.generate([{"role": "user", "content": "x"}], {"target_words": 25}).split()) == 25
    assert any(m["id"] == "dummy" and m["loaded"] for m in svc.list())


def test_generator_service_transformers_lists_lazily():
    s_real = _settings_with(KGS_DUMMY="false", KGS_BACKEND="transformers")
    svc = GeneratorService(s_real)
    listed = svc.list()
    assert s_real.model_name in [m["id"] for m in listed]
    # Ленивость: ничего не загружено, backend — transformers.
    assert all(m["loaded"] is False for m in listed)
    assert all(m["backend"] == "transformers" for m in listed)


# ── Ollama-бэкенд (Ф1.5) — без запущенного сервиса ────────────────────────

def test_ollama_options_mapping():
    g = OllamaGenerator(settings, "qwen2.5:7b-instruct")
    opts = g._options({"target_words": 150, "temperature": 0.4, "num_ctx": 4096})
    tpw, buf = settings.tokens_per_word, settings.length_buffer_words
    assert opts["num_predict"] == int((150 + buf) * tpw)   # верхний лимит длины
    assert opts["temperature"] == 0.4
    assert "repeat_penalty" in opts and "top_p" in opts and "top_k" in opts
    # У Ollama нет нижнего порога длины и beam-search.
    assert "min_new_tokens" not in opts and "num_beams" not in opts


def test_ollama_num_ctx_explicit_and_max():
    g = OllamaGenerator(settings, "m")
    g._fetch_max_ctx = lambda: 32768          # эмуляция /api/show
    # Явное значение — как задано.
    assert g._options({"num_ctx": 8192})["num_ctx"] == 8192
    # None → максимум модели (кэшируется).
    assert g._options({})["num_ctx"] == 32768
    assert g._options({"num_ctx": None})["num_ctx"] == 32768


def test_ollama_num_ctx_fallback_and_cap():
    # /api/show недоступен → fallback из конфига.
    g = OllamaGenerator(_settings_with(KGS_OLLAMA_NUM_CTX_FALLBACK="4096"), "m")
    g._fetch_max_ctx = lambda: None
    assert g._options({})["num_ctx"] == 4096
    # Cap ограничивает даже «максимум».
    g2 = OllamaGenerator(_settings_with(KGS_OLLAMA_NUM_CTX_CAP="16384"), "m")
    g2._fetch_max_ctx = lambda: 131072
    assert g2._options({})["num_ctx"] == 16384
    assert g2._options({"num_ctx": 8192})["num_ctx"] == 8192   # ниже капа — как есть


def test_escalated_limits():
    g = OllamaGenerator(settings, "m")   # дефолт: factor 2, tries 3, cap 4096
    assert g._escalated_limits(500) == [500, 1000, 2000, 4000]
    assert g._escalated_limits(3000)[-1] <= 4096      # кап ограничивает рост
    assert g._escalated_limits(5000) == [5000]        # выше капа — без роста


def test_ollama_escalates_num_predict_on_length():
    # Пустой content + done_reason=length → повышаем num_predict и повторяем.
    g = OllamaGenerator(settings, "m")
    g._max_ctx = 4096
    seen = []

    def fake_post(payload):
        np = payload["options"]["num_predict"]
        seen.append(np)
        if np < 1000:                                 # маленький бюджет → обрыв
            return {"message": {"content": ""}, "done_reason": "length"}
        return {"message": {"content": "Готовый реферат на русском языке."},
                "done_reason": "stop"}

    g._post_chat = fake_post
    out = g._raw_generate([{"role": "user", "content": "x"}], {"target_words": 150})
    assert "реферат" in out
    assert len(seen) >= 2 and seen[0] < seen[1]       # эскалация состоялась


def test_ollama_escalation_exhausted_raises():
    # Если и на капе пусто по длине — информативная ошибка (не бесконечный цикл).
    g = OllamaGenerator(settings, "m")
    g._max_ctx = 4096
    g._post_chat = lambda payload: {"message": {"content": ""}, "done_reason": "length"}
    try:
        g._raw_generate([{"role": "user", "content": "x"}], {"target_words": 150})
    except GenerationError as exc:
        assert "length" in str(exc)
    else:
        raise AssertionError("ожидался GenerationError после исчерпания эскалации")


def test_ollama_extract():
    assert OllamaGenerator._extract(
        {"message": {"role": "assistant", "content": "  реферат  "}}
    ) == "реферат"
    # Инлайн-<think> вырезается, остаётся финальный ответ.
    assert OllamaGenerator._extract(
        {"message": {"content": "<think>рассуждаю…</think>Итоговый реферат."}}
    ) == "Итоговый реферат."
    # Кривой ответ → GenerationError.
    try:
        OllamaGenerator._extract({"unexpected": True})
    except GenerationError:
        pass
    else:
        raise AssertionError("ожидался GenerationError на кривом ответе Ollama")
    # Пустой content у reasoning-модели → информативная ошибка (thinking/done_reason).
    try:
        OllamaGenerator._extract(
            {"message": {"content": "", "thinking": "долгое рассуждение"},
             "done_reason": "length"})
    except GenerationError as exc:
        assert "размышление" in str(exc) and "length" in str(exc)
    else:
        raise AssertionError("ожидался GenerationError на пустом content")


def test_effective_think_override():
    g = OllamaGenerator(_settings_with(KGS_ENABLE_THINKING="false"), "m")
    assert g._effective_think({}) is False              # дефолт конфига
    assert g._effective_think({"think": None}) is False  # None → дефолт
    assert g._effective_think({"think": True}) is True    # запрос перекрывает
    g2 = OllamaGenerator(_settings_with(KGS_ENABLE_THINKING="true"), "m")
    assert g2._effective_think({}) is True
    assert g2._effective_think({"think": False}) is False


def test_ollama_inherits_retry():
    # Обработка отказов — общая (база _RetryingGenerator); проверяем на Ollama.
    ok = "Приемлемый русский реферат достаточной длины про метод и результаты."
    seq = iter(["", ok])   # первый ответ пустой → повтор, второй приемлемый
    g = OllamaGenerator(settings, "m")
    g._raw_generate = lambda messages, decoding: next(seq)  # type: ignore[assignment]
    g.max_retries = 1
    assert g.generate([{"role": "user", "content": "x"}], {}) == ok


def test_generator_service_ollama_lists_lazily():
    s_ol = _settings_with(KGS_DUMMY="false", KGS_BACKEND="ollama")
    svc = GeneratorService(s_ol)
    svc._ollama_tags = lambda: []
    assert svc.default_backend == "ollama"
    assert svc.default_model == s_ol.ollama_model
    listed = svc.list()
    assert s_ol.ollama_model in [m["id"] for m in listed]
    assert all(m["backend"] == "ollama" and m["loaded"] is False for m in listed)
    # ensure() строит OllamaGenerator без сетевого вызова (load — no-op).
    gen = svc.ensure()
    assert gen.backend == "ollama"


def test_service_rejects_unknown_backend():
    s_bad = _settings_with(KGS_DUMMY="false", KGS_BACKEND="vllm")
    try:
        GeneratorService(s_bad)
    except ValueError:
        pass
    else:
        raise AssertionError("ожидался ValueError на неизвестном backend")


def test_service_multibackend_cache_keyed_by_backend():
    # Один сервис держит несколько бэкендов; кэш по (backend, model).
    s = _settings_with(KGS_DUMMY="false", KGS_BACKEND="transformers")
    svc = GeneratorService(s)
    svc._ollama_tags = lambda: []
    assert svc.resolve_backend("ollama") == "ollama"          # per-request override
    assert svc.resolve_backend(None) == "transformers"        # дефолт
    assert [m["backend"] for m in svc.list("ollama")][0] == "ollama"
    assert svc.default_model_for("ollama") == s.ollama_model
    assert svc.default_model_for("transformers") == s.model_name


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
