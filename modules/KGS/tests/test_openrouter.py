"""test_openrouter.py — облачный OpenAI-совместимый бэкенд (без сети).

Запуск (plain-скрипт, как test_generator):
    ./.auref/bin/python modules/KGS/tests/test_openrouter.py

Проверяет чистую логику облачного генератора без реальных вызовов: маппинг θ →
тело запроса (max_tokens, temperature, seed), заголовки авторизации, разбор
ответа OpenAI-схемы, отказ без ключа, перечень моделей в GeneratorService и
подмену HTTP (генерация через мок). Боевой прогон с настоящим ключом — за
автором (сеть + пересборка образа).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["KGS_DUMMY"] = "true"
os.environ["KGS_TSM_DUMMY"] = "true"   # цикл /iterate — на заглушке TSM

_KGS_ROOT = Path(__file__).resolve().parents[1]  # modules/KGS
if str(_KGS_ROOT) not in sys.path:
    sys.path.insert(0, str(_KGS_ROOT))

from src import generator as gen_mod  # noqa: E402
from src.config import Settings  # noqa: E402
from src.generator import (  # noqa: E402
    DEFAULT_OPENROUTER_MODELS,
    GenerationError,
    GeneratorService,
    OpenAICompatGenerator,
)


def _settings_with(**env) -> Settings:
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


class _FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text

    def json(self):
        return self._payload


def test_body_mapping():
    s = _settings_with(OPENROUTER_API_KEY="k", OPENROUTER_MODEL="prov/model")
    g = OpenAICompatGenerator(s, "prov/model")
    body = g._body([{"role": "user", "content": "x"}],
                   {"target_words": 150, "temperature": 0.4, "seed": 7})
    tpw, buf = s.tokens_per_word, s.length_buffer_words
    assert body["max_tokens"] == int((150 + buf) * tpw)
    assert body["temperature"] == 0.4 and body["seed"] == 7
    assert body["model"] == "prov/model" and body["stream"] is False


def test_headers_auth():
    s = _settings_with(OPENROUTER_API_KEY="secret-123")
    g = OpenAICompatGenerator(s, "m")
    h = g._headers()
    assert h["Authorization"] == "Bearer secret-123"
    assert h["X-Title"] == "AutoRefer"          # атрибуция по умолчанию


def test_parse_openai_schema():
    text = OpenAICompatGenerator._extract(
        {"choices": [{"message": {"role": "assistant", "content": "  реферат  "}}]})
    assert text == "реферат"
    for bad in ({"choices": []}, {"unexpected": True}, {"choices": [{}]}):
        try:
            OpenAICompatGenerator._extract(bad)
        except GenerationError:
            pass
        else:
            raise AssertionError(f"ожидался GenerationError на {bad!r}")


def test_load_requires_api_key():
    s = _settings_with(KGS_OPENROUTER_API_KEY="")   # ключ не задан
    try:
        OpenAICompatGenerator(s, "m").load()
    except GenerationError as exc:
        assert "OPENROUTER_API_KEY" in str(exc)
    else:
        raise AssertionError("без ключа load() должен падать")


def test_generate_with_mocked_http(monkeypatch=None):
    s = _settings_with(OPENROUTER_API_KEY="k")
    g = OpenAICompatGenerator(s, "m").load()
    seen = {}
    ok = "Приемлемый русский реферат достаточной длины про метод и результаты."

    def fake_post(url, json=None, headers=None, timeout=None):
        seen["url"] = url
        seen["auth"] = headers.get("Authorization")
        return _FakeResponse(200, {"choices": [{"message": {"content": ok}}]})

    orig = gen_mod.httpx.post
    gen_mod.httpx.post = fake_post
    try:
        out = g.generate([{"role": "user", "content": "x"}], {"target_words": 120})
    finally:
        gen_mod.httpx.post = orig
    assert out == ok
    assert seen["url"].endswith("/chat/completions")
    assert seen["auth"] == "Bearer k"


def test_http_error_raises():
    s = _settings_with(OPENROUTER_API_KEY="k")
    g = OpenAICompatGenerator(s, "m").load()
    g.max_retries = 0

    def fake_post(url, json=None, headers=None, timeout=None):
        return _FakeResponse(429, text="rate limited")

    orig = gen_mod.httpx.post
    gen_mod.httpx.post = fake_post
    try:
        g.generate([{"role": "user", "content": "x"}], {})
    except GenerationError as exc:
        assert "429" in str(exc)
    else:
        raise AssertionError("ожидался GenerationError на 429")
    finally:
        gen_mod.httpx.post = orig


def test_service_lists_and_builds_openrouter():
    s = _settings_with(KGS_DUMMY="false", KGS_BACKEND="openrouter",
                       OPENROUTER_API_KEY="k")
    svc = GeneratorService(s)
    assert svc.default_backend == "openrouter"
    assert svc.default_model == s.openrouter_model
    listed = [m["id"] for m in svc.list()]
    assert s.openrouter_model in listed
    assert all(m["backend"] == "openrouter" for m in svc.list())
    gen = svc.ensure()          # load() проходит — ключ задан
    assert gen.backend == "openrouter"


def test_service_curated_models_from_env():
    s = _settings_with(KGS_DUMMY="false", KGS_BACKEND="openrouter",
                       OPENROUTER_API_KEY="k",
                       KGS_OPENROUTER_MODELS="a/one, b/two")
    svc = GeneratorService(s)
    ids = [m["id"] for m in svc.list()]
    assert "a/one" in ids and "b/two" in ids
    # Дефолтный СПИСОК не подмешивается при явном CSV: модель, которой нет ни в
    # CSV, ни среди дефолтной модели сервиса, отсутствует.
    assert DEFAULT_OPENROUTER_MODELS[1] not in ids   # meta-llama — не в CSV


# ── Контракт API: backend='openrouter' должен ПРИНИМАТЬСЯ запросами ──────
# Регрессия: `Backend` в schemas — Literal с закрытым перечнем; забыть в нём
# openrouter → /iterate и /summarize отвечают 422, и облако недоступно из UI,
# сколь бы ни был готов сам генератор.

def _api_client():
    from fastapi.testclient import TestClient  # noqa: PLC0415
    from src.api import app  # noqa: PLC0415
    return TestClient(app)


def test_api_accepts_openrouter_backend():
    c = _api_client()          # KGS_DUMMY=true → исполняется dummy-генератором
    body = {"original_text": "Текст научной публикации для реферирования." * 3,
            "keywords": ["термин"], "profile_id": "p", "backend": "openrouter"}
    for path in ("/iterate", "/summarize"):
        r = c.post(path, json=body)
        assert r.status_code != 422, f"{path} отверг backend=openrouter: {r.text[:200]}"
        assert r.status_code == 200, f"{path} → {r.status_code}: {r.text[:200]}"

    r = c.post("/load_model", json={"model": "m", "backend": "openrouter"})
    assert r.status_code != 422, f"/load_model отверг openrouter: {r.text[:200]}"


def test_api_rejects_unknown_backend():
    c = _api_client()
    r = c.post("/summarize", json={
        "original_text": "т" * 50, "keywords": [], "profile_id": "p",
        "backend": "no-such-backend"})
    assert r.status_code == 422    # закрытый перечень по-прежнему валидирует


def test_openapi_enum_lists_openrouter():
    c = _api_client()
    spec = c.get("/openapi.json").json()
    enum = spec["components"]["schemas"]["IterateRequest"]["properties"]["backend"]
    values = [v for a in enum.get("anyOf", []) for v in a.get("enum", [])]
    assert "openrouter" in values, f"в контракте /iterate нет openrouter: {values}"


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"PASS  {test.__name__}")
        except Exception as exc:                       # noqa: BLE001
            failed += 1
            print(f"FAIL  {test.__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
