"""test_clients.py — юнит-тесты HTTP-клиентов на httpx.MockTransport.

Запуск (WSL, venv .auref; plain-скрипт или pytest):
    ./.auref/bin/python portal/tests/test_clients.py

Сеть не используется: MockTransport проверяет, ЧТО клиент шлёт по контрактам
соседей (состав payload, отбрасывание None), и как разбирает ответы/ошибки.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx

_PORTAL_ROOT = Path(__file__).resolve().parents[1]  # portal/
if str(_PORTAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_PORTAL_ROOT))

from src.clients import (HttpKGSClient, HttpKWEClient, HttpTSMClient,  # noqa: E402
                         UpstreamError)
from src.health import probe_service  # noqa: E402

KWE_EXTRACT_RESPONSE = {
    "doc_id": "d1",
    "keywords": [
        {"surface_form": "извлечение ключевых терминов",
         "normalized_surface_form": "извлечение ключевых терминов",
         "canonical_lemma_form": ["извлечение", "ключевой", "термин"],
         "tokens": [], "origin": ["dep"], "score": 0.91},
        {"surface_form": "реферирование",
         "normalized_surface_form": "реферирование",
         "canonical_lemma_form": ["реферирование"],
         "tokens": [], "origin": ["single"], "score": 0.55},
    ],
    "processing_meta": {"method": "dep_tree"},
}


def _kwe(handler) -> HttpKWEClient:
    return HttpKWEClient("http://kwe:8008", 5.0, httpx.MockTransport(handler))


def _kgs(handler) -> HttpKGSClient:
    return HttpKGSClient("http://kgs:8010", 5.0, httpx.MockTransport(handler))


def _tsm(handler) -> HttpTSMClient:
    return HttpTSMClient("http://tsm:8020", 5.0, httpx.MockTransport(handler))


def test_unconfigured_kwe_does_not_send_requests():
    def handler(request):
        raise AssertionError(f"неожиданный HTTP-запрос {request}")

    client = HttpKWEClient("", 5.0, httpx.MockTransport(handler))
    assert probe_service("", 5.0)["status"] == "not_configured"
    try:
        client.methods()
    except UpstreamError as exc:
        assert "адрес сервиса не задан" in exc.detail
    else:
        raise AssertionError("ожидался UpstreamError")


def test_kwe_extract_payload_and_parse():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["payload"] = json.loads(request.content)
        return httpx.Response(200, json=KWE_EXTRACT_RESPONSE)

    terms = _kwe(handler).extract(
        "текст", method="yake", top_k=10, params={"max_ngram_size": 2})
    assert seen["path"] == "/extract"
    assert seen["payload"] == {
        "text": "текст", "method": "yake", "top_k": 10,
        "params": {"max_ngram_size": 2}}
    assert len(terms) == 2
    assert terms[0].normalized == "извлечение ключевых терминов"
    assert terms[0].score == 0.91
    assert terms[1].lemmas == ["реферирование"]


def test_kwe_extract_minimal_payload():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload == {"text": "т", "method": "dep_tree"}, payload
        return httpx.Response(200, json=KWE_EXTRACT_RESPONSE)

    _kwe(handler).extract("т")


def test_kwe_bad_shape_raises():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"нет": "keywords"})

    try:
        _kwe(handler).extract("т")
    except UpstreamError as exc:
        assert exc.service == "KWE"
    else:
        raise AssertionError("ожидался UpstreamError")


def test_kgs_iterate_payload_drops_none():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["payload"] = json.loads(request.content)
        return httpx.Response(200, json={"best_summary": "s", "best_q": 0.9})

    _kgs(handler).iterate(
        original_text="текст", keywords=["а", "б"], profile_id="p1",
        use_keywords=True, use_feedback=False, revise=None,
        theta0={"k": 10}, t_max=None, model=None, backend="ollama",
        publication_id=5, aspect="сварка", prompts={"user": "Передай выводы."})
    assert seen["path"] == "/iterate"
    assert seen["payload"] == {
        "original_text": "текст", "keywords": ["а", "б"], "profile_id": "p1",
        "use_keywords": True, "use_feedback": False,
        "theta0": {"k": 10}, "backend": "ollama", "lang": "ru",
        "publication_id": 5, "aspect": "сварка", "prompts": {"user": "Передай выводы."}}
    assert "revise" not in seen["payload"]
    assert "t_max" not in seen["payload"]


def test_kgs_summarize_minimal():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload == {"original_text": "т", "keywords": [],
                           "profile_id": "p1", "lang": "ru"}, payload
        return httpx.Response(200, json={"summary": "s"})

    _kgs(handler).summarize("т", [], "p1")


def test_kgs_summarize_english_no_profile():
    # EN-режим: без профиля (диагноза нет), lang=en в payload.
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["payload"] = json.loads(request.content)
        return httpx.Response(200, json={"summary": "s", "model": "m"})

    _kgs(handler).summarize("text", [], profile_id=None, lang="en", aspect="Welding",
                            prompts={"system": "Write an abstract."})
    assert seen["payload"] == {"original_text": "text", "keywords": [],
                               "lang": "en", "aspect": "Welding",
                               "prompts": {"system": "Write an abstract."}}
    assert "profile_id" not in seen["payload"]     # None отброшен


def test_kgs_models_backend_param():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params.get("backend") == "ollama"
        return httpx.Response(200, json={"default": "m", "models": ["m"]})

    _kgs(handler).models("ollama")


def test_tsm_calibrate_passthrough():
    params = {"source": "480", "alpha": 20.0, "kfold": 5, "label": "тест"}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/calibrate"
        assert json.loads(request.content) == params
        return httpx.Response(200, json={"profile_id": "p-новый"})

    assert _tsm(handler).calibrate(params)["profile_id"] == "p-новый"


def test_tsm_default_encoder_and_reset():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/profile-settings"
        assert request.url.params["action"] == "default_encoder"
        return httpx.Response(200, json={"default_encoder": request.url.params["value"]})

    client = _tsm(handler)
    for name in ("org/encoder", ""):
        assert client.edit_profile_settings("default_encoder", name)["default_encoder"] == name


def test_tsm_profiles():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/profiles"
        return httpx.Response(200, json=[{"profile_id": "p1"}])

    assert _tsm(handler).profiles()[0]["profile_id"] == "p1"


def test_upstream_http_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="internal")

    try:
        _tsm(handler).profiles()
    except UpstreamError as exc:
        assert exc.service == "TSM" and "500" in exc.detail
    else:
        raise AssertionError("ожидался UpstreamError")


def test_upstream_connect_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    try:
        _kwe(handler).health()
    except UpstreamError as exc:
        assert "недоступен" in exc.detail
    else:
        raise AssertionError("ожидался UpstreamError")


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
