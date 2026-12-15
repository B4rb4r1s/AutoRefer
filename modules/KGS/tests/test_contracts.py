"""test_contracts.py — контрактные тесты каркаса Ф0.

Запуск (pytest в venv нет — как plain-скрипт, паттерн TSM/.old smoke):
    ./.auref/bin/python modules/KGS/tests/test_contracts.py

Проверяет: /health, состав OpenAPI, алиас `class` в ответах, границы Θ у Theta,
реестры 6/6, разрешение флагов E1–E5 + ручной override, dummy-генератор и
dummy-TSM, 501-заглушки, clamp в Θ, экспорт траектории в JSON. torch не нужен.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

# Изолируем окружение ДО импорта config/app: dummy-режим, БД не настроена,
# траектории пишем во временный каталог.
os.environ["KGS_DUMMY"] = "true"
os.environ["KGS_TSM_DUMMY"] = "true"
os.environ["KGS_RUNS_DIR"] = tempfile.mkdtemp(prefix="kgs_runs_")
os.environ.pop("DB_DSN", None)
os.environ.pop("KGS_DB_DSN", None)

_KGS_ROOT = Path(__file__).resolve().parents[1]  # modules/KGS
if str(_KGS_ROOT) not in sys.path:
    sys.path.insert(0, str(_KGS_ROOT))

import httpx  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from src.api import app  # noqa: E402
from src import api as kgs_api  # noqa: E402
from src import db, policy  # noqa: E402
from src.generator import DummyGenerator  # noqa: E402
from src.modes import resolve_flags  # noqa: E402
from src.registries import FORMATS, INSTRUCTIONS, render_keywords  # noqa: E402
from src.schemas import (  # noqa: E402
    IterateResponse,
    IterationRecord,
    SummarizeResponse,
    Theta,
    ZScores,
)
from src.tsm_client import DummyTSMClient, HttpTSMClient, TSMError  # noqa: E402

client = TestClient(app)

EXPECTED_PATHS = {
    "/health",
    "/deps",
    "/models",
    "/registries",
    "/load_model",
    "/summarize",
    "/iterate",
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "ok"
    assert body["db"] == "unset"
    assert body["dummy"] is True
    assert body["backend"] == "dummy"
    assert body["model"] == "dummy"


def test_openapi_has_all_operations():
    paths = set(app.openapi()["paths"].keys())
    missing = EXPECTED_PATHS - paths
    assert not missing, f"в OpenAPI нет операций: {missing}"


def test_response_class_alias():
    # Ответы KGS сериализуют диагностический класс через алиас `class`.
    resp = SummarizeResponse(
        summary="s", diag_class="c1", q=1.0,
        z=ZScores(lex=0.0, sem=0.0, comp=0.0), model="dummy",
    )
    dumped = resp.model_dump(by_alias=True)
    assert dumped["class"] == "c1"
    schemas = app.openapi()["components"]["schemas"]
    assert "class" in schemas["SummarizeResponse"]["properties"]
    assert "class" in schemas["IterationRecord"]["properties"]


def test_theta_bounds():
    # Валидный θ.
    Theta(instruction="INSTR_NEUTRAL", fmt="FMT_LIST", k=15, temperature=0.3)
    for bad in (
        {"k": 100},                      # вне [5,30]
        {"k": 1},
        {"temperature": 1.5},            # вне [0.1,0.9]
        {"instruction": "INSTR_X"},      # не из реестра
        {"fmt": "FMT_X"},                # не из реестра
        {"target_words": 10},            # < 50
    ):
        try:
            Theta(**bad)
        except Exception:
            pass
        else:
            raise AssertionError(f"ожидалась ошибка валидации Theta({bad})")


def test_registries_counts_and_render():
    assert len(INSTRUCTIONS) == 6
    assert len(FORMATS) == 6
    assert render_keywords("FMT_NONE", ["a", "b"]) == ""
    assert "a; b" in render_keywords("FMT_LIST", ["a", "b"])
    r = client.get("/registries")
    assert r.status_code == 200
    body = r.json()
    assert len(body["instructions"]) == 6 and len(body["formats"]) == 6


def test_resolve_flags():
    assert resolve_flags("E1") == (False, False, False)
    assert resolve_flags("E2") == (True, False, False)
    assert resolve_flags("E3") == (False, True, False)
    assert resolve_flags("E4") == (True, True, False)
    assert resolve_flags("E5") == (True, True, True)
    # Ручной override перекрывает пресет.
    assert resolve_flags("E1", use_keywords=True) == (True, False, False)
    assert resolve_flags("E5", revise=False) == (True, True, False)
    # Без пресета — дефолт (E4-подобный).
    assert resolve_flags(None) == (True, True, False)
    try:
        resolve_flags("E9")
    except ValueError:
        pass
    else:
        raise AssertionError("ожидался ValueError на неизвестном режиме")


def test_dummy_tsm_client():
    res = DummyTSMClient().diagnose(
        "оригинальный научный текст про метод и результаты исследования",
        "краткий реферат про метод и результаты",
        profile_id="p",
    )
    assert res.diag_class in {"c1", "c2", "c3", "c4", "c5", "c6", "c7"}
    assert 0.0 <= res.q <= 1.0
    assert isinstance(res.z, ZScores)


def test_dummy_generator():
    text = DummyGenerator().generate(
        [{"role": "user", "content": "x"}], {"target_words": 20},
    )
    assert isinstance(text, str) and text.strip()
    assert len(text.split()) == 20


def test_tsm_read_timeout_has_diagnosis_context():
    tsm = HttpTSMClient("http://tsm:8020", timeout_s=600)
    with patch("src.tsm_client.httpx.post", side_effect=httpx.ReadTimeout("timed out")) as post:
        try:
            tsm.diagnose("Статья", "Реферат", "profile-a")
        except TSMError as exc:
            assert "/diagnose не ответил за 600 с" in str(exc)
            assert "profile-a" in str(exc)
        else:
            raise AssertionError("ожидался TSMError")
    timeout = post.call_args.kwargs["timeout"]
    assert timeout.connect == 5 and timeout.read == 600


_CLASSES = {"c1", "c2", "c3", "c4", "c5", "c6", "c7"}


def test_ui_served():
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers.get("content-type", "")
    assert "KGS" in r.text
    # UI не засоряет OpenAPI (include_in_schema=False).
    assert "/" not in set(app.openapi()["paths"].keys())


def test_load_model_live():
    r = client.post("/load_model", json={"model": "dummy"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "ok" and body["backend"] == "dummy"


def test_summarize_live():
    r = client.post("/summarize", json={
        "original_text": "Научная статья про метод и результаты исследования.",
        "profile_id": "p", "keywords": ["метод", "результат"],
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["summary"] and body["class"] in _CLASSES
    assert 0.0 <= body["q"] <= 1.0
    assert set(body["z"]) == {"lex", "sem", "comp"}
    assert body["model"] == "dummy"


def test_iterate_live():
    r = client.post("/iterate", json={
        "original_text": "Научная статья про метод и результаты.",
        "profile_id": "p", "keywords": ["метод"], "mode": "E4",
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["best_summary"] and isinstance(body["trajectory"], list)
    assert len(body["trajectory"]) >= 1
    rec = body["trajectory"][0]
    assert rec["class"] in _CLASSES
    assert set(rec["z"]) == {"lex", "sem", "comp"}       # z по итерации (п.4)
    assert "seconds" in rec and rec["seconds"] >= 0.0     # тайминг (п.3)
    assert "summary_text" in rec                          # текст итерации (п.5)
    assert body["stop_reason"] and body["resolved"]["use_feedback"] is True
    assert body["trajectory_file"]        # траектория экспортирована в файл
    assert body["abstract_id"] is None    # БД не настроена → не пишем


def test_aspect_in_generation_and_persistence():
    original_text = "Научная статья о сварке и о производстве поршневых двигателей."
    payload = {"original_text": original_text, "profile_id": "p",
               "aspect": "  сварка  ", "publication_id": 17,
               "prompts": {"system": "Системный промпт.", "user": "Укажи результат."}}
    for path, options in (("/summarize", {}), ("/iterate", {"use_feedback": False})):
        generator = Mock(wraps=DummyGenerator(), id="dummy", backend="dummy")
        writer = Mock()
        writer.write_best.return_value = 42
        tsm = Mock(wraps=DummyTSMClient())
        with patch.object(kgs_api._gen_service, "ensure", return_value=generator), \
             patch.object(kgs_api, "_tsm_client", tsm), \
             patch.object(db, "get_writer", return_value=writer):
            response = client.post(path, json={**payload, **options})

        assert response.status_code == 200, response.text
        assert response.json()["abstract_id"] == 42
        messages = generator.generate.call_args.args[0]
        assert 'Предметная область: "сварка"' in messages[1]["content"]
        assert original_text in messages[1]["content"]
        assert messages[0]["content"].startswith("Системный промпт.")
        assert "Укажи результат." in messages[1]["content"]
        assert writer.write_best.call_args.kwargs["aspect"] == "сварка"
        assert writer.write_best.call_args.args[3]["resolved"]["aspect"] == "сварка"
        assert len(tsm.diagnose.call_args_list) == 2
        assert all(call.args[0] == original_text for call in tsm.diagnose.call_args_list)
        if path == "/iterate":
            assert response.json()["resolved"]["aspect"] == "сварка"
        for bad_aspect in ("   ", "а" * 256):
            assert client.post(path, json={**payload, "aspect": bad_aspect}).status_code == 422


def test_iterate_custom_theta_and_manual_flags():
    # Кастомная ι/f (override) + ручные флаги вместо пресета.
    r = client.post("/iterate", json={
        "original_text": "Текст про метод и данные исследования.",
        "profile_id": "p", "keywords": ["метод", "данные"],
        "use_keywords": True, "use_feedback": False, "revise": False,
        "theta0": {"instruction": "INSTR_NEUTRAL", "instruction_text": "Ты — краткий референт.",
                   "fmt": "FMT_LIST", "format_template": "Термины: {keywords}.",
                   "k": 8, "temperature": 0.5, "target_words": 120},
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["total_iterations"] == 1                  # use_feedback=False → однопроходно
    assert body["resolved"]["use_feedback"] is False
    # Кастомные override сохраняются в θ0 (clamp их не теряет).
    th0 = body["resolved"]["theta0"]
    assert th0["instruction_text"] == "Ты — краткий референт."
    assert th0["format_template"] == "Термины: {keywords}." and th0["k"] == 8


def test_deps():
    r = client.get("/deps")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["tsm_ok"] is True and body["tsm_mode"] == "dummy"   # KGS_TSM_DUMMY=true
    assert body["kwe_ok"] is None                                    # KWE_URL не задан
    assert body["backends"] == ["dummy"]                            # KGS_DUMMY=true
    assert body["default_backend"] == "dummy"


def test_models_backend_query():
    r = client.get("/models?backend=dummy")
    assert r.status_code == 200
    assert r.json()["default"] == "dummy"


def test_clamp_theta():
    # target_words вне коридора [max(0.5·150,50)=75 .. 2·150=300] прижимается.
    assert policy.clamp_theta(Theta(target_words=50)).target_words == 75
    assert policy.clamp_theta(Theta(target_words=10000)).target_words == 300
    # В границах — без изменений.
    assert policy.clamp_theta(Theta(target_words=150)).target_words == 150


def test_export_trajectory():
    rec = IterationRecord(
        iteration=0, theta=Theta(), summary_text="s",
        z=ZScores(lex=0.0, sem=0.0, comp=0.0), diag_class="c1", q=1.0,
    )
    resp = IterateResponse(
        best_summary="s", best_q=1.0, best_iteration=0, total_iterations=1,
        reached_target=True, stop_reason="reached_target", trajectory=[rec],
        resolved={"mode": "E4", "use_keywords": True}, model="dummy",
    )
    payload = resp.model_dump(by_alias=True)
    with tempfile.TemporaryDirectory(prefix="kgs_runs_") as tmp:
        path = db.export_trajectory(payload, Path(tmp))
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    assert data["best_summary"] == "s"
    assert data["trajectory"][0]["class"] == "c1"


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


def test_isolated_compare_physical_cost_and_isolation():
    payload = dict(original_text="Модель решает поставленную задачу.", model="dummy",
                   backend="dummy", profile_id="dummy", selection_strategy="R1", budget=5,
                   target_words=150, seed=7, repeat=2)
    with patch.object(kgs_api.db, "export_trajectory") as export:
        response = client.post("/isolated/compare", json=payload)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["diagnostic_backend"] == "dummy"
    assert data["selection_strategy"] == "R1" and data["physical"] == 13
    assert data["slice_costs"]["3"]["physical"] == 7
    assert data["branches"]["BON"]["accounting"]["repeat"] == 2
    assert set(data["branches"]) == {"E3*", "RAND", "BON"}
    export.assert_not_called()
    for change in ({"budget": 4}, {"original_text": " "}, {"keywords": ["термин"]}):
        assert client.post("/isolated/compare", json={**payload, **change}).status_code == 422


def test_isolated_api_validation_and_generation():
    task = dict(id="item", description="Count", instruction="Two",
                parameters=dict(type="object", required=["n"], additionalProperties=False,
                                properties={"n": {"type": "integer"}}))
    payload = dict(task=task, backend="dummy", model="dummy", budget=3)
    assert client.post("/isolated/validate", json={"tasks": [task]}).json() == {"tasks": 1}
    for tasks in ([], [task, task], [{**task, "expected": {"n": 2}}]):
        assert client.post("/isolated/validate", json={"tasks": tasks}).status_code == 422
    for change in ({"budget": 4}, {"expected": 2}, {"task": {**task, "expected": 2}}):
        assert client.post("/isolated/json", json={**payload, **change}).status_code == 422
    response = client.post("/isolated/json", json=payload)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["accounting"]["generation_requests"] == 3
    assert data["selected_iteration"] == 1 and data["backend"] == "scripted"
