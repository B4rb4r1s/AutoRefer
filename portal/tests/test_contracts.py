"""test_contracts.py — контрактные тесты каркаса Ф0 портала.

Запуск (WSL, venv .auref; работает и как plain-скрипт, и под pytest):
    ./.auref/bin/python portal/tests/test_contracts.py

Проверяет: /health, состав OpenAPI, индикаторы на заглушках, справочники-прокси,
валидацию RunRequest/RunConfig, 501-заглушки фаз Ф1/Ф3/Ф4, 503 без DB_DSN,
отдачу заглавной страницы. Сервисы и БД не нужны.
"""

from __future__ import annotations

import os
import re
import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

# Изолируем окружение ДО импорта config/app: клиенты-заглушки, БД не настроена.
os.environ["PORTAL_KWE_DUMMY"] = "true"
os.environ["PORTAL_KGS_DUMMY"] = "true"
os.environ["PORTAL_TSM_DUMMY"] = "true"
os.environ.pop("DB_DSN", None)
os.environ.pop("PORTAL_DB_DSN", None)

_PORTAL_ROOT = Path(__file__).resolve().parents[1]  # portal/
if str(_PORTAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_PORTAL_ROOT))

from fastapi.testclient import TestClient  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from src import api as portal_api  # noqa: E402
from src.api import app  # noqa: E402
from src.schemas import RunConfig, RunRequest, Theta0  # noqa: E402

client = TestClient(app)

EXPECTED_PATHS = {
    "/health",
    "/api/services",
    "/api/publications",
    "/api/runs",
    "/api/runs/{run_id}",
    "/api/runs/{run_id}/cancel",
    "/api/user/config",
    "/api/user/runs",
    "/api/experiments",
    "/api/calibrations",
    "/api/kwe/methods",
    "/api/kgs/models",
    "/api/kgs/deps",
    "/api/kgs/registries",
    "/api/kgs/load_model",
    "/api/profiles",
    "/api/profiles/{profile_id}",
}

_CONFIG = {"profile_id": "dummy-profile"}


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["status"] == "ok"
    assert data["db"] == "not_configured"
    # Версия задана и осмысленна: «<major>.<minor>.<patch>-<метка>».
    assert re.fullmatch(r"\d+\.\d+\.\d+-\w+", data["version"]), data["version"]


def test_openapi_paths():
    resp = client.get("/openapi.json")
    assert resp.status_code == 200
    paths = set(resp.json()["paths"])
    missing = EXPECTED_PATHS - paths
    assert not missing, f"в OpenAPI нет путей: {missing}"


def test_services_dummy():
    resp = client.get("/api/services")
    assert resp.status_code == 200, resp.text
    data = resp.json()
    for svc in ("kwe", "kgs", "tsm"):
        assert data[svc]["status"] == "dummy", data[svc]
    assert data["db"]["status"] == "not_configured", data["db"]


def test_reference_proxies_dummy():
    methods = client.get("/api/kwe/methods")
    assert methods.status_code == 200
    assert methods.json()["methods"][0]["name"] == "dep_tree"

    models = client.get("/api/kgs/models")
    assert models.status_code == 200
    # KGS-контракт: models — список объектов {id, loaded, backend}.
    model_ids = [m["id"] for m in models.json()["models"]]
    assert "dummy-model" in model_ids

    registries = client.get("/api/kgs/registries")
    assert registries.status_code == 200
    body = registries.json()
    assert body["instructions"] and body["formats"]

    # /deps нужен UI для осей «бэкенд · модель» и выбора бэкенда.
    deps = client.get("/api/kgs/deps")
    assert deps.status_code == 200
    assert "backends" in deps.json()

    load = client.post("/api/kgs/load_model", json={"model": "dummy-model"})
    assert load.status_code == 200

    profiles = client.get("/api/profiles")
    assert profiles.status_code == 200
    assert profiles.json()[0]["profile_id"] == "dummy-profile"

    profile = client.get("/api/profiles/p1")
    assert profile.status_code == 200
    assert profile.json()["profile_id"] == "p1"


def test_run_request_validation():
    # Валидный: text без publication_id.
    RunRequest(text="т" * 10, config=RunConfig(**_CONFIG))
    # Валидный: publication_id без text.
    RunRequest(publication_id=1, config=RunConfig(**_CONFIG))
    # Невалидные: оба источника, ни одного, пустой text.
    for kwargs in (
        {"text": "т", "publication_id": 1},
        {},
        {"text": "   "},
    ):
        try:
            RunRequest(config=RunConfig(**_CONFIG), **kwargs)
        except ValidationError:
            pass
        else:
            raise AssertionError(f"ожидалась ошибка валидации: {kwargs}")


def test_run_config_defaults_and_preset():
    cfg = RunConfig(**_CONFIG)
    # Дефолт — E4-подобный (как у KGS): КС + обратная связь, без ревизии.
    assert cfg.use_keywords and cfg.use_feedback and not cfg.revise
    assert cfg.terms.method == "dep_tree" and cfg.terms.top_k == 15
    RunConfig(preset="E2", **_CONFIG)
    try:
        RunConfig(preset="E9", **_CONFIG)
    except ValidationError:
        pass
    else:
        raise AssertionError("preset=E9 должен отвергаться")


def test_theta0_payload():
    assert Theta0().to_payload() is None
    payload = Theta0(k=10, temperature=0.5).to_payload()
    assert payload == {"k": 10, "temperature": 0.5}


def test_study_preview_collapses_grid():
    # Превью сетки не требует БД: без КС метод извлечения не плодит дубликаты.
    resp = client.post("/api/studies/preview", json={
        "base": {"profile_id": "p"},
        "design": {"use_keywords": [False, True],
                   "terms_method": ["a", "b", "c", "d"]}})
    assert resp.status_code == 200, resp.text
    assert resp.json()["grid_size"] == 5


def test_metrics_endpoint():
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "portal_up 1" in resp.text


def test_invalid_run_request_422():
    resp = client.post("/api/runs", json={"config": _CONFIG})  # нет источника
    assert resp.status_code == 422, resp.text


def test_db_endpoints_503_without_dsn():
    for url in ("/api/publications", "/api/runs", "/api/runs/1"):
        resp = client.get(url)
        assert resp.status_code == 503, f"{url}: {resp.status_code}"
        assert "DB_DSN" in resp.json()["detail"]

    # Запуск и отмена прогона без настроенной БД тоже отвечают 503.
    run = client.post("/api/runs", json={
        "text": "текст для реферирования", "config": _CONFIG})
    assert run.status_code == 503, run.text

    cancel = client.post("/api/runs/1/cancel")
    assert cancel.status_code == 503, cancel.text

    # Эксперименты (запуск/детали/экспорт) без БД — тоже 503.
    exp = client.post("/api/experiments", json={"config": _CONFIG})
    assert exp.status_code == 503, exp.text
    assert client.get("/api/experiments/1").status_code == 503
    assert client.get("/api/experiments/1/export.csv").status_code == 503

    # Калибровка без БД — 503 (строка прогона пишется в БД до фоновой задачи).
    cal = client.post("/api/calibrations", json={"source": "480"})
    assert cal.status_code == 503, cal.text

    # Загрузка документов без БД — детали/текст/коммит → 503.
    assert client.get("/api/data/ingest/1").status_code == 503
    assert client.get("/api/data/ingest/1/text/0").status_code == 503
    commit = client.post("/api/data/ingest/1/commit", json={"source": "набор"})
    assert commit.status_code == 503, commit.text


def test_ingest_endpoint_validation():
    # Загрузка без файлов → 422 (нужны .pdf); не-PDF отфильтрован.
    no_files = client.post("/api/data/ingest/preview/upload",
                           files={"files": ("a.txt", b"hello", "text/plain")})
    assert no_files.status_code == 422, no_files.text

    # Настоящий .pdf без БД: multipart разобран, создание партии → 503.
    pdf_bytes = b"%PDF-1.4\n%%EOF\n"
    with_db = client.post("/api/data/ingest/preview/upload",
                          files={"files": ("doc.pdf", pdf_bytes, "application/pdf")})
    assert with_db.status_code == 503, with_db.text

    # Режим каталога выключен (PORTAL_INGEST_ALLOWED_ROOT не задан) → 403.
    scan = client.post("/api/data/ingest/preview/scan",
                       json={"dir_path": "/tmp"})
    assert scan.status_code == 403, scan.text


def test_index_served():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "AutoRefer Portal" in resp.text


def test_pages_and_assets_served():
    # Обе страницы операторского интерфейса и их статические ассеты.
    isolated = client.get("/isolated")
    assert isolated.status_code == 200 and "Пилот JSON" in isolated.text
    for name in ("isolated.js", "isolated.css"):
        file = client.get("/static/" + name)
        assert file.status_code == 200 and "no-cache" in file.headers["cache-control"]
    history = client.get("/history")
    assert history.status_code == 200
    assert "История прогонов" in history.text

    experiments = client.get("/experiments")
    assert experiments.status_code == 200
    assert "Эксперименты" in experiments.text

    calibration = client.get("/calibration")
    assert calibration.status_code == 200
    assert "Калибровка профиля TSM" in calibration.text

    studies = client.get("/studies")
    assert studies.status_code == 200
    assert "Факторный перебор" in studies.text

    data = client.get("/data")
    assert data.status_code == 200
    assert 'href="/data/tools/statistics"' in data.text
    assert "Обзор базы данных" in client.get("/data/tools/statistics").text

    expert_studies = client.get("/expert-studies")
    assert expert_studies.status_code == 200
    assert "Экспертная валидация метрики" in expert_studies.text

    # Рабочее место эксперта изолировано: ни одной ссылки на разделы портала,
    # иначе эксперт мог бы увидеть автоматические оценки (слепота нарушена).
    expert = client.get("/expert")
    assert expert.status_code == 200
    assert "Экспертная оценка рефератов" in expert.text
    for leak in ('href="/studies"', 'href="/experiments"', 'href="/calibration"',
                 'href="/data"', 'href="/history"'):
        assert leak not in expert.text, f"страница эксперта не должна вести на {leak}"

    for asset in ("/static/styles.css", "/static/common.js",
                  "/static/run.js", "/static/history.js",
                  "/static/experiments.js", "/static/calibration.js",
                  "/static/studies.js", "/static/data.js",
                  "/static/expert.js", "/static/expert-studies.js"):
        resp = client.get(asset)
        assert resp.status_code == 200, f"{asset}: {resp.status_code}"
        # no-cache — чтобы после пересборки образа бралась свежая версия ассета.
        assert "no-cache" in resp.headers.get("cache-control", ""), asset


def test_user_run_snapshots_published_configuration():
    db = Mock()
    db.get_user_config.return_value = None
    db.create_run.return_value = 42
    config = {**_CONFIG, "model": "developer-model", "revise": True,
              "prompts": {"system": "Общий системный промпт", "user": "Общие требования"},
              "theta0": {"temperature": 0.4}}
    db.save_user_config.side_effect = lambda value: {"config": value}
    with patch.object(portal_api, "_db", side_effect=lambda: nullcontext(db)), \
         patch.object(portal_api, "run_single_task") as task:
        assert client.get("/api/user/config").json()["config"] is None
        assert client.post("/api/user/runs", json={"text": "Статья"}).status_code == 409
        published = client.put("/api/user/config", json=config)
        assert published.status_code == 200
        db.get_user_config.return_value = published.json()
        assert client.post("/api/user/runs", json={"text": "Статья", "model": "other"}).status_code == 422
        assert client.post("/api/user/runs", json={"text": "Статья"}).status_code == 202
        assert db.create_run.call_args.kwargs["config"]["theta0"]["temperature"] == 0.4
        for temperature in (0.09, 0.91):
            payload = {"text": "Статья", "temperature": temperature}
            assert client.post("/api/user/runs", json=payload).status_code == 422
        response = client.post("/api/user/runs", json={
            "text": "Статья", "target_words": 110,
            "temperature": 0.75,
            "aspect": "  Обработка данных  ",
            "prompts": {"user": "Личные требования"},
        })
        assert client.post("/api/user/runs", json={"text": "Статья", "aspect": " "}).status_code == 422
        assert client.post("/api/user/runs", json={"text": "Статья", "aspect": "а" * 256}).status_code == 422
    assert response.status_code == 202, response.text
    snapshot = db.create_run.call_args.kwargs["config"]
    assert snapshot["model"] == "developer-model"
    assert snapshot["profile_id"] == _CONFIG["profile_id"]
    assert snapshot["revise"] is True and snapshot["t_max"] == 5
    assert snapshot["theta0"]["temperature"] == 0.75
    assert snapshot["theta0"]["target_words"] == 110
    assert snapshot["prompts"] == {"system": "Общий системный промпт", "user": "Личные требования"}
    assert db.get_user_config.return_value["config"]["prompts"]["user"] == "Общие требования"
    assert db.get_user_config.return_value["config"]["theta0"]["temperature"] == 0.4
    assert task.call_args.args[1].config.model_dump(mode="json") == snapshot
    assert task.call_args.args[1].aspects == ["Обработка данных"]


def test_user_pages_expose_only_user_navigation():
    paths = ["/user", "/user/history", "/user/data"]
    for path in paths:
        page = client.get(path)
        assert page.status_code == 200
        nav = re.search(r"<nav[^>]*>(.*?)</nav>", page.text, re.S).group(1)
        assert re.findall(r'href="([^"]+)"', nav) == paths
        assert f'href="{path}" class="active" aria-current="page"' in nav
    assert 'href="/tools"' in client.get("/").text
    assert 'href="/experiments"' in client.get("/tools").text
    assert 'id="user-budget"' in client.get("/user").text
    assert 'href="/user/data/tools/upload"' in client.get("/user/data").text
    assert 'id="ing-parse"' in client.get("/user/data/tools/upload").text


def test_kwe_tool_before_tsm():
    page = client.get("/tools").text
    assert page.index('id="kwe-service" href="http://localhost:8008/"') < page.index('id="tsm-dashboard"')


def test_history_pages_use_shared_inline_details():
    for path in ("/history", "/user/history"):
        page = client.get(path).text
        assert "/static/history-table.js" in page
        assert "/static/run-detail.js" in page
        assert 'id="detail-card"' not in page
    html = client.get("/user/history").text
    for heading in ("Статус", "Класс", "Q", "Создан"):
        assert f'<th scope="col">{heading}</th>' in html


def test_publication_text_returns_original_without_result_data():
    db = Mock()
    db.get_publication.side_effect = [
        {"title": "Статья", "full_text": "Исходный текст", "clean_text": "Очищенный текст"},
        {"title": "Статья", "full_text": "", "clean_text": "Очищенный текст"},
        None,
    ]
    with patch.object(portal_api, "_db", side_effect=lambda: nullcontext(db)):
        url = "/api/data/publications/42/text"
        assert client.get(url).json() == {"title": "Статья", "text": "Исходный текст"}
        assert client.get(url).json()["text"] == "Очищенный текст"
        assert client.get(url).status_code == 404
    db.publication_card.assert_not_called()


def test_isolated_proxy_only_for_public_input():
    task = dict(id="one", description="Parse", instruction="Two", parameters={})
    payload = dict(backend="dummy", model="dummy", task=task)
    with patch.object(portal_api, "kgs_client") as kgs, patch.object(portal_api.settings, "kgs_dummy", False):
        kgs.isolated.return_value = {"id": "one"}
        for path, data in [("json", {**payload, "expected": "private"}),
                           ("validate", {"tasks": [{**task, "expected": "private"}]}),
                           ("other", payload)]:
            assert client.post("/api/isolated/" + path, json=data).status_code == 422
        kgs.isolated.assert_not_called()
        assert client.post("/api/isolated/json", json=payload).json() == {"id": "one"}
        kgs.isolated.assert_called_once_with("json", payload)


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
