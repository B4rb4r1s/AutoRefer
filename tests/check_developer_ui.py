"""Optional Chromium smoke tests. Run via python -m pytest tests/check_developer_ui.py."""
import json
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def browser():
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        yield browser
        browser.close()


def test_kwe_themes(browser):
    context = browser.new_context(color_scheme="light", viewport={"width": 375, "height": 800})
    context.route("**/*", lambda route: route.fulfill(
        content_type="text/html", body=(ROOT / "modules/KWE/web/index.html").read_text()
    ) if route.request.is_navigation_request() else route.fulfill(
        json={"methods": [], "tasks": [], "models_loaded": True, "version": "test"}))
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda exc: errors.append(exc))
    page.goto("http://kwe.test:8008/")
    field = page.locator("#theme-choice")

    def check(mode):
        page.wait_for_function("t => getComputedStyle(document.documentElement).colorScheme === t",
                               arg=mode, timeout=2000)
        return page.locator("#ex_text").evaluate("e => getComputedStyle(e).backgroundColor")

    assert field.input_value() == "system"
    light = check("light")
    page.emulate_media(color_scheme="dark")
    assert check("dark") != light
    field.select_option("light")
    page.reload()
    assert field.input_value() == "light" and check("light") == light
    other = context.new_page()
    other.goto(page.url)
    other.select_option("#theme-choice", "dark")
    check("dark")
    field.select_option("system")
    page.emulate_media(color_scheme="light")
    check("light")
    page.add_init_script('Object.defineProperty(window,"localStorage",{get(){throw Error("blocked")}})')
    page.reload()
    field.select_option("dark")
    check("dark")
    assert page.locator("#theme-status").inner_text()
    assert not errors


def test_isolated_developer_flow(browser, monkeypatch, tmp_path):
    for name in ("KGS_DUMMY", "KGS_TSM_DUMMY", "PORTAL_KWE_DUMMY", "PORTAL_TSM_DUMMY"):
        monkeypatch.setenv(name, "true")
    monkeypatch.setenv("PORTAL_KGS_DUMMY", "false")
    monkeypatch.setenv("DB_DSN", "")
    from modules.KGS.src import api as kgs
    from portal.src import api as portal
    from portal.src.clients import HttpKGSClient

    app = TestClient(portal.app)
    engine = TestClient(kgs.app)
    calls, errors = [], []

    def proxy(request):
        calls.append(request.url.path)
        return engine.post(request.url.path, json=json.loads(request.content))

    def local(route):
        req = route.request
        response = app.request(req.method, req.url, content=req.post_data,
                               headers={"content-type": "application/json"})
        route.fulfill(status=response.status_code, body=response.content,
                      content_type=response.headers.get("content-type"))

    with patch.object(portal, "kgs_client", HttpKGSClient("http://kgs", 5, httpx.MockTransport(proxy))):
        page = browser.new_page(viewport={"width": 1200, "height": 850})
        page.set_default_timeout(5000)
        page.route("**/*", local)
        page.on("pageerror", lambda exc: errors.append(exc))
        page.goto("https://portal.test:8080/tools")
        for selector, port in (("#kwe-service", 8008), ("#tsm-dashboard", 8050)):
            assert page.locator(selector).evaluate("a=>a.href") == f"https://portal.test:{port}/"
        page.click('a[href="/isolated"]')
        assert page.locator('a[href="/tools"]').get_attribute("aria-current") == "location"
        assert page.locator(".retention").bounding_box()["width"] > 500
        page.fill("#article", "Проверка воспроизводимости результатов анализа.")
        page.select_option("#strategy", "R1")
        page.click("#start")
        page.wait_for_selector("#results select")
        assert "13" in page.locator("#results .kv").first.inner_text()
        assert "R1" in page.locator("#results").inner_text()
        page.select_option('select[aria-label="Срез по бюджету"]', "2")
        page.select_option('select[aria-label="Показать отбор"]', "R0")
        assert "4 физических" in page.locator("#results").inner_text()
        assert calls == ["/isolated/compare"]
        assert page.locator("#results section").count() == 3
        page.set_viewport_size({"width": 375, "height": 800})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.click("#json-tab")
        page.fill("#tasks", '{"expected":1}')
        page.click("#start")
        assert "public.jsonl" in page.locator("#status").inner_text()
        assert len(calls) == 1
        page.click("#example")
        page.click("#start")
        page.wait_for_selector("#results details.card")
        assert "По схеме 1 из 1" in page.locator("#status").inner_text()
        assert calls == ["/isolated/compare", "/isolated/validate", "/isolated/json"]
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        with page.expect_download() as downloaded:
            page.click("#download")
        path = tmp_path / "answers.jsonl"
        downloaded.value.save_as(path)
        result = json.loads(path.read_text())
        assert result["selected_iteration"] == 2
        assert result["accounting"]["generation_requests"] == 3
        with page.expect_download() as downloaded:
            page.click("#manifest")
        plan = json.loads(downloaded.value.path().read_text())
        assert plan["task_hashes"] == {result["id"]: result["task_hash"]}
        label = page.locator("#download-run").inner_text()
        assert "№3" in label
        for operation in ("validate", "json"):
            url = "**/api/isolated/" + operation
            page.route(url, lambda route: route.abort())
            page.click("#start")
            page.wait_for_selector("#status.failed")
            page.unroute(url)
            assert page.locator("#download-run").inner_text() == label
            with page.expect_download() as previous:
                page.click("#download")
            assert previous.value.path().read_bytes() == path.read_bytes()
        # Multiple public rows retain per-task budgets and export individually.
        task = json.loads(page.locator("#tasks").input_value())
        content = "\n".join(json.dumps({**task, "id": str(i)}) for i in range(3))
        page.set_input_files("#upload", {"name": "public.jsonl", "mimeType": "text/plain",
                                         "buffer": content.encode()})
        page.wait_for_function('document.getElementById("tasks").value.includes("\\n")')
        page.select_option("#task-budget", "2")
        page.click("#start")
        page.wait_for_function('document.getElementById("status").innerText.includes("Завершено 3 из 3")')
        assert "Отправок — 6" in page.locator("#status").inner_text()
        assert page.locator("#results details.card").count() == 3
        page.click("#compare-tab")
        page.route("**/api/isolated/compare", lambda route: route.fulfill(json={
            "status": "protocol_violation", "failed_arm": "BON", "physical": 6,
            "branches": {}, "error": "Revision changed"}))
        page.click("#start")
        page.wait_for_selector("#status.failed")
        assert "Revision changed" in page.locator("#status").inner_text()
        assert "исключён" in page.locator("#results").inner_text()
        with page.expect_download() as violation:
            page.click("#download")
        assert json.loads(violation.value.path().read_text())["failed_arm"] == "BON"
        assert not errors
