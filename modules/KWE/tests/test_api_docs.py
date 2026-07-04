"""Тесты API-документации (Ф2): /docs и /openapi.json живые.

Не инициализируют пайплайн (TestClient без lifespan) — быстрые.
"""
import sys
from pathlib import Path

from fastapi.testclient import TestClient

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

from src.app import app  # noqa: E402

client = TestClient(app)  # без lifespan: сервис не грузится, /docs доступен


def test_swagger_ui_alive():
    resp = client.get("/docs")
    assert resp.status_code == 200
    assert "swagger" in resp.text.lower()


def test_openapi_schema():
    resp = client.get("/openapi.json")
    assert resp.status_code == 200
    schema = resp.json()
    # Все эндпоинты сервиса описаны (корень / отдаёт UI и не в схеме)
    for path in ("/info", "/health", "/extract", "/methods", "/bulk",
                 "/batch", "/evaluation", "/config"):
        assert path in schema["paths"], f"нет {path} в OpenAPI"
    # Ключевые модели присутствуют в components
    for model in ("ExtractRequest", "ExtractionOutput", "KeywordOutput",
                  "BulkResponse", "HealthResponse", "ExtractionConfig",
                  "EvaluationResponse"):
        assert model in schema["components"]["schemas"], f"нет модели {model}"


def test_ui_served_at_root():
    """Корень отдаёт веб-интерфейс (HTML)."""
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "KWE" in resp.text


def test_health_without_service():
    """/health отвечает и до инициализации моделей."""
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["models_loaded"] is False


def test_extract_before_init_returns_503():
    resp = client.post("/extract", json={"text": "проверка"})
    assert resp.status_code == 503
