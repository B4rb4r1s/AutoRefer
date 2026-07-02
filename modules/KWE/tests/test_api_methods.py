"""Тесты API выбора метода (Ф3): /methods и /extract?method=…

TestClient без lifespan: основной пайплайн (Stanza) не загружается,
бейзлайны при этом полностью работоспособны.
"""
import sys
from pathlib import Path

from fastapi.testclient import TestClient

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

from src.app import app  # noqa: E402

client = TestClient(app)

SAMPLE = (
    "Автоматическое реферирование научных публикаций опирается на извлечение "
    "ключевых терминов из дерева синтаксических зависимостей предложения. "
    "Многофакторное ранжирование кандидатов использует признаки TF-IDF, "
    "C-value, TextRank и позиционный признак."
)


def test_methods_endpoint():
    resp = client.get("/methods")
    assert resp.status_code == 200
    body = resp.json()
    assert body["default"] == "dep_tree"
    names = {m["name"] for m in body["methods"]}
    assert {"dep_tree", "tfidf", "rake", "yake", "textrank",
            "spacy", "keybert", "rutermextract"} == names
    for m in body["methods"]:
        if not m["available"]:
            assert m["unavailable_reason"]


def test_extract_unknown_method_404():
    resp = client.post("/extract", json={"text": SAMPLE, "method": "no_such"})
    assert resp.status_code == 404
    assert "no_such" in resp.json()["detail"]


def test_extract_baseline_without_service():
    """Бейзлайн работает без инициализации основного пайплайна."""
    resp = client.post("/extract", json={
        "text": SAMPLE, "method": "yake", "top_k": 5,
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body["processing_meta"]["method"] == "yake"
    assert 0 < len(body["keywords"]) <= 5
    kw = body["keywords"][0]
    assert kw["surface_form"] and kw["origin"] == ["yake"]


def test_extract_dep_tree_before_init_503():
    resp = client.post("/extract", json={"text": SAMPLE})  # default dep_tree
    assert resp.status_code == 503


def test_extract_unavailable_method_400():
    methods = client.get("/methods").json()["methods"]
    unavailable = [m["name"] for m in methods if not m["available"]]
    if not unavailable:
        import pytest
        pytest.skip("все методы доступны в этом окружении")
    resp = client.post("/extract", json={"text": SAMPLE,
                                         "method": unavailable[0]})
    assert resp.status_code == 400
    assert "недоступен" in resp.json()["detail"]


def test_bulk_mixed_methods():
    resp = client.post("/bulk", json=[
        {"text": SAMPLE, "method": "yake", "top_k": 3},
        {"text": SAMPLE, "method": "rake", "top_k": 3},
    ])
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 2
    assert body["results"][0]["processing_meta"]["method"] == "yake"
    assert body["results"][1]["processing_meta"]["method"] == "rake"
