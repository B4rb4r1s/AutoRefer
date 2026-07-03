"""Тесты оценки методов (Ф5, бриф §6): матчинг, метрики, прогон по БД, API.

Живая БД не используется (FakeDatabase); значения метрик посчитаны вручную.
"""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

import src.evaluation.runner as runner_module  # noqa: E402
from src.evaluation import (  # noqa: E402
    Matcher,
    MatchMode,
    average_precision,
    coverage,
    evaluate_from_db,
    evaluate_method,
    export_summary,
    f1_at_k,
    precision_at_k,
    recall_at_k,
)
from src.evaluation.runner import render_csv, render_latex, render_markdown  # noqa: E402
from tests.test_batch import FakeDatabase, make_pubs  # noqa: E402


# ---------------------------------------------------------------------------
# Режимы совпадения
# ---------------------------------------------------------------------------

def test_match_exact():
    m = Matcher(MatchMode.EXACT)
    assert m.match("Нейронная сеть", "нейронная сеть")
    assert not m.match("нейронные сети", "нейронная сеть")


def test_match_lemma():
    m = Matcher(MatchMode.LEMMA)
    assert m.match("нейронные сети", "нейронная сеть")
    assert m.match("извлечение ключевых терминов", "извлечение ключевого термина")
    assert not m.match("нейронная сеть", "семантическая сеть")


def test_match_partial():
    m = Matcher(MatchMode.PARTIAL)
    assert m.match("машинное обучение", "методы машинного обучения")
    assert m.match("методы машинного обучения", "машинное обучение")
    assert not m.match("машинное обучение", "нейронная сеть")


# ---------------------------------------------------------------------------
# Метрики (значения посчитаны вручную, exact-режим)
# ---------------------------------------------------------------------------

PRED = ["альфа", "бета", "гамма", "дельта"]
GOLD = ["альфа", "гамма", "омега"]


@pytest.fixture(scope="module")
def exact():
    return Matcher(MatchMode.EXACT)


def test_precision_at_k(exact):
    assert precision_at_k(PRED, GOLD, 2, exact) == pytest.approx(0.5)   # {альфа}/2
    assert precision_at_k(PRED, GOLD, 4, exact) == pytest.approx(0.5)   # {альфа,гамма}/4


def test_recall_at_k(exact):
    assert recall_at_k(PRED, GOLD, 2, exact) == pytest.approx(1 / 3)
    assert recall_at_k(PRED, GOLD, 4, exact) == pytest.approx(2 / 3)


def test_f1_at_k(exact):
    # P@2=0.5, R@2=1/3 -> F1 = 2*0.5*(1/3)/(0.5+1/3) = 0.4
    assert f1_at_k(PRED, GOLD, 2, exact) == pytest.approx(0.4)


def test_average_precision(exact):
    # Совпадения: альфа на поз.1 (P=1/1), гамма на поз.3 (P=2/3)
    # AP = (1 + 2/3) / |GOLD| = (5/3)/3 = 5/9
    assert average_precision(PRED, GOLD, exact) == pytest.approx(5 / 9)


def test_coverage_full_list(exact):
    assert coverage(PRED, GOLD, exact) == pytest.approx(2 / 3)
    assert coverage([], GOLD, exact) == 0.0
    assert coverage(PRED, [], exact) == 0.0


def test_evaluate_method_missing_docs(exact):
    gold = {1: ["альфа"], 2: ["бета"]}
    predictions = {1: ["альфа"]}  # для документа 2 термины отсутствуют
    result = evaluate_method("m", predictions, gold, exact, k_values=[1])
    assert result.num_documents == 2
    assert result.docs_covered == 1
    # Документ 2 участвует нулями: P@1 = (1 + 0)/2
    assert result.precision_at_k[1] == pytest.approx(0.5)
    assert result.coverage == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Прогон по БД (FakeDatabase) и экспорт
# ---------------------------------------------------------------------------

@pytest.fixture
def eval_db():
    pubs = make_pubs(3)
    authors = {
        1: ["извлечение ключевых терминов", "реферирование"],
        2: ["ранжирование кандидатов"],
        # у публикации 3 авторских КС нет — не входит в базу сравнения
    }
    db = FakeDatabase(pubs, author_keywords=authors)
    yake_id = db.add_extraction_method("yake")
    rake_id = db.add_extraction_method("rake")
    db.add_extracted_keywords(1, yake_id, [("извлечение ключевых терминов", 0.9),
                                           ("шум", 0.5)])
    db.add_extracted_keywords(2, yake_id, [("другой термин", 0.8)])
    db.add_extracted_keywords(1, rake_id, [("реферирование", 1.0)])
    return db


def test_evaluate_from_db(monkeypatch, eval_db):
    monkeypatch.setattr(runner_module, "db_factory", lambda dsn: eval_db)
    summary = evaluate_from_db(source="480", match_mode=MatchMode.EXACT,
                               k_values=[1, 5])
    assert summary["num_documents"] == 2
    assert summary["methods_found_in_db"] == ["rake", "yake"]
    by_method = {r["method"]: r for r in summary["results"]}
    # yake: док1 покрыл 1 из 2 авторских, док2 — 0 из 1 → coverage (0.5+0)/2
    assert by_method["yake"]["coverage"] == pytest.approx(0.25)
    assert by_method["yake"]["docs_covered"] == 2
    # rake: термины только у док1 (реферирование → 0.5); док2 — нули
    assert by_method["rake"]["docs_covered"] == 1
    assert by_method["rake"]["coverage"] == pytest.approx(0.25)
    assert eval_db.closed


def test_evaluate_missing_method(monkeypatch, eval_db):
    monkeypatch.setattr(runner_module, "db_factory", lambda dsn: eval_db)
    summary = evaluate_from_db(source="480", methods=["yake", "dep_tree"],
                               match_mode=MatchMode.EXACT, k_values=[5])
    assert summary["missing_methods"] == ["dep_tree"]
    assert {r["method"] for r in summary["results"]} == {"yake", "dep_tree"}


def test_export_formats(monkeypatch, eval_db, tmp_path):
    monkeypatch.setattr(runner_module, "db_factory", lambda dsn: eval_db)
    summary = evaluate_from_db(source="480", match_mode=MatchMode.LEMMA,
                               k_values=[5])
    csv_text = render_csv(summary)
    assert csv_text.splitlines()[0].startswith("method,docs,P@5,R@5,F1@5,MAP,Coverage")
    md_text = render_markdown(summary)
    assert "| method |" in md_text.replace("  ", " ")
    tex_text = render_latex(summary)
    assert r"\begin{tabular}" in tex_text and "dep\\_tree" not in tex_text

    paths = export_summary(summary, ["csv", "markdown", "latex"],
                           out_dir=tmp_path)
    assert len(paths) == 4  # + summary.json
    for p in paths:
        assert Path(p).exists() and Path(p).stat().st_size > 0

    with pytest.raises(ValueError, match="формат"):
        export_summary(summary, ["xlsx"], out_dir=tmp_path)


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

def test_api_evaluation(monkeypatch, eval_db):
    import src.app as app_module
    monkeypatch.setattr(runner_module, "db_factory", lambda dsn: eval_db)
    client = TestClient(app_module.app)

    resp = client.post("/evaluation", json={
        "source": "480", "match_mode": "lemma", "k_values": [5],
        "export": [],
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body["num_documents"] == 2
    assert body["export_files"] == []
    assert {r["method"] for r in body["results"]} == {"yake", "rake"}

    resp = client.post("/evaluation", json={"match_mode": "fuzzy"})
    assert resp.status_code == 422
