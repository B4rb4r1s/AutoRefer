"""test_ranking.py — отбор набора и анкета ранжирования (§ 4.3.4, ranking).

Запуск (WSL, venv .auref; plain-скрипт или pytest):
    ./.auref/bin/python portal/tests/test_ranking.py

Логика чистая (без БД): отбор документов с несколькими рефератами разных
моделей и round-trip ranking-анкеты (рендер → простановка рангов → разбор).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

_PORTAL_ROOT = Path(__file__).resolve().parents[1]  # portal/
if str(_PORTAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_PORTAL_ROOT))

from src.expert import build_ranking_sample, ranking_sample_stats  # noqa: E402
from src.questionnaire import (parse_ranking_markdown,  # noqa: E402
                               render_ranking_markdown)


def _pool():
    """Пул `ranking_pool`: по одному реферату на (документ, модель)."""
    rows = []
    # doc 1: три модели; doc 2: две; doc 3: одна (не пройдёт порог).
    plan = {1: ["m1", "m2", "m3"], 2: ["m1", "m2"], 3: ["m1"]}
    aid = 100
    for pub, models in plan.items():
        for m in models:
            rows.append({"abstract_id": aid, "publication_id": pub, "run_id": aid,
                         "model": m, "stratum": "c1", "q": 0.5 + aid * 0.001,
                         "z": {"lex": 0.1, "sem": -0.2, "comp": 0.05},
                         "backend": "ollama"})
            aid += 1
    return rows


def test_ranking_selects_docs_with_multiple_models():
    docs = build_ranking_sample(_pool(), documents=10, seed=1)
    pubs = {d["publication_id"] for d in docs}
    # doc 3 (одна модель) отброшен; остаются doc 1 и doc 2.
    assert pubs == {1, 2}
    for d in docs:
        assert len(d["candidates"]) >= 2


def test_ranking_per_document_limit():
    docs = build_ranking_sample(_pool(), documents=10, per_document=2, seed=1)
    doc1 = next(d for d in docs if d["publication_id"] == 1)
    assert len(doc1["candidates"]) == 2          # из трёх взяли два
    # Взятые кандидаты — из доступных этого документа.
    assert all(c["publication_id"] == 1 for c in doc1["candidates"])


def test_ranking_distinct_models_only():
    pool = _pool() + [{"abstract_id": 999, "publication_id": 1, "run_id": 999,
                       "model": "m1", "stratum": "c2", "q": 0.9, "z": {},
                       "backend": "ollama"}]   # второй m1 у doc 1
    docs = build_ranking_sample(pool, documents=10, distinct_models=True, seed=2)
    doc1 = next(d for d in docs if d["publication_id"] == 1)
    models = [c["model"] for c in doc1["candidates"]]
    assert len(models) == len(set(models)), "модели в наборе не должны повторяться"


def test_ranking_deterministic_by_seed():
    a = build_ranking_sample(_pool(), documents=1, seed=5)
    b = build_ranking_sample(_pool(), documents=1, seed=5)
    c = build_ranking_sample(_pool(), documents=1, seed=6)
    key = lambda docs: [d["publication_id"] for d in docs]  # noqa: E731
    assert key(a) == key(b)
    # при seed=6 возможен другой выбор одного документа из двух
    assert key(a) == key(b) and isinstance(key(c), list)


def test_ranking_stats():
    stats = ranking_sample_stats(build_ranking_sample(_pool(), documents=10, seed=1))
    assert stats["documents"] == 2
    assert stats["candidates_total"] == 5        # 3 + 2
    assert stats["max_per_document"] == 3 and stats["min_per_document"] == 2
    assert set(stats["by_model"]) <= {"m1", "m2", "m3"}


def test_ranking_full_takes_all_docs_and_candidates():
    # full: все пригодные документы (≥2 моделей) и ВСЕ их кандидаты, порядок
    # детерминирован (по publication_id), documents/per_document игнорируются.
    docs = build_ranking_sample(_pool(), documents=1, per_document=2,
                                seed=7, full=True)
    assert [d["publication_id"] for d in docs] == [1, 2]   # оба, по возрастанию
    doc1 = next(d for d in docs if d["publication_id"] == 1)
    assert len(doc1["candidates"]) == 3          # все три модели, лимит не применён


# ── Анкета ранжирования ─────────────────────────────────────────────────

def _worklist_items():
    return [
        {"item_id": 1, "publication_title": "Документ один",
         "original_text": "Текст первого документа.",
         "ranks": None, "comment": None,
         "candidates": [{"cand_id": 10, "slot": 0, "summary_text": "Реферат X."},
                        {"cand_id": 11, "slot": 1, "summary_text": "Реферат Y."},
                        {"cand_id": 12, "slot": 2, "summary_text": "Реферат Z."}]},
        {"item_id": 2, "publication_title": "Документ два",
         "original_text": "Текст второго документа.",
         "ranks": {"20": 1, "21": 2}, "comment": None,
         "candidates": [{"cand_id": 20, "slot": 0, "summary_text": "Реферат P."},
                        {"cand_id": 21, "slot": 1, "summary_text": "Реферат Q."}]},
    ]


def test_ranking_render_is_blind():
    items = _worklist_items()
    items[0]["candidates"][0]["model"] = "qwen2.5"          # не должно попасть
    md = render_ranking_markdown(study_id=3, expert_code="Э1", items=items,
                                 study_label="ранжирование")
    assert "<!-- kind: ranking -->" in md
    assert "<!-- cand: 10 -->" in md and "<!-- cand: 21 -->" in md
    assert "Реферат X." in md and "Ранг" in md
    for leak in ("qwen", "model", "diagnosis", "0.5"):
        assert leak not in md, f"утечка в ranking-анкете: {leak}"
    # Предзаполненные ранги второго документа отражены.
    assert re.search(r"<!-- cand: 20 -->.*?\*\*Ранг[^:]*:\*\* 1", md, re.DOTALL)


def test_ranking_round_trip():
    md = render_ranking_markdown(study_id=3, expert_code="Э1",
                                 items=_worklist_items())
    # Заполняем первый документ: X=1, Y=1 (ничья), Z=2.
    def set_rank(text, cand_id, value):
        marker = f"<!-- cand: {cand_id} -->"
        i = text.index(marker)
        return re.sub(r"(\*\*Ранг[^:]*:\*\*)\s*\d*", rf"\g<1> {value}", text, count=1) \
            if False else text[:i] + re.sub(
                r"(\*\*Ранг[^:]*:\*\*)\s*\d*", rf"\g<1> {value}",
                text[i:], count=1)

    filled = md
    for cand_id, value in [(10, 1), (11, 1), (12, 2)]:
        filled = set_rank(filled, cand_id, value)

    parsed = parse_ranking_markdown(filled)
    assert parsed["study_id"] == 3 and parsed["expert"] == "Э1"
    doc1 = next(a for a in parsed["answers"] if a["item_id"] == 1)
    assert doc1["ranks"] == {"10": 1, "11": 1, "12": 2}, doc1["ranks"]
    # Ничья сохранилась (X и Y одного ранга).
    assert doc1["ranks"]["10"] == doc1["ranks"]["11"]
    # Предзаполненный второй документ читается без правок.
    doc2 = next(a for a in parsed["answers"] if a["item_id"] == 2)
    assert doc2["ranks"] == {"20": 1, "21": 2}


def test_ranking_parse_skips_unranked():
    md = render_ranking_markdown(study_id=3, expert_code="Э1",
                                 items=[_worklist_items()[0]])   # без рангов
    parsed = parse_ranking_markdown(md)
    assert parsed["items_found"] == 1 and parsed["answers"] == []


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
