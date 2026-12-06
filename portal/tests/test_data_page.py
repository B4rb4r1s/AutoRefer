"""test_data_page.py — страница «Данные» (У3): обзор, экспорт, уборка.

Запуск (WSL, venv .auref; нужен postgres, иначе SKIP):
    ./.auref/bin/python portal/tests/test_data_page.py

ГЛАВНОЕ здесь — ограничения удаления. Они зашиты в SQL, и тест обязан их
стеречь: корпус исследования и авторские рефераты не должны удаляться через
портал НИ ПРИ КАКИХ запросах к API. Тест работает на своих временных данных и
убирает их за собой; чужие записи не трогает.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import psycopg

os.environ.setdefault("PORTAL_KWE_DUMMY", "true")
os.environ.setdefault("PORTAL_KGS_DUMMY", "true")
os.environ.setdefault("PORTAL_TSM_DUMMY", "true")

_PORTAL_ROOT = Path(__file__).resolve().parents[1]  # portal/
if str(_PORTAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_PORTAL_ROOT))

DSN_CANDIDATES = [
    os.environ.get("DB_DSN"),
    "postgresql://user:1234@localhost:5534/articles",
    "postgresql://user:1234@localhost:5535/articles",
]


def _pick_dsn() -> str | None:
    for dsn in DSN_CANDIDATES:
        if not dsn:
            continue
        try:
            with psycopg.connect(dsn, connect_timeout=2) as conn:
                conn.execute("SELECT 1")
            return dsn
        except psycopg.Error:
            continue
    return None


DSN = _pick_dsn()

if DSN is None and "pytest" in sys.modules:
    import pytest
    pytest.skip("postgres недоступен — тест данных пропущен",
                allow_module_level=True)

if DSN is not None:
    from fastapi.testclient import TestClient  # noqa: E402

    from src.api import app  # noqa: E402
    from src.config import settings  # noqa: E402
    from src.db import PortalDB  # noqa: E402

_ORIG_DSN: str | None = None
# Метка своих данных: тест удаляет только их.
_MARK = "__data-page-test__"
_CREATED: dict[str, list[int]] = {"runs": [], "pubs": [], "abstracts": []}


def setup_module(module=None):
    global _ORIG_DSN
    _ORIG_DSN = settings.db_dsn
    settings.db_dsn = DSN
    db = PortalDB(DSN)
    try:
        db.ensure_schema()
    finally:
        db.close()


def teardown_module(module=None):
    if DSN is None:
        return
    db = PortalDB(DSN)
    try:
        with db.cursor() as cur:
            if _CREATED["runs"]:
                cur.execute("DELETE FROM portal_runs WHERE id = ANY(%s)",
                            (_CREATED["runs"],))
            # Публикации теста — строго свои, по метке в заголовке.
            cur.execute(
                "DELETE FROM publications WHERE title LIKE %s", (f"%{_MARK}%",))
    finally:
        db.close()
    settings.db_dsn = _ORIG_DSN


def _seed_publication(source: str) -> int:
    """Своя публикация с меткой в заголовке (чтобы убрать только её)."""
    db = PortalDB(DSN)
    try:
        pub_id = db.add_publication(
            title=f"{_MARK} документ ({source})",
            full_text="Текст для проверки страницы данных. " * 5,
            source=source)
    finally:
        db.close()
    _CREATED["pubs"].append(pub_id)
    return pub_id


def _seed_abstract(pub_id: int, abstract_type: str) -> int:
    db = PortalDB(DSN)
    try:
        with db.cursor() as cur:
            cur.execute(
                "INSERT INTO abstracts (publication_id, abstract_type, text) "
                "VALUES (%s, %s, %s) RETURNING id",
                (pub_id, abstract_type, f"{_MARK} реферат"))
            abs_id = cur.fetchone()["id"]
    finally:
        db.close()
    _CREATED["abstracts"].append(abs_id)
    return abs_id


# ── Обзор ─────────────────────────────────────────────────────────────
def test_overview_shape():
    with TestClient(app) as client:
        d = client.get("/api/data/overview").json()
    for key in ("runs", "publications", "abstracts", "metrics", "keywords"):
        assert key in d, d.keys()
    assert isinstance(d["runs"], dict)


def test_catalog_search_filters_and_coverage():
    source = f"{_MARK}-catalog"
    first = _seed_publication(source)
    second = _seed_publication(source)
    _seed_abstract(first, "author")
    _seed_abstract(second, "machine")
    db = PortalDB(DSN)
    try:
        with db.cursor() as cur:
            cur.execute("UPDATE publications SET tag = %s WHERE id = %s",
                        (_MARK, second))
    finally:
        db.close()

    with TestClient(app) as client:
        catalog = "/api/data/publications"
        filters = {"q": _MARK.upper(), "source": source, "limit": 1}
        page = client.get(catalog, params=filters).json()
        assert page["total"] == 2
        assert [p["id"] for p in page["items"]] == [second]
        assert page["items"][0]["machine_abstracts_count"] == 1
        other = client.get(catalog, params={**filters, "offset": 1}).json()
        assert [p["id"] for p in other["items"]] == [first]

        by_id = client.get(catalog, params={"q": f"#{first}"}).json()
        assert [p["id"] for p in by_id["items"]] == [first]
        assert client.get(catalog, params={"q": "%", "source": source}).json()["total"] == 0
        with_abstract = client.get(catalog, params={
            "source": source, "tag": _MARK, "has_abstracts": True,
        }).json()
        assert [p["id"] for p in with_abstract["items"]] == [second]
        without_abstract = client.get(catalog, params={
            "source": source, "has_abstracts": False,
        }).json()
        assert [p["id"] for p in without_abstract["items"]] == [first]
        assert without_abstract["items"][0]["machine_abstracts_count"] == 0

        options = client.get("/api/data/publication-filters").json()
        assert source in options["sources"] and _MARK in options["tags"]
        overview = client.get("/api/data/overview?include_coverage=true").json()
        stat = next(row for row in overview["coverage"] if row["source"] == source)
        assert stat == {"source": source, "with_abstracts": 1, "without_abstracts": 1}


def test_document_paginates_abstracts_and_links_normal_and_aspect_runs():
    pub_id = _seed_publication(f"{_MARK}-document")
    normal_id = _seed_abstract(pub_id, "machine")
    aspect_id = _seed_abstract(pub_id, "machine")
    db = PortalDB(DSN)
    try:
        with db.cursor() as cur:
            cur.execute("UPDATE abstracts SET aspect = %s WHERE id = %s",
                        ("методы", aspect_id))
        normal_run = db.create_run("single", {}, publication_id=pub_id)
        db.finish_run(normal_run, {"abstract_id": normal_id, "q": 0.6, "class": "c1"})
        aspect_run = db.create_run("single", {}, publication_id=pub_id)
        db.finish_run(aspect_run, {"aspects": [
            {"abstract_id": aspect_id, "q": 0.8, "class": "c2"},
        ]})
    finally:
        db.close()
    _CREATED["runs"] += [normal_run, aspect_run]

    with TestClient(app) as client:
        path = f"/api/data/publications/{pub_id}"
        params = {"include_runs": True, "abstracts_limit": 1}
        detail = client.get(path, params=params).json()
        assert detail["abstracts_total"] == 2 and detail["full_text"]
        aspect, = detail["abstracts"]
        assert (aspect["id"], aspect["aspect"], aspect["run_id"]) == (
            aspect_id, "методы", aspect_run)
        assert (aspect["q"], aspect["diagnostic_class"]) == (0.8, "c2")
        next_page = client.get(path, params={**params, "abstracts_offset": 1}).json()
        normal, = next_page["abstracts"]
        assert (normal["id"], normal["run_id"], normal["q"]) == (normal_id, normal_run, 0.6)


# ── Экспорт выделенного ───────────────────────────────────────────────
def test_export_selected_runs():
    db = PortalDB(DSN)
    try:
        run_id = db.create_run("single", {"profile_id": "p1", "model": "m1"})
        db.finish_run(run_id, {"q": 0.9, "class": "c1",
                               "z": {"lex": 0.1, "sem": -0.2, "comp": 0.05}})
    finally:
        db.close()
    _CREATED["runs"].append(run_id)

    with TestClient(app) as client:
        resp = client.post("/api/data/runs/export.csv",
                           json={"run_ids": [run_id]})
        assert resp.status_code == 200, resp.text
        assert resp.headers["content-type"].startswith("text/csv")
        lines = resp.text.strip().splitlines()
        assert lines[0].startswith("run_id,kind,parent_id,status")
        assert str(run_id) in lines[1] and "c1" in lines[1]

        missing = client.post("/api/data/runs/export.csv",
                              json={"run_ids": [999999999]})
        assert missing.status_code == 404


# ── Удаление прогонов: предпросмотр и каскад ──────────────────────────
def test_delete_runs_dry_run_shows_descendants():
    db = PortalDB(DSN)
    try:
        study_id = db.create_run("study", {"design": {}})
        exp_id = db.create_run("experiment", {"profile_id": "p"},
                               parent_id=study_id)
        item_id = db.create_run("experiment_item", {"profile_id": "p"},
                                parent_id=exp_id)
    finally:
        db.close()
    _CREATED["runs"] += [study_id, exp_id, item_id]

    with TestClient(app) as client:
        # Предпросмотр: выбрано одно исследование — показать всё дерево.
        p = client.post("/api/data/runs/delete",
                        json={"run_ids": [study_id], "dry_run": True}).json()
        assert p["dry_run"] is True
        assert p["runs"] == 3, p
        assert p["runs_by_kind"] == {"study": 1, "experiment": 1,
                                     "experiment_item": 1}
        # Ничего не удалено.
        assert client.get(f"/api/runs/{item_id}").status_code == 200

        # Применение: каскад уносит потомков.
        done = client.post("/api/data/runs/delete",
                           json={"run_ids": [study_id], "dry_run": False}).json()
        assert done["dry_run"] is False and done["runs"] == 3
        assert client.get(f"/api/runs/{study_id}").status_code == 404
        assert client.get(f"/api/runs/{item_id}").status_code == 404


def test_delete_runs_keeps_abstracts_unless_asked():
    pub_id = _seed_publication("portal")
    machine_id = _seed_abstract(pub_id, "machine")
    db = PortalDB(DSN)
    try:
        run_id = db.create_run("single", {"profile_id": "p"},
                               publication_id=pub_id)
        db.finish_run(run_id, {"q": 0.5, "abstract_id": machine_id})
    finally:
        db.close()
    _CREATED["runs"].append(run_id)

    with TestClient(app) as client:
        # По умолчанию рефераты не трогаем — это исследовательские данные.
        client.post("/api/data/runs/delete",
                    json={"run_ids": [run_id], "dry_run": False})
    db = PortalDB(DSN)
    try:
        assert db.get_abstracts(pub_id), "реферат не должен был удалиться"
    finally:
        db.close()


def test_delete_runs_with_results_removes_only_machine_abstract():
    pub_id = _seed_publication("portal")
    author_id = _seed_abstract(pub_id, "author")
    machine_id = _seed_abstract(pub_id, "machine")
    db = PortalDB(DSN)
    try:
        run_a = db.create_run("single", {"profile_id": "p"}, publication_id=pub_id)
        db.finish_run(run_a, {"q": 0.5, "abstract_id": machine_id})
        # Прогон, «указывающий» на авторский реферат: даже так удалить нельзя.
        run_b = db.create_run("single", {"profile_id": "p"}, publication_id=pub_id)
        db.finish_run(run_b, {"q": 0.5, "abstract_id": author_id})
    finally:
        db.close()
    _CREATED["runs"] += [run_a, run_b]

    with TestClient(app) as client:
        done = client.post("/api/data/runs/delete", json={
            "run_ids": [run_a, run_b], "with_results": True,
            "dry_run": False}).json()
        # Удалён ровно один — машинный; авторский защищён условием в SQL.
        assert done["abstracts"] == 1, done

    db = PortalDB(DSN)
    try:
        types = {a["abstract_type"] for a in db.get_abstracts(pub_id)}
    finally:
        db.close()
    assert types == {"author"}, f"авторский реферат должен уцелеть: {types}"


# ── Удаление публикаций: корпус защищён ───────────────────────────────
def test_corpus_publication_cannot_be_deleted():
    corpus_id = _seed_publication("480")        # имитация записи корпуса
    portal_id = _seed_publication("portal")

    with TestClient(app) as client:
        # Предпросмотр честно говорит: одна защищена, удалится только своя.
        p = client.post("/api/data/publications/delete", json={
            "publication_ids": [corpus_id, portal_id], "dry_run": True}).json()
        assert p["publications"] == 1 and p["protected"] == 1, p

        done = client.post("/api/data/publications/delete", json={
            "publication_ids": [corpus_id, portal_id], "dry_run": False}).json()
        assert done["publications"] == 1, done

    db = PortalDB(DSN)
    try:
        assert db.get_publication(corpus_id) is not None, \
            "публикация корпуса не должна удаляться через портал"
        assert db.get_publication(portal_id) is None
    finally:
        db.close()


def test_delete_only_corpus_selection_deletes_nothing():
    corpus_id = _seed_publication("17k")
    with TestClient(app) as client:
        done = client.post("/api/data/publications/delete", json={
            "publication_ids": [corpus_id], "dry_run": False}).json()
        assert done["publications"] == 0 and done["protected"] == 1
    db = PortalDB(DSN)
    try:
        assert db.get_publication(corpus_id) is not None
    finally:
        db.close()


# ── Карточка документа ────────────────────────────────────────────────
def test_publication_detail():
    pub_id = _seed_publication("portal")
    _seed_abstract(pub_id, "author")
    with TestClient(app) as client:
        d = client.get(f"/api/data/publications/{pub_id}").json()
        assert d["id"] == pub_id
        assert d["deletable"] is True            # создана порталом
        assert len(d["abstracts"]) == 1
        assert d["abstracts"][0]["abstract_type"] == "author"
        assert d["full_text"]

        missing = client.get("/api/data/publications/999999999")
        assert missing.status_code == 404


def test_corpus_publication_marked_not_deletable():
    pub_id = _seed_publication("480")
    with TestClient(app) as client:
        d = client.get(f"/api/data/publications/{pub_id}").json()
        assert d["deletable"] is False, "корпус должен быть помечен как защищённый"


def main() -> int:
    if DSN is None:
        print("SKIP: postgres недоступен")
        return 0
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    setup_module()
    try:
        for test in tests:
            try:
                test()
                print(f"PASS  {test.__name__}")
            except Exception as exc:               # noqa: BLE001
                failed += 1
                print(f"FAIL  {test.__name__}: {exc}")
    finally:
        teardown_module()
    print(f"\n{len(tests) - failed}/{len(tests)} PASS (DSN {DSN})")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
