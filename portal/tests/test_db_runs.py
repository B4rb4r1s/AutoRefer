"""test_db_runs.py — живой тест слоя прогонов portal_runs (нужен postgres).

Запуск (WSL, venv .auref):
    DB_DSN=postgresql://user:1234@localhost:5535/articles \
        ./.auref/bin/python portal/tests/test_db_runs.py

Без доступной БД тест ПРОПУСКАЕТСЯ (exit 0) — контрактные тесты от БД не
зависят. Локальный postgres: docker compose в modules/TSM (tsm-db, порт 5535,
том data/articles_pgdata) либо data/docker-compose.yaml (порт 5534).

Тест применяет миграцию (идемпотентно), гоняет полный цикл CRUD и удаляет
созданные строки за собой.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import psycopg

_PORTAL_ROOT = Path(__file__).resolve().parents[1]  # portal/
if str(_PORTAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_PORTAL_ROOT))

from src.db import PortalDB, run_row_to_info  # noqa: E402

DSN_CANDIDATES = [
    os.environ.get("DB_DSN"),
    "postgresql://user:1234@localhost:5534/articles",   # data/docker-compose
    "postgresql://user:1234@localhost:5535/articles",   # modules/TSM tsm-db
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


def run_checks(dsn: str) -> None:
    db = PortalDB(dsn)
    created: list[int] = []
    pubs: list[int] = []
    try:
        db.ensure_schema()
        db.ensure_schema()          # идемпотентность
        db.ping()

        # strict-режим: пустой DSN отвергается на конструкторе
        try:
            PortalDB("")
        except RuntimeError:
            pass
        else:
            raise AssertionError("PortalDB('') должен падать (строгий DSN)")

        # ── одиночный прогон: pending → running → done ────────────────
        cfg = {"profile_id": "p1", "use_keywords": True}
        run_id = db.create_run("single", cfg)
        created.append(run_id)
        row = db.get_run(run_id)
        assert row["status"] == "pending" and row["config"] == cfg

        db.start_run(run_id)
        assert db.get_run_status(run_id) == "running"

        db.finish_run(run_id, {"q": 0.9, "class": "c1"})
        row = db.get_run(run_id)
        assert row["status"] == "done" and row["result"]["q"] == 0.9
        assert row["started_at"] and row["finished_at"]

        info = run_row_to_info(row)
        assert info["run_id"] == run_id and info["created_at"]

        # done не отменяется
        assert db.cancel_run(run_id) is False

        # ── ошибка и отмена ────────────────────────────────────────────
        bad_id = db.create_run("single", cfg)
        created.append(bad_id)
        db.start_run(bad_id)
        db.fail_run(bad_id, "KGS недоступен")
        assert db.get_run(bad_id)["status"] == "error"

        cancel_id = db.create_run("single", cfg)
        created.append(cancel_id)
        assert db.cancel_run(cancel_id) is True
        assert db.get_run(cancel_id)["status"] == "cancelled"

        # ── эксперимент с элементами + прогресс ───────────────────────
        exp_id = db.create_run("experiment", cfg)
        created.append(exp_id)
        item_id = db.create_run("experiment_item", cfg,
                                publication_id=None, parent_id=exp_id)
        created.append(item_id)
        db.update_progress(exp_id, {"total": 2, "processed": 1})
        assert db.get_run(exp_id)["progress"]["processed"] == 1

        total, rows = db.list_runs(kind="experiment_item", parent_id=exp_id)
        assert total == 1 and rows[0]["id"] == item_id

        # ── interrupted: только pending/running ───────────────────────
        hang_id = db.create_run("single", cfg)
        created.append(hang_id)
        db.start_run(hang_id)
        marked = db.mark_interrupted()
        assert marked >= 1
        assert db.get_run(hang_id)["status"] == "interrupted"
        assert db.get_run(run_id)["status"] == "done"   # done не тронут

        # ── экспертный пул со scope по факторному исследованию (§9) ────
        _check_expert_pool_scoping(db, created, pubs)

        print(f"OK: слой portal_runs жив (DSN {dsn})")
    finally:
        if created:
            with db.cursor() as cur:
                cur.execute("DELETE FROM portal_runs WHERE id = ANY(%s)",
                            (created,))
        if pubs:
            with db.cursor() as cur:      # каскад уносит созданные abstracts
                cur.execute("DELETE FROM publications WHERE id = ANY(%s)", (pubs,))
        db.close()


def _check_expert_pool_scoping(db, created: list, pubs: list) -> None:
    """Пулы отбора экспертной выборки ограничиваются одним исследованием."""
    cfg = {"profile_id": "p", "backend": "ollama"}

    def _machine_run(kind, pub, model, parent_id=None):
        aid = db.add_abstract(pub, "machine", f"реферат {model}", model_id=None)
        rid = db.create_run(kind, cfg, publication_id=pub, parent_id=parent_id)
        created.append(rid)
        db.finish_run(rid, {"abstract_id": aid, "class": "c1", "q": 0.9,
                            "model": model, "z": {"lex": .1, "sem": -.2, "comp": .05}})
        return aid

    pub = db.add_publication(title="scope-тест", full_text="текст " * 30,
                             source="portal-test")
    pubs.append(pub)

    # Исслед, study → experiment → 2 элемента (модели m1, m2 на одном документе).
    study_id = db.create_run("study", cfg); created.append(study_id)
    exp_id = db.create_run("experiment", cfg, parent_id=study_id); created.append(exp_id)
    a1 = _machine_run("experiment_item", pub, "m1", parent_id=exp_id)
    a2 = _machine_run("experiment_item", pub, "m2", parent_id=exp_id)
    # Посторонний одиночный прогон по тому же документу — НЕ из исследования.
    a3 = _machine_run("single", pub, "m3")

    # rating-пул: со scope — только рефераты исследования; без — включая посторонний.
    scoped = {r["abstract_id"] for r in db.expert_sampling_pool(study_id=study_id)}
    assert scoped == {a1, a2}, scoped
    allpool = {r["abstract_id"] for r in db.expert_sampling_pool()}
    assert {a1, a2, a3} <= allpool

    # ranking-пул: со scope — ровно модели исследования (m1, m2) на документе.
    rank = db.ranking_pool(study_id=study_id)
    assert {r["abstract_id"] for r in rank} == {a1, a2}
    assert {r["model"] for r in rank} == {"m1", "m2"}

    # авторский пул со scope — только публикации исследования (пусто, если нет автора).
    db.add_abstract(pub, "author", "авторский реферат", model_id=None)
    authors = db.expert_author_pool(study_id=study_id)
    assert {r["publication_id"] for r in authors} == {pub}


def main() -> int:
    dsn = _pick_dsn()
    if dsn is None:
        print("SKIP: postgres недоступен (кандидаты: env DB_DSN, "
              "localhost:5534, localhost:5535)")
        return 0
    run_checks(dsn)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
