"""test_e2e_run.py — живой сквозной прогон через API (нужен postgres).

Клиенты сервисов — заглушки (PORTAL_*_DUMMY), БД — настоящая локальная:
проверяется весь путь POST /api/runs → фоновая задача → статусы/термины/итог
в БД → GET /api/runs/{id}, плюс цикл мягкой отмены. Без доступного postgres
тест ПРОПУСКАЕТСЯ (exit 0 / pytest skip).

Запуск (WSL, venv .auref):
    ./.auref/bin/python portal/tests/test_e2e_run.py

Тест чистит за собой: удаляет свои строки portal_runs и созданную публикацию
(source='portal'; каскад уносит её термины).
"""

from __future__ import annotations

import os
import re
import sys
import tempfile
from pathlib import Path

import psycopg

# Заглушки клиентов — ДО импорта приложения (если его ещё не импортировали).
os.environ.setdefault("PORTAL_KWE_DUMMY", "true")
os.environ.setdefault("PORTAL_KGS_DUMMY", "true")
os.environ.setdefault("PORTAL_TSM_DUMMY", "true")

_PORTAL_ROOT = Path(__file__).resolve().parents[1]  # portal/
if str(_PORTAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_PORTAL_ROOT))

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


DSN = _pick_dsn()

if DSN is None and "pytest" in sys.modules:
    import pytest
    pytest.skip("postgres недоступен — e2e пропущен", allow_module_level=True)

if DSN is not None:
    from fastapi.testclient import TestClient  # noqa: E402

    from src.api import app  # noqa: E402
    from src.config import settings  # noqa: E402
    from src.db import PortalDB  # noqa: E402
    from src.results import STUDY_COLUMNS  # noqa: E402

_ORIG_DSN: str | None = None


def setup_module(module=None):
    """Форсим живой DSN ТОЛЬКО на время тестов этого модуля.

    settings — модульный синглтон, его читают динамически _db()/tasks; менять
    его на этапе импорта нельзя — pytest импортирует все файлы до прогона, и
    контрактные тесты (рассчитанные на «без БД») увидели бы живую БД.
    """
    global _ORIG_DSN
    _ORIG_DSN = settings.db_dsn
    settings.db_dsn = DSN

TEXT = ("Автоматическое реферирование научных публикаций опирается на "
        "извлечение ключевых терминов и итерационную генерацию рефератов "
        "с диагностической обратной связью по классам качества. " * 3)

_CLEANUP: dict[str, list] = {"runs": [], "pubs": [], "expert_studies": [],
                             "dirs": []}


def _cleanup() -> None:
    # Каталоги выгрузок (results/expert_study_*) — тестовые, убираем их тоже.
    for path in _CLEANUP["dirs"]:
        try:
            for child in Path(path).glob("*"):
                child.unlink()
            Path(path).rmdir()
        except OSError:
            pass
    db = PortalDB(DSN)
    try:
        with db.cursor() as cur:
            if _CLEANUP["expert_studies"]:
                cur.execute("DELETE FROM expert_studies WHERE id = ANY(%s)",
                            (_CLEANUP["expert_studies"],))
            if _CLEANUP["runs"]:
                cur.execute("DELETE FROM portal_runs WHERE id = ANY(%s)",
                            (_CLEANUP["runs"],))
            if _CLEANUP["pubs"]:
                cur.execute(
                    "DELETE FROM publications WHERE id = ANY(%s) "
                    "AND source = 'portal'", (_CLEANUP["pubs"],))
    finally:
        db.close()


def test_run_via_api_end_to_end():
    with TestClient(app) as client:      # lifespan применяет миграцию
        resp = client.post("/api/runs", json={
            "text": TEXT, "title": "e2e-тест портала",
            "config": {"profile_id": "dummy-profile"}})
        assert resp.status_code == 202, resp.text
        run_id = resp.json()["run_id"]
        _CLEANUP["runs"].append(run_id)

        # Фоновая задача TestClient выполняется до возврата ответа —
        # прогон уже завершён.
        info = client.get(f"/api/runs/{run_id}").json()
        assert info["status"] == "done", info
        assert info["publication_id"], "публикация не привязана"
        _CLEANUP["pubs"].append(info["publication_id"])

        result = info["result"]
        assert result["summary"] and result["class"] == "c1"
        assert result["keywords"], "термины не попали в итог"
        assert result["timings"]["total_s"] >= 0

        # Термины сохранены в общую БД (source='extracted').
        db = PortalDB(DSN)
        try:
            saved = db.get_keywords(info["publication_id"], source="extracted")
        finally:
            db.close()
        assert saved, "термины не записаны в publication_keywords"

        # Завершённый прогон не отменяется.
        cancel = client.post(f"/api/runs/{run_id}/cancel")
        assert cancel.status_code == 409, cancel.text

        # История видит прогон.
        listing = client.get("/api/runs", params={"kind": "single"}).json()
        assert any(item["run_id"] == run_id for item in listing["items"])


def test_cancel_cycle():
    with TestClient(app) as client:
        # Running-прогон создаётся ПОСЛЕ старта приложения: на старте lifespan
        # честно помечает повисшие running-задачи как interrupted.
        db = PortalDB(DSN)
        try:
            run_id = db.create_run("single", {"profile_id": "p"})
            _CLEANUP["runs"].append(run_id)
            db.start_run(run_id)
        finally:
            db.close()

        ok = client.post(f"/api/runs/{run_id}/cancel")
        assert ok.status_code == 200 and ok.json()["status"] == "cancelled"

        again = client.post(f"/api/runs/{run_id}/cancel")
        assert again.status_code == 409

        missing = client.post("/api/runs/999999999/cancel")
        assert missing.status_code == 404


def test_missing_publication_rejected():
    with TestClient(app) as client:
        resp = client.post("/api/runs", json={
            "publication_id": 999999999,
            "config": {"profile_id": "dummy-profile"}})
        assert resp.status_code == 404, resp.text


def _seed_publications(n: int) -> list[int]:
    """Создать n временных публикаций (source='portal') для эксперимента."""
    db = PortalDB(DSN)
    ids = []
    try:
        for i in range(n):
            pid = db.add_publication(
                title=f"e2e-эксперимент {i}",
                full_text="Текст публикации корпуса для эксперимента. " * 5,
                source="portal")
            ids.append(pid)
    finally:
        db.close()
    _CLEANUP["pubs"].extend(ids)
    return ids


def test_experiment_end_to_end():
    ids = _seed_publications(3)
    with TestClient(app) as client:
        resp = client.post("/api/experiments", json={
            "config": {"profile_id": "dummy-profile"},
            "selection": {"ids": ids}})
        assert resp.status_code == 202, resp.text
        exp_id = resp.json()["run_id"]
        _CLEANUP["runs"].append(exp_id)

        # Фоновая задача TestClient отрабатывает синхронно — эксперимент готов.
        detail = client.get(f"/api/experiments/{exp_id}").json()
        exp = detail["experiment"]
        assert exp["status"] == "done", exp
        assert exp["result"]["total"] == 3 and exp["result"]["processed"] == 3
        assert exp["result"]["mean_q"] is not None
        assert len(detail["items"]) == 3
        for item in detail["items"]:
            assert item["status"] == "done"
            _CLEANUP["runs"].append(item["run_id"])
        # Провенанс: конфигурация + выборка в строке эксперимента.
        assert exp["config"]["selection"]["ids"] == ids

        # CSV-выгрузка: заголовок + строка на документ.
        csv_resp = client.get(f"/api/experiments/{exp_id}/export.csv")
        assert csv_resp.status_code == 200
        assert csv_resp.headers["content-type"].startswith("text/csv")
        lines = csv_resp.text.strip().splitlines()
        assert len(lines) == 4 and lines[0].startswith("run_id,publication_id")


def test_empty_selection_rejected():
    with TestClient(app) as client:
        resp = client.post("/api/experiments", json={
            "config": {"profile_id": "dummy-profile"},
            "selection": {"source": "нет-такого-источника-zzz"}})
        assert resp.status_code == 400, resp.text


def test_study_end_to_end():
    ids = _seed_publications(2)
    with TestClient(app) as client:
        # Сетка 2 конфигурации (use_feedback) × 2 документа = 4 элемента.
        resp = client.post("/api/studies", json={
            "base": {"profile_id": "dummy-profile"},
            "design": {"use_feedback": [False, True]},
            "selection": {"ids": ids}})
        assert resp.status_code == 202, resp.text
        study_id = resp.json()["run_id"]
        _CLEANUP["runs"].append(study_id)

        detail = client.get(f"/api/studies/{study_id}").json()
        study = detail["study"]
        assert study["status"] == "done", study
        assert study["result"]["configs"] == 2
        assert study["result"]["items_done"] == 4
        assert study["result"]["rows"], "сводка модель×режим пуста"
        # Провенанс: дизайн, выборка, версия, снимок сервисов.
        assert study["config"]["design"] == {"use_feedback": [False, True]}
        assert study["config"]["grid_size"] == 2
        assert "services" in study["config"]
        # Две конфигурации-эксперимента под исследованием — для уборки.
        for exp in detail["experiments"]:
            _CLEANUP["runs"].append(exp["run_id"])

        # Сводная таблица CSV.
        csv_resp = client.get(f"/api/studies/{study_id}/export.csv")
        assert csv_resp.status_code == 200
        # Заголовок сводки — из STUDY_COLUMNS (бэкенд входит в ключ группы:
        # одна модель локально и через облако — разные технологии).
        assert csv_resp.text.startswith(",".join(STUDY_COLUMNS))

        # Возобновление идемпотентно: элементов не прибавилось.
        before = study["result"]["items_done"]
        resume = client.post(f"/api/studies/{study_id}/resume")
        assert resume.status_code == 202
        after = client.get(f"/api/studies/{study_id}").json()
        assert after["study"]["result"]["items_done"] == before


_CORPUS_ROOT = Path(__file__).resolve().parents[2] / "data" / "2026-04_PDF" / "SID2SUBSCR"
_CORPUS_PDF = next(_CORPUS_ROOT.rglob("*.pdf"), None) if _CORPUS_ROOT.is_dir() else None


def test_ingest_upload_end_to_end():
    if _CORPUS_PDF is None:
        print("SKIP test_ingest_upload_end_to_end: корпус 2026-04_PDF отсутствует")
        return
    with TestClient(app) as client:
        # Предпросмотр: загрузка одного реального PDF.
        with open(_CORPUS_PDF, "rb") as f:
            up = client.post(
                "/api/data/ingest/preview/upload",
                files={"files": (_CORPUS_PDF.name, f.read(), "application/pdf")})
        assert up.status_code == 202, up.text
        run_id = up.json()["run_id"]
        _CLEANUP["runs"].append(run_id)

        detail = client.get(f"/api/data/ingest/{run_id}").json()
        ingest = detail["ingest"]
        assert ingest["status"] == "done", ingest
        manifest = ingest["result"]["manifest"]
        assert len(manifest) == 1 and manifest[0]["ok"]
        assert manifest[0]["hash"] and manifest[0]["title"]

        # Подтверждение: записать в корпус (source='portal' — уберётся уборкой).
        commit = client.post(f"/api/data/ingest/{run_id}/commit", json={
            "source": "portal", "tag": "e2e",
            "items": [{"idx": 0, "include": True, "title": "e2e-загрузка"}]})
        assert commit.status_code == 202, commit.text

        after = client.get(f"/api/data/ingest/{run_id}").json()
        items = after["items"]
        assert len(items) == 1 and items[0]["status"] == "done"
        pub_id = items[0]["publication_id"]
        assert pub_id
        _CLEANUP["pubs"].append(pub_id)

    # Публикация в корпусе с content_hash и очищенным текстом.
    db = PortalDB(DSN)
    try:
        pub = db.get_publication(pub_id)
    finally:
        db.close()
    assert pub["title"] == "e2e-загрузка" and pub["source"] == "portal"
    assert pub["content_hash"] and pub["clean_text"]


def test_ingest_scan_end_to_end():
    if _CORPUS_PDF is None:
        print("SKIP test_ingest_scan_end_to_end: корпус 2026-04_PDF отсутствует")
        return
    import shutil
    from src.config import settings

    # Другие PDF, чем в upload-тесте (тот берёт первый): иначе одинаковый
    # content_hash → дубль, и порядок тестов ломал бы проверки.
    pdfs = list(_CORPUS_ROOT.rglob("*.pdf"))[1:3]
    if len(pdfs) < 2:
        print("SKIP test_ingest_scan_end_to_end: мало PDF в корпусе")
        return
    tmp = tempfile.mkdtemp(prefix="ing_scan_")
    _CLEANUP["dirs"].append(tmp)
    for i, p in enumerate(pdfs):
        shutil.copy(p, Path(tmp) / f"doc{i}.pdf")

    orig_root = settings.ingest_allowed_root
    settings.ingest_allowed_root = tmp
    try:
        with TestClient(app) as client:
            # Каталог вне разрешённого корня → 400.
            bad = client.post("/api/data/ingest/preview/scan",
                              json={"dir_path": "/etc"})
            assert bad.status_code == 400, bad.text

            resp = client.post("/api/data/ingest/preview/scan",
                               json={"dir_path": tmp})
            assert resp.status_code == 202, resp.text
            run_id = resp.json()["run_id"]
            _CLEANUP["runs"].append(run_id)

            detail = client.get(f"/api/data/ingest/{run_id}").json()
            assert detail["ingest"]["status"] == "done", detail["ingest"]
            manifest = detail["ingest"]["result"]["manifest"]
            assert len(manifest) == 2 and detail["ingest"]["config"]["mode"] == "scan"

            commit = client.post(f"/api/data/ingest/{run_id}/commit", json={
                "source": "portal", "tag": "scan-e2e",
                "items": [{"idx": e["idx"], "include": True}
                          for e in manifest if e.get("ok")]})
            assert commit.status_code == 202, commit.text

            after = client.get(f"/api/data/ingest/{run_id}").json()
            done = [it for it in after["items"] if it["status"] == "done"]
            assert done, "ни один документ не записан"
            for it in after["items"]:
                if it["publication_id"]:
                    _CLEANUP["pubs"].append(it["publication_id"])
    finally:
        settings.ingest_allowed_root = orig_root


def _seed_expert_pool(n: int = 12) -> None:
    """Публикации + машинные рефераты с диагнозом + авторские рефераты.

    Dummy-клиенты не пишут abstract_id, поэтому пул для экспертной выборки
    засеваем напрямую: прогон с готовым результатом (класс, Q, z, модель).
    """
    db = PortalDB(DSN)
    try:
        classes = ["c1", "c1", "c2", "c3", "c5", "c6"]
        for i in range(n):
            pub_id = db.add_publication(
                title=f"e2e-эксперт {i}",
                full_text="Текст научной публикации для экспертной оценки. " * 6,
                source="portal")
            _CLEANUP["pubs"].append(pub_id)
            db.add_abstract(pub_id, "author", "Авторский реферат публикации.")
            abstract_id = db.add_abstract(pub_id, "machine",
                                          f"Машинный реферат №{i}.")
            cls = classes[i % len(classes)]
            run_id = db.create_run("single", {"profile_id": "p", "backend": "dummy"},
                                   publication_id=pub_id)
            _CLEANUP["runs"].append(run_id)
            db.finish_run(run_id, {
                "summary": f"Машинный реферат №{i}.", "class": cls,
                "q": 0.9 - 0.05 * i, "z": {"lex": 0.3, "sem": -0.4 - i, "comp": 0.1},
                "model": ["m1", "m2"][i % 2], "abstract_id": abstract_id,
                "iterations": 1})
    finally:
        db.close()


def test_expert_study_end_to_end():
    _seed_expert_pool(12)
    with TestClient(app) as client:
        # Предпросмотр объёма без записи.
        preview = client.post("/api/expert-studies/preview", json={
            "design": {"core": 70, "strata": 20, "anchors": 10, "total": 80,
                       "source": "portal"}})
        assert preview.status_code == 200, preview.text
        assert preview.json()["sizes"] == {"core": 56, "strata": 16,
                                           "anchors": 8, "total": 80}

        # Создание исследования: выборка + эксперты.
        resp = client.post("/api/expert-studies", json={
            "label": "e2e-валидация",
            "design": {"core": 6, "strata": 4, "anchors": 2,
                       "source": "portal", "seed": 17, "min_per_class": 3},
            "experts": ["Э1", "Э2"]})
        assert resp.status_code == 201, resp.text
        detail = resp.json()
        study_id = detail["study"]["study_id"]
        _CLEANUP["expert_studies"].append(study_id)
        assert detail["study"]["experts_count"] == 2
        assert detail["sample"]["items"] > 0

        # Слепая выдача: тексты есть, автоматической оценки и модели — нет.
        work = client.get(f"/api/expert-studies/{study_id}/worklist",
                          params={"expert": "Э1"}).json()
        assert work["items"], work
        first = work["items"][0]
        assert first["original_text"] and first["summary_text"]
        leaked = {"class", "q", "z", "model", "diagnosis", "stratum", "role"}
        assert not (leaked & set(first)), f"утечка автоматической оценки: {first.keys()}"
        assert work["criteria"] and work["defects"]

        # У второго эксперта тот же набор, но свой порядок предъявления.
        work2 = client.get(f"/api/expert-studies/{study_id}/worklist",
                           params={"expert": "Э2"}).json()
        ids1 = [i["item_id"] for i in work["items"]]
        ids2 = [i["item_id"] for i in work2["items"]]
        assert sorted(ids1) == sorted(ids2)
        assert len(ids1) > 2 and ids1 != ids2

        # Сохранение оценки и её возврат при повторном открытии.
        rate = client.post(f"/api/expert-studies/{study_id}/ratings", json={
            "expert": "Э1", "item_id": ids1[0], "coherence": 4,
            "consistency": 5, "fluency": 4, "relevance": 3,
            "defects": ["copying"], "comment": "перенос формулировок"})
        assert rate.status_code == 200, rate.text
        again = client.get(f"/api/expert-studies/{study_id}/worklist",
                           params={"expert": "Э1"}).json()
        saved = next(i for i in again["items"] if i["item_id"] == ids1[0])
        assert saved["rating"]["coherence"] == 4
        assert saved["rating"]["defects"] == ["copying"]

        # Правка той же позиции не плодит вторую оценку.
        client.post(f"/api/expert-studies/{study_id}/ratings", json={
            "expert": "Э1", "item_id": ids1[0], "coherence": 2,
            "consistency": 2, "fluency": 2, "relevance": 2, "defects": []})
        ratings = client.get(f"/api/expert-studies/{study_id}/ratings").json()
        filled = [r for r in ratings["ratings"] if r["coherence"] is not None]
        assert len(filled) == 1 and filled[0]["coherence"] == 2
        # Диагноз доступен для анализа (но не эксперту).
        assert filled[0]["diagnosis"] and filled[0]["role"]

        # Неизвестный эксперт отвергается.
        bad = client.post(f"/api/expert-studies/{study_id}/ratings", json={
            "expert": "нет-такого", "item_id": ids1[0], "coherence": 3})
        assert bad.status_code == 404

        # Офлайн-цикл: выгрузить анкету, заполнить как эксперт, вернуть файлом.
        # Проверяется ДО закрытия исследования — закрытое правок не принимает.
        anketa = client.get(f"/api/expert-studies/{study_id}/questionnaire.md",
                            params={"expert": "Э2", "original": "short"})
        assert anketa.status_code == 200, anketa.text
        md = anketa.text
        assert f"<!-- study: {study_id} -->" in md and "<!-- expert: Э2 -->" in md
        # Анкета слепая: ни класса, ни Q в файле нет.
        assert "diagnosis" not in md and "stratum" not in md

        target = ids2[0]
        marked = md.replace(f"<!-- item: {target} -->",
                            f"<!-- item: {target} -->\n<!--МЕТКА-->", 1)
        head, tail = marked.split("<!--МЕТКА-->", 1)
        tail = re.sub(r"(\|[^|\n]*`coherence`[^|\n]*\|)([^|\n]*)\|",
                      r"\1 5 |", tail, count=1)
        tail = re.sub(r"(\|[^|\n]*`relevance`[^|\n]*\|)([^|\n]*)\|",
                      r"\1 4 |", tail, count=1)
        tail = tail.replace("- [ ] ", "- [x] ", 1)
        imported = client.post(f"/api/expert-studies/{study_id}/import",
                               json={"markdown": head + tail})
        assert imported.status_code == 200, imported.text
        report = imported.json()
        assert report["expert"] == "Э2" and report["applied"] >= 1

        # Оценка из файла видна в интерфейсе эксперта.
        back = client.get(f"/api/expert-studies/{study_id}/worklist",
                          params={"expert": "Э2"}).json()
        saved_offline = next(i for i in back["items"] if i["item_id"] == target)
        assert saved_offline["rating"]["coherence"] == 5

        # Чужое исследование в файле — отказ, ответы не уедут не туда.
        wrong = client.post(f"/api/expert-studies/{study_id}/import",
                            json={"markdown": md.replace(
                                f"<!-- study: {study_id} -->", "<!-- study: 999999 -->")})
        assert wrong.status_code == 409, wrong.text
        assert client.post(f"/api/expert-studies/{study_id}/import",
                           json={"markdown": "не анкета"}).status_code == 422

        # Закрытое исследование не принимает правок.
        client.post(f"/api/expert-studies/{study_id}/status",
                    params={"status": "closed"})
        closed = client.post(f"/api/expert-studies/{study_id}/ratings", json={
            "expert": "Э1", "item_id": ids1[0], "coherence": 5})
        assert closed.status_code == 409

        # Исследование видно в списке.
        listing = client.get("/api/expert-studies").json()
        assert any(s["study_id"] == study_id for s in listing["items"])

        # Анализ: портал собирает данные и отдаёт их TSM (сам не считает).
        # Профиль не указан — выводится из конфигурации прогонов выборки.
        analysis = client.post(f"/api/expert-studies/{study_id}/analysis")
        assert analysis.status_code == 200, analysis.text
        body = analysis.json()
        assert body["study_id"] == study_id
        assert body["profile_id"] == "p", body      # из config прогонов
        assert "agreement" in body and "correlations" in body

        # Выгрузка таблиц на диск и CSV-скачивание.
        tables = client.post(f"/api/expert-studies/{study_id}/tables")
        assert tables.status_code == 200, tables.text
        files = tables.json()["files"]
        assert "correlations_tex" in files and "points_csv" in files
        for path in files.values():
            assert Path(path).exists(), path
        _CLEANUP["dirs"].append(Path(files["points_csv"]).parent)

        csv_resp = client.get(f"/api/expert-studies/{study_id}/export.csv",
                              params={"table": "points"})
        assert csv_resp.status_code == 200
        assert csv_resp.text.startswith("item_id,class,role,q,expert_mean")
        assert client.get(f"/api/expert-studies/{study_id}/export.csv",
                          params={"table": "нет-такой"}).status_code == 422

        # Удаление уносит выборку и оценки, но не рефераты корпуса.
        assert client.delete(f"/api/expert-studies/{study_id}").status_code == 200
        assert client.get(f"/api/expert-studies/{study_id}").status_code == 404
        assert client.delete(f"/api/expert-studies/{study_id}").status_code == 404
        _CLEANUP["expert_studies"].remove(study_id)


def _seed_ranking_pool(n_docs: int = 4, models=("m1", "m2", "m3")) -> None:
    """Публикации с несколькими машинными рефератами РАЗНЫХ моделей + прогоны.

    Для ranking нужен пул, где у документа ≥2 модели; dummy-клиенты abstract_id
    не пишут, поэтому засеваем напрямую (реферат + завершённый прогон с диагнозом).
    """
    db = PortalDB(DSN)
    try:
        for i in range(n_docs):
            pub_id = db.add_publication(
                title=f"e2e-ranking {i}",
                full_text="Текст документа для ранжирования рефератов. " * 6,
                source="portal")
            _CLEANUP["pubs"].append(pub_id)
            for j, model in enumerate(models):
                abstract_id = db.add_abstract(pub_id, "machine",
                                              f"Реферат {model} документа {i}.")
                run_id = db.create_run(
                    "single", {"profile_id": "p", "backend": "dummy"},
                    publication_id=pub_id)
                _CLEANUP["runs"].append(run_id)
                db.finish_run(run_id, {
                    "summary": f"Реферат {model}.", "class": "c1",
                    "q": 0.9 - 0.1 * j, "z": {"lex": 0.1, "sem": -0.2, "comp": 0.0},
                    "model": model, "abstract_id": abstract_id, "iterations": 1})
    finally:
        db.close()


def test_ranking_study_end_to_end():
    _seed_ranking_pool(4)
    with TestClient(app) as client:
        # Предпросмотр набора ranking-типа.
        preview = client.post("/api/expert-studies/preview", json={
            "kind": "ranking",
            "ranking": {"documents": 10, "source": "portal", "seed": 3}})
        assert preview.status_code == 200, preview.text
        assert preview.json()["kind"] == "ranking"
        assert preview.json()["sample"]["documents"] >= 1

        # Создание ranking-исследования.
        resp = client.post("/api/expert-studies", json={
            "label": "e2e-ранжирование", "kind": "ranking",
            "ranking": {"documents": 4, "source": "portal", "seed": 3,
                        "per_document": 3},
            "experts": ["Э1", "Э2"]})
        assert resp.status_code == 201, resp.text
        detail = resp.json()
        study_id = detail["study"]["study_id"]
        _CLEANUP["expert_studies"].append(study_id)
        assert detail["study"]["kind"] == "ranking"

        # Слепая выдача: набор рефератов документа, без модели/оценки.
        work = client.get(f"/api/expert-studies/{study_id}/worklist",
                          params={"expert": "Э1"}).json()
        assert work["kind"] == "ranking" and work["items"]
        doc = work["items"][0]
        assert len(doc["candidates"]) >= 2
        leaked = {"model", "q", "diagnosis", "class"}
        assert not (leaked & set(doc["candidates"][0])), doc["candidates"][0]

        # Сохранение упорядочения: ранги 1..m (с ничьёй).
        cand_ids = [c["cand_id"] for c in doc["candidates"]]
        ranks = {cid: idx + 1 for idx, cid in enumerate(cand_ids)}
        ranks[cand_ids[1]] = 1                    # ничья первых двух
        rate = client.post(f"/api/expert-studies/{study_id}/rankings", json={
            "expert": "Э1", "item_id": doc["item_id"], "ranks": ranks})
        assert rate.status_code == 200, rate.text

        # Ранги вернулись при повторном открытии.
        back = client.get(f"/api/expert-studies/{study_id}/worklist",
                          params={"expert": "Э1"}).json()
        saved = next(d for d in back["items"] if d["item_id"] == doc["item_id"])
        assert saved["ranks"][str(cand_ids[0])] == 1

        # Анкета ranking выгружается и загружается обратно.
        anketa = client.get(f"/api/expert-studies/{study_id}/questionnaire.md",
                            params={"expert": "Э2"})
        assert anketa.status_code == 200
        assert "<!-- kind: ranking -->" in anketa.text
        md = anketa.text.replace("**Ранг (1 — лучший):** ", "**Ранг (1 — лучший):** 1", 1)
        imported = client.post(f"/api/expert-studies/{study_id}/import",
                               json={"markdown": md})
        assert imported.status_code == 200, imported.text

        # Анализ ranking проходит через мост (статистику считает TSM).
        analysis = client.post(f"/api/expert-studies/{study_id}/analysis")
        assert analysis.status_code == 200, analysis.text
        assert analysis.json().get("kind") == "ranking"


def test_calibration_end_to_end():
    with TestClient(app) as client:
        resp = client.post("/api/calibrations", json={
            "source": "480", "label": "e2e-калибровка"})
        assert resp.status_code == 202, resp.text
        cal_id = resp.json()["run_id"]
        _CLEANUP["runs"].append(cal_id)

        # Фоновая задача TestClient отработала синхронно (dummy TSM).
        info = client.get(f"/api/runs/{cal_id}").json()
        assert info["status"] == "done", info
        assert info["kind"] == "calibration"
        assert info["result"]["profile_id"] == "dummy-profile"
        # Параметры сохранены в конфигурации прогона (провенанс).
        assert info["config"]["source"] == "480"


def teardown_module(module=None):
    """Уборка и возврат исходного DSN (plain-скрипт чистит в main)."""
    if DSN is not None:
        _cleanup()
        settings.db_dsn = _ORIG_DSN


def main() -> int:
    if DSN is None:
        print("SKIP: postgres недоступен (кандидаты: env DB_DSN, "
              "localhost:5534, localhost:5535)")
        return 0
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    setup_module()
    try:
        for test in tests:
            try:
                test()
                print(f"PASS  {test.__name__}")
            except Exception as exc:                   # noqa: BLE001
                failed += 1
                print(f"FAIL  {test.__name__}: {exc}")
    finally:
        _cleanup()
    print(f"\n{len(tests) - failed}/{len(tests)} PASS (DSN {DSN})")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
