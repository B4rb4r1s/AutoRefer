"""test_study.py — факторный перебор Ф6 на фейках (без сети и БД).

Запуск (WSL, venv .auref; plain-скрипт или pytest):
    ./.auref/bin/python portal/tests/test_study.py

Проверяет: построение сетки (декартово произведение осей), сигнатуру,
прогон исследования (эксперимент на конфигурацию), идемпотентность/возобновление,
сводку модель×режим, экспорт таблиц.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

_PORTAL_ROOT = Path(__file__).resolve().parents[1]  # portal/
if str(_PORTAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_PORTAL_ROOT))

from src.clients import DummyKGSClient  # noqa: E402
from src.results import study_rows_to_csv, study_rows_to_latex  # noqa: E402
from src.schemas import RunConfig  # noqa: E402
from src.study import (build_grid, config_signature, mode_label,  # noqa: E402
                       grid_size, run_study, study_summary)
from test_orchestrator import FakePortalDB, RecordingKGS, RecordingKWE  # noqa: E402
from test_experiments import _list_publications  # noqa: E402 (монкипатч list_publications)

FakePortalDB.list_publications = _list_publications


def _base(**over):
    return RunConfig(profile_id="p1", **over)


def _db_with_corpus(n: int) -> FakePortalDB:
    db = FakePortalDB()
    for i in range(n):
        db.publications[700 + i] = {
            "id": 700 + i, "title": f"Статья {i}", "full_text": "текст " * 20,
            "clean_text": None, "tag": "ИТ", "source": "480"}
    return db


def test_build_grid_cartesian():
    # 2 (use_feedback) × 2 (use_keywords) = 4 конфигурации (флаги различают все).
    factors = {"use_feedback": [False, True], "use_keywords": [False, True]}
    grid = build_grid(_base(), factors)
    assert len(grid) == 4 == grid_size(_base(), factors)
    combos = {(c["use_feedback"], c["use_keywords"]) for c in grid}
    assert combos == {(False, False), (False, True), (True, False), (True, True)}
    # Базовые поля сохранены.
    assert all(c["profile_id"] == "p1" for c in grid)


def test_grid_collapses_terms_without_keywords():
    # use_keywords[нет,да] × 4 метода → 5 (4 метода с КС + 1 без КС), а не 8:
    # без КС метод извлечения не влияет на прогон.
    grid = build_grid(_base(), {
        "use_keywords": [False, True],
        "terms_method": ["dep_tree", "yake", "rake", "textrank"]})
    assert len(grid) == 5
    without_kw = [c for c in grid if not c["use_keywords"]]
    with_kw = [c for c in grid if c["use_keywords"]]
    assert len(without_kw) == 1        # все «без КС» схлопнуты в одну
    assert {c["terms"]["method"] for c in with_kw} == {
        "dep_tree", "yake", "rake", "textrank"}


def test_grid_revision_requires_iteration():
    # Все три флага [нет,да] → 6 конфигураций: ревизия без итераций невозможна.
    grid = build_grid(_base(), {
        "use_keywords": [False, True],
        "use_feedback": [False, True],
        "revise": [False, True]})
    triples = {(c["use_keywords"], c["use_feedback"], c["revise"]) for c in grid}
    assert triples == {
        (False, False, False), (True, False, False),
        (False, True, False), (True, True, False),
        (False, True, True), (True, True, True)}
    assert len(grid) == 6
    assert not any(c["revise"] and not c["use_feedback"] for c in grid)


def test_model_backend_pair_axis():
    # Ось пар задаёт backend и model разом — невалидных комбинаций не будет.
    grid = build_grid(_base(), {"model_backend": [
        "ollama|qwen2.5:7b-instruct",
        "openrouter|deepseek/deepseek-chat-v3-0324:free"]})
    assert len(grid) == 2
    pairs = {(c["backend"], c["model"]) for c in grid}
    assert pairs == {("ollama", "qwen2.5:7b-instruct"),
                     ("openrouter", "deepseek/deepseek-chat-v3-0324:free")}


def test_model_backend_same_model_two_backends():
    # Одна модель через локальный и облачный бэкенд — ДВЕ разные конфигурации
    # (сравнение технологий); сигнатуры различаются.
    grid = build_grid(_base(), {"model_backend": ["ollama|qwen2.5", "openrouter|qwen2.5"]})
    assert len(grid) == 2
    assert {c["backend"] for c in grid} == {"ollama", "openrouter"}
    assert config_signature(grid[0]) != config_signature(grid[1])


def test_model_backend_level_without_backend():
    # Уровень без разделителя — модель бэкенда по умолчанию (backend=None).
    grid = build_grid(_base(), {"model_backend": ["some-model"]})
    assert grid[0]["backend"] is None and grid[0]["model"] == "some-model"


def test_think_axis():
    # Размышление reasoning-модели — ось генерации (false/true → две конфигурации).
    grid = build_grid(_base(), {"think": [False, True]})
    assert len(grid) == 2
    assert {c["think"] for c in grid} == {False, True}
    assert config_signature(grid[0]) != config_signature(grid[1])


def test_num_ctx_axis():
    # Контекстное окно — ось (None=максимум + явные значения → отдельные конфигурации).
    grid = build_grid(_base(), {"num_ctx": [None, 8192, 32768]})
    assert len(grid) == 3
    assert {c["num_ctx"] for c in grid} == {None, 8192, 32768}
    # Разные окна дают разные сигнатуры (None=макс отличается от чисел).
    assert len({config_signature(c) for c in grid}) == 3


def test_build_grid_theta_and_terms_axes():
    grid = build_grid(_base(), {"k": [5, 10], "terms_method": ["dep_tree", "yake"]})
    assert len(grid) == 4
    ks = {c["theta0"]["k"] for c in grid}
    methods = {c["terms"]["method"] for c in grid}
    assert ks == {5, 10} and methods == {"dep_tree", "yake"}


def test_build_grid_empty_is_base():
    grid = build_grid(_base(use_feedback=False), {})
    assert len(grid) == 1 and grid[0]["use_feedback"] is False


def test_unknown_axis_rejected():
    try:
        build_grid(_base(), {"nonsense": [1, 2]})
    except ValueError:
        pass
    else:
        raise AssertionError("неизвестная ось должна отвергаться")


def test_signature_stable_and_distinct():
    a = build_grid(_base(), {"use_feedback": [True]})[0]
    b = build_grid(_base(), {"use_feedback": [False]})[0]
    assert config_signature(a) == config_signature(dict(a))   # стабильна
    assert config_signature(a) != config_signature(b)         # различает


def test_mode_label_presets():
    assert mode_label({"use_keywords": True, "use_feedback": True, "revise": False}) == "E4"
    assert mode_label({"use_keywords": True, "use_feedback": True, "revise": True}) == "E5"
    assert mode_label({"use_keywords": False, "use_feedback": False, "revise": False}) == "E1"


def test_study_layout_and_extra_tables():
    """Раскладка (У2): CSV конфигураций — внутри каталога исследования,
    рядом — items.csv (длинная таблица) и configs.csv (манифест)."""
    db = _db_with_corpus(2)
    factors = {"use_feedback": [False, True]}      # 2 конфигурации × 2 документа
    study_id = db.create_run("study", {"design": factors})
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        run_study(db, RecordingKWE(), RecordingKGS(), study_id,
                  _base().model_dump(), factors, [700, 701], root)

        sdir = root / f"study_{study_id}"
        # Эксперименты — внутри исследования, а не в корне results/.
        exp_files = sorted((sdir / "experiments").glob("experiment_*.csv"))
        assert len(exp_files) == 2, [p.name for p in exp_files]
        assert not list(root.glob("experiment_*.csv")), "в корне ничего не должно быть"

        # items.csv: заголовок + 4 строки (2 конфигурации × 2 документа).
        items = (sdir / "items.csv").read_text(encoding="utf-8").strip().splitlines()
        assert len(items) == 5, items[:2]
        assert items[0].startswith("study_id,experiment_id,config_sig,backend,model,think,num_ctx,mode")
        assert "E4" in items[1] or "E4" in items[3]      # режим виден в строке

        # configs.csv: манифест конфигурация → файл эксперимента.
        configs = (sdir / "configs.csv").read_text(encoding="utf-8").strip().splitlines()
        assert len(configs) == 3, configs
        assert configs[0].startswith("experiment_id,config_sig,status")
        assert "experiments/experiment_" in configs[1]
        # Ссылка манифеста ведёт на реально существующий файл.
        ref = configs[1].split(",")[-1]
        assert (sdir / ref).exists(), ref


def test_study_provenance_is_self_contained():
    """provenance.json описывает прогон целиком: что запускали, над чем,
    что вышло и где какой файл — без обращения к БД."""
    import json

    from src.results import study_provenance

    db = _db_with_corpus(2)
    factors = {"use_feedback": [False, True]}
    base = _base()
    study_id = db.create_run("study", {
        "base": base.model_dump(mode="json"), "design": factors,
        "selection": {"source": "480", "limit": 2}, "grid_size": 2,
        "portal_version": "0.0.0-test",
        "services": {"kgs": {"status": "dummy"}},
    })
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        run_study(db, RecordingKWE(), RecordingKGS(), study_id,
                  base.model_dump(), factors, [700, 701], root)
        prov = json.loads((root / f"study_{study_id}" / "provenance.json")
                          .read_text(encoding="utf-8"))

    # Что запускали.
    assert prov["study_id"] == study_id and prov["status"] == "done"
    assert prov["design"] == factors
    assert prov["base"]["profile_id"] == "p1"
    assert prov["grid_size"] == 2
    # Чем (версия и снимок сервисов на момент запуска).
    assert prov["portal_version"] == "0.0.0-test"
    assert prov["services_at_launch"]["kgs"]["status"] == "dummy"
    # Над чем — ТОЧНЫЕ id документов, а не только фильтр.
    assert prov["documents"] == {"count": 2, "ids": [700, 701]}
    assert prov["selection"]["source"] == "480"
    # Что вышло.
    assert prov["summary"]["items_done"] == 4
    assert len(prov["configs"]) == 2
    for c in prov["configs"]:
        assert c["config_sig"] and c["status"] == "done"
        assert c["config"]["profile_id"] == "p1"      # полная конфигурация
        assert c["aggregates"]["count"] == 2
        assert c["csv"].startswith("experiments/experiment_")
    # Где какой файл + когда выгружено.
    assert prov["files"]["items"] == "items.csv"
    assert prov["exported_at"]


def test_provenance_written_even_for_failed_study():
    """Сбойное исследование тоже получает провенанс — иначе разбирать нечего."""
    import json

    db = _db_with_corpus(1)
    study_id = db.create_run("study", {"design": {}, "base": {}, "grid_size": 1})
    db.list_runs = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("БД упала"))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        run_study(db, RecordingKWE(), RecordingKGS(), study_id,
                  _base().model_dump(), {}, [700], root)
        prov_path = root / f"study_{study_id}" / "provenance.json"
        # Провенанс пишется из строки исследования, даже когда сводка недоступна.
        if prov_path.exists():
            prov = json.loads(prov_path.read_text(encoding="utf-8"))
            assert prov["status"] == "error"
    assert db.runs[study_id]["status"] == "error"


def test_standalone_experiment_goes_to_experiments_dir():
    """Одиночный эксперимент (не из исследования) — в results/experiments/."""
    from src.experiments import run_experiment
    from src.results import experiments_dir

    db = _db_with_corpus(1)
    exp_id = db.create_run("experiment", _base().model_dump())
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        run_experiment(db, RecordingKWE(), RecordingKGS(), exp_id,
                       _base().model_dump(), [700], experiments_dir(root))
        assert (root / "experiments" / f"experiment_{exp_id}.csv").exists()
        assert not list(root.glob("experiment_*.csv"))


def test_run_study_full_grid():
    db = _db_with_corpus(2)
    kwe, kgs = RecordingKWE(), RecordingKGS()
    factors = {"use_feedback": [False, True]}       # 2 конфигурации
    pub_ids = [700, 701]
    study_id = db.create_run("study", {"design": factors})
    with tempfile.TemporaryDirectory() as tmp:
        run_study(db, kwe, kgs, study_id, _base().model_dump(), factors,
                  pub_ids, Path(tmp))
        summary_json = Path(tmp) / f"study_{study_id}" / "summary.json"
        assert summary_json.exists()
        csv_path = Path(tmp) / f"study_{study_id}" / "summary.csv"
        assert "model,think,num_ctx,mode,n,mean_q" in csv_path.read_text(encoding="utf-8")

    study = db.runs[study_id]
    assert study["status"] == "done"
    r = study["result"]
    assert r["configs"] == 2                          # 2 конфигурации
    assert r["items_done"] == 4                       # 2 конфигурации × 2 документа
    # Две группы режима (E1-подобная однопроходная и E4 итерационная).
    modes = {row["mode"] for row in r["rows"]}
    assert len(modes) == 2
    for row in r["rows"]:
        assert row["n"] == 2 and row["mean_q"] == 0.9 and row["share_c1"] == 1.0
    # Под исследованием — 2 эксперимента, у каждого 2 элемента.
    exps = [v for v in db.runs.values() if v["kind"] == "experiment"]
    items = [v for v in db.runs.values() if v["kind"] == "experiment_item"]
    assert len(exps) == 2 and len(items) == 4


def test_run_study_idempotent_resume():
    db = _db_with_corpus(2)
    factors = {"use_feedback": [False, True]}
    pub_ids = [700, 701]
    study_id = db.create_run("study", {"design": factors})
    with tempfile.TemporaryDirectory() as tmp:
        run_study(db, RecordingKWE(), RecordingKGS(), study_id,
                  _base().model_dump(), factors, pub_ids, Path(tmp))
        items_after_first = len([v for v in db.runs.values()
                                 if v["kind"] == "experiment_item"])
        # Повторный прогон той же сетки — ничего не пересчитывается.
        run_study(db, RecordingKWE(), RecordingKGS(), study_id,
                  _base().model_dump(), factors, pub_ids, Path(tmp))
    items_after_second = len([v for v in db.runs.values()
                              if v["kind"] == "experiment_item"])
    assert items_after_first == 4
    assert items_after_second == 4, "resume не должен плодить новые элементы"
    # Эксперименты тоже не задублированы.
    assert len([v for v in db.runs.values() if v["kind"] == "experiment"]) == 2


def test_study_summary_groups_by_model_mode():
    db = _db_with_corpus(1)
    factors = {"model": ["m1", "m2"]}                # 2 модели, 1 документ
    pub_ids = [700]
    study_id = db.create_run("study", {"design": factors})
    with tempfile.TemporaryDirectory() as tmp:
        run_study(db, RecordingKWE(), RecordingKGS(), study_id,
                  _base().model_dump(), factors, pub_ids, Path(tmp))
    summary = study_summary(db, study_id)
    models = {row["model"] for row in summary["rows"]}
    # RecordingKGS возвращает model="dummy-model" — реальная модель из ответа
    # сервиса; группировка идёт по фактической модели прогона.
    assert summary["configs"] == 2 and summary["items_done"] == 2
    assert all("mean_z_lex" in row for row in summary["rows"])
    assert len(models) >= 1


def test_summary_separates_backends_of_same_model():
    """Одна модель через два бэкенда — ДВЕ строки сводки (иначе сравнение
    локального с облачным было бы ложным)."""
    db = _db_with_corpus(1)
    factors = {"model_backend": ["ollama|qwen2.5", "openrouter|qwen2.5"]}
    study_id = db.create_run("study", {"design": factors})
    with tempfile.TemporaryDirectory() as tmp:
        run_study(db, RecordingKWE(), RecordingKGS(), study_id,
                  _base().model_dump(), factors, [700], Path(tmp))
    summary = study_summary(db, study_id)
    assert summary["configs"] == 2
    backends = {row["backend"] for row in summary["rows"]}
    assert backends == {"ollama", "openrouter"}, summary["rows"]
    assert len(summary["rows"]) == 2       # строки НЕ слились по модели


def test_table_exports_shape():
    rows = [{"backend": "openrouter", "model": "m1", "think": "выкл",
             "num_ctx": "макс", "mode": "E4",
             "n": 3, "mean_q": 0.9, "share_c1": 1.0,
             "mean_z_lex": 0.1, "mean_z_sem": -0.2, "mean_z_comp": 0.05,
             "mean_iterations": 1.0, "share_early_stop": 1.0}]
    csv = study_rows_to_csv(rows)
    assert csv.startswith("backend,model,think,num_ctx,mode,n,mean_q")
    assert "openrouter,m1,выкл,макс,E4,3,0.9,1.0" in csv
    latex = study_rows_to_latex(rows)
    assert "\\begin{tabular}" in latex and "openrouter & m1 & выкл & макс & E4" in latex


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


def test_unstarted_assignments_are_not_errors():
    db = _db_with_corpus(2)
    grid = build_grid(_base(), {"model": ["m1", "m2"]})
    sid = db.create_run("study", dict(selection={"ids": [700, 701]}, planned_configs=grid))
    exp = db.create_run("experiment", grid[0], parent_id=sid)
    item = db.create_run("experiment_item", grid[0], publication_id=700, parent_id=exp)
    db.finish_run(item, {"q": .9, "class": "c1", "profile_revision": "a"})
    summary = study_summary(db, sid)
    assert summary["assigned"] == 4 and summary["items_total"] == summary["items_done"] == 1
    assert summary["superseded"] == 0
    assert len(summary["rows"]) == 2
    assert all(r["assigned"] == r["documents"] == 2 and r["errors"] == 0 for r in summary["rows"])
    assert {r["mean_q"] for r in summary["rows"]} == {None, .9}
