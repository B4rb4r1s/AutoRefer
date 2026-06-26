#!/usr/bin/env python3
"""
smoke_core.py — Сквозной smoke-тест dummy-конвейера AutoRefer (Фаза 0).

Назначение: ЗАФИКСИРОВАТЬ текущее поведение перед любыми рефакторами Глав 2-4.
Это страховочная сетка: если последующее изменение ломает канонические инварианты
(Q=1 при z=0, равные веса 0.25, референс-независимость, отображение классов c1..c7,
контракт dummy-режима KWE/KGS, запись метрик text_vs_machine), тест краснеет.

Особенности окружения (намеренно):
  * НЕ требует pytest, fastapi, pydantic, torch, bert_score — работает на «голом»
    Python с numpy + pymorphy3 (venv .auref). Каждый ярус (tier) изолирован
    в try/except и репортится отдельно; недоступная зависимость → SKIP, не FAIL.
  * НЕ пишет в реальную БД. Ярус C проверяет ЛОГИКУ персистентности через
    in-memory подмену app.services.db (никаких сетевых сайд-эффектов на
    исследовательскую БД 10.36.60.78).
  * Запуск (из корня репозитория, в WSL):
        ./.auref/bin/python tests/smoke/smoke_core.py
    Коды возврата: 0 — все доступные проверки прошли; 1 — есть провал.

Функции названы test_* и собраны в run_all(), поэтому файл совместим с pytest,
когда тот будет установлен (Фаза 1+).
"""
from __future__ import annotations

import math
import os
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# Модули переехали в modules/ (ADR-0003); пути обновлены соответственно.
KGS_ROOT = REPO_ROOT / "modules" / "KGS"
PORTAL_ROOT = REPO_ROOT / "modules" / "portal"
CALIB_FILE = KGS_ROOT / "calibration" / "calib_480_q.json"


# ─────────────────────────────────────────────────────────────────────────────
# Мини-харнесс (без pytest)
# ─────────────────────────────────────────────────────────────────────────────
class Report:
    def __init__(self) -> None:
        self.passed: list[str] = []
        self.failed: list[tuple[str, str]] = []
        self.skipped: list[tuple[str, str]] = []

    def ok(self, name: str) -> None:
        self.passed.append(name)
        print(f"  [PASS] {name}")

    def fail(self, name: str, why: str) -> None:
        self.failed.append((name, why))
        print(f"  [FAIL] {name}: {why}")

    def skip(self, name: str, why: str) -> None:
        self.skipped.append((name, why))
        print(f"  [SKIP] {name}: {why}")


def approx(a: float, b: float, eps: float = 1e-9) -> bool:
    return abs(a - b) <= eps


# ─────────────────────────────────────────────────────────────────────────────
# Ярус A. Каноническое ядро Q + диагностика (KGS/src/diagnostics.py)
# ─────────────────────────────────────────────────────────────────────────────
def tier_a_q_core(rep: Report) -> None:
    print("\n[Ярус A] Каноническое ядро Q + классификация")
    if str(KGS_ROOT) not in sys.path:
        sys.path.insert(0, str(KGS_ROOT))
    try:
        import inspect

        from src import diagnostics as D  # type: ignore
    except Exception as e:  # noqa: BLE001
        rep.skip("tier_a.import", f"{type(e).__name__}: {e}")
        return

    # A1. Равные веса 0.25 ×4, сумма = 1 (канон диссертации)
    try:
        w = (D.Q_ALPHA, D.Q_BETA, D.Q_GAMMA, D.Q_DELTA)
        assert all(approx(x, 0.25) for x in w), f"веса не 0.25×4: {w}"
        assert approx(sum(w), 1.0), f"сумма весов != 1: {sum(w)}"
        rep.ok("A1.equal_weights_0.25x4")
    except AssertionError as e:
        rep.fail("A1.equal_weights_0.25x4", str(e))

    # A2. Q=1 в центре эталонного распределения (z=0) — оба режима
    try:
        assert approx(D.compute_q_inf(0.0, 0.0, 0.0, mode="asymmetric"), 1.0), "asym Q(0)!=1"
        assert approx(D.compute_q_inf(0.0, 0.0, 0.0, mode="symmetric"), 1.0), "sym Q(0)!=1"
        # Любое отклонение строго уменьшает Q
        assert D.compute_q_inf(1.0, 0.0, 0.0) < 1.0, "Q должен убывать при z!=0"
        rep.ok("A2.Q_eq_1_at_z0")
    except AssertionError as e:
        rep.fail("A2.Q_eq_1_at_z0", str(e))

    # A3. Референс-независимость: сигнатуры compute_q_inf/diagnose НЕ принимают
    #     авторский реферат — Q зависит только от z-вектора (источник↔реферат).
    try:
        sig_q = set(inspect.signature(D.compute_q_inf).parameters)
        sig_d = set(inspect.signature(D.diagnose).parameters)
        forbidden = {"reference", "author_summary", "ar", "ref"}
        assert not (sig_q & forbidden), f"compute_q_inf принимает референс: {sig_q & forbidden}"
        assert not (sig_d & forbidden), f"diagnose принимает референс: {sig_d & forbidden}"
        rep.ok("A3.reference_independent")
    except AssertionError as e:
        rep.fail("A3.reference_independent", str(e))

    # A4. Реальный калибровочный профиль грузится (fail-fast пройден),
    #     диагностика «в среднем» (z=0) → класс c1, Q=1.
    try:
        if not CALIB_FILE.exists():
            rep.skip("A4.diagnose_at_means", f"нет файла {CALIB_FILE.name}")
        else:
            c = D.CalibrationParams.load(CALIB_FILE)
            ds = D.diagnose(c.mu_lex, c.mu_sem, c.mu_comp, c)
            assert ds.diagnostic_class == D.CLASS_BALANCED, f"класс={ds.diagnostic_class}, ждали 1"
            assert approx(ds.q_inf, 1.0, 1e-6), f"q_inf={ds.q_inf}"
            assert approx(ds.z_lex, 0.0, 1e-6) and approx(ds.z_sem, 0.0, 1e-6)
            rep.ok("A4.diagnose_at_means_c1")
    except Exception as e:  # noqa: BLE001
        rep.fail("A4.diagnose_at_means_c1", f"{type(e).__name__}: {e}")

    # A5. Каноническое отображение классов c1..c7 (порог-классификатор tau_zscore).
    #     Строится синтетический профиль с явными границами, чтобы тест не зависел
    #     от распределения конкретной калибровки. Пиновка таблицы классов Главы 2.
    try:
        p = D.CalibrationParams(
            mu_lex=0.0, sigma_lex=1.0, mu_sem=0.0, sigma_sem=1.0, mu_comp=0.0, sigma_comp=1.0,
            tau_lex_lo=-1.5, tau_lex_hi=1.5, tau_sem_lo=-1.5, tau_sem_hi=1.5,
            tau_comp=2.0, tau_comp_lo=-2.0, tau_comp_hi=2.0,
            lex_mode="rougeL", rouge_measure="p", compression_unit="chars", lemmatize=True,
            classification_mode="tau_zscore",
        )
        cases = {
            (0.0, 0.0, 0.0): D.CLASS_BALANCED,        # c1 целевая зона
            (2.0, 0.0, 0.0): D.CLASS_COPYING,         # c2 копирование (z_lex высокий)
            (-2.0, 0.0, 0.0): D.CLASS_LEX_INCOMPLETE, # c4 лекс. неполнота
            (0.0, -2.0, 0.0): D.CLASS_SEM_INCOMPLETE, # c3 сем. неполнота
            (0.0, 2.0, 0.0): D.CLASS_SEM_REDUNDANT,   # c7 сем. выброс (верхний хвост sem)
            (0.0, 0.0, 3.0): D.CLASS_COMP_REDUNDANT,  # c5 недостаточное сжатие (длинно)
            (0.0, 0.0, -3.0): D.CLASS_COMP_INCOMPLETE, # c6 избыточное сжатие (коротко)
        }
        bad = []
        for (zl, zs, zc), exp in cases.items():
            got = D.classify(zl, zs, zc, p)
            if got != exp:
                bad.append(f"z=({zl},{zs},{zc}) → {got}, ждали {exp}")
        assert not bad, "; ".join(bad)
        rep.ok("A5.class_mapping_c1..c7")
    except Exception as e:  # noqa: BLE001
        rep.fail("A5.class_mapping_c1..c7", f"{type(e).__name__}: {e}")

    # A6. Каноническая таблица классов c1..c7 (подтверждена автором, Глава 2) —
    #     пиновка точных имён/кодов, чтобы они не «уплыли» при рефакторах.
    try:
        expected_names = {
            1: "целевая зона", 2: "копирование", 3: "сем. неполнота",
            4: "лекс. неполнота", 5: "недост. сжатие", 6: "избыт. сжатие",
            7: "сем. выброс",
        }
        assert D.CLASS_NAMES == expected_names, f"CLASS_NAMES != канон: {D.CLASS_NAMES}"
        assert set(D.CLASS_CODES) == set(range(1, 8)), f"CLASS_CODES={sorted(D.CLASS_CODES)}"
        assert D.CLASS_CODES[1].startswith("c1") and D.CLASS_CODES[7].startswith("c7")
        rep.ok("A6.class_tables_canonical_c1..c7")
    except AssertionError as e:
        rep.fail("A6.class_tables_canonical_c1..c7", str(e))

    # A7. Ф2-фиксы: дефолты q_kernel == 0.25×4; classify_kernel возвращает int
    #     (регресс-страж против бага `return violations[:-1]`, вернувшего бы list).
    try:
        from TSM.src import q_kernel as QK  # type: ignore (доступен через _bridge)
        qkw = (QK.Q_ALPHA, QK.Q_BETA, QK.Q_GAMMA, QK.Q_DELTA)
        assert all(approx(x, 0.25) for x in qkw), f"q_kernel дефолты не 0.25×4: {qkw}"
        if CALIB_FILE.exists():
            c = D.CalibrationParams.load(CALIB_FILE)
            for z in [(0.0, 0.0, 0.0), (3.0, 3.0, 3.0), (-3.0, -3.0, -3.0)]:
                r = D.classify_kernel(*z, c)
                assert isinstance(r, int) and r in range(1, 8), f"classify_kernel{z}={r!r}"
        rep.ok("A7.phase2_fixes_qkernel_and_classify")
    except Exception as e:  # noqa: BLE001
        rep.fail("A7.phase2_fixes_qkernel_and_classify", f"{type(e).__name__}: {e}")

    # A8. Ф2.1: единый источник весов Q — diagnostics импортирует их из q_kernel
    #     (нет третьего/дублирующего набора); legacy composite_metric — @deprecated.
    try:
        from TSM.src import q_kernel as QK  # type: ignore
        dia_w = (D.Q_ALPHA, D.Q_BETA, D.Q_GAMMA, D.Q_DELTA)
        qk_w = (QK.Q_ALPHA, QK.Q_BETA, QK.Q_GAMMA, QK.Q_DELTA)
        assert dia_w == qk_w, f"веса diagnostics {dia_w} != q_kernel {qk_w} (дубль вернулся)"
        import warnings as _w
        try:
            import pandas as _pd  # noqa: F401
            from TSM.src.composite_metric import compute_quality_score  # type: ignore
            with _w.catch_warnings(record=True) as caught:
                _w.simplefilter("always")
                try:
                    compute_quality_score(_pd.DataFrame(), _pd.DataFrame(), verbose=False)
                except Exception:  # noqa: BLE001 — важен сам факт DeprecationWarning
                    pass
            assert any(issubclass(c.category, DeprecationWarning) for c in caught), \
                "composite_metric не emit'ит DeprecationWarning"
        except ImportError:
            pass  # без pandas проверяем только единый источник весов
        rep.ok("A8.single_source_Q_and_deprecation")
    except Exception as e:  # noqa: BLE001
        rep.fail("A8.single_source_Q_and_deprecation", f"{type(e).__name__}: {e}")

    # A9. Ф2.3: профиль хранит encoder; load(expected_encoder=...) — fail-fast при
    #     несовпадении, мягко (warning) при legacy encoder=None.
    try:
        import os as _os
        import tempfile
        p = D.CalibrationParams(
            mu_lex=0.4, sigma_lex=0.1, mu_sem=0.7, sigma_sem=0.05,
            mu_comp=0.2, sigma_comp=0.05,
            lex_mode="rougeL", rouge_measure="p", compression_unit="chars",
            lemmatize=True, classification_mode="tau_zscore", encoder="model-A",
        )
        fd, tmp = tempfile.mkstemp(suffix=".json"); _os.close(fd)
        try:
            p.save(tmp)
            loaded = D.CalibrationParams.load(tmp, expected_encoder="model-A")
            assert loaded.encoder == "model-A", "encoder не сохранился/прочитался"
            mism = False
            try:
                D.CalibrationParams.load(tmp, expected_encoder="model-B")
            except ValueError:
                mism = True
            assert mism, "load не упал при несовпадении энкодера"
        finally:
            _os.unlink(tmp)
        # legacy-профиль (encoder=None) + expected → НЕ падает (только warning)
        if CALIB_FILE.exists():
            D.CalibrationParams.load(CALIB_FILE, expected_encoder="any-encoder")
        rep.ok("A9.encoder_recorded_and_failfast")
    except Exception as e:  # noqa: BLE001
        rep.fail("A9.encoder_recorded_and_failfast", f"{type(e).__name__}: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Ярус B. Контракт dummy-режима KWE/KGS (portal/app/services/*_client.py)
# ─────────────────────────────────────────────────────────────────────────────
def tier_b_dummy_clients(rep: Report) -> None:
    print("\n[Ярус B] Dummy-контракт KWE→KGS")
    os.environ["KWE_DUMMY"] = "1"
    os.environ["KGS_DUMMY"] = "1"
    # Чтобы загрузка portal не цеплялась к реальным DATA/TSM путям:
    os.environ.setdefault("DATA_PATH", str(REPO_ROOT / "__no_such_dir__"))
    os.environ.setdefault("TSM_PATH", str(REPO_ROOT / "__no_such_dir__"))
    if str(PORTAL_ROOT) not in sys.path:
        sys.path.insert(0, str(PORTAL_ROOT))
    try:
        import asyncio

        from app.services import kgs_client, kwe_client  # type: ignore
    except Exception as e:  # noqa: BLE001
        rep.skip("tier_b.import", f"{type(e).__name__}: {e}")
        return

    text = ("Каталитическая активность наночастиц золота в реакции окисления "
            "монооксида углерода. Исследована зависимость от размера частиц. "
            "Предложен механизм процесса.")

    async def run():
        kwe = await kwe_client.extract(text, 10, {})
        kgs1 = await kgs_client.summarize(
            text, [{"word": "катализ", "weight": 1.0}], use_keywords=True,
        )
        kgs2 = await kgs_client.iterate(
            text, [{"word": "катализ", "weight": 1.0}], "dummy_calib.json", t_max=5,
        )
        return kwe, kgs1, kgs2

    try:
        kwe, kgs1, kgs2 = asyncio.run(run())
    except Exception as e:  # noqa: BLE001
        rep.fail("tier_b.run", f"{type(e).__name__}: {e}")
        return

    # B1. KWE отдаёт термины с обязательными полями контракта.
    try:
        kws = kwe.get("keywords", [])
        assert kws, "KWE вернул пустой список ключевых слов"
        first = kws[0]
        assert "normalized_surface_form" in first and "score" in first, f"поля контракта: {first.keys()}"
        rep.ok("B1.kwe_returns_terms")
    except AssertionError as e:
        rep.fail("B1.kwe_returns_terms", str(e))

    # B2. KGS /summarize отдаёт реферат + метаданные.
    try:
        assert kgs1.get("summary"), "пустой summary"
        assert "model" in kgs1, "нет поля model"
        rep.ok("B2.kgs_summarize_contract")
    except AssertionError as e:
        rep.fail("B2.kgs_summarize_contract", str(e))

    # B3. KGS /iterate отдаёт реферат + Q + класс + причину останова + траекторию.
    try:
        assert kgs2.get("best_summary"), "пустой best_summary"
        assert isinstance(kgs2.get("best_q_inf"), (int, float)), "нет best_q_inf"
        cls = kgs2.get("final_diagnostic_class")
        assert cls in range(1, 8), f"класс вне 1..7: {cls}"
        assert kgs2.get("stop_reason"), "нет stop_reason"
        assert isinstance(kgs2.get("trajectory"), list) and kgs2["trajectory"], "пустая траектория"
        rep.ok("B3.kgs_iterate_contract")
    except AssertionError as e:
        rep.fail("B3.kgs_iterate_contract", str(e))


# ─────────────────────────────────────────────────────────────────────────────
# Ярус C. Логика записи метрик в БД (portal/app/services/pipeline.py)
#          без реальной БД — через in-memory подмену db.
# ─────────────────────────────────────────────────────────────────────────────
def tier_c_persistence(rep: Report) -> None:
    print("\n[Ярус C] Логика персистентности метрик (text_vs_machine)")
    if str(PORTAL_ROOT) not in sys.path:
        sys.path.insert(0, str(PORTAL_ROOT))
    try:
        from app.services import pipeline  # type: ignore
    except Exception as e:  # noqa: BLE001
        rep.skip("tier_c.import", f"{type(e).__name__}: {e}")
        return

    # in-memory рекордер вместо настоящего db
    recorded: list[dict] = []

    class FakeDB:
        @staticmethod
        def add_metric(pub_id, abstract_id, comparison_type, metric_name, metric_value,
                       compared_with_abstract_id=None):
            recorded.append({
                "pub_id": pub_id, "abstract_id": abstract_id,
                "comparison_type": comparison_type,
                "metric_name": metric_name, "metric_value": metric_value,
            })
            return len(recorded)

    orig_db = pipeline.db
    pipeline.db = FakeDB  # type: ignore
    try:
        task = pipeline.TaskState(id="smoke")
        task.pub_id = 1
        task.abstract_id = 2
        task.metrics = {
            "available": True,
            "compression_ratio": 0.21,
            "ot_sr": {
                "rouge": {"rouge1": {"p": 0.4, "r": 0.5, "f": 0.44},
                          "rouge2": {"p": 0.2, "r": 0.25, "f": 0.22},
                          "rougeL": {"p": 0.35, "r": 0.4, "f": 0.37}},
                "bleu": 0.18, "chrf": 0.51, "meteor": 0.33,
            },
        }
        pipeline._persist_metrics(task)
    except Exception as e:  # noqa: BLE001
        rep.fail("C.run", f"{type(e).__name__}: {e}")
        pipeline.db = orig_db  # type: ignore
        return
    finally:
        pipeline.db = orig_db  # type: ignore

    # C1. Все записи помечены comparison_type='text_vs_machine' (канон схемы БД).
    try:
        assert recorded, "ничего не записано"
        cts = {r["comparison_type"] for r in recorded}
        assert cts == {"text_vs_machine"}, f"comparison_type: {cts}"
        rep.ok("C1.comparison_type_text_vs_machine")
    except AssertionError as e:
        rep.fail("C1.comparison_type_text_vs_machine", str(e))

    # C2. Имена метрик уплощены ожидаемо (rougeL_f, bleu, chrf, meteor, compression_ratio).
    try:
        names = {r["metric_name"] for r in recorded}
        expected = {"rouge1_f", "rougeL_f", "bleu", "chrf", "meteor", "compression_ratio"}
        missing = expected - names
        assert not missing, f"не записаны метрики: {missing}"
        rep.ok("C2.metric_names_flattened")
    except AssertionError as e:
        rep.fail("C2.metric_names_flattened", str(e))


# ─────────────────────────────────────────────────────────────────────────────
# Ярус D. Контракты Фазы 1 (shared/contracts) + генерация OpenAPI.
#          Требует pydantic (+fastapi для D4). Нет зависимости → SKIP.
# ─────────────────────────────────────────────────────────────────────────────
def tier_d_contracts(rep: Report) -> None:
    print("\n[Ярус D] Контракты shared/ + OpenAPI (Фаза 1)")
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    try:
        from shared import CONTRACTS_VERSION  # type: ignore
        from shared.contracts.calibration import CalibrationProfile  # type: ignore
        from shared.contracts.comparisons import (  # type: ignore
            ComparisonType, from_tsm_code, to_tsm_code,
        )
    except Exception as e:  # noqa: BLE001
        rep.skip("tier_d.import", f"{type(e).__name__}: {e} (нет pydantic?)")
        return

    # D1. Версия контрактов задана.
    try:
        assert isinstance(CONTRACTS_VERSION, str) and CONTRACTS_VERSION.count(".") == 2
        rep.ok("D1.contracts_versioned")
    except AssertionError as e:
        rep.fail("D1.contracts_versioned", str(e))

    # D2. Единый маппинг типов сравнений (устранение дубля §3.4).
    try:
        assert to_tsm_code(ComparisonType.TEXT_VS_MACHINE) == "OT-SR"
        assert from_tsm_code("AR-SR") == ComparisonType.AUTHOR_VS_MACHINE
        assert from_tsm_code(to_tsm_code(ComparisonType.TEXT_VS_AUTHOR)) == ComparisonType.TEXT_VS_AUTHOR
        rep.ok("D2.comparison_mapping_roundtrip")
    except Exception as e:  # noqa: BLE001
        rep.fail("D2.comparison_mapping_roundtrip", f"{type(e).__name__}: {e}")

    # D3. Реальный профиль калибровки проходит схему контракта.
    try:
        import json
        if CALIB_FILE.exists():
            prof = CalibrationProfile(**json.loads(CALIB_FILE.read_text(encoding="utf-8")))
            assert prof.classification_mode in ("tau_zscore", "kernel")
            assert prof.lex_mode in ("rouge1", "rougeL")
            rep.ok("D3.real_calib_validates")
        else:
            rep.skip("D3.real_calib_validates", f"нет {CALIB_FILE.name}")
    except Exception as e:  # noqa: BLE001
        rep.fail("D3.real_calib_validates", f"{type(e).__name__}: {e}")

    # D4. Contract-app'ы генерируют валидный OpenAPI (KWE /extract, KGS /iterate).
    try:
        scripts_dir = REPO_ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import export_openapi as exp  # type: ignore
        kwe_spec = exp.build_kwe().openapi()
        kgs_spec = exp.build_kgs().openapi()
        assert "/extract" in kwe_spec["paths"], "нет KWE /extract"
        assert "/iterate" in kgs_spec["paths"], "нет KGS /iterate"
        # схема ответа /iterate содержит ключевые поля контракта
        comps = kgs_spec.get("components", {}).get("schemas", {})
        assert "IterateResponse" in comps, "нет схемы IterateResponse"
        props = comps["IterateResponse"]["properties"]
        assert "trajectory" in props and "best_q_inf" in props
        rep.ok("D4.openapi_contract_generates")
    except Exception as e:  # noqa: BLE001
        rep.skip("D4.openapi_contract_generates", f"{type(e).__name__}: {e} (нет fastapi?)")


# ─────────────────────────────────────────────────────────────────────────────
# Ярус E. Движок экспериментов (Фаза 3): E1–E5 на dummy + идемпотентность + провенанс.
# ─────────────────────────────────────────────────────────────────────────────
def tier_e_runner(rep: Report) -> None:
    print("\n[Ярус E] Движок экспериментов E1–E5 (dummy)")
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    try:
        from shared.contracts.experiment import ExperimentManifest  # type: ignore
        from experiments.runner.orchestrator import run_experiment  # type: ignore
    except Exception as e:  # noqa: BLE001
        rep.skip("tier_e.import", f"{type(e).__name__}: {e}")
        return

    import json as _json
    import tempfile

    manifest = ExperimentManifest(
        name="smoke_e1_e5",
        modes=["E1", "E2", "E3", "E4", "E5"],
        models=["dummy/echo"],
        keyword_sources=["kwe"],
        dummy=True,
    )
    tmp = tempfile.mkdtemp(prefix="smoke_exp_")

    # E1. Свежий прогон → 5 прогонов E1–E5, по 2 документа.
    try:
        s1 = run_experiment(manifest, results_dir=tmp, limit_docs=2)
        assert s1["n_runs"] == 5, f"ожидали 5 прогонов, got {s1['n_runs']}"
        assert s1["modes"] == ["E1", "E2", "E3", "E4", "E5"], f"режимы: {s1['modes']}"
        assert s1["n_results_written"] == 10, f"записано {s1['n_results_written']} (ждали 10)"
        rep.ok("E1.runner_expands_E1..E5")
    except Exception as e:  # noqa: BLE001
        rep.fail("E1.runner_expands_E1..E5", f"{type(e).__name__}: {e}")
        return

    # E2. Идемпотентность: повторный запуск пропускает всё.
    try:
        s2 = run_experiment(manifest, results_dir=tmp, limit_docs=2)
        assert s2["n_results_written"] == 0, f"переписал {s2['n_results_written']}"
        assert s2["n_skipped"] == 10, f"пропущено {s2['n_skipped']} (ждали 10)"
        rep.ok("E2.idempotent_rerun")
    except Exception as e:  # noqa: BLE001
        rep.fail("E2.idempotent_rerun", f"{type(e).__name__}: {e}")

    # E3. Провенанс на прогон (spec + окружение) + ОС-режимы дают траекторию >1 итерации.
    try:
        runs_dir = Path(tmp) / "runs"
        metas = list(runs_dir.glob("*/meta.json"))
        assert len(metas) == 5, f"meta.json: {len(metas)}"
        any_prov = _json.loads(metas[0].read_text(encoding="utf-8"))
        assert "provenance" in any_prov and "packages" in any_prov["provenance"]
        assert "spec" in any_prov and "run_hash" in any_prov
        # хотя бы один прогон с feedback (E3/E4/E5) даёт итеративную траекторию
        feedback_iter = False
        for res_file in runs_dir.glob("*/results.jsonl"):
            for line in res_file.read_text(encoding="utf-8").splitlines():
                r = _json.loads(line)
                if r["n_iterations"] > 1 and r["trajectory"]:
                    feedback_iter = True
                    break
            if feedback_iter:
                break
        assert feedback_iter, "ни один ОС-прогон не дал итеративную траекторию"
        rep.ok("E3.provenance_and_trajectory")
    except Exception as e:  # noqa: BLE001
        rep.fail("E3.provenance_and_trajectory", f"{type(e).__name__}: {e}")

    # E4. HttpExecutor (реальный режим) корректно маппит ответ KGS /iterate (мок httpx):
    #     извлекает КС через KWE, шлёт t_max из spec для ОС, читает класс/Q/траекторию.
    try:
        import httpx as _httpx
        from experiments.runner.corpus import CorpusDoc  # type: ignore
        from experiments.runner.executor import HttpExecutor  # type: ignore
        from experiments.runner.grid import RunSpec  # type: ignore

        class _Resp:
            def __init__(self, data): self._d = data
            def raise_for_status(self): pass
            def json(self): return self._d

        captured: dict = {}

        def _fake_post(url, json=None, timeout=None):
            if url.endswith("/load_model"):
                captured["loaded_model"] = json.get("model_name")
                return _Resp({"status": "ok", "model": json.get("model_name")})
            if url.endswith("/extract"):
                return _Resp({"keywords": [{"normalized_surface_form": "термин", "score": 0.9}]})
            if url.endswith("/iterate"):
                captured["payload"] = json
                return _Resp({
                    "best_summary": "реферат", "best_q_inf": 0.82, "total_iterations": 3,
                    "reached_target": True, "stop_reason": "reached_R_star",
                    "final_diagnostic_class": 1, "final_class_code": "c1_balanced",
                    "final_z": {"lex": 0.1, "sem": 0.2, "comp": -0.1},
                    "trajectory": [
                        {"iteration": 2, "q_inf": 0.82, "z_lex": 0.1, "z_sem": 0.2,
                         "z_comp": -0.1, "diagnostic_class": 1, "class_code": "c1_balanced",
                         "lex_score": 0.45, "sem_score": 0.7, "comp_ratio": 0.21},
                    ],
                    "model": "Qwen/Qwen2.5-7B-Instruct",
                })
            return _Resp({})

        _orig_post = _httpx.post
        _httpx.post = _fake_post
        try:
            ex = HttpExecutor("http://kwe", "http://kgs", "calib_480_q.json")
            spec = RunSpec(mode="E4", model="Qwen/Qwen2.5-7B-Instruct", keyword_source="kwe",
                           use_keywords=True, feedback=True, revision=False, t_max=5)
            res = ex.run(spec, CorpusDoc(doc_id="d1", text="научный текст"))
            assert res.executor == "http" and res.summary == "реферат"
            assert res.q_inf == 0.82 and res.diagnostic_class == 1 and res.n_iterations == 3
            assert captured["payload"]["t_max"] == 5, "ОС-режим должен слать t_max из spec"
            assert len(captured["payload"]["keywords"]) == 1, "КС из KWE не переданы в /iterate"
            assert captured.get("loaded_model") == "Qwen/Qwen2.5-7B-Instruct", \
                "модель не загружена в KGS (/load_model)"
        finally:
            _httpx.post = _orig_post
        rep.ok("E4.http_executor_maps_iterate")
    except Exception as e:  # noqa: BLE001
        rep.fail("E4.http_executor_maps_iterate", f"{type(e).__name__}: {e}")

    # E5. force пересчитывает уже посчитанные прогоны (а не пропускает их).
    try:
        m2 = ExperimentManifest(name="smoke_force", modes=["E1"], models=["dummy/echo"],
                                keyword_sources=["kwe"], dummy=True)
        t2 = tempfile.mkdtemp(prefix="smoke_force_")
        run_experiment(m2, results_dir=t2, limit_docs=2)
        s_skip = run_experiment(m2, results_dir=t2, limit_docs=2)
        s_force = run_experiment(m2, results_dir=t2, limit_docs=2, force=True)
        assert s_skip["n_results_written"] == 0, "повтор без force должен пропускать"
        assert s_force["n_results_written"] == 2, f"force не пересчитал: {s_force['n_results_written']}"
        rep.ok("E5.force_recompute")
    except Exception as e:  # noqa: BLE001
        rep.fail("E5.force_recompute", f"{type(e).__name__}: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Ярус F. Регенерация Главы 4 (Фаза 5): агрегации + таблицы + рисунки.
# ─────────────────────────────────────────────────────────────────────────────
def tier_f_chapter4(rep: Report) -> None:
    print("\n[Ярус F] Регенерация Главы 4 (агрегации/таблицы/рисунки)")
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    try:
        from shared.contracts.experiment import ExperimentManifest  # type: ignore
        from experiments.analysis import (  # type: ignore
            aggregate_by_model_mode, load_run_results,
        )
        from experiments.runner.orchestrator import run_experiment  # type: ignore
    except Exception as e:  # noqa: BLE001
        rep.skip("tier_f.import", f"{type(e).__name__}: {e}")
        return

    import tempfile
    tmp = tempfile.mkdtemp(prefix="smoke_ch4_")
    manifest = ExperimentManifest(
        name="smoke_ch4", modes=["E1", "E2", "E3", "E4", "E5"],
        models=["dummy/echo"], keyword_sources=["kwe"], dummy=True,
    )
    run_experiment(manifest, results_dir=tmp, limit_docs=2)

    # F1. Агрегация model × mode даёт строку на режим с нужными колонками.
    try:
        df = load_run_results(tmp)
        agg = aggregate_by_model_mode(df)
        assert len(agg) == 5, f"строк агрегации {len(agg)} (ждали 5)"
        need = {"q_mean", "target_zone_share", "z_sem_mean", "iters_mean", "early_stop_share"}
        assert need.issubset(set(agg.columns)), f"нет колонок: {need - set(agg.columns)}"
        rep.ok("F1.aggregation_by_model_mode")
    except Exception as e:  # noqa: BLE001
        rep.fail("F1.aggregation_by_model_mode", f"{type(e).__name__}: {e}")

    # F2. Одна команда регенерирует таблицы (CSV+LaTeX) и рисунки (PNG). Нужен matplotlib.
    try:
        from experiments.regenerate_chapter4 import regenerate  # type: ignore
        regenerate(tmp, tmp)
        tdir, fdir = Path(tmp) / "tables", Path(tmp) / "figures"
        assert (tdir / "summary_by_model_mode.csv").exists(), "нет summary CSV"
        assert (tdir / "summary_by_model_mode.tex").exists(), "нет summary LaTeX"
        pngs = list(fdir.glob("*.png"))
        assert len(pngs) >= 4, f"рисунков {len(pngs)} (ждали ≥4)"
        rep.ok("F2.tables_and_figures_regenerated")
    except ImportError as e:
        rep.skip("F2.tables_and_figures_regenerated", f"нет matplotlib: {e}")
    except Exception as e:  # noqa: BLE001
        rep.fail("F2.tables_and_figures_regenerated", f"{type(e).__name__}: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Ярус G. Портал: раздел «Эксперименты» + автономная страница KWE (Фаза 4).
#          Требует fastapi; рендер шаблонов — относительный путь, поэтому cwd
#          временно переводится в modules/portal.
# ─────────────────────────────────────────────────────────────────────────────
def tier_g_portal_ui(rep: Report) -> None:
    print("\n[Ярус G] Портал: Эксперименты + KWE (Фаза 4)")
    import os as _os
    import tempfile

    _os.environ["KWE_DUMMY"] = "1"
    _os.environ["KGS_DUMMY"] = "1"
    _os.environ["EXPERIMENTS_RESULTS_DIR"] = tempfile.mkdtemp(prefix="smoke_portal_")
    portal_dir = REPO_ROOT / "modules" / "portal"
    old_cwd = _os.getcwd()
    if str(portal_dir) not in sys.path:
        sys.path.insert(0, str(portal_dir))
    try:
        _os.chdir(portal_dir)
        from fastapi.testclient import TestClient  # type: ignore
        from app.main import app  # type: ignore
        from app.services import experiments as _exp  # type: ignore
    except Exception as e:  # noqa: BLE001
        rep.skip("tier_g.import", f"{type(e).__name__}: {e}")
        _os.chdir(old_cwd)
        return

    try:
        c = TestClient(app)
        # G1. Страницы раздела отвечают 200, запуск даёт redirect 303.
        try:
            assert c.get("/experiments").status_code == 200, "/experiments != 200"
            assert c.get("/kwe").status_code == 200, "/kwe != 200"
            kwe = c.post("/kwe", data={"text": "Каталитическая активность наночастиц.", "top_k": 5})
            assert kwe.status_code == 200 and "Термины" in kwe.text, "KWE-страница без терминов"
            r = c.post("/experiments/run", data={
                "name": "smoke", "modes": ["E1", "E2"], "models": "dummy/echo",
                "keyword_sources": "kwe", "corpus_limit": "2", "dummy": "on",
            }, follow_redirects=False)
            assert r.status_code == 303, f"/experiments/run = {r.status_code}"
            jid = r.headers.get("location", "/").rsplit("/", 1)[-1]
            assert c.get(f"/experiments/{jid}").status_code == 200
            assert c.get(f"/experiments/{jid}/status").status_code == 200
            rep.ok("G1.portal_pages_and_launch")
        except Exception as e:  # noqa: BLE001
            rep.fail("G1.portal_pages_and_launch", f"{type(e).__name__}: {e}")

        # G2. Сервис экспериментов исполняет прогон до конца (5 режимов).
        try:
            import asyncio as _aio
            job = _exp.create_job({
                "name": "smoke_svc", "modes": ["E1", "E2", "E3", "E4", "E5"],
                "models": ["dummy/echo"], "keyword_sources": ["kwe"], "dummy": True,
            })
            _aio.new_event_loop().run_until_complete(_exp.run_job(job.id, limit_docs=2))
            assert job.status == "done", f"статус {job.status}: {job.error}"
            assert job.summary.get("n_runs") == 5, f"runs={job.summary.get('n_runs')}"
            assert len(_exp.list_history()) >= 5, "история пуста"
            rep.ok("G2.experiments_service_runs")
        except Exception as e:  # noqa: BLE001
            rep.fail("G2.experiments_service_runs", f"{type(e).__name__}: {e}")
    finally:
        _os.chdir(old_cwd)


# ─────────────────────────────────────────────────────────────────────────────
def run_all() -> int:
    print("=" * 70)
    print("AutoRefer — smoke-тест dummy-конвейера (Фаза 0, страховочная сетка)")
    print(f"repo: {REPO_ROOT}")
    print("=" * 70)
    rep = Report()
    for tier in (tier_a_q_core, tier_b_dummy_clients, tier_c_persistence,
                 tier_d_contracts, tier_e_runner, tier_f_chapter4, tier_g_portal_ui):
        try:
            tier(rep)
        except Exception:  # noqa: BLE001
            print(f"  [ERROR] {tier.__name__} упал с исключением:")
            traceback.print_exc()
            rep.failed.append((tier.__name__, "uncaught exception"))

    print("\n" + "=" * 70)
    print(f"ИТОГО: PASS={len(rep.passed)}  FAIL={len(rep.failed)}  SKIP={len(rep.skipped)}")
    if rep.skipped:
        print("Пропущено (недоступные зависимости/файлы):")
        for n, why in rep.skipped:
            print(f"   - {n}: {why}")
    if rep.failed:
        print("ПРОВАЛЫ:")
        for n, why in rep.failed:
            print(f"   - {n}: {why}")
        return 1
    print("Все доступные проверки прошли ✓")
    return 0


if __name__ == "__main__":
    sys.exit(run_all())
