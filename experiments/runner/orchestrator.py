"""Оркестратор: раскрытие манифеста → исполнение прогонов с провенансом.

Свойства (Фаза 3):
  * идемпотентность — повторный запуск пропускает уже посчитанные (run_hash, doc_id);
  * возобновляемость — после прерывания продолжает с недостающих документов;
  * провенанс — на каждый прогон пишется meta.json (разрешённый spec + окружение).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from shared.contracts.experiment import ExperimentManifest

from experiments.runner.corpus import load_corpus
from experiments.runner.executor import DummyExecutor, HttpExecutor
from experiments.runner.grid import expand_manifest
from experiments.runner.provenance import env_snapshot
from experiments.runner.store import FileStore

REPO_ROOT = Path(__file__).resolve().parents[2]


def _default_executor(manifest: ExperimentManifest) -> Any:
    """Выбор исполнителя по манифесту: dummy → синтетика; иначе → реальные KWE/KGS."""
    if manifest.dummy:
        return DummyExecutor()
    return HttpExecutor(
        kwe_url=os.getenv("KWE_URL", "http://kwe:8008"),
        kgs_url=os.getenv("KGS_URL", "http://kgs:8010"),
        calibration_name=manifest.calibration_profile_id,
    )


def run_experiment(
    manifest: ExperimentManifest,
    results_dir: str | Path,
    executor: Any | None = None,
    limit_docs: int | None = None,
    progress_cb: Any | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Исполняет все прогоны манифеста. Возвращает сводку.

    executor: если None — выбирается по manifest.dummy (DummyExecutor либо
    HttpExecutor с реальными вызовами KWE/KGS по KWE_URL/KGS_URL).
    force: если True — уже посчитанные прогоны пересчитываются (results.jsonl
    очищается перед запуском), а не пропускаются.
    progress_cb (опц.): progress_cb(done:int, total:int, run_summary:dict).
    """
    executor = executor or _default_executor(manifest)
    store = FileStore(results_dir)
    # Группируем прогоны по модели: реальный исполнитель грузит модель в KGS один
    # раз на модель (а не на каждый прогон) — порядок (model, mode) это обеспечивает.
    specs = sorted(expand_manifest(manifest), key=lambda s: (s.model, s.mode))

    corpus = load_corpus(
        dummy=manifest.dummy, limit=limit_docs,
        corpus_tag=manifest.corpus_tag, subset=manifest.corpus_subset,
    )

    env = env_snapshot(REPO_ROOT)
    n_written = 0
    n_skipped = 0
    run_summaries: list[dict[str, Any]] = []

    for spec in specs:
        rh = spec.run_hash
        store.write_meta(rh, {
            "run_hash": rh,
            "spec": spec.identity(),
            "manifest_name": manifest.name,
            "executor": executor.name,
            "provenance": env,
        })
        if force:
            store.clear_run(rh)
            existing: set[str] = set()
        else:
            existing = store.existing_doc_ids(rh)
        written_here = 0
        for doc in corpus:
            if doc.doc_id in existing:
                n_skipped += 1
                continue
            result = executor.run(spec, doc)
            store.append_result(rh, result.to_dict())
            n_written += 1
            written_here += 1
        rs = {
            "run_hash": rh, "mode": spec.mode, "model": spec.model,
            "keyword_source": spec.keyword_source,
            "docs_total": len(corpus), "docs_written": written_here,
        }
        run_summaries.append(rs)
        if progress_cb is not None:
            try:
                progress_cb(len(run_summaries), len(specs), rs)
            except Exception:  # noqa: BLE001 — мониторинг не должен ронять прогон
                pass

    return {
        "manifest": manifest.name,
        "n_runs": len(specs),
        "n_docs": len(corpus),
        "n_results_written": n_written,
        "n_skipped": n_skipped,
        "modes": sorted({s.mode for s in specs}),
        "runs": run_summaries,
        "results_dir": str(Path(results_dir)),
    }
