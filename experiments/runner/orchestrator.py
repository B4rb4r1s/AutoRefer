"""Оркестратор: раскрытие манифеста → исполнение прогонов с провенансом.

Свойства (Фаза 3):
  * идемпотентность — повторный запуск пропускает уже посчитанные (run_hash, doc_id);
  * возобновляемость — после прерывания продолжает с недостающих документов;
  * провенанс — на каждый прогон пишется meta.json (разрешённый spec + окружение).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from shared.contracts.experiment import ExperimentManifest

from experiments.runner.corpus import load_corpus
from experiments.runner.executor import DummyExecutor
from experiments.runner.grid import expand_manifest
from experiments.runner.provenance import env_snapshot
from experiments.runner.store import FileStore

REPO_ROOT = Path(__file__).resolve().parents[2]


def run_experiment(
    manifest: ExperimentManifest,
    results_dir: str | Path,
    executor: Any | None = None,
    limit_docs: int | None = None,
) -> dict[str, Any]:
    """Исполняет все прогоны манифеста. Возвращает сводку."""
    executor = executor or DummyExecutor()
    store = FileStore(results_dir)
    specs = expand_manifest(manifest)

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
        run_summaries.append({
            "run_hash": rh, "mode": spec.mode, "model": spec.model,
            "keyword_source": spec.keyword_source,
            "docs_total": len(corpus), "docs_written": written_here,
        })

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
