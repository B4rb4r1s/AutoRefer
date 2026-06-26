"""Сервис раздела «Эксперименты» портала (Фаза 4).

Запускает факторный раннер (experiments.runner) в фоне, отслеживает прогресс,
читает историю прогонов из файлового хранилища результатов.

Раннер и контракты лежат в корне репозитория (experiments/, shared/). Локально
они доступны через добавление корня в sys.path. В контейнере портала их нужно
смонтировать (см. docker-compose: тома ./experiments, ./shared, ./results) —
делается на docker-шаге; до тех пор раздел работает локально/в dev.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _find_repo_root() -> Path:
    """Ищет корень, где лежат пакеты shared/ и experiments/ — устойчиво к обеим
    раскладкам (локальная modules/portal/... vs контейнерная /app/...).
    """
    env = os.getenv("EXPERIMENTS_REPO_ROOT")
    if env and (Path(env) / "shared" / "contracts").exists():
        return Path(env)
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / "shared" / "contracts" / "experiment.py").exists() \
                and (p / "experiments" / "runner").exists():
            return p
    return here.parents[4]  # fallback на локальную раскладку


_REPO_ROOT = _find_repo_root()
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

RESULTS_DIR = Path(os.getenv("EXPERIMENTS_RESULTS_DIR", str(_REPO_ROOT / "results")))

_RUNNER_OK = True
_RUNNER_ERR = ""
try:
    from shared.contracts.experiment import ExperimentManifest, ExperimentMode  # type: ignore
    from experiments.runner.orchestrator import run_experiment  # type: ignore
except Exception as e:  # noqa: BLE001
    _RUNNER_OK = False
    _RUNNER_ERR = f"{type(e).__name__}: {e}"
    logger.warning("Движок экспериментов недоступен: %s", _RUNNER_ERR)


def runner_available() -> tuple[bool, str]:
    return _RUNNER_OK, _RUNNER_ERR


@dataclass
class ExperimentJob:
    id: str
    manifest_name: str
    status: str = "pending"        # pending | running | done | error
    total_runs: int = 0
    done_runs: int = 0
    n_written: int = 0
    n_skipped: int = 0
    modes: list[str] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    error: str | None = None
    results_dir: str = ""
    summary: dict[str, Any] = field(default_factory=dict)
    manifest: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def progress_pct(self) -> int:
        if not self.total_runs:
            return 0
        return int(100 * self.done_runs / self.total_runs)


JOBS: dict[str, ExperimentJob] = {}


def create_job(manifest_data: dict[str, Any]) -> ExperimentJob:
    job = ExperimentJob(
        id=uuid.uuid4().hex[:8],
        manifest_name=manifest_data.get("name", "experiment"),
        manifest=manifest_data,
        results_dir=str(RESULTS_DIR),
    )
    JOBS[job.id] = job
    return job


def get_job(job_id: str) -> ExperimentJob | None:
    return JOBS.get(job_id)


def list_jobs() -> list[ExperimentJob]:
    return sorted(JOBS.values(), key=lambda j: -j.started_at)


async def run_job(job_id: str, limit_docs: int | None = None,
                  force: bool = False) -> None:
    """Фоновое исполнение: раннер в пуле потоков, прогресс через callback.

    force=True → уже посчитанные прогоны пересчитываются (а не пропускаются).
    Исполнитель выбирается по manifest.dummy (synthetic vs реальные KWE/KGS).
    """
    job = JOBS[job_id]
    if not _RUNNER_OK:
        job.status = "error"
        job.error = f"Движок недоступен: {_RUNNER_ERR}"
        job.finished_at = time.time()
        return
    job.status = "running"

    def _progress(done: int, total: int, _rs: dict[str, Any]) -> None:
        job.done_runs = done
        job.total_runs = total

    def _blocking() -> dict[str, Any]:
        manifest = ExperimentManifest(**job.manifest)
        return run_experiment(
            manifest, results_dir=RESULTS_DIR,
            limit_docs=limit_docs, progress_cb=_progress, force=force,
        )

    try:
        summary = await asyncio.get_event_loop().run_in_executor(None, _blocking)
        job.summary = summary
        job.total_runs = summary.get("n_runs", job.total_runs)
        job.done_runs = job.total_runs
        job.n_written = summary.get("n_results_written", 0)
        job.n_skipped = summary.get("n_skipped", 0)
        job.modes = summary.get("modes", [])
        job.status = "done"
    except Exception as e:  # noqa: BLE001
        logger.exception("Эксперимент %s упал", job_id)
        job.status = "error"
        job.error = str(e)
    finally:
        job.finished_at = time.time()


def available_modes() -> list[str]:
    if not _RUNNER_OK:
        return ["E1", "E2", "E3", "E4", "E5"]
    return [m.value for m in ExperimentMode]


def list_history(limit: int = 50) -> list[dict[str, Any]]:
    """История прогонов из файлового хранилища (results/runs/*/meta.json).

    Примечание: запись расчётов в БД и чтение истории из БД — отдельный шаг
    (real-режим). Здесь источник — файлы, что работает локально без БД.
    """
    runs_dir = RESULTS_DIR / "runs"
    out: list[dict[str, Any]] = []
    if not runs_dir.exists():
        return out
    for meta_path in sorted(runs_dir.glob("*/meta.json"),
                            key=lambda p: p.stat().st_mtime, reverse=True)[:limit]:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        spec = meta.get("spec", {})
        results_file = meta_path.parent / "results.jsonl"
        n_docs = 0
        if results_file.exists():
            n_docs = sum(1 for ln in results_file.read_text(encoding="utf-8").splitlines() if ln.strip())
        out.append({
            "run_hash": meta.get("run_hash"),
            "manifest_name": meta.get("manifest_name"),
            "mode": spec.get("mode"), "model": spec.get("model"),
            "keyword_source": spec.get("keyword_source"),
            "n_docs": n_docs,
            "git_commit": meta.get("provenance", {}).get("git_commit"),
        })
    return out
