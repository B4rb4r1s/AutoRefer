"""experiments.runner — факторный движок экспериментов E1–E5 (Фаза 3).

Раскрывает манифест (shared.contracts.experiment.ExperimentManifest) в список
прогонов (декартово произведение факторов), исполняет их (dummy/CPU или через
HTTP-сервисы) с идемпотентностью, возобновляемостью и провенансом.
"""
from __future__ import annotations

from experiments.runner.grid import RunSpec, expand_manifest, run_hash

__all__ = ["RunSpec", "expand_manifest", "run_hash"]
