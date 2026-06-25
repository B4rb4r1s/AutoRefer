"""Раскрытие манифеста в список прогонов (RunSpec) + стабильный хэш прогона.

Декартово произведение факторов: modes × models × keyword_sources × kwe_configs.
Для каждого режима E1–E5 (use_keywords/feedback/revision) берутся из PRESET_DEFAULTS.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any

from shared.contracts.experiment import (
    PRESET_DEFAULTS,
    ExperimentManifest,
    ExperimentMode,
    KeywordSource,
)

# Поля, НЕ влияющие на идентичность прогона (исключаются из хэша).
_HASH_EXCLUDE = {"manifest_name"}


@dataclass(frozen=True)
class RunSpec:
    """Один разрешённый прогон (комбинация факторов)."""

    mode: str                       # "E1".."E5"
    model: str
    keyword_source: str             # "kwe"/"none"/...
    use_keywords: bool
    feedback: bool
    revision: bool
    kwe_config: dict[str, Any] = field(default_factory=dict)
    decoding: dict[str, Any] = field(default_factory=dict)
    calibration_profile_id: str | None = None
    t_max: int = 5
    corpus_tag: str = "480"
    seed: int = 42
    dummy: bool = True
    manifest_name: str = ""         # справочно, не входит в хэш

    def identity(self) -> dict[str, Any]:
        """Канонический словарь для хэширования (без справочных полей)."""
        d = asdict(self)
        for k in _HASH_EXCLUDE:
            d.pop(k, None)
        return d

    @property
    def run_hash(self) -> str:
        return run_hash(self.identity())


def run_hash(identity: dict[str, Any]) -> str:
    """Стабильный короткий хэш прогона (SHA1[:12] от канонического JSON)."""
    blob = json.dumps(identity, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:12]


def _modes_of(manifest: ExperimentManifest) -> list[ExperimentMode]:
    if manifest.modes:
        return list(manifest.modes)
    if manifest.mode is not None:
        return [manifest.mode]
    raise ValueError(
        "Манифест не задаёт ни `modes`, ни `mode`. Укажите режимы E1–E5."
    )


def expand_manifest(manifest: ExperimentManifest) -> list[RunSpec]:
    """Декартово произведение факторов → список уникальных RunSpec.

    Для каждого режима use_keywords/feedback/revision берутся из PRESET_DEFAULTS;
    keyword_sources перебираются только когда режим использует КС (иначе 'none').
    """
    models = manifest.models or ["dummy/echo"]
    kwe_configs = manifest.kwe_configs or [{}]
    decoding = manifest.decoding.model_dump() if manifest.decoding else {}

    specs: list[RunSpec] = []
    seen: set[str] = set()
    for mode in _modes_of(manifest):
        preset = PRESET_DEFAULTS[mode]
        use_kw = bool(preset["use_keywords"])
        if use_kw:
            ks_list = manifest.keyword_sources or [KeywordSource.KWE]
        else:
            ks_list = [KeywordSource.NONE]
        for model in models:
            for ks in ks_list:
                for kwe_cfg in kwe_configs:
                    spec = RunSpec(
                        mode=mode.value,
                        model=model,
                        keyword_source=ks.value if isinstance(ks, KeywordSource) else str(ks),
                        use_keywords=use_kw,
                        feedback=bool(preset["feedback"]),
                        revision=bool(preset["revision"]),
                        kwe_config=dict(kwe_cfg),
                        decoding=dict(decoding),
                        calibration_profile_id=manifest.calibration_profile_id,
                        t_max=manifest.t_max,
                        corpus_tag=manifest.corpus_tag,
                        seed=manifest.seed,
                        dummy=manifest.dummy,
                        manifest_name=manifest.name,
                    )
                    h = spec.run_hash
                    if h not in seen:
                        seen.add(h)
                        specs.append(spec)
    return specs
