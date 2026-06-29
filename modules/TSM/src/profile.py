"""profile.py — схема калибровочного профиля, загрузка/сохранение, fail-fast.

Профили хранятся как JSON-файлы в ``settings.profiles_dir`` (решение Ф0:
файловое хранилище, схему БД не трогаем). ``profile_id`` = имя файла без ``.json``.

Состав профиля — бриф §4. Поля распределения (mu/sigma/thresholds/nu)
заполняет калибровка (Ф3); в Ф0 они опциональны. Метрическая конвенция —
обязательна, и её неполнота приводит к отказу при загрузке (fail-fast, §4).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field, ValidationError


class ProfileError(Exception):
    """Профиль непригоден к использованию (неполная конвенция/битый файл)."""


class MetricConvention(BaseModel):
    """Метрическая конвенция — ВСЕ поля обязательны (fail-fast, бриф §4)."""
    rouge: str               # вид ROUGE, напр. "rougeL"
    rouge_measure: str       # мера: "precision"
    compression_unit: str    # единицы сжатия: "chars"
    lemmatization: bool      # флаг лемматизации
    encoder: str             # имя энкодера BERTScore


class Hyperparams(BaseModel):
    h_lex: float
    h_sem: float
    h_comp: float
    beta: float
    alpha: float


class AxisStats(BaseModel):
    lex: float
    sem: float
    comp: float


class NuBounds(BaseModel):
    lo: float
    hi: float


class ProfileMeta(BaseModel):
    corpus_size: Optional[int] = None
    method: Optional[str] = None
    normality_p: dict[str, float] = Field(default_factory=dict)
    outliers: dict = Field(default_factory=dict)
    bootstrap_ci: dict = Field(default_factory=dict)


class CalibrationProfile(BaseModel):
    """Калибровочный профиль (бриф §4)."""
    profile_id: str
    label: Optional[str] = None
    created_at: Optional[str] = None

    # Метрическая конвенция — обязательна (источник fail-fast).
    metric_convention: MetricConvention

    # Заполняются калибровкой (Ф3); в Ф0 опциональны.
    hyperparams: Optional[Hyperparams] = None
    mu: Optional[AxisStats] = None
    sigma: Optional[AxisStats] = None
    thresholds: Optional[AxisStats] = None
    nu: Optional[dict[str, NuBounds]] = None  # ключи: lex/sem/comp
    meta: ProfileMeta = Field(default_factory=ProfileMeta)


# ── Файловые операции ───────────────────────────────────────────────────

def _profile_path(profiles_dir: Path, profile_id: str) -> Path:
    return Path(profiles_dir) / f"{profile_id}.json"


def save_profile(profile: CalibrationProfile, profiles_dir: Path) -> Path:
    """Сохранить профиль в JSON. Возвращает путь к файлу."""
    profiles_dir = Path(profiles_dir)
    profiles_dir.mkdir(parents=True, exist_ok=True)
    path = _profile_path(profiles_dir, profile.profile_id)
    path.write_text(
        json.dumps(profile.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def load_profile(
    profiles_dir: Path,
    profile_id: str,
    expected_encoder: Optional[str] = None,
) -> CalibrationProfile:
    """Загрузить профиль с fail-fast проверкой (бриф §4).

    Отвергает профиль, если:
      * файл отсутствует или не парсится;
      * метрическая конвенция неполна (любое из полей MetricConvention);
      * ``expected_encoder`` задан и не совпадает с конвенцией профиля.
    """
    path = _profile_path(profiles_dir, profile_id)
    if not path.exists():
        raise ProfileError(f"Профиль не найден: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        profile = CalibrationProfile.model_validate(data)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise ProfileError(
            f"Профиль '{profile_id}' непригоден (неполная метрическая "
            f"конвенция или битый файл): {exc}"
        ) from exc

    if expected_encoder is not None and profile.metric_convention.encoder != expected_encoder:
        raise ProfileError(
            f"Энкодер профиля '{profile.metric_convention.encoder}' не совпадает "
            f"с ожидаемым '{expected_encoder}'. Применять профиль другой "
            f"конвенции нельзя."
        )
    return profile


def list_profiles(profiles_dir: Path) -> list[CalibrationProfile]:
    """Перечислить валидные профили в каталоге (битые пропускаются)."""
    profiles_dir = Path(profiles_dir)
    if not profiles_dir.exists():
        return []
    out: list[CalibrationProfile] = []
    for path in sorted(profiles_dir.glob("*.json")):
        try:
            out.append(load_profile(profiles_dir, path.stem))
        except ProfileError:
            continue
    return out
