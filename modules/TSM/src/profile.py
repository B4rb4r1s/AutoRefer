"""profile.py — схема калибровочного профиля, загрузка/сохранение, fail-fast.

Профили хранятся как JSON-файлы в ``settings.profiles_dir`` (решение Ф0:
файловое хранилище, схему БД не трогаем). ``profile_id`` = имя файла без ``.json``.

Состав профиля — бриф §4. Поля распределения (mu/sigma/thresholds/nu)
заполняет калибровка (Ф3); в Ф0 они опциональны. Метрическая конвенция —
обязательна, и её неполнота приводит к отказу при загрузке (fail-fast, §4).
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import stat
import json
import re
from contextlib import contextmanager
from tempfile import NamedTemporaryFile
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field, ValidationError, field_validator


class ProfileError(ValueError):
    """Профиль непригоден к использованию (неполная конвенция/битый файл)."""


class MetricConvention(BaseModel):
    """Метрическая конвенция — ВСЕ поля обязательны (fail-fast, бриф §4)."""
    num_layers: Optional[int] = None
    rouge: str               # вид ROUGE, напр. "rougeL"
    rouge_measure: str       # мера: "precision"
    compression_unit: str    # единицы сжатия: "chars"
    lemmatization: bool      # флаг лемматизации
    encoder: str             # имя энкодера BERTScore


    @field_validator("encoder")
    @classmethod
    def validate_encoder(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("В профиле отсутствует энкодер BERTScore")
        return value.strip()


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
    parameters: dict = Field(default_factory=dict)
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

def profile_path(profiles_dir: Path, profile_id: str) -> Path:
    if not re.fullmatch(r"[\w.-]{1,200}", profile_id) or profile_id.startswith("."):
        raise ProfileError("Недопустимый ID профиля")
    return Path(profiles_dir) / f"{profile_id}.json"


def save_profile(profile: CalibrationProfile, profiles_dir: Path) -> Path:
    """Сохранить профиль в JSON. Возвращает путь к файлу."""
    profiles_dir = Path(profiles_dir)
    profiles_dir.mkdir(parents=True, exist_ok=True)
    path = profile_path(profiles_dir, profile.profile_id)
    _atomic_json(path, profile.model_dump())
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
    path = profile_path(profiles_dir, profile_id)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        profile = CalibrationProfile.model_validate(data)
    except FileNotFoundError as exc:
        raise ProfileError(f"Профиль не найден: {path}") from exc
    except (UnicodeDecodeError, json.JSONDecodeError, ValidationError) as exc:
        raise ProfileError(
            f"Профиль '{profile_id}' непригоден (неполная метрическая "
            f"конвенция или битый файл): {exc}"
        ) from exc

    if profile.profile_id != profile_id:
        raise ProfileError(f"{path.name}: внутренний ID {profile.profile_id!r} отличается от имени файла. Требуется перекалибровка.")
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


def _atomic_json(path: Path, data: dict) -> None:
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as out:
        temp = Path(out.name)
        try:
            json.dump(data, out, ensure_ascii=False, indent=2)
            out.flush()
            if path.exists():
                os.chmod(temp, stat.S_IMODE(path.stat().st_mode))
            elif path.suffix == ".json":
                os.chmod(temp, 0o644)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


@contextmanager
def catalog_lock(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".catalog-lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def profile_revision(profile: CalibrationProfile) -> str:
    return hashlib.sha256(profile.model_dump_json().encode()).hexdigest()


def _catalog_data(directory: Path) -> dict:
    path = directory / ".catalog"
    return json.loads(path.read_text()) if path.exists() else {}


def service_encoder() -> str:
    """Read the shared override on demand, including in the dashboard process."""
    from .config import settings
    return _catalog_data(settings.profiles_dir).get("default_encoder") or settings.encoder


def catalog(directory: Path, configured_encoder: str) -> dict:
    state = _catalog_data(directory)
    selected = state.get("default_encoder")
    encoders = set(state.get("encoders", [])) | {configured_encoder}
    if selected:
        encoders.add(selected)
    issues = {}
    for file in directory.glob("*.json"):
        try:
            profile = load_profile(directory, file.stem)
            encoders.add(profile.metric_convention.encoder)
        except ProfileError as exc:
            issues[file.stem] = str(exc)
    return dict(default_profile=state.get("default_profile"), encoders=sorted(encoders),
                configured_encoder=selected or configured_encoder, default_encoder=selected,
                environment_encoder=configured_encoder, issues=issues)


def change_catalog(directory: Path, configured_encoder: str, action: str, value: str) -> dict:
    with catalog_lock(directory):
        state = catalog(directory, configured_encoder)
        if action == "default_encoder":
            from .encoder_cache import local_encoders
            if value and value not in local_encoders():
                raise ProfileError("Сначала скачайте энкодер на странице «Модели»")
            state["default_encoder"] = value or None
        elif action == "default":
            if not value:
                state["default_profile"] = None
            else:
                profile = load_profile(directory, value)
                if not all((profile.mu, profile.sigma, profile.nu, profile.hyperparams)):
                    raise ProfileError("Сначала откалибруйте профиль")
                state["default_profile"] = value
        elif action == "delete_profile":
            if value == state["default_profile"]:
                raise ProfileError("Сначала выберите другой профиль по умолчанию")
            path = profile_path(directory, value)
            if not path.exists():
                raise ProfileError("Профиль не найден")
            path.unlink()
        elif action == "add_encoder":
            if not re.fullmatch(r"[\w-]+(?:/[\w.-]+)?", value) or value.endswith(("/.", "/..")):
                raise ProfileError("Укажите идентификатор модели, например ai-forever/ruRoberta-large")
            state["encoders"] = sorted(set(state["encoders"]) | {value})
        elif action == "remove_encoder":
            if value in (configured_encoder, state["configured_encoder"]) or any(
                p.metric_convention.encoder == value for p in list_profiles(directory)
            ):
                raise ProfileError("Энкодер используется сервисом или профилем")
            state["encoders"] = [enc for enc in state["encoders"] if enc != value]
        else:
            raise ProfileError("Неизвестная операция")
        _atomic_json(directory / ".catalog", {k: state[k] for k in ("encoders", "default_profile", "default_encoder")})
        return catalog(directory, configured_encoder)
