"""qtools.py — мост к математике TSM (профили, Q, классификация).

Формулы НЕ дублируются: импортируется ядро ``modules/TSM/src`` (q_kernel,
profile) — то же, что считало метрику в прогонах и калибровке. Отсюда ноутбук
получает: загрузку профилей по α, пересчёт (z, класс, Q) из сырых метрик
(``diagnose_from_metrics``-эквивалент) и переклассификацию готовых z под
ν-границами другого α (чувствительность блока 6).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "modules" / "TSM"))

from src import q_kernel as qk          # noqa: E402
from src.profile import CalibrationProfile, load_profile  # noqa: E402

PROFILES_DIR = ROOT / "modules" / "TSM" / "profiles"

# α → файл профиля (ruRoberta-тройка; α=10 сохранён под датированным именем).
ALPHA_PROFILE_FILES = {
    10: "calib_480_2026-07-05",
    15: "calib-480-v15-rRl",
    20: "calib-480-v20-rRl",
}
CANONICAL_ALPHA = 15


def load_alpha_profile(alpha: int) -> CalibrationProfile:
    return load_profile(PROFILES_DIR, ALPHA_PROFILE_FILES[alpha],
                        expected_encoder="ai-forever/ruRoberta-large")


def nu_dict(profile: CalibrationProfile) -> dict:
    return {ax: {"lo": nb.lo, "hi": nb.hi} for ax, nb in profile.nu.items()}


def z_from_raw(profile: CalibrationProfile, s_lex, s_sem, s_comp) -> pd.DataFrame:
    """Нормализация сырых метрик по μ/σ профиля → DataFrame z-колонок."""
    mu, sg = profile.mu, profile.sigma
    return pd.DataFrame({
        "z_lex": (np.asarray(s_lex, float) - mu.lex) / sg.lex,
        "z_sem": (np.asarray(s_sem, float) - mu.sem) / sg.sem,
        "z_comp": (np.asarray(s_comp, float) - mu.comp) / sg.comp,
    })


def classify_z(profile: CalibrationProfile, z: pd.DataFrame) -> pd.Series:
    """κ(z) по ν-границам профиля (приоритетные правила q_kernel.classify)."""
    nu = nu_dict(profile)
    return pd.Series(
        [qk.classify(zl, zs, zc, nu)
         for zl, zs, zc in zip(z["z_lex"], z["z_sem"], z["z_comp"])],
        index=z.index, name="class")


def quality_z(profile: CalibrationProfile, z: pd.DataFrame) -> pd.Series:
    """Q(z) по ядрам профиля (h_x, β). От α НЕ зависит (ν не участвует)."""
    hp = profile.hyperparams
    return pd.Series(
        [qk.quality(zl, zs, zc, hp.h_lex, hp.h_sem, hp.h_comp, hp.beta)[0]
         for zl, zs, zc in zip(z["z_lex"], z["z_sem"], z["z_comp"])],
        index=z.index, name="q")


def diagnose_raw(profile: CalibrationProfile,
                 df: pd.DataFrame,
                 s_cols: tuple[str, str, str] = ("s_lex", "s_sem", "s_comp"),
                 ) -> pd.DataFrame:
    """Полный пересчёт из сырых метрик: z + класс + Q (конвенция профиля)."""
    z = z_from_raw(profile, df[s_cols[0]], df[s_cols[1]], df[s_cols[2]])
    z.index = df.index
    out = pd.concat([df.reset_index(drop=True), z.reset_index(drop=True)], axis=1)
    out["class"] = classify_z(profile, out)
    out["q"] = quality_z(profile, out)
    return out
