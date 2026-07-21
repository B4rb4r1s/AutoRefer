"""service.py — композиция диагностики: профиль + метрики + ядро.

Тонкий слой между API и `q_kernel`/`metrics`/`profile`. Сам математику не
дублирует: нормализует z по профилю и зовёт `q_kernel`. Базовые метрики считаются
конвенцией ПРОФИЛЯ (энкодер, лемматизация) — иначе z несопоставим с калибровкой.
"""

from __future__ import annotations

from . import metrics as M
from . import q_kernel as qk
from .profile import CalibrationProfile
from .schemas import RawMetrics, ZScores


class ProfileNotCalibrated(ValueError):
    """Профиль без μ/σ/ν/гиперпараметров — диагностика невозможна."""


def _require_calibrated(profile: CalibrationProfile) -> None:
    missing = [n for n in ("mu", "sigma", "nu", "hyperparams")
               if getattr(profile, n) is None]
    if missing:
        raise ProfileNotCalibrated(
            f"Профиль '{profile.profile_id}' не откалиброван (нет: {', '.join(missing)})."
        )


def _nu_dict(profile: CalibrationProfile) -> dict[str, dict[str, float]]:
    return {ax: {"lo": nb.lo, "hi": nb.hi} for ax, nb in profile.nu.items()}


def diagnose_from_metrics(
    profile: CalibrationProfile, s_lex: float, s_sem: float, s_comp: float,
) -> tuple[ZScores, str, float, dict[str, float]]:
    """Нормализовать метрики по профилю, классифицировать, посчитать Q.

    Возвращает и покомпонентные вклады (q_lex, q_sem, q_comp, q_align): они
    нужны экспертной валидации (§4.3.4) — какая ось ближе к какому критерию
    эксперта. Коррелировать следует именно их, а не сырые z: z знаковый и
    немонотонный по качеству (одинаково плохи и z≪0, и z≫0), тогда как
    q-компоненты монотонно растут с «пригодностью».
    """
    _require_calibrated(profile)
    mu, sg, hp = profile.mu, profile.sigma, profile.hyperparams
    z_lex = qk.z_score(s_lex, mu.lex, sg.lex)
    z_sem = qk.z_score(s_sem, mu.sem, sg.sem)
    z_comp = qk.z_score(s_comp, mu.comp, sg.comp)
    q, components = qk.quality(z_lex, z_sem, z_comp,
                               hp.h_lex, hp.h_sem, hp.h_comp, hp.beta)
    cls = qk.classify(z_lex, z_sem, z_comp, _nu_dict(profile))
    return ZScores(lex=z_lex, sem=z_sem, comp=z_comp), cls, q, components


def diagnose_texts(
    profile: CalibrationProfile, original_text: str, summary_text: str,
) -> tuple[RawMetrics, ZScores, str, float, dict[str, float]]:
    """Посчитать метрики (конвенцией профиля) и поставить диагноз."""
    _require_calibrated(profile)
    conv = profile.metric_convention
    s_lex = M.rouge_l_precision(original_text, summary_text, conv.lemmatization)
    s_sem = M.bertscore_f1(original_text, summary_text, encoder=conv.encoder)
    s_comp = M.compression_ratio_chars(original_text, summary_text)
    metrics = RawMetrics(lex=s_lex, sem=s_sem, comp=s_comp)
    z, cls, q, components = diagnose_from_metrics(profile, s_lex, s_sem, s_comp)
    return metrics, z, cls, q, components
