"""service.py — композиция диагностики: профиль + метрики + ядро.

Тонкий слой между API и `q_kernel`/`metrics`/`profile`. Сам математику не
дублирует: нормализует z по профилю и зовёт `q_kernel`. Базовые метрики считаются
конвенцией ПРОФИЛЯ (энкодер, лемматизация) — иначе z несопоставим с калибровкой.
"""

from __future__ import annotations

import math
from typing import Optional

from . import metrics as M
from . import q_kernel as qk
from .profile import CalibrationProfile
from .schemas import RawMetrics, ZScores


class InvalidLength(ValueError):
    """Длина не определена в единицах калибровочного профиля."""


def compression_target(text: str, unit: str, target_words: int | None) -> float | None:
    """В chars приближаем длину цели по средней длине слова с разделителями.

    Для исходника C символов, W слов получаем T·(C/W) символов. Отношение
    к исходнику равно T/W. Вычисляем сокращённую дробь без округления цели,
    сохраняя точность исторических расчётов. Это оценка, а не точное число слов.
    """
    if unit not in ("chars", "words"):
        raise InvalidLength(f"Неизвестная единица сжатия {unit!r}")
    if not text.strip():
        raise InvalidLength("Пустой оригинал — коэффициент сжатия не определён")
    if target_words is None and unit == "chars":
        return None
    words = M.word_count(text)
    if not words:
        raise InvalidLength("В оригинале нет слов для расчёта сжатия")
    if target_words is None:
        return None
    if target_words <= 0:
        raise InvalidLength("target_words должен быть положительным")
    return target_words / words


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
    mu_comp_override: Optional[float] = None,
) -> tuple[ZScores, str, float, dict[str, float]]:
    """Нормализовать метрики по профилю, классифицировать, посчитать Q.

    `mu_comp_override` — целевое среднее оси сжатия (целевая длина/длина
    оригинала). Если задано, `μ_comp` профиля НЕ используется для z_comp: берётся
    цель, а разброс σ_comp — из калибровки. Так реферат короче цели даёт z_comp<0
    → «избыточное сжатие», а не сравнение со «стилем авторов» корпуса.

    Возвращает и покомпонентные вклады (q_lex, q_sem, q_comp, q_align): они
    нужны экспертной валидации (§4.3.4) — какая ось ближе к какому критерию
    эксперта. Коррелировать следует именно их, а не сырые z: z знаковый и
    немонотонный по качеству (одинаково плохи и z≪0, и z≫0), тогда как
    q-компоненты монотонно растут с «пригодностью».
    """
    _require_calibrated(profile)
    mu, sg, hp = profile.mu, profile.sigma, profile.hyperparams
    if not all(math.isfinite(v) and v > 0 for v in (sg.lex, sg.sem, sg.comp)):
        raise ProfileNotCalibrated("Профиль содержит некорректное σ")
    mu_comp = mu.comp if mu_comp_override is None else mu_comp_override
    z_lex = qk.z_score(s_lex, mu.lex, sg.lex)
    z_sem = qk.z_score(s_sem, mu.sem, sg.sem)
    z_comp = qk.z_score(s_comp, mu_comp, sg.comp)
    q, components = qk.quality(z_lex, z_sem, z_comp,
                               hp.h_lex, hp.h_sem, hp.h_comp, hp.beta)
    cls = qk.classify(z_lex, z_sem, z_comp, _nu_dict(profile))
    return ZScores(lex=z_lex, sem=z_sem, comp=z_comp), cls, q, components


def diagnose_texts(
    profile: CalibrationProfile, original_text: str, summary_text: str,
    target_words: Optional[int] = None,
) -> tuple[RawMetrics, ZScores, str, float, dict[str, float]]:
    """Посчитать метрики (конвенцией профиля) и поставить диагноз.

    `target_words` — заданная оператором целевая длина реферата. Если указана,
    ось сжатия нормируется относительно цели: μ_comp = target_words/слов(оригинал).
    Сжатие считается в единицах профиля (`compression_unit`).
    """
    _require_calibrated(profile)
    conv = profile.metric_convention
    mu_comp_override = compression_target(original_text, conv.compression_unit, target_words)
    s_lex = M.rouge_l_precision(original_text, summary_text, conv.lemmatization)
    layers = {"num_layers": conv.num_layers} if conv.num_layers is not None else {}
    s_sem = M.bertscore_f1(original_text, summary_text, encoder=conv.encoder, **layers)
    s_comp = M.compression_ratio(original_text, summary_text, conv.compression_unit)
    metrics = RawMetrics(lex=s_lex, sem=s_sem, comp=s_comp)

    z, cls, q, components = diagnose_from_metrics(
        profile, s_lex, s_sem, s_comp, mu_comp_override=mu_comp_override)
    return metrics, z, cls, q, components
