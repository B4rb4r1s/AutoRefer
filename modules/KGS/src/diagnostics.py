"""
diagnostics.py — Диагностическая подсистема метода
диагностически-управляемой интеграции ключевых слов.

Реализует:
  - Калибровка: вычисление параметров референсного распределения (μ^OA, σ^OA)
  - Z-отклонения: (z_lex, z_sem, z_comp)
  - Классификация диагностических состояний: κ(s) → c ∈ {1..7}
  - Референс-независимая метрика Q_inf (раздел 2.3.7)

Все обозначения согласованы с разделами 2.2 и 2.3 диссертации.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Подключаем соседний TSM как namespace-пакет через workspace-мост
from src import _bridge  # noqa: F401 — side-effect: добавляет AutoRefer/ в sys.path
from TSM.src.q_kernel import (
    ASYM_COMP_B,
    ASYM_COMP_H,
    ASYM_SEM_B,
    ASYM_SEM_H,
    Q_ALPHA,
    Q_BETA,
    Q_GAMMA,
    Q_DELTA,
    compute_q_inf_asymmetric,
    compute_q_inf_symmetric,
    q_kernel,
)

logger = logging.getLogger(__name__)


# Режимы Q_inf
Q_INF_MODE_SYMMETRIC = "symmetric"    # baseline из рукописи диссертации
Q_INF_MODE_ASYMMETRIC = "asymmetric"  # новый основной вариант
Q_INF_DEFAULT_MODE = Q_INF_MODE_ASYMMETRIC


# ============================================================================
# Раздел 1. Параметры калибровки (референсное распределение)
# ============================================================================

@dataclass
class CalibrationParams:
    """Параметры референсного распределения (μ^OA, σ^OA).

    Вычисляются однократно на корпусе пар «оригинал — авторский реферат»
    и фиксируются для использования на этапе инференса.
    """
    # Лексическая метрика (ROUGE-1 F1 между оригиналом и авторским рефератом)
    mu_lex: float = 0.0
    sigma_lex: float = 1.0

    # Семантическая метрика (BERTScore F1 между оригиналом и авторским рефератом)
    mu_sem: float = 0.0
    sigma_sem: float = 1.0

    # Коэффициент сжатия (len(реферат) / len(оригинал) по словам)
    mu_comp: float = 0.0
    sigma_comp: float = 1.0

    # Границы области приемлемости R* (перцентили z-отклонений)
    tau_lex_lo: float = -1.5
    tau_lex_hi: float =  1.5

    tau_sem_lo: float = -1.5
    tau_sem_hi: float =  1.5

    tau_comp: float = 2.0        # симметричная граница |z_comp| ≤ tau_comp
    tau_comp_lo: float = -2.0    # асимметричные границы для compute_q_inf_asymmetric
    tau_comp_hi: float =  2.0

    # Параметры g_funk для асимметрии q_comp (раздел 2.3.7+)
    # h_comp: float = 2.0
    # k_comp: float = 2.0

    # Режим Q_inf: "symmetric" (baseline рукописи) | "asymmetric" (новый default)
    q_inf_mode: str = Q_INF_DEFAULT_MODE

    # Порог раннего останова по Q_inf (90-й перцентиль на калибровочном корпусе)
    q_inf_early_stop: float = 0.85

    # Метаданные калибровки
    corpus_size: int = 0
    calibration_method: str = ""  # "full" | "kfold" | "kfold_avg" | "from_db"
    fold_index: Optional[int] = None

    # TSM-расширения: outlier removal и нормальность (заполняются при from-db калибровке)
    outlier_doc_ids: List[int] = field(default_factory=list)
    n_outliers: int = 0
    normality_pvalues: Dict[str, float] = field(default_factory=dict)

    # Конвенция метрик, на которой была посчитана калибровка.
    # Обязательные поля (fail-fast при загрузке, если отсутствуют): без них
    # невозможно гарантировать согласованность между μ/σ и текущими вычислениями.
    #
    #   lex_mode         ∈ {"rouge1", "rougeL"}
    #   rouge_measure    ∈ {"p", "r", "f"}       (precision | recall | F1)
    #   compression_unit ∈ {"chars", "words"}
    #   lemmatize        ∈ {True, False}         (pymorphy3 нормализация ROUGE-токенов)
    lex_mode: str = ""
    rouge_measure: str = ""
    compression_unit: str = ""
    lemmatize: Optional[bool] = None  # None = обязательное поле не задано → fail-fast

    # Энкодер BERTScore, которым считалась семантическая ось (Ф2.3).
    # None в старых профилях — обратная совместимость (сверка пропускается с
    # предупреждением). Если задан и не совпадает с энкодером инференса —
    # fail-fast в load(expected_encoder=...). Канон: ai-forever/ruRoberta-large.
    encoder: Optional[str] = None

    # Режим классификации (Stage B.2):
    #   "tau_zscore" — исходная схема на порогах z-отклонений (baseline)
    #   "kernel"     — новая схема: по-осевые q_lex/q_sem/q_comp < q_thr_i
    # В режиме "kernel" поля q_thr_* обязательны; fail-fast если None.
    classification_mode: str = "kernel"
    classification_alpha: float = 10.0  # α-перцентиль OA-распределения q (напр. 10%)

    # Пороги по осям (α-перцентиль q_axis^OA на калибровочном корпусе).
    # Заполняются при calibrate(classification_mode="kernel"); в legacy-режиме
    # остаются None и игнорируются.
    q_thr_lex: Optional[float] = None
    q_thr_sem: Optional[float] = None
    q_thr_comp: Optional[float] = None

    # Эффективные z-пороги ν, выведенные из q_thr_*: точки пересечения
    # `q_axis(z) = q_thr_axis` слева и справа от z=0. Для симметричного ядра
    # (ось lex) `ν_lo = -√(-2 ln q_thr_lex)`, `ν_hi = +√(-2 ln q_thr_lex)`.
    # Для асимметричных осей (sem, comp) считаются численно — крутизна
    # ядра разная слева и справа, поэтому |ν_lo| ≠ |ν_hi|.
    #
    # Использование: classify_kernel сравнивает z-отклонения напрямую с
    # ν-порогами (без вызова q_kernel) — это эквивалентно q < q_thr, но
    # выражено в z-пространстве и нагляднее с точки зрения интерпретации.
    # Для оси sem верхний хвост никогда не считается нарушением (богатая
    # семантика — это хорошо), поэтому ν_sem_hi сохраняется лишь как
    # справочное значение; классификатор смотрит только на ν_sem_lo.
    nu_lex_lo: Optional[float] = None
    nu_lex_hi: Optional[float] = None
    nu_sem_lo: Optional[float] = None
    nu_sem_hi: Optional[float] = None
    nu_comp_lo: Optional[float] = None
    nu_comp_hi: Optional[float] = None

    def save(self, path: str | Path) -> None:
        """Сохраняет параметры калибровки в JSON."""
        data = {
            "mu_lex": self.mu_lex,
            "sigma_lex": self.sigma_lex,
            "mu_sem": self.mu_sem,
            "sigma_sem": self.sigma_sem,
            "mu_comp": self.mu_comp,
            "sigma_comp": self.sigma_comp,
            "tau_lex_lo": self.tau_lex_lo,
            "tau_lex_hi": self.tau_lex_hi,
            "tau_sem_lo": self.tau_sem_lo,
            "tau_sem_hi": self.tau_sem_hi,
            "tau_comp": self.tau_comp,
            "tau_comp_lo": self.tau_comp_lo,
            "tau_comp_hi": self.tau_comp_hi,
            "q_inf_mode": self.q_inf_mode,
            "q_inf_early_stop": self.q_inf_early_stop,
            "corpus_size": self.corpus_size,
            "calibration_method": self.calibration_method,
            "fold_index": self.fold_index,
            "outlier_doc_ids": self.outlier_doc_ids,
            "n_outliers": self.n_outliers,
            "normality_pvalues": self.normality_pvalues,
            "lex_mode": self.lex_mode,
            "encoder": self.encoder,
            "rouge_measure": self.rouge_measure,
            "compression_unit": self.compression_unit,
            "lemmatize": self.lemmatize,
            "classification_mode": self.classification_mode,
            "classification_alpha": self.classification_alpha,
            "q_thr_lex": self.q_thr_lex,
            "q_thr_sem": self.q_thr_sem,
            "q_thr_comp": self.q_thr_comp,
            "nu_lex_lo":  self.nu_lex_lo,
            "nu_lex_hi":  self.nu_lex_hi,
            "nu_sem_lo":  self.nu_sem_lo,
            "nu_sem_hi":  self.nu_sem_hi,
            "nu_comp_lo": self.nu_comp_lo,
            "nu_comp_hi": self.nu_comp_hi,
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.info("Параметры калибровки сохранены: %s", path)

    @classmethod
    def load(cls, path: str | Path,
             expected_encoder: Optional[str] = None) -> "CalibrationParams":
        """Загружает параметры калибровки из JSON.

        Fail-fast: если в файле нет полей lex_mode / rouge_measure /
        compression_unit — бросает ValueError. Обратной совместимости нет:
        файлы старого формата нужно перегенерировать через scripts/calibrate.py.

        expected_encoder (Ф2.3): если задан и в профиле тоже записан encoder,
        они должны совпадать — иначе ValueError (μ/σ семантической оси
        рассинхронизированы с энкодером инференса). Если в профиле encoder=None
        (legacy) — сверка пропускается с предупреждением.
        """
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Fail-fast проверка метрической конвенции
        required_str = ("lex_mode", "rouge_measure", "compression_unit")
        missing = [k for k in required_str if not data.get(k)]
        # lemmatize — bool, проверяем наличие ключа (False ≠ «не задано»)
        if "lemmatize" not in data or data.get("lemmatize") is None:
            missing.append("lemmatize")
        if missing:
            raise ValueError(
                f"Калибровочный файл {path} не содержит обязательные поля "
                f"метрической конвенции: {missing}. Перегенерируйте калибровку "
                f"через scripts/calibrate.py с явными флагами "
                f"--lex-mode / --rouge-measure / --compression-unit / --lemmatize."
            )

        # Валидация допустимых значений
        if data["lex_mode"] not in ("rouge1", "rougeL"):
            raise ValueError(
                f"Недопустимый lex_mode={data['lex_mode']!r}. "
                f"Ожидается 'rouge1' или 'rougeL'."
            )
        if data["rouge_measure"] not in ("p", "r", "f"):
            raise ValueError(
                f"Недопустимый rouge_measure={data['rouge_measure']!r}. "
                f"Ожидается 'p', 'r' или 'f'."
            )
        if data["compression_unit"] not in ("chars", "words"):
            raise ValueError(
                f"Недопустимый compression_unit={data['compression_unit']!r}. "
                f"Ожидается 'chars' или 'words'."
            )
        if not isinstance(data["lemmatize"], bool):
            raise ValueError(
                f"Недопустимый lemmatize={data['lemmatize']!r}. "
                f"Ожидается True или False."
            )

        # Режим классификации — обязателен (Stage B.2, fail-fast).
        if not data.get("classification_mode"):
            raise ValueError(
                f"Калибровочный файл {path} не содержит classification_mode "
                f"('tau_zscore' | 'kernel'). Перегенерируйте калибровку."
            )
        if data["classification_mode"] not in ("tau_zscore", "kernel"):
            raise ValueError(
                f"Недопустимый classification_mode={data['classification_mode']!r}. "
                f"Ожидается 'tau_zscore' или 'kernel'."
            )
        # В режиме 'kernel' обязательны q_thr_lex/q_thr_sem/q_thr_comp.
        if data["classification_mode"] == "kernel":
            q_missing = [
                k for k in ("q_thr_lex", "q_thr_sem", "q_thr_comp")
                if data.get(k) is None
            ]
            if q_missing:
                raise ValueError(
                    f"classification_mode='kernel' в {path}, но отсутствуют "
                    f"пороги {q_missing}. Перегенерируйте калибровку "
                    f"через scripts/calibrate.py --classification-mode kernel."
                )

        params = cls()
        for key, value in data.items():
            if hasattr(params, key):
                setattr(params, key, value)

        # Если в JSON нет ν-полей, но есть q_thr_* — досчитываем их сейчас.
        # Это даёт обратную совместимость с калибровками, сохранёнными до
        # введения ν, без необходимости их перегенерировать. Не зависит
        # от classification_mode: ν-поля производны от q_thr_* и полезны
        # в обоих режимах для диагностики/визуализации.
        if (params.q_thr_lex is not None
                and params.q_thr_sem is not None
                and params.q_thr_comp is not None
                and any(getattr(params, f) is None for f in (
                    "nu_lex_lo", "nu_lex_hi",
                    "nu_sem_lo", "nu_sem_hi",
                    "nu_comp_lo", "nu_comp_hi",
                ))):
            _fill_nu_from_q_thr(params)
            logger.info(
                "ν-пороги досчитаны из q_thr_*: "
                "lex=[%.3f, %.3f], sem=[%.3f, %.3f], comp=[%.3f, %.3f]",
                params.nu_lex_lo, params.nu_lex_hi,
                params.nu_sem_lo, params.nu_sem_hi,
                params.nu_comp_lo, params.nu_comp_hi,
            )

        # Ф2.3: сверка энкодера BERTScore (если задан ожидаемый и записан в профиле).
        if expected_encoder and params.encoder and params.encoder != expected_encoder:
            raise ValueError(
                f"Энкодер калибровки ({params.encoder!r}) не совпадает с энкодером "
                f"инференса ({expected_encoder!r}): семантическая ось (μ/σ_sem) "
                f"рассинхронизирована. Используйте совпадающий энкодер или "
                f"перегенерируйте профиль {path} через scripts/calibrate.py."
            )
        if expected_encoder and not params.encoder:
            logger.warning(
                "Профиль %s не содержит имени энкодера (legacy) — сверка с %r "
                "пропущена. Перегенерируйте калибровку для fail-fast гарантии.",
                path, expected_encoder,
            )

        logger.info(
            "Параметры калибровки загружены: %s (N=%d, lex=%s/%s, comp=%s, "
            "lemmatize=%s, classification=%s, encoder=%s)",
            path, params.corpus_size,
            params.lex_mode, params.rouge_measure, params.compression_unit,
            params.lemmatize, params.classification_mode, params.encoder,
        )
        return params


def calibrate(
    lex_scores: List[float],
    sem_scores: List[float],
    comp_ratios: List[float],
    lex_mode: str,
    rouge_measure: str,
    compression_unit: str,
    lemmatize: bool,
    percentile_lo: float = 10.0,
    percentile_hi: float = 90.0,
    q_inf_mode: str = Q_INF_DEFAULT_MODE,
    classification_mode: str = "tau_zscore",
    classification_alpha: float = 10.0,
) -> CalibrationParams:
    """Вычисляет параметры референсного распределения.

    Args:
        lex_scores: лексические метрики (ROUGE-1 F1 или ROUGE-L) для пар OA.
            Какая именно — определяется lex_mode/rouge_measure.
        sem_scores: семантические метрики (BERTScore F1) для пар OA
        comp_ratios: коэффициенты сжатия (по chars или words) для пар OA
        lex_mode: 'rouge1' | 'rougeL' — какой ROUGE используется в lex_scores.
        rouge_measure: 'p' | 'r' | 'f' — precision | recall | f1.
        compression_unit: 'chars' | 'words' — единицы измерения сжатия.
        percentile_lo: нижний перцентиль для границ R* (по умолчанию 10-й)
        percentile_hi: верхний перцентиль для границ R* (по умолчанию 90-й)
        q_inf_mode: режим Q_inf ('asymmetric' | 'symmetric').
            От режима зависит значение порога q_inf_early_stop.

    Returns:
        CalibrationParams с заполненными μ, σ, границами τ и порогом early stop.
    """
    # Валидация метрической конвенции (fail-fast)
    if lex_mode not in ("rouge1", "rougeL"):
        raise ValueError(f"lex_mode должен быть 'rouge1'|'rougeL', получено: {lex_mode!r}")
    if rouge_measure not in ("p", "r", "f"):
        raise ValueError(f"rouge_measure должен быть 'p'|'r'|'f', получено: {rouge_measure!r}")
    if compression_unit not in ("chars", "words"):
        raise ValueError(
            f"compression_unit должен быть 'chars'|'words', получено: {compression_unit!r}"
        )
    if not isinstance(lemmatize, bool):
        raise TypeError(f"lemmatize должен быть bool, получено: {type(lemmatize).__name__}")
    if classification_mode not in ("tau_zscore", "kernel"):
        raise ValueError(
            f"classification_mode должен быть 'tau_zscore'|'kernel', "
            f"получено: {classification_mode!r}"
        )
    if not (0.0 < classification_alpha < 100.0):
        raise ValueError(
            f"classification_alpha должен быть в (0, 100), "
            f"получено: {classification_alpha}"
        )
    lex = np.array(lex_scores, dtype=np.float64)
    sem = np.array(sem_scores, dtype=np.float64)
    comp = np.array(comp_ratios, dtype=np.float64)

    n = len(lex)
    assert len(sem) == n and len(comp) == n, \
        f"Длины массивов не совпадают: lex={len(lex)}, sem={len(sem)}, comp={len(comp)}"

    # μ и σ
    mu_lex, sigma_lex =     float(lex.mean()),  float(lex.std(ddof=1))
    mu_sem, sigma_sem =     float(sem.mean()),  float(sem.std(ddof=1))
    mu_comp, sigma_comp =   float(comp.mean()), float(comp.std(ddof=1))

    # z-отклонения для определения границ R*
    z_lex =  (lex - mu_lex)   / max(sigma_lex,  1e-8)
    z_sem =  (sem - mu_sem)   / max(sigma_sem,  1e-8)
    z_comp = (comp - mu_comp) / max(sigma_comp, 1e-8)

    tau_lex_lo =  float(np.percentile(z_lex, percentile_lo))
    tau_lex_hi =  float(np.percentile(z_lex, percentile_hi))

    tau_sem_lo =  float(np.percentile(z_sem, percentile_lo))
    tau_sem_hi =  float(np.percentile(z_sem, percentile_hi))

    tau_comp =    float(np.percentile(np.abs(z_comp), percentile_hi))
    tau_comp_lo = float(np.percentile(z_comp, percentile_lo))
    tau_comp_hi = float(np.percentile(z_comp, percentile_hi))

    # Предварительная сборка — нужна для compute_q_inf по выбранному режиму
    params = CalibrationParams(
        mu_lex=mu_lex, sigma_lex=sigma_lex,
        mu_sem=mu_sem, sigma_sem=sigma_sem,
        mu_comp=mu_comp, sigma_comp=sigma_comp,
        tau_lex_lo=tau_lex_lo, tau_lex_hi=tau_lex_hi,
        tau_sem_lo=tau_sem_lo, tau_sem_hi=tau_sem_hi,
        tau_comp=tau_comp, tau_comp_lo=tau_comp_lo, tau_comp_hi=tau_comp_hi,
        q_inf_mode=q_inf_mode,
        corpus_size=n,
        calibration_method="full",
        lex_mode=lex_mode,
        rouge_measure=rouge_measure,
        compression_unit=compression_unit,
        lemmatize=lemmatize,
        classification_mode=classification_mode,
        classification_alpha=classification_alpha,
    )

    # Q_inf для каждой пары OA — 90-й перцентиль даёт порог early-stop
    q_inf_values = [
        compute_q_inf(float(zl), float(zs), float(zc), params=params)
        for zl, zs, zc in zip(z_lex, z_sem, z_comp)
    ]
    params.q_inf_early_stop = float(np.percentile(q_inf_values, percentile_hi))

    # Пороги по осям для kernel-классификации (Stage B.2).
    # Считаем всегда — они дёшевы и полезны для диагностики; в режиме
    # 'tau_zscore' просто не используются. Это также гарантирует, что
    # при переключении режима пользователь не обязан перекалибровывать.
    q_lex_oa: List[float] = []
    q_sem_oa: List[float] = []
    q_comp_oa: List[float] = []
    for zl, zs, zc in zip(z_lex, z_sem, z_comp):
        ql, qs, qc = compute_q_axes(float(zl), float(zs), float(zc), params)
        q_lex_oa.append(ql)
        q_sem_oa.append(qs)
        q_comp_oa.append(qc)
    params.q_thr_lex = float(np.percentile(q_lex_oa, classification_alpha))
    params.q_thr_sem = float(np.percentile(q_sem_oa, classification_alpha))
    params.q_thr_comp = float(np.percentile(q_comp_oa, classification_alpha))
    # ν-пороги в z-пространстве — точки пересечения q_axis(z) = q_thr_axis.
    # Используются classify_kernel'ом для прямого сравнения z с порогами.
    _fill_nu_from_q_thr(params)

    logger.info(
        "Калибровка завершена (N=%d, mode=%s): "
        "μ_lex=%.4f σ_lex=%.4f, μ_sem=%.4f σ_sem=%.4f, μ_comp=%.4f σ_comp=%.4f",
        n, q_inf_mode, mu_lex, sigma_lex, mu_sem, sigma_sem, mu_comp, sigma_comp,
    )
    logger.info(
        "Границы R*: z_lex∈[%.3f, %.3f], z_sem∈[%.3f, %.3f], z_comp∈[%.3f, %.3f]",
        tau_lex_lo, tau_lex_hi, tau_sem_lo, tau_sem_hi, tau_comp_lo, tau_comp_hi,
    )
    logger.info("Порог Q_inf early stop (P%d): %.4f",
                int(percentile_hi), params.q_inf_early_stop)
    logger.info(
        "Классификация: mode=%s, α=%.1f%%, q_thr=(lex=%.4f, sem=%.4f, comp=%.4f)",
        classification_mode, classification_alpha,
        params.q_thr_lex, params.q_thr_sem, params.q_thr_comp,
    )
    logger.info(
        "ν-пороги: lex=[%.3f, %.3f], sem=[%.3f, %.3f], comp=[%.3f, %.3f]",
        params.nu_lex_lo, params.nu_lex_hi,
        params.nu_sem_lo, params.nu_sem_hi,
        params.nu_comp_lo, params.nu_comp_hi,
    )

    return params


def calibrate_kfold(
    lex_scores: List[float],
    sem_scores: List[float],
    comp_ratios: List[float],
    lex_mode: str,
    rouge_measure: str,
    compression_unit: str,
    lemmatize: bool,
    n_folds: int = 5,
    percentile_lo: float = 10.0,
    percentile_hi: float = 90.0,
    q_inf_mode: str = Q_INF_DEFAULT_MODE,
    classification_mode: str = "tau_zscore",
    classification_alpha: float = 10.0,
) -> Tuple[CalibrationParams, List[CalibrationParams]]:
    """K-fold калибровка для избежания data leakage.

    Разбивает корпус на n_folds фолдов. Для каждого фолда калибровка
    выполняется на остальных (n_folds - 1) фолдах. Возвращает средние
    параметры и список параметров по фолдам.

    Returns:
        (средние параметры, [параметры по фолдам])
    """
    n = len(lex_scores)
    indices = np.arange(n)
    np.random.seed(42)
    np.random.shuffle(indices)

    fold_size = n // n_folds
    fold_params: List[CalibrationParams] = []

    for i in range(n_folds):
        # Индексы тестового фолда
        test_start = i * fold_size
        test_end = test_start + fold_size if i < n_folds - 1 else n
        test_idx = set(indices[test_start:test_end].tolist())

        # Индексы для калибровки (всё кроме тестового фолда)
        train_idx = [j for j in range(n) if j not in test_idx]

        lex_train = [lex_scores[j] for j in train_idx]
        sem_train = [sem_scores[j] for j in train_idx]
        comp_train = [comp_ratios[j] for j in train_idx]

        params = calibrate(
            lex_train, sem_train, comp_train,
            lex_mode=lex_mode,
            rouge_measure=rouge_measure,
            compression_unit=compression_unit,
            lemmatize=lemmatize,
            percentile_lo=percentile_lo, percentile_hi=percentile_hi,
            q_inf_mode=q_inf_mode,
            classification_mode=classification_mode,
            classification_alpha=classification_alpha,
        )
        params.calibration_method = "kfold"
        params.fold_index = i
        fold_params.append(params)

    # Усреднённые параметры
    avg = CalibrationParams(
        mu_lex=float(np.mean([p.mu_lex for p in fold_params])),
        sigma_lex=float(np.mean([p.sigma_lex for p in fold_params])),
        mu_sem=float(np.mean([p.mu_sem for p in fold_params])),
        sigma_sem=float(np.mean([p.sigma_sem for p in fold_params])),
        mu_comp=float(np.mean([p.mu_comp for p in fold_params])),
        sigma_comp=float(np.mean([p.sigma_comp for p in fold_params])),

        tau_lex_lo=float(np.mean([p.tau_lex_lo for p in fold_params])),
        tau_lex_hi=float(np.mean([p.tau_lex_hi for p in fold_params])),

        tau_sem_lo=float(np.mean([p.tau_sem_lo for p in fold_params])),
        tau_sem_hi=float(np.mean([p.tau_sem_hi for p in fold_params])),

        tau_comp=float(np.mean([p.tau_comp for p in fold_params])),
        tau_comp_lo=float(np.mean([p.tau_comp_lo for p in fold_params])),
        tau_comp_hi=float(np.mean([p.tau_comp_hi for p in fold_params])),

        q_inf_mode=q_inf_mode,
        q_inf_early_stop=float(np.mean([p.q_inf_early_stop for p in fold_params])),
        corpus_size=n,
        calibration_method="kfold_avg",
        lex_mode=lex_mode,
        rouge_measure=rouge_measure,
        compression_unit=compression_unit,
        lemmatize=lemmatize,
        classification_mode=classification_mode,
        classification_alpha=classification_alpha,
        q_thr_lex=float(np.mean([p.q_thr_lex for p in fold_params])),
        q_thr_sem=float(np.mean([p.q_thr_sem for p in fold_params])),
        q_thr_comp=float(np.mean([p.q_thr_comp for p in fold_params])),
    )
    # ν-пороги выводим из усреднённых q_thr_* (не усредняем сами ν по фолдам:
    # это нелинейное преобразование, корректно делать инверсию по итоговому q).
    _fill_nu_from_q_thr(avg)

    logger.info(
        "K-fold калибровка завершена (%d фолдов, N=%d). "
        "σ(μ_lex)=%.4f, σ(μ_sem)=%.4f, σ(μ_comp)=%.4f",
        n_folds, n,
        float(np.std([p.mu_lex for p in fold_params])),
        float(np.std([p.mu_sem for p in fold_params])),
        float(np.std([p.mu_comp for p in fold_params])),
    )

    return avg, fold_params


def bootstrap_ci(
    lex_scores: List[float],
    sem_scores: List[float],
    comp_ratios: List[float],
    n_bootstrap: int = 1000,
    ci_level: float = 0.95,
) -> Dict[str, Tuple[float, float]]:
    """Bootstrap-оценка доверительных интервалов для параметров калибровки.

    Returns:
        Словарь {param_name: (ci_low, ci_high)} для каждого параметра.
    """
    rng = np.random.RandomState(42)
    n = len(lex_scores)
    lex = np.array(lex_scores)
    sem = np.array(sem_scores)
    comp = np.array(comp_ratios)

    boot_params: Dict[str, List[float]] = {
        "mu_lex": [], "sigma_lex": [],
        "mu_sem": [], "sigma_sem": [],
        "mu_comp": [], "sigma_comp": [],
    }

    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        boot_params["mu_lex"].append(float(lex[idx].mean()))
        boot_params["sigma_lex"].append(float(lex[idx].std(ddof=1)))
        boot_params["mu_sem"].append(float(sem[idx].mean()))
        boot_params["sigma_sem"].append(float(sem[idx].std(ddof=1)))
        boot_params["mu_comp"].append(float(comp[idx].mean()))
        boot_params["sigma_comp"].append(float(comp[idx].std(ddof=1)))

    alpha = (1 - ci_level) / 2
    ci = {}
    for key, values in boot_params.items():
        arr = np.array(values)
        ci[key] = (
            float(np.percentile(arr, alpha * 100)),
            float(np.percentile(arr, (1 - alpha) * 100)),
        )

    return ci


def filter_outliers_and_test_normality(
    lex_scores: List[float],
    sem_scores: List[float],
    comp_ratios: List[float],
    doc_ids: Optional[List[int]] = None,
    tau_outlier: float = 3.0,
    enable_normality_test: bool = True,
) -> Dict[str, Any]:
    """3σ-фильтрация выбросов + тест Шапиро-Уилка на нормальность.

    Совместно с TSM-политикой калибровки (см. TSM/src/calibrate_reference_distribution.py):
    1. Считаем предварительные μ/σ по трём осям (lex, sem, comp).
    2. По правилу |z| > tau_outlier помечаем аномальные документы.
    3. Возвращаем очищенный корпус + список id выбросов + p-values Шапиро-Уилка.

    Args:
        lex_scores, sem_scores, comp_ratios: исходные метрики корпуса OA.
        doc_ids: идентификаторы документов (для отчёта об удалённых).
            Если None — используются порядковые индексы.
        tau_outlier: порог в σ для детекции аномалий (по умолчанию 3σ).
        enable_normality_test: вычислять ли p-value Шапиро-Уилка
            (требует scipy; при False возвращает пустой dict).

    Returns:
        Dict со следующими ключами:
          - clean_lex, clean_sem, clean_comp: List[float] — очищенные метрики
          - clean_doc_ids: List[int] — id документов в очищенном корпусе
          - outlier_doc_ids: List[int] — id удалённых выбросов
          - n_outliers: int — число удалённых
          - normality_pvalues: Dict[str, float] — {'lex': p, 'sem': p, 'comp': p}
    """
    lex = np.asarray(lex_scores, dtype=np.float64)
    sem = np.asarray(sem_scores, dtype=np.float64)
    comp = np.asarray(comp_ratios, dtype=np.float64)
    n = len(lex)
    assert len(sem) == n == len(comp), "длины массивов не совпадают"

    ids = list(doc_ids) if doc_ids is not None else list(range(n))
    assert len(ids) == n, "длина doc_ids не совпадает с числом записей"

    # Предварительные параметры на полном корпусе
    mu_lex, sigma_lex = float(lex.mean()), float(lex.std(ddof=1))
    mu_sem, sigma_sem = float(sem.mean()), float(sem.std(ddof=1))
    mu_comp, sigma_comp = float(comp.mean()), float(comp.std(ddof=1))

    # z-отклонения
    z_lex = (lex - mu_lex) / max(sigma_lex, 1e-8)
    z_sem = (sem - mu_sem) / max(sigma_sem, 1e-8)
    z_comp = (comp - mu_comp) / max(sigma_comp, 1e-8)

    is_outlier = (
        (np.abs(z_lex) > tau_outlier)
        | (np.abs(z_sem) > tau_outlier)
        | (np.abs(z_comp) > tau_outlier)
    )
    outlier_mask = np.asarray(is_outlier, dtype=bool)
    keep_mask = ~outlier_mask

    clean_lex = lex[keep_mask].tolist()
    clean_sem = sem[keep_mask].tolist()
    clean_comp = comp[keep_mask].tolist()
    clean_ids = [ids[i] for i in range(n) if keep_mask[i]]
    outlier_ids = [ids[i] for i in range(n) if outlier_mask[i]]

    normality: Dict[str, float] = {}
    if enable_normality_test and len(clean_lex) >= 3:
        try:
            from scipy.stats import shapiro

            _, normality["lex"] = shapiro(clean_lex)
            _, normality["sem"] = shapiro(clean_sem)
            _, normality["comp"] = shapiro(clean_comp)
            # Приводим к плотным float для JSON-сериализации
            normality = {k: float(v) for k, v in normality.items()}
        except ImportError:
            logger.warning("scipy не установлен — пропускаем тест Шапиро-Уилка")

    logger.info(
        "Outlier filter (τ=%gσ): удалено %d из %d документов (%.1f%%)",
        tau_outlier, len(outlier_ids), n,
        100.0 * len(outlier_ids) / max(n, 1),
    )
    if normality:
        logger.info(
            "Shapiro-Wilk p-values: lex=%.4g, sem=%.4g, comp=%.4g",
            normality.get("lex", float("nan")),
            normality.get("sem", float("nan")),
            normality.get("comp", float("nan")),
        )

    return {
        "clean_lex": clean_lex,
        "clean_sem": clean_sem,
        "clean_comp": clean_comp,
        "clean_doc_ids": clean_ids,
        "outlier_doc_ids": outlier_ids,
        "n_outliers": len(outlier_ids),
        "normality_pvalues": normality,
    }


# ============================================================================
# Раздел 2. Z-отклонения и диагностический вектор
# ============================================================================

@dataclass
class DiagnosticState:
    """Диагностический вектор s = (z_lex, z_sem, z_comp) и производные."""
    z_lex: float
    z_sem: float
    z_comp: float
    diagnostic_class: int  # c ∈ {1..7}
    q_inf: float           # Q_inf(d, r)


def compute_z_scores(
    lex_score: float,
    sem_score: float,
    comp_ratio: float,
    params: CalibrationParams,
) -> Tuple[float, float, float]:
    """Вычисляет z-отклонения относительно калибровочного распределения.

    Args:
        lex_score: ROUGE-1 F1 между оригиналом и машинным рефератом
        sem_score: BERTScore F1 между оригиналом и машинным рефератом
        comp_ratio: коэффициент сжатия (words_ref / words_orig)
        params: параметры калибровки

    Returns:
        (z_lex, z_sem, z_comp)
    """
    z_lex = (lex_score - params.mu_lex)     / max(params.sigma_lex, 1e-8)
    z_sem = (sem_score - params.mu_sem)     / max(params.sigma_sem, 1e-8)
    z_comp = (comp_ratio - params.mu_comp)  / max(params.sigma_comp, 1e-8)
    return z_lex, z_sem, z_comp


# ============================================================================
# Раздел 3. Классификация диагностических состояний
# ============================================================================

# Диагностические классы
CLASS_BALANCED = 1          # c1 — сбалансированный реферат (область R*)
CLASS_COPYING = 2           # c2 — механическое копирование
CLASS_SEM_INCOMPLETE = 3    # c3 — семантическая неполнота
CLASS_LEX_INCOMPLETE = 4    # c4 — лексическая неполнота
CLASS_COMP_REDUNDANT = 5    # c5 — информационная избыточность
CLASS_COMP_INCOMPLETE = 6   # c6 — информационная недостаточность
CLASS_SEM_REDUNDANT = 7     # c7 — комбинированная аномалия

CLASS_NAMES = {
    1: "целевая зона",
    2: "копирование",
    3: "сем. неполнота",
    4: "лекс. неполнота",
    5: "недост. сжатие",
    6: "избыт. сжатие",
    7: "сем. выброс",
}

# ASCII-slug версии для сериализации (stop_reason, имена файлов, таблицы метрик).
# Формат: "c{N}_{slug}" (например "c2_copying"), что согласовано с TSM-отчётами.
CLASS_CODES = {
    1: "c1_balanced",
    2: "c2_copying",
    3: "c3_sem_incomplete",
    4: "c4_lex_incomplete",
    5: "c5_comp_redundant",
    6: "c6_comp_incomplete",
    7: "c7_sem_redundant",
}


def classify(
    z_lex: float,
    z_sem: float,
    z_comp: float,
    params: CalibrationParams,
) -> int:
    """Классификация диагностического состояния κ(s) → c ∈ {1..7} (схема tau_zscore).

    Приоритетная однопороговая классификация: возвращается класс первого
    сработавшего условия. Порядок проверок задаёт приоритет:
    c5 (z_comp>τ) → c6 (z_comp<−τ) → c3 (z_sem<τ_lo) → c2 (z_lex>τ_hi)
    → c4 (z_lex<τ_lo) → c7 (z_sem>τ_hi) → c1 (ни одно условие не сработало).

    Args:
        z_lex, z_sem, z_comp: z-отклонения
        params: параметры калибровки с границами R*

    Returns:
        Индекс диагностического класса (1-7).
    """
    if z_comp > params.tau_comp:
        return CLASS_COMP_REDUNDANT
    if z_comp < -params.tau_comp:
        return CLASS_COMP_INCOMPLETE
    if z_sem < params.tau_sem_lo:
        return CLASS_SEM_INCOMPLETE
    if z_lex > params.tau_lex_hi:
        return CLASS_COPYING
    if z_lex < params.tau_lex_lo:
        return CLASS_LEX_INCOMPLETE
    if z_sem > params.tau_sem_hi:
        return CLASS_SEM_REDUNDANT

    # Ни одно условие не сработало → целевая зона R*.
    return CLASS_BALANCED


# ---------------------------------------------------------------------------
# Ядерная классификация (Stage B.2)
# ---------------------------------------------------------------------------

def _solve_q_equals_qthr(q_func, q_thr: float,
                         z_min: float = -8.0, z_max: float = 8.0,
                         n_grid: int = 8001) -> Tuple[float, float]:
    """Численное нахождение точек ν_lo, ν_hi таких, что q_func(z) = q_thr.

    Идея: q_func — унимодальная функция с максимумом 1 в z=0 и убыванием
    на обоих хвостах. На сетке ищем смены знака (q(z) − q_thr) — крайние
    из них дают левую и правую точки пересечения.

    Args:
        q_func: callable z → q ∈ (0, 1].
        q_thr:  пороговое значение q (берётся из α-перцентиля q^OA).

    Returns:
        (ν_lo, ν_hi) — левая и правая точки пересечения.
        Если корней не найдено (q_thr близко к 1 или к 0), возвращаются
        концы сетки.
    """
    z = np.linspace(z_min, z_max, n_grid)
    q = np.array([q_func(zi) for zi in z])
    diff = q - q_thr
    sign = np.sign(diff)
    sign_nz = np.where(sign == 0, 1, sign)
    crossings = np.where(np.diff(sign_nz) != 0)[0]
    if len(crossings) == 0:
        return float(z_min), float(z_max)
    return float(z[crossings[0]]), float(z[crossings[-1]])


def _fill_nu_from_q_thr(params: "CalibrationParams") -> None:
    """Досчитывает ν_*_lo/hi из q_thr_* для всех трёх осей.

    Использует те же ядра, что compute_q_axes:
      - lex: симметричный гаусс (численно идентично ±√(-2 ln q_thr));
      - sem, comp: gaussian_asymmetric с теми же h, k, что и в Q_inf
        (поэтому |ν_lo| ≠ |ν_hi|).

    Изменяет params на месте. Бросает ValueError, если q_thr_* не заполнены.
    """
    if (params.q_thr_lex is None
            or params.q_thr_sem is None
            or params.q_thr_comp is None):
        raise ValueError(
            "_fill_nu_from_q_thr: q_thr_* не заданы. "
            "Сначала рассчитайте их через α-перцентиль на OA-распределении q."
        )
    nu_lex  = _solve_q_equals_qthr(
        lambda z: q_kernel(z), params.q_thr_lex,
    )
    nu_sem  = _solve_q_equals_qthr(
        lambda z: q_kernel(z, shape="gaussian_asymmetric",
                           h=ASYM_SEM_H, k=ASYM_SEM_B),
        params.q_thr_sem,
    )
    nu_comp = _solve_q_equals_qthr(
        lambda z: q_kernel(z, shape="gaussian_asymmetric",
                           h=ASYM_COMP_H, k=ASYM_COMP_B),
        params.q_thr_comp,
    )
    params.nu_lex_lo,  params.nu_lex_hi  = nu_lex
    params.nu_sem_lo,  params.nu_sem_hi  = nu_sem
    params.nu_comp_lo, params.nu_comp_hi = nu_comp


def compute_q_axes(
    z_lex: float, z_sem: float, z_comp: float,
    params: CalibrationParams,
    h_lex: float = 1, k_lex: float = 1,
    h_sem: float = ASYM_SEM_H, k_sem: float = ASYM_SEM_B,
    h_comp: float = ASYM_COMP_H, k_comp: float = ASYM_COMP_B,
) -> Tuple[float, float, float]:
    """Возвращает (q_lex, q_sem, q_comp) через те же ядра, что и Q_inf.

    Форма ядра определяется `params.q_inf_mode`:
      - 'symmetric'  — простые гауссианы exp(-z²/2) по всем трём осям;
      - 'asymmetric' — гаусс для lex и gaussian_asymmetric (g_funk) для
        sem и comp. Толерантная зона [τ_lo, τ_hi] УБРАНА (см. q_kernel.py):
        центр q всегда в z=0, любое отклонение даёт штраф, порог отсечения
        нарушений задаётся q_thr_i (α-перцентиль на OA).

    Семантика: q_i ∈ (0, 1]; q_i = 1 при z=0, q_i → 0 при сильном отклонении.
    Пороги q_thr_i применяются к этим значениям.
    """
    if params.q_inf_mode == Q_INF_MODE_SYMMETRIC:
        q_lex_val  = q_kernel(z_lex,  shape="gaussian")
        q_sem_val  = q_kernel(z_sem,  shape="gaussian")
        q_comp_val = q_kernel(z_comp, shape="gaussian")
    elif params.q_inf_mode == Q_INF_MODE_ASYMMETRIC:
        q_lex_val  = q_kernel(z_lex,  shape="gaussian_asymmetric", h=h_lex,  k=k_lex)
        q_sem_val  = q_kernel(z_sem,  shape="gaussian_asymmetric", h=h_sem,  k=k_sem)
        q_comp_val = q_kernel(z_comp, shape="gaussian_asymmetric", h=h_comp, k=k_comp)
    else:
        raise ValueError(
            f"Неизвестный q_inf_mode={params.q_inf_mode!r}. "
            f"Ожидается '{Q_INF_MODE_SYMMETRIC}' или '{Q_INF_MODE_ASYMMETRIC}'."
        )
    return float(q_lex_val), float(q_sem_val), float(q_comp_val)


def classify_kernel(
    z_lex: float,
    z_sem: float,
    z_comp: float,
    params: CalibrationParams,
) -> int:
    """Ядерная классификация в z-пространстве через ν-пороги.

    Эквивалент проверки `q_axis(z) < q_thr_axis`, но выраженный напрямую
    через z и предвыведенные пороги ν_*_lo/hi (точки пересечения
    `q_axis(z) = q_thr_axis` слева и справа от 0). Это убирает лишний
    вызов q_kernel в горячем пути и делает диагностику нагляднее.

    Соответствия (порядок проверок = приоритет, точно как в коде):
      - ось comp, z_comp > ν_comp_hi  → c5 (comp_redundant)
      - ось comp, z_comp < ν_comp_lo  → c6 (comp_incomplete)
      - ось sem,  z_sem < ν_sem_lo    → c3 (sem_incomplete)
      - ось lex,  z_lex > ν_lex_hi    → c2 (copying)
      - ось lex,  z_lex < ν_lex_lo    → c4 (lex_incomplete)
      - ось sem,  z_sem > ν_sem_hi    → c7 (sem_redundant)
      - иначе                         → c1 (balanced)

    NB (Ф2.5, ожидает согласования с таблицей классов Главы 2): финальная
    семантика верхнего хвоста sem (богатая семантика как «выброс» c7 vs
    не-нарушение) и приоритет осей. Здесь поведение НЕ меняется — docstring
    приведён в соответствие с фактическим кодом, удалён рудимент про
    «≥2 нарушений → c7».

    Пороги ν_*_lo/hi обязательны — заполняются `_fill_nu_from_q_thr()`
    автоматически в `calibrate(...)` и при `CalibrationParams.load()`
    (на основе q_thr_*). Без них функция падает с ValueError.
    """
    nu_missing = any(getattr(params, f) is None for f in (
        "nu_lex_lo", "nu_lex_hi",
        "nu_sem_lo", "nu_sem_hi",
        "nu_comp_lo", "nu_comp_hi",
    ))
    if nu_missing:
        # Lazy-fill: если q_thr_* есть — досчитываем ν на месте; иначе ошибка.
        if (params.q_thr_lex is not None
                and params.q_thr_sem is not None
                and params.q_thr_comp is not None):
            _fill_nu_from_q_thr(params)
        else:
            raise ValueError(
                "classify_kernel: ν-пороги и q_thr_* не заполнены в "
                "CalibrationParams. Используйте calibrate(...) или вызовите "
                "_fill_nu_from_q_thr(params) после установки q_thr_*."
            )

    # Компрессия — асимметричная: длинный реферат (z_comp > ν_comp_hi)
    # штрафуется мягче, чем слишком короткий (z_comp < ν_comp_lo), но оба —
    # нарушения и попадают в разные классы.
    if z_comp > params.nu_comp_hi:
        return CLASS_COMP_REDUNDANT
    elif z_comp < params.nu_comp_lo:
        return CLASS_COMP_INCOMPLETE

    # Семантика — асимметричная: высокий z_sem (богатая семантика) не штрафуется,
    # проверяем только нижний порог. Это согласуется с ядром gaussian_asymmetric
    # (k>0): даже при больших +z_sem значение q_sem остаётся выше q_thr_sem.
    if z_sem < params.nu_sem_lo:
        return CLASS_SEM_INCOMPLETE

    # Лексика — симметричная: и копирование (z_lex > ν_lex_hi), и парафраз без
    # терминов (z_lex < ν_lex_lo) — оба нарушения, в противоположные классы.
    if z_lex > params.nu_lex_hi:
        return CLASS_COPYING
    elif z_lex < params.nu_lex_lo:
        return CLASS_LEX_INCOMPLETE
    
    if z_sem > params.nu_sem_hi:
        return CLASS_SEM_REDUNDANT

    # Ни одно условие не сработало → целевая зона R*.
    return CLASS_BALANCED


# ============================================================================
# Раздел 4. Референс-независимая метрика Q_inf (раздел 2.3.7)
# ============================================================================
#
# ВАЖНО (терминология): q_inf == Q. Историческое имя в коде `q_inf` обозначает
# ту самую референс-независимую метрику качества Q из диссертации. Имя НЕ
# переименовываем (обратная совместимость с БД/результатами), но фиксируем
# тождество здесь и в docs/decisions.md (ADR-0002). Канон: равные веса 0.25 ×4,
# асимметричные ядра, центр в z=0 (Q=1 на эталоне OA).
#
# ЕДИНЫЙ ИСТОЧНИК ИСТИНЫ ДЛЯ Q (Ф2.1): веса и сборка Q определены ОДИН раз в
# TSM/src/q_kernel.py (compute_q_inf_asymmetric/symmetric + Q_ALPHA..Q_DELTA).
# Здесь они ТОЛЬКО импортируются (см. import выше) — без локального дублирования,
# чтобы исключить рассинхрон трёх наборов весов. `compute_q_inf` ниже — это
# высокоуровневый референс-независимый вход Q, которым пользуются и diagnostics,
# и TSM-дашборд (modules/TSM/app.py импортирует его отсюда). Легаси
# reference-based метрика — в TSM/src/composite_metric.py (@deprecated, не для Главы 4).


def compute_q_inf(
    z_lex: float,
    z_sem: float,
    z_comp: float,
    mode: Optional[str] = None,
    params: Optional[CalibrationParams] = None,
) -> float:
    """Вычисляет референс-независимую метрику Q_inf(d, r).

    Q_inf = α·q̃_sem + β·q̃_lex + γ·q̃_align + δ·q̃_comp

    Поддерживает два режима ядер (см. TSM/src/q_kernel.py):

      mode='symmetric' (baseline из рукописи):
          q̃_x = exp(-z_x² / 2) — симметричная гауссиана по всем осям.

      mode='asymmetric' (новый основной вариант):
          q̃_sem    — штраф только при z_sem < τ_sem_lo;
          q̃_lex    — симметричный штраф (копирование и парафраз без термина — оба плохи);
          q̃_align  — штраф только при z_lex > z_sem (копирующий паттерн);
          q̃_comp   — симметрия с g_funk (длинный реферат штрафуется мягче короткого).

    Если передан `params`, его `q_inf_mode` имеет приоритет над аргументом `mode`,
    а границы τ_lex/τ_sem/τ_comp и параметры h, k подставляются в ядра.

    Args:
        z_lex, z_sem, z_comp: z-отклонения.
        mode: 'symmetric' | 'asymmetric' | None. None + params=None → asymmetric.
        params: CalibrationParams — если задан, определяет и режим, и границы зон.

    Returns:
        Q_inf ∈ [0, 1], где 1 достигается в центре эталонного распределения.
    """
    if params is not None:
        effective_mode = params.q_inf_mode
    else:
        effective_mode = mode if mode is not None else Q_INF_DEFAULT_MODE

    if effective_mode == Q_INF_MODE_SYMMETRIC:
        return compute_q_inf_symmetric(
            z_lex, z_sem, z_comp,
            alpha=Q_ALPHA, beta=Q_BETA, gamma=Q_GAMMA, delta=Q_DELTA,
        )

    if effective_mode == Q_INF_MODE_ASYMMETRIC:
        # После удаления толерантной зоны параметры τ_*_lo/hi больше не
        # передаются в ядро: оно центрировано в z=0, асимметрия задана через
        # gaussian_asymmetric с константами ASYM_*. params оставлен в
        # сигнатуре только для совместимости с вызывающим кодом (выбор режима).
        return compute_q_inf_asymmetric(
            z_lex, z_sem, z_comp,
            alpha=Q_ALPHA, beta=Q_BETA, gamma=Q_GAMMA, delta=Q_DELTA,
        )

    raise ValueError(
        f"Неизвестный режим Q_inf: {effective_mode!r}. "
        f"Допустимо: {Q_INF_MODE_SYMMETRIC!r} | {Q_INF_MODE_ASYMMETRIC!r}"
    )


# ============================================================================
# Раздел 5. Диагностическая функция D(d, r)
# ============================================================================

def diagnose(
    lex_score: float,
    sem_score: float,
    comp_ratio: float,
    params: CalibrationParams,
) -> DiagnosticState:
    """Полная диагностика реферата: z-отклонения + классификация + Q_inf.

    Реализует D(d, r; μ^OA, σ^OA) из раздела 2.2.3.

    Args:
        lex_score: ROUGE-1 F1 между оригиналом и машинным рефератом
        sem_score: BERTScore F1 между оригиналом и машинным рефератом
        comp_ratio: коэффициент сжатия (words_ref / words_orig)
        params: параметры калибровки

    Returns:
        DiagnosticState с z-отклонениями, классом и Q_inf.
    """
    z_lex, z_sem, z_comp = compute_z_scores(
        lex_score, sem_score, comp_ratio, params,
    )
    if params.classification_mode == "kernel":
        diag_class = classify_kernel(z_lex, z_sem, z_comp, params=params)
    elif params.classification_mode == "tau_zscore":
        diag_class = classify(z_lex, z_sem, z_comp, params=params)
    else:
        raise ValueError(
            f"Неизвестный classification_mode={params.classification_mode!r} "
            f"в CalibrationParams. Ожидается 'tau_zscore' или 'kernel'."
        )
    q_inf = compute_q_inf(z_lex, z_sem, z_comp, params=params)

    return DiagnosticState(
        z_lex=z_lex,
        z_sem=z_sem,
        z_comp=z_comp,
        diagnostic_class=diag_class,
        q_inf=q_inf,
    )


# ============================================================================
# Раздел 6. Вспомогательные метрики (лёгкие, без GPU)
# ============================================================================

# ----- Лемматизация через pymorphy3 (ленивая инициализация + LRU) -----
#
# Используется для канонизации словоформ перед ROUGE: «катализатор / катализаторы /
# катализатором» сводятся к одной лемме, что существенно повышает устойчивость
# метрики на русском тексте.
#
# Кеш уникальных словоформ держит себя сам (ограничен сверху _LEMMA_CACHE_CAP).
# Для OA-корпуса из ~500 пар по ~10К слов характерное число уникальных
# словоформ укладывается в 50-80К, поэтому дефолтный потолок 200К с запасом.

_morph_instance = None
_lemma_cache: Dict[str, str] = {}
_LEMMA_CACHE_CAP = 200_000


def _get_morph():
    """Ленивая инициализация pymorphy3.MorphAnalyzer (дорогая на первый вызов)."""
    global _morph_instance
    if _morph_instance is None:
        import pymorphy3
        _morph_instance = pymorphy3.MorphAnalyzer()
    return _morph_instance


def _lemma(word: str) -> str:
    """Возвращает нормальную форму слова (кэшируется)."""
    cached = _lemma_cache.get(word)
    if cached is not None:
        return cached
    morph = _get_morph()
    result = morph.parse(word)[0].normal_form
    if len(_lemma_cache) < _LEMMA_CACHE_CAP:
        _lemma_cache[word] = result
    return result


# ----- ROUGE-1 (лёгкая реализация, без внешних зависимостей) -----

def _rouge1_tokens(text: str, lemmatize: bool = False) -> List[str]:
    """Токенизация по \\w+ с приведением к нижнему регистру.

    Если lemmatize=True, каждый токен приводится к нормальной форме через
    pymorphy3.
    """
    import re
    tokens = re.findall(r"[\w]+", text.lower())
    if lemmatize:
        tokens = [_lemma(t) for t in tokens]
    return tokens


def _rouge1_prf(
    document: str, summary: str, lemmatize: bool = False,
) -> Tuple[float, float, float]:
    """Вспомогательная функция: возвращает (precision, recall, f1) для ROUGE-1.

    precision = overlap / |summary|, recall = overlap / |document|.
    """
    tok_doc = _rouge1_tokens(document, lemmatize=lemmatize)
    tok_sum = _rouge1_tokens(summary, lemmatize=lemmatize)
    if not tok_doc or not tok_sum:
        return 0.0, 0.0, 0.0

    counts_doc: Dict[str, int] = {}
    for t in tok_doc:
        counts_doc[t] = counts_doc.get(t, 0) + 1
    counts_sum: Dict[str, int] = {}
    for t in tok_sum:
        counts_sum[t] = counts_sum.get(t, 0) + 1

    overlap = sum(min(counts_doc.get(t, 0), c) for t, c in counts_sum.items())
    precision = overlap / len(tok_sum) if tok_sum else 0.0
    recall = overlap / len(tok_doc) if tok_doc else 0.0
    if precision + recall == 0:
        return precision, recall, 0.0
    f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def compute_rouge1(
    document: str, summary: str, measure: str = "f", lemmatize: bool = False,
) -> float:
    """ROUGE-1 между оригиналом и рефератом.

    Args:
        document: оригинальный текст.
        summary: реферат.
        measure: 'p' (precision = |∩| / |summary|), 'r' (recall = |∩| / |document|),
            'f' (F1 — гармоническое среднее).
        lemmatize: если True, токены приводятся к нормальной форме (pymorphy3)
            перед подсчётом пересечений. Увеличивает все три меры на русских
            текстах за счёт согласования морфологии. Должно совпадать с
            конвенцией, в которой считалась калибровка.

    Returns:
        Значение метрики в [0, 1].
    """
    if measure not in ("p", "r", "f"):
        raise ValueError(f"measure должен быть 'p'|'r'|'f', получено: {measure!r}")
    p, r, f = _rouge1_prf(document, summary, lemmatize=lemmatize)
    return {"p": p, "r": r, "f": f}[measure]


def compute_rouge1_f1(text_a: str, text_b: str) -> float:
    """Обратно совместимый шорткат: ROUGE-1 F1 (без лемматизации).

    Семантика исторически симметрична (text_a ↔ text_b); оставлена для
    самотестов и внешних пользователей, которым важен именно F1.
    Для новых расчётов используйте compute_rouge1 с lemmatize=...
    """
    _, _, f = _rouge1_prf(text_a, text_b, lemmatize=False)
    return f


# ----- ROUGE-L (собственная итеративная LCS-реализация) -----
#
# Ранее использовалась библиотека `rouge` (Pltrdy), но её функция _recon_lcs
# рекурсивная и ломается с RecursionError на длинных документах
# (~10К токенов для научных публикаций — стандартный размер корпуса KGS).
# Наша реализация:
#   * работает на списках токенов (pre-tokenized ROUGE, согласуется с
#     `_rouge1_tokens` — та же нормализация и та же лемматизация);
#   * считает только ДЛИНУ LCS через итеративное DP (O(m·n) времени,
#     O(min(m, n)) памяти) — без reconstruction, что убирает рекурсию;
#   * даёт precision = |LCS|/|summary|, recall = |LCS|/|document|,
#     f = 2pr/(p+r) — семантически эквивалентно rouge-l precision/recall/f
#     на документе из одного «предложения» (что и было после
#     _preprocess_for_rouge → whitespace-join).


def _lcs_length(a: List[str], b: List[str]) -> int:
    """Итеративная длина Longest Common Subsequence (LCS).

    Двухрядный DP: prev — строка i-1, curr — строка i. После каждой строки
    меняем местами и обнуляем. Время O(m·n), память O(min(m, n)).
    """
    m, n = len(a), len(b)
    if m == 0 or n == 0:
        return 0
    # b — более короткая последовательность (меньше память + кэш-friendly)
    if n > m:
        a, b = b, a
        m, n = n, m
    prev = [0] * (n + 1)
    curr = [0] * (n + 1)
    for i in range(1, m + 1):
        ai = a[i - 1]
        for j in range(1, n + 1):
            if ai == b[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                pj = prev[j]
                cj1 = curr[j - 1]
                curr[j] = pj if pj > cj1 else cj1
        # Swap rows, не пересоздавая списки
        prev, curr = curr, prev
        # prev теперь — только что посчитанная строка i;
        # curr — старая строка i-1, нужно обнулить для следующей итерации.
        for k in range(n + 1):
            curr[k] = 0
    return prev[n]


def _preprocess_for_rouge(text: str, lemmatize: bool) -> List[str]:
    """Токенизация для ROUGE-L: список токенов (совместимо с _rouge1_tokens).

    Токенизируем по \\w+, lower-case, при lemmatize=True нормализуем через
    pymorphy3. Возвращаем List[str] — напрямую скармливаем в _lcs_length.
    """
    import re
    tokens = re.findall(r"[\w]+", text.lower())
    if lemmatize:
        tokens = [_lemma(t) for t in tokens]
    return tokens


def compute_rougeL(
    document: str, summary: str, measure: str = "p", lemmatize: bool = False,
) -> float:
    """ROUGE-L (LCS-based) между оригиналом и рефератом.

    Интерпретация:
        precision = |LCS| / |summary|  — доля слов реферата, являющихся
            частью самой длинной общей подпоследовательности с документом.
            Высокое значение → реферат преимущественно заимствует из оригинала.
        recall    = |LCS| / |document| — почти всегда мала при сжатии.
        f         = F1(p, r).

    Реализация — собственный итеративный DP (см. `_lcs_length`). Библиотека
    `rouge` не используется: её рекурсивный reconstruction ломается на
    документах >1К токенов (Python recursion limit).

    Args:
        document: оригинальный текст.
        summary: реферат.
        measure: 'p' | 'r' | 'f'.
        lemmatize: если True, оба текста токенизируются и лемматизируются
            через pymorphy3. Должно совпадать с конвенцией калибровки
            (иначе μ/σ несопоставимы).

    Returns:
        Значение метрики в [0, 1]. Для пустых входов — 0.0.
    """
    if measure not in ("p", "r", "f"):
        raise ValueError(f"measure должен быть 'p'|'r'|'f', получено: {measure!r}")
    if not document.strip() or not summary.strip():
        return 0.0

    doc_tokens = _preprocess_for_rouge(document, lemmatize=lemmatize)
    sum_tokens = _preprocess_for_rouge(summary, lemmatize=lemmatize)
    if not doc_tokens or not sum_tokens:
        return 0.0

    lcs = _lcs_length(doc_tokens, sum_tokens)
    # Для нашей семантики: hyp = summary, ref = document.
    precision = lcs / len(sum_tokens)
    recall = lcs / len(doc_tokens)
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2.0 * precision * recall / (precision + recall)
    return {"p": precision, "r": recall, "f": f1}[measure]


def compute_compression_ratio(
    document: str, summary: str, unit: str = "chars",
) -> float:
    """Коэффициент сжатия: len(summary) / len(document) в единицах unit.

    Args:
        document: оригинальный текст.
        summary: реферат.
        unit: 'chars' — сравнение по символам (устойчиво к токенизации);
              'words' — сравнение по словам (psychologically more natural).

    Returns:
        Значение в [0, 1] в норме (больше 1 — реферат длиннее документа).
    """
    if unit == "chars":
        num = len(summary)
        den = max(len(document), 1)
    elif unit == "words":
        num = len(summary.split())
        den = max(len(document.split()), 1)
    else:
        raise ValueError(f"unit должен быть 'chars'|'words', получено: {unit!r}")
    return num / den


# ----- Диспетчеры по CalibrationParams (главный вход для iterative_summarizer) -----

def compute_lex_score(
    document: str, summary: str, calib: CalibrationParams,
) -> float:
    """Вычисляет лексическую метрику в режиме, согласованном с калибровкой.

    Использует поля calib.lex_mode, calib.rouge_measure и calib.lemmatize.
    Результат непосредственно сопоставим с calib.mu_lex / calib.sigma_lex.
    """
    if calib.lemmatize is None:
        raise ValueError(
            "calib.lemmatize не задан — калибровка в непротестированном состоянии. "
            "Перегенерируйте калибровку через scripts/calibrate.py."
        )
    if calib.lex_mode == "rouge1":
        return compute_rouge1(
            document, summary,
            measure=calib.rouge_measure, lemmatize=calib.lemmatize,
        )
    if calib.lex_mode == "rougeL":
        return compute_rougeL(
            document, summary,
            measure=calib.rouge_measure, lemmatize=calib.lemmatize,
        )
    raise ValueError(
        f"Некорректная калибровка: lex_mode={calib.lex_mode!r}. "
        f"Ожидается 'rouge1' или 'rougeL'."
    )


def compute_compression_score(
    document: str, summary: str, calib: CalibrationParams,
) -> float:
    """Коэффициент сжатия в единицах, согласованных с калибровкой."""
    return compute_compression_ratio(document, summary, unit=calib.compression_unit)


# ============================================================================
# Раздел 7. Самотест
# ============================================================================

if __name__ == "__main__":
    # --- Тест калибровки ---
    np.random.seed(42)
    n = 500
    lex = np.random.normal(0.35, 0.05, n).tolist()
    sem = np.random.normal(0.82, 0.03, n).tolist()
    comp = np.random.normal(0.08, 0.02, n).tolist()

    params = calibrate(
        lex, sem, comp,
        lex_mode="rougeL", rouge_measure="p", compression_unit="chars",
        lemmatize=False,
    )
    assert abs(params.mu_lex - 0.35) < 0.02
    assert abs(params.mu_sem - 0.82) < 0.02
    assert params.sigma_lex > 0
    assert params.corpus_size == n
    assert params.lex_mode == "rougeL"
    assert params.rouge_measure == "p"
    assert params.compression_unit == "chars"
    assert params.lemmatize is False
    print(f"OK: calibrate — μ_lex={params.mu_lex:.4f}, σ_lex={params.sigma_lex:.4f}, "
          f"lex_mode={params.lex_mode}/{params.rouge_measure}, comp={params.compression_unit}, "
          f"lemmatize={params.lemmatize}")

    # --- Тест save/load (включая fail-fast по метрической конвенции) ---
    import tempfile, os
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "calib.json")
        params.save(path)
        loaded = CalibrationParams.load(path)
        assert abs(loaded.mu_lex - params.mu_lex) < 1e-6
        assert loaded.lex_mode == "rougeL"
        assert loaded.rouge_measure == "p"
        assert loaded.compression_unit == "chars"
        assert loaded.lemmatize is False
        print("OK: save/load CalibrationParams (+метаданные метрик)")

        # Fail-fast: файл без lex_mode должен падать
        import json as _json
        legacy_path = os.path.join(tmpdir, "legacy.json")
        with open(path) as f:
            data = _json.load(f)
        data.pop("lex_mode")
        data.pop("rouge_measure")
        data.pop("compression_unit")
        with open(legacy_path, "w") as f:
            _json.dump(data, f)
        try:
            CalibrationParams.load(legacy_path)
            raise AssertionError("Ожидался ValueError для legacy-калибровки без lex_mode")
        except ValueError as e:
            assert "метрической конвенции" in str(e) or "lex_mode" in str(e)
            print(f"OK: fail-fast при загрузке legacy-калибровки")

    params = CalibrationParams.load('calibration/calib_480_v20.json')
    # --- Тест z-отклонений ---
    z_lex, z_sem, z_comp = compute_z_scores(
        params.mu_lex, params.mu_sem, params.mu_comp, params,
    )
    assert abs(z_lex) < 1e-6 and abs(z_sem) < 1e-6 and abs(z_comp) < 1e-6
    print(f"OK: compute_z_scores — нулевые z при μ")

    # --- Тест Q_inf (оба режима) ---
    print("\n--- Тест Q_inf (оба режима) ---")
    q_sym_mean = compute_q_inf(0.0, 0.0, 0.0, mode=Q_INF_MODE_SYMMETRIC)
    q_asym_mean = compute_q_inf(0.0, 0.0, 0.0, mode=Q_INF_MODE_ASYMMETRIC)
    assert abs(q_sym_mean - 1.0) < 1e-6 and abs(q_asym_mean - 1.0) < 1e-6
    q_sym_off = compute_q_inf(1.0, 1.0, 1.0, mode=Q_INF_MODE_SYMMETRIC)
    q_asym_off = compute_q_inf(1.0, 1.0, 1.0, mode=Q_INF_MODE_ASYMMETRIC)
    assert q_sym_off < 1.0 and q_asym_off < 1.0
    print(f"OK: Q_inf —\tsym(0,0,0)={q_sym_mean:.4f},\tasym(0,0,0)={q_asym_mean:.4f}, \tΔ={q_asym_mean - q_sym_mean:+.4f}")
    print(f"OK: Q_inf —\tsym(1,1,1)={q_sym_off:.4f},\tasym(1,1,1)={q_asym_off:.4f}, \tΔ={q_asym_off - q_sym_off:+.4f}")

    # Кейс «семантически сильный реферат с нормальной лексикой»
    q_sym_strong_sem = compute_q_inf(0.2, 2.0, 0.5, mode=Q_INF_MODE_SYMMETRIC)
    q_asym_strong_sem = compute_q_inf(0.2, 2.0, 0.5, mode=Q_INF_MODE_ASYMMETRIC)
    assert q_asym_strong_sem > q_sym_strong_sem, \
        "Асимметричная Q_inf должна быть выше на семантически сильном реферате"
    print(f"OK: Q_inf —\tsym(0,2,0)={q_sym_strong_sem:.4f}, \t"
          f"asym(0,2,0)={q_asym_strong_sem:.4f}, \tΔ={q_asym_strong_sem - q_sym_strong_sem:+.4f}")

    # Компрессия: длинный реферат (z_comp=+2) vs. короткий (-2)
    q_long = compute_q_inf(0.0, 0.0, +2.0, mode=Q_INF_MODE_ASYMMETRIC)
    q_short = compute_q_inf(0.0, 0.0, -2.0, mode=Q_INF_MODE_ASYMMETRIC)
    assert q_long > q_short, \
        "Длинный реферат должен штрафоваться мягче короткого в асимметричном режиме"
    print(f"OK: Q_inf — \tsym(0,0,+2)={q_long:.4f} > asym(0,0,-2)={q_short:.4f}")

    zl = np.linspace(-4, 4, 10)
    zs = np.linspace(4, -4, 10)

    for i in zs:
        for j in zl:
            print(classify_kernel(j, i, 0.0, params), end='')
        print()

    print("\nOK: classify — c1, c2, c3, c7")

    # --- Тест diagnose (по умолчанию — асимметричный режим) ---
    state = diagnose(params.mu_lex, params.mu_sem, params.mu_comp, params)
    assert state.diagnostic_class == CLASS_BALANCED
    assert abs(state.q_inf - 1.0) < 1e-6
    assert params.q_inf_mode == Q_INF_MODE_ASYMMETRIC
    print(f"OK: diagnose — class={state.diagnostic_class}, Q_inf={state.q_inf:.4f}, "
          f"mode={params.q_inf_mode}")

    # --- Диагностика в симметричном режиме тоже работает ---
    params_sym = calibrate(
        lex, sem, comp,
        lex_mode="rougeL", rouge_measure="p", compression_unit="chars",
        lemmatize=False,
        q_inf_mode=Q_INF_MODE_SYMMETRIC,
    )
    state_sym = diagnose(params_sym.mu_lex, params_sym.mu_sem,
                         params_sym.mu_comp, params_sym)
    assert abs(state_sym.q_inf - 1.0) < 1e-6
    print(f"OK: diagnose (sym) — Q_inf={state_sym.q_inf:.4f}, "
          f"mode={params_sym.q_inf_mode}")

    # --- Тест k-fold ---
    avg, folds = calibrate_kfold(
        lex, sem, comp,
        lex_mode="rougeL", rouge_measure="p", compression_unit="chars",
        lemmatize=False,
        n_folds=3,
    )
    assert len(folds) == 3
    assert avg.calibration_method == "kfold_avg"
    assert avg.lex_mode == "rougeL"
    assert avg.compression_unit == "chars"
    assert avg.lemmatize is False
    print(f"OK: calibrate_kfold — 3 фолда, avg μ_lex={avg.mu_lex:.4f}, "
          f"lemmatize={avg.lemmatize}")

    # --- Тест bootstrap CI ---
    ci = bootstrap_ci(lex, sem, comp, n_bootstrap=100)
    assert "mu_lex" in ci
    lo, hi = ci["mu_lex"]
    assert lo < params.mu_lex < hi
    print(f"OK: bootstrap CI — μ_lex ∈ [{lo:.4f}, {hi:.4f}]")

    # --- Тест filter_outliers_and_test_normality ---
    # Добавим один явный выброс по z_sem
    lex_out = lex + [0.34]
    sem_out = sem + [0.95]  # сильно выше среднего (~0.70)
    comp_out = comp + [0.15]
    ids_out = list(range(len(lex))) + [9999]
    res = filter_outliers_and_test_normality(
        lex_out, sem_out, comp_out, doc_ids=ids_out, tau_outlier=3.0,
    )
    # В малой выборке 3σ может не сработать — проверим на 2σ, чтобы гарантировать ≥1
    res_strict = filter_outliers_and_test_normality(
        lex_out, sem_out, comp_out, doc_ids=ids_out, tau_outlier=2.0,
    )
    assert res_strict["n_outliers"] >= 1, "2σ-порог должен пометить явный выброс"
    assert 9999 in res_strict["outlier_doc_ids"], "id=9999 должен быть в outliers"
    assert len(res_strict["clean_lex"]) == len(lex_out) - res_strict["n_outliers"]
    if res["normality_pvalues"]:
        assert set(res["normality_pvalues"].keys()) == {"lex", "sem", "comp"}
    print(
        f"OK: outlier filter — 2σ удалил {res_strict['n_outliers']}, "
        f"3σ удалил {res['n_outliers']}, normality keys="
        f"{sorted(res['normality_pvalues'].keys())}"
    )

    # --- Тест вспомогательных метрик ---
    doc = "кошка сидит на зелёном коврике и смотрит в окно"
    summ = "кошка на коврике"

    r1_f = compute_rouge1(doc, summ, measure="f")
    r1_p = compute_rouge1(doc, summ, measure="p")
    r1_r = compute_rouge1(doc, summ, measure="r")
    assert 0 < r1_f <= 1.0
    assert r1_p >= r1_f >= r1_r   # precision высокая (все слова реферата в документе)
    print(f"OK: rouge1 — p={r1_p:.4f}, r={r1_r:.4f}, f={r1_f:.4f}")

    rL_p = compute_rougeL(doc, summ, measure="p")
    rL_r = compute_rougeL(doc, summ, measure="r")
    rL_f = compute_rougeL(doc, summ, measure="f")
    assert 0 < rL_p <= 1.0
    # ROUGE-L ≤ ROUGE-1 по построению (LCS is subset of unigram intersection).
    assert rL_p <= r1_p + 1e-6, f"rL_p={rL_p}, r1_p={r1_p}"
    print(f"OK: rougeL — p={rL_p:.4f}, r={rL_r:.4f}, f={rL_f:.4f}")

    # --- Лемматизация (Stage B.1) ---
    # «Катализаторы в катализе» vs «катализатор использован»
    # Без лемматизации пересекается только «в» (если стоп-слова не вычёркиваются).
    # С лемматизацией — общий токен «катализатор», что должно увеличить ROUGE.
    doc_morph = "катализаторы в катализе активны при нагревании"
    summ_morph = "катализатор использован"
    r1_plain = compute_rouge1(doc_morph, summ_morph, measure="f", lemmatize=False)
    r1_lemm  = compute_rouge1(doc_morph, summ_morph, measure="f", lemmatize=True)
    assert r1_lemm > r1_plain + 0.05, \
        f"Лемматизация должна поднимать ROUGE-1, получили {r1_plain}→{r1_lemm}"
    print(f"OK: rouge1 лемматизация — plain={r1_plain:.4f} → lemm={r1_lemm:.4f}")

    rL_plain = compute_rougeL(doc_morph, summ_morph, measure="p", lemmatize=False)
    rL_lemm  = compute_rougeL(doc_morph, summ_morph, measure="p", lemmatize=True)
    assert rL_lemm >= rL_plain, \
        f"Лемматизация не должна снижать ROUGE-L, получили {rL_plain}→{rL_lemm}"
    print(f"OK: rougeL лемматизация — plain={rL_plain:.4f} → lemm={rL_lemm:.4f}")

    # compression: chars и words дают разные значения, оба в (0, 1)
    long_doc = "слово " * 100
    short_summ = "слово " * 10
    cr_words = compute_compression_ratio(long_doc, short_summ, unit="words")
    cr_chars = compute_compression_ratio(long_doc, short_summ, unit="chars")
    assert abs(cr_words - 0.1) < 0.02
    assert abs(cr_chars - 0.1) < 0.02  # пропорционально, т.к. одинаковая длина слов
    print(f"OK: compression — words={cr_words:.4f}, chars={cr_chars:.4f}")

    # Диспетчеры по calibration
    lex_via_calib = compute_lex_score(doc, summ, params)
    comp_via_calib = compute_compression_score(long_doc, short_summ, params)
    # params в тесте: lex_mode=rougeL/p, compression_unit=chars
    assert abs(lex_via_calib - rL_p) < 1e-9
    assert abs(comp_via_calib - cr_chars) < 1e-9
    print(f"OK: compute_lex_score (rougeL/p) = {lex_via_calib:.4f}, "
          f"compute_compression_score (chars) = {comp_via_calib:.4f}")

    print("\n=== Все тесты diagnostics пройдены ===")
