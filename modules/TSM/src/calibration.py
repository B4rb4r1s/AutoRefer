"""calibration.py — построение калибровочного профиля (бриф §4).

Разделено на:
  * `build_profile(...)` — ЧИСТАЯ математика (numpy/scipy), тестируется локально:
    итеративное 3σ → нормальность → (μ,σ) с ОПЦИОНАЛЬНЫМ k-fold → ОПЦИОНАЛЬНЫЙ
    бутстрэп-CI → пороги q_thr (α-перцентиль) и границы ν (q_kernel.solve_nu_bounds).
  * `calibrate(req)` — оркестратор (СЕРВЕР): читает пары ОТ–АР из БД по DB_DSN,
    считает базовые метрики (BERTScore → torch), пишет их в БД (ОТ–АР), строит
    профиль и сохраняет JSON.

k-fold и бутстрэп опциональны: `kfold < 2` → обычные mean/std; `bootstrap == 0` →
без доверительных интервалов (бриф §4: бутстрэп — «дополнительно»).
"""

from __future__ import annotations

import re
from hashlib import sha256
from pathlib import Path
from . import holdout
from datetime import date
from typing import Optional, Sequence

import numpy as np
from scipy import stats

from . import db
from . import q_kernel as qk
from .config import settings
from .metrics import (bertscore_f1_batch, calibration_layers, compression_ratio,
                      rouge_l_precision)
from .profile import (
    _atomic_json,
    AxisStats,
    CalibrationProfile,
    Hyperparams,
    MetricConvention,
    NuBounds,
    ProfileMeta,
    catalog_lock,
    service_encoder,
    profile_path,
    ProfileError,
    load_profile,
    save_profile,
)
from .schemas import CalibrateRequest, RawMetrics

AXES = ("lex", "sem", "comp")


# ── Шаги калибровки (чистая математика) ──────────────────────────────────

def iterative_3sigma(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Итеративное правило 3σ по всем осям до сходимости.

    Возвращает (keep_mask, removed_indices). Документ отсеивается, если хотя бы
    по одной оси выходит за ±3σ текущей (по оставшимся) выборки.
    """
    n = len(X)
    keep = np.ones(n, dtype=bool)
    while True:
        sub = X[keep]
        mu = sub.mean(axis=0)
        sd = sub.std(axis=0, ddof=1)
        sd_safe = np.where(sd > 0, sd, np.inf)  # вырожденная ось → не отсекаем
        within = np.all(np.abs(X - mu) <= 3.0 * sd_safe, axis=1)
        new_keep = keep & within
        if new_keep.sum() == keep.sum():
            break
        keep = new_keep
    return keep, np.where(~keep)[0]


def _normality(X: np.ndarray) -> dict[str, float]:
    """p-значения нормальности по осям (для отчётности; на метод не влияют)."""
    out: dict[str, float] = {}
    for i, ax in enumerate(AXES):
        col = X[:, i]
        n = len(col)
        try:
            if 3 <= n <= 5000:
                p = float(stats.shapiro(col).pvalue)
            elif n > 5000:
                p = float(stats.normaltest(col).pvalue)
            else:
                p = float("nan")
        except Exception:
            p = float("nan")
        if np.isfinite(p):
            out[ax] = p
    return out


def _estimate_mu_sigma(X: np.ndarray, kfold: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, str]:
    """(μ,σ) по осям. k-fold с усреднением по фолдам, если kfold>=2 и хватает данных."""
    if kfold and kfold >= 2 and len(X) >= kfold:
        idx = np.arange(len(X))
        np.random.default_rng(seed).shuffle(idx)
        mus, sds = [], []
        for fold in np.array_split(idx, kfold):
            sub = X[fold]
            mus.append(sub.mean(axis=0))
            sds.append(sub.std(axis=0, ddof=1))
        return np.mean(mus, axis=0), np.mean(sds, axis=0), "kfold_avg"
    return X.mean(axis=0), X.std(axis=0, ddof=1), "plain"


def _bootstrap_ci(X: np.ndarray, n_resamples: int, ci: float = 95.0) -> dict:
    """Бутстрэп-CI для μ по осям. Пусто, если n_resamples<=0."""
    if not n_resamples or n_resamples <= 0:
        return {}
    rng = np.random.default_rng(0)
    n = len(X)
    means = np.empty((n_resamples, 3))
    for b in range(n_resamples):
        means[b] = X[rng.integers(0, n, n)].mean(axis=0)
    lo = np.percentile(means, (100 - ci) / 2, axis=0)
    hi = np.percentile(means, 100 - (100 - ci) / 2, axis=0)
    return {
        "ci": ci,
        "mu_lo": {ax: float(lo[i]) for i, ax in enumerate(AXES)},
        "mu_hi": {ax: float(hi[i]) for i, ax in enumerate(AXES)},
    }


def build_profile(
    profile_id: str,
    samples: Sequence[Sequence[float]],
    *,
    h_sem: float,
    h_comp: float,
    beta: float,
    alpha: float,
    kfold: int,
    bootstrap: int,
    encoder: str,
    h_lex: float = 1.0,
    label: Optional[str] = None,
    lemmatization: bool = True,
    rouge: str = "rougeL",
    rouge_measure: str = "precision",
    compression_unit: str = "chars",
    sample_ids: Optional[Sequence] = None,
    fold_seed: int = 0,
) -> CalibrationProfile:
    """Собрать калибровочный профиль из выборки троек (s_lex, s_sem, s_comp)."""
    X = np.asarray(samples, dtype=float)
    if len(X) == 0:
        raise ValueError("пустая калибровочная выборка")
    if X.ndim != 2 or X.shape[1] != 3 or len(X) < 2 or not np.isfinite(X).all():
        raise ValueError("Для калибровки нужны как минимум две конечные тройки метрик")
    if sample_ids is not None and len(sample_ids) != len(X):
        raise ValueError("Число идентификаторов и троек различается")
    ids = list(sample_ids) if sample_ids is not None else list(range(len(X)))

    keep, removed_idx = iterative_3sigma(X)
    Xc = X[keep]
    removed_ids = [ids[i] for i in removed_idx.tolist()]

    if len(Xc) < 2 or (kfold >= 2 and len(Xc) < 2 * kfold):
        raise ValueError("Для выборочного σ нужны минимум два наблюдения в каждой части")
    normp = _normality(Xc)
    mu, sigma, method = _estimate_mu_sigma(Xc, kfold, fold_seed)
    boot = _bootstrap_ci(Xc, bootstrap)

    h = {"lex": h_lex, "sem": h_sem, "comp": h_comp}
    thr: dict[str, float] = {}
    nu: dict[str, NuBounds] = {}
    for i, ax in enumerate(AXES):
        if not np.isfinite(sigma[i]) or sigma[i] <= 0:
            raise ValueError(f"σ_{ax}=0 — вырожденная ось, калибровка невозможна")
        z = (Xc[:, i] - mu[i]) / sigma[i]
        q = np.array([qk.phi(float(zz), h[ax], beta) for zz in z])
        q_thr = float(np.percentile(q, alpha))
        thr[ax] = q_thr
        lo, hi = qk.solve_nu_bounds(h[ax], beta, q_thr)
        nu[ax] = NuBounds(lo=lo, hi=hi)

    return CalibrationProfile(
        profile_id=profile_id,
        label=label,
        created_at=date.today().isoformat(),
        metric_convention=MetricConvention(
            rouge=rouge, rouge_measure=rouge_measure,
            compression_unit=compression_unit,
            lemmatization=lemmatization, encoder=encoder,
        ),
        hyperparams=Hyperparams(h_lex=h_lex, h_sem=h_sem, h_comp=h_comp,
                                beta=beta, alpha=alpha),
        mu=AxisStats(lex=float(mu[0]), sem=float(mu[1]), comp=float(mu[2])),
        sigma=AxisStats(lex=float(sigma[0]), sem=float(sigma[1]), comp=float(sigma[2])),
        thresholds=AxisStats(lex=thr["lex"], sem=thr["sem"], comp=thr["comp"]),
        nu=nu,
        meta=ProfileMeta(
            corpus_size=len(Xc),
            method=method,
            normality_p=normp,
            outliers={"count": len(removed_ids), "ids": removed_ids},
            bootstrap_ci=boot,
        ),
    )


# ── Оркестратор (сервер: БД + метрики) ───────────────────────────────────

def _slug(text: str) -> str:
    return re.sub(r"[^0-9A-Za-zА-Яа-яЁё_.-]+", "_", text).strip("_") or "calib"


def calibrate(req: CalibrateRequest) -> CalibrationProfile:
    """Прочитать пары ОТ–АР из БД, посчитать метрики, построить и сохранить профиль."""
    if not settings.db_dsn:
        raise ValueError("DB_DSN не задан — калибровка требует доступ к БД")

    profile_id = req.update_profile or _slug(req.label or f"calib_{req.source}_{date.today().isoformat()}")
    path = profile_path(settings.profiles_dir, profile_id)
    previous = path.read_bytes() if path.exists() else None
    if req.update_profile and previous is None:
        raise ValueError("Обновляемый профиль не найден")
    if not req.update_profile and previous is not None:
        raise ValueError("ID уже занят. Задайте другую метку или выберите обновление профиля.")

    unit = settings.compression_unit
    if req.update_profile:
        try:
            old = load_profile(settings.profiles_dir, profile_id)
        except ProfileError:
            if not req.encoder:
                raise ValueError("Для восстановления профиля явно укажите энкодер")
        else:
            unit = old.metric_convention.compression_unit
            if old.meta.parameters.get("split"):
                raise ValueError("Разбиение уже зафиксировано. Создайте новый профиль.")
            defaults = dict(old.meta.parameters)
            if old.hyperparams:
                defaults.update(old.hyperparams.model_dump())
            defaults.update(encoder=old.metric_convention.encoder, label=old.label)
            req = CalibrateRequest.model_validate({**defaults, **req.model_dump(exclude_unset=True)})
    separate = req.test_ids is not None or req.test_size is not None
    if separate and req.update_profile:
        raise ValueError("Для отдельной тестовой выборки создайте новый профиль")
    pairs = db.read_calibration_pairs(settings.db_dsn, req.source, req.tag)
    if not pairs:
        raise ValueError(
            f"нет пар ОТ–АР для source={req.source!r}"
            + (f", tag={req.tag!r}" if req.tag else "")
        )

    encoder = (req.encoder or service_encoder()).strip()
    if not encoder:
        raise ValueError("Укажите энкодер BERTScore")
    plan = None
    if separate:
        pairs, plan = holdout.split(pairs, test_ids=req.test_ids, test_size=req.test_size,
                                    seed=req.split_seed)
        code = sha256()
        for src in sorted(Path(__file__).parent.glob("*.py")):
            code.update(src.name.encode() + src.read_bytes())
        plan.update(profile_id=profile_id, kfold=req.kfold, fold_seed=req.fold_seed,
                    code_sha256=code.hexdigest(), encoder=encoder, compression_unit=unit,
                    lemmatization=settings.lemmatize)
        plan["split_sha256"] = holdout.freeze(settings.profiles_dir, plan)
    # Holdout profiles never modify measurements of the historical corpus.
    writer = None if separate else db.get_writer()
    samples: list[tuple[float, float, float]] = []
    ids: list = []

    # Семантику (BERTScore) считаем ОДНИМ батчем по всем парам — иначе на
    # корпусе идёт перезагрузка/по-парный forward и калибровка тянется минутами.
    originals = [row["original_text"] or "" for row in pairs]
    summaries = [row["summary_text"] or "" for row in pairs]
    from .service import compression_target
    for original in originals:
        compression_target(original, unit, None)
    sem_scores = bertscore_f1_batch(originals, summaries, encoder=encoder)

    if len(sem_scores) != len(pairs):
        raise ValueError("Неполный ответ BERTScore")
    for row, orig, summ, s_sem in zip(pairs, originals, summaries, sem_scores):
        s_lex = rouge_l_precision(orig, summ, settings.lemmatize)
        s_comp = compression_ratio(orig, summ, unit)
        samples.append((s_lex, s_sem, s_comp))
        ids.append(row["publication_id"])
        if writer is not None:
            writer.write_base_metrics(
                row["publication_id"], row["abstract_id"],
                RawMetrics(lex=s_lex, sem=s_sem, comp=s_comp),
                comparison_type=db.COMPARISON_CALIBRATION, compression_unit=unit,
            )

    profile = build_profile(
        profile_id, samples,
        h_lex=req.h_lex, h_sem=req.h_sem, h_comp=req.h_comp,
        beta=req.beta, alpha=req.alpha,
        kfold=req.kfold, bootstrap=req.bootstrap,
        encoder=encoder, label=req.label, lemmatization=settings.lemmatize,
        sample_ids=ids, compression_unit=unit, fold_seed=req.fold_seed,
    )
    profile.metric_convention.num_layers = calibration_layers(encoder)
    profile.meta.parameters = {**req.model_dump(exclude={"update_profile"}), "encoder": encoder}
    if plan is not None:
        mask, _ = iterative_3sigma(np.asarray(samples))
        kept = [row for row, keep in zip(pairs, mask) if keep]
        plan.update(kept_ids=[r["publication_id"] for r in kept],
                    kept_topics=holdout.counts(kept), convention=profile.metric_convention.model_dump())
        plan["overlap_kept"] = sorted(set(plan["kept_ids"]) & set(plan["test_ids"]))
        profile.meta.parameters["split"] = plan
    with catalog_lock(settings.profiles_dir):
        current = path.read_bytes() if path.exists() else None
        if current != previous:
            raise ValueError("Профиль изменился во время калибровки. Повторите операцию.")
        save_profile(profile, settings.profiles_dir)
        if plan is not None:
            _atomic_json(path.parent / "splits" / (plan["split_sha256"] + ".result.json"),
                         dict(**plan, profile_sha256=sha256(path.read_bytes()).hexdigest()))
    return profile
