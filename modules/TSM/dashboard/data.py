"""data.py — данные для дашборда: БД → DataFrame, живая калибровка, перезапись.

Переиспускает наш код: `db` (чтение), `calibration.build_profile` (живая
калибровка), `q_kernel` (z/класс/Q), `metrics` (пересчёт). Математику не дублирует.
"""

from __future__ import annotations

from typing import Optional

from src import db
from src import metrics as M
from src import q_kernel as qk
from src.calibration import build_profile
from src.config import settings
from src.profile import CalibrationProfile, service_encoder

AXES = ("lex", "sem", "comp")
_MEASURE_WORD = {"p": "precision", "r": "recall", "f": "f1"}


def axis_thresholds(oa_df, mu, sigma, h_lex: float, h_sem: float, h_comp: float,
                    beta: float, alpha: float):
    """Пересчитать q_thr и ν по осям из OT-AR выборки (для интерактива «Ядро и проба»).

    mu/sigma — из профиля (AxisStats); h_*/β/α — текущие значения. Возвращает
    (q_thr: dict, nu: dict[str,{lo,hi}]).
    """
    import numpy as np
    h = {"lex": h_lex, "sem": h_sem, "comp": h_comp}
    cols = {"lex": "lexical", "sem": "semantic", "comp": "compression_ratio"}
    mus = {"lex": mu.lex, "sem": mu.sem, "comp": mu.comp}
    sgs = {"lex": sigma.lex, "sem": sigma.sem, "comp": sigma.comp}
    q_thr, nu = {}, {}
    for ax in AXES:
        if sgs[ax] == 0:
            continue
        z = (oa_df[cols[ax]].to_numpy() - mus[ax]) / sgs[ax]
        qv = np.array([qk.phi(float(zz), h[ax], beta) for zz in z])
        qt = float(np.percentile(qv, alpha))
        q_thr[ax] = qt
        lo, hi = qk.solve_nu_bounds(h[ax], beta, qt)
        nu[ax] = {"lo": lo, "hi": hi}
    return q_thr, nu


def classify_df(df, profile: CalibrationProfile):
    """Добавить к копии df столбцы z_lex/z_sem/z_comp/diag_class/q_inf."""
    mu, sg, hp = profile.mu, profile.sigma, profile.hyperparams
    nu = {ax: {"lo": profile.nu[ax].lo, "hi": profile.nu[ax].hi} for ax in AXES}
    df = df.copy()
    df["z_lex"] = (df["lexical"] - mu.lex) / sg.lex
    df["z_sem"] = (df["semantic"] - mu.sem) / sg.sem
    df["z_comp"] = (df["compression_ratio"] - mu.comp) / sg.comp

    classes, qs = [], []
    for zl, zs, zc in zip(df["z_lex"], df["z_sem"], df["z_comp"]):
        q, _ = qk.quality(zl, zs, zc, hp.h_lex, hp.h_sem, hp.h_comp, hp.beta)
        classes.append(qk.classify(zl, zs, zc, nu))
        qs.append(q)
    df["diag_class"] = classes
    df["q_inf"] = qs
    return df


def calibrate(
    df, *, h_lex: float = 1.0, h_sem: float, h_comp: float, beta: float, alpha: float,
    lex_mode: str, rouge_measure: str, comp_unit: str,
    encoder: Optional[str] = None, label: Optional[str] = None,
) -> CalibrationProfile:
    """df из db.read_metrics_dataframe → профиль живой калибровки (на OT-AR).

    Без k-fold/бутстрэпа для скорости. Классификацию делать отдельно (classify_df).
    """
    oa = df[df["comparison"] == "OT-AR"]
    if len(oa) < 2:
        raise ValueError("недостаточно пар ОТ–АР для калибровки")
    samples = oa[["lexical", "semantic", "compression_ratio"]].to_numpy()
    return build_profile(
        label or "dashboard_live", samples,
        h_lex=h_lex, h_sem=h_sem, h_comp=h_comp, beta=beta, alpha=alpha,
        kfold=0, bootstrap=0,
        encoder=encoder or service_encoder(), label=label,
        lemmatization=settings.lemmatize,
        rouge=lex_mode, rouge_measure=_MEASURE_WORD.get(rouge_measure, rouge_measure),
        compression_unit=comp_unit,
    )


def calibrate_and_classify(df, **kw) -> tuple[CalibrationProfile, "object"]:
    """Совместимость/удобство: профиль + классифицированный df одним вызовом."""
    profile = calibrate(df, **kw)
    return profile, classify_df(df, profile)


def recompute_overwrite(
    dsn: str, source: str, abstract_type: str,
    tag: Optional[str] = None, encoder: Optional[str] = None,
) -> int:
    """Пересчитать базовые метрики и ПЕРЕЗАПИСАТЬ в БД (тяжёлый путь, BERTScore).

    abstract_type='author' → ОТ–АР (text_vs_author); 'machine' → ОТ–СР (text_vs_machine).
    Возвращает число обработанных пар.
    """
    pairs = db.read_text_pairs(dsn, source, abstract_type, tag)
    writer = db.MetricsWriter(dsn)
    comparison = (db.COMPARISON_CALIBRATION if abstract_type == "author"
                  else db.COMPARISON_DIAGNOSIS)
    enc = encoder or service_encoder()
    n = 0
    for row in pairs:
        orig, summ = row["original_text"] or "", row["summary_text"] or ""
        metrics = M.RawMetrics(
            lex=M.rouge_l_precision(orig, summ, settings.lemmatize),
            sem=M.bertscore_f1(orig, summ, encoder=enc),
            comp=M.compression_ratio_chars(orig, summ),
        )
        writer.write_base_metrics(row["publication_id"], row["abstract_id"],
                                  metrics, comparison_type=comparison)
        n += 1
    return n
