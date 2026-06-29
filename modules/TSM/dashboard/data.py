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
from src.profile import CalibrationProfile

AXES = ("lex", "sem", "comp")
_MEASURE_WORD = {"p": "precision", "r": "recall", "f": "f1"}


def _classify_df(df, profile: CalibrationProfile):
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


def calibrate_and_classify(
    df, *, h_sem: float, h_comp: float, beta: float, alpha: float,
    lex_mode: str, rouge_measure: str, comp_unit: str,
    encoder: Optional[str] = None, label: Optional[str] = None,
) -> tuple[CalibrationProfile, "object"]:
    """df из db.read_metrics_dataframe → (профиль живой калибровки, df со z/классами).

    Калибровка на OT-AR (3σ + перцентильные пороги, без k-fold/бутстрэпа для скорости).
    """
    oa = df[df["comparison"] == "OT-AR"]
    if len(oa) < 2:
        raise ValueError("недостаточно пар ОТ–АР для калибровки")
    samples = oa[["lexical", "semantic", "compression_ratio"]].to_numpy()
    profile = build_profile(
        label or "dashboard_live", samples,
        h_sem=h_sem, h_comp=h_comp, beta=beta, alpha=alpha,
        kfold=0, bootstrap=0,
        encoder=encoder or settings.encoder, label=label,
        lemmatization=settings.lemmatize,
        rouge=lex_mode, rouge_measure=_MEASURE_WORD.get(rouge_measure, rouge_measure),
        compression_unit=comp_unit,
    )
    return profile, _classify_df(df, profile)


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
    enc = encoder or settings.encoder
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
