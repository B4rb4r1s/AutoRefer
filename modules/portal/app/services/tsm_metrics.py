"""Обёртка над TSM/metrics_compute.py для портала.

Загружает модуль через importlib.util из заданного пути, чтобы избежать
конфликта имён (в каталоге TSM/ есть `app.py` и `db.py`, которые могли бы
перекрыть одноимённые модули портала через sys.path).

В отличие от прежней версии — НЕ зовёт `compute_all_metrics`, а вызывает
индивидуальные `compute_*` функции по подмножеству. Это:
  * не запускает BLEURT/TF без необходимости;
  * корректно учитывает галочку «считать BERTScore» в форме.
"""
from __future__ import annotations

import importlib.util
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_TSM_PATH = Path(os.getenv("TSM_PATH", "/app/tsm"))

_mc = None  # модуль metrics_compute
_AVAILABLE = False


def _try_load() -> None:
    global _mc, _AVAILABLE
    target = _TSM_PATH / "metrics_compute.py"
    if not target.exists():
        logger.warning("TSM metrics_compute.py не найден по пути %s", target)
        return
    try:
        spec = importlib.util.spec_from_file_location(
            "_autorefer_tsm_metrics", str(target),
        )
        if spec is None or spec.loader is None:
            return
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _mc = mod
        _AVAILABLE = True
    except Exception as e:  # noqa: BLE001
        logger.warning("Не удалось загрузить TSM metrics_compute: %s", e)


_try_load()


def is_available() -> bool:
    return _AVAILABLE


def bertscore_available() -> bool:
    """Установлен ли пакет bert_score в текущем окружении портала."""
    try:
        import bert_score  # noqa: F401
        return True
    except ImportError:
        return False


# Все имена метрик, которые умеет считать TSM
ALL_METRICS = {"rouge", "bleu", "chrf", "meteor", "bertscore", "bleurt"}
LIGHT_METRICS = {"rouge", "bleu", "chrf", "meteor"}


def _compute_block(
    reference: str,
    hypothesis: str,
    subset: set[str],
    device: str,
) -> dict[str, Any]:
    """Считает метрики для пары (reference, hypothesis), только из subset."""
    out: dict[str, Any] = {}
    if "rouge" in subset:
        out["rouge"] = _mc.compute_rouge(reference, hypothesis)
    if "bleu" in subset:
        out["bleu"] = _mc.compute_bleu(reference, hypothesis)
    if "chrf" in subset:
        out["chrf"] = _mc.compute_chrf(reference, hypothesis)
    if "meteor" in subset:
        out["meteor"] = _mc.compute_meteor(reference, hypothesis)
    if "bertscore" in subset:
        out["bertscore"] = _mc.compute_bertscore(reference, hypothesis, device=device)
    if "bleurt" in subset:
        out["bleurt"] = _mc.compute_bleurt(reference, hypothesis)
    return out


def compute(
    source: str,
    summary: str,
    reference: str | None = None,
    device: str = "cpu",
    metrics_subset: set[str] | None = None,
) -> dict[str, Any]:
    """Вычислить метрики source-vs-summary (опц. reference-vs-summary).

    metrics_subset: подмножество имён ('rouge','bleu','chrf','meteor',
                    'bertscore','bleurt'). Если None — все лёгкие метрики
                    (без BERTScore и BLEURT).
    """
    if not _AVAILABLE or _mc is None:
        return {
            "available": False,
            "error": f"TSM metrics_compute недоступен (TSM_PATH={_TSM_PATH})",
        }

    subset = set(metrics_subset) if metrics_subset is not None else set(LIGHT_METRICS)
    subset &= ALL_METRICS  # отсекаем неизвестные

    notes: list[str] = []
    if "bertscore" in subset and not bertscore_available():
        notes.append(
            "BERTScore запрошен, но пакет bert_score не установлен в "
            "контейнере портала — пересоберите образ с --build-arg WITH_BERTSCORE=1."
        )
        subset.discard("bertscore")

    result: dict[str, Any] = {
        "available": True,
        "ot_sr": _compute_block(source, summary, subset, device),
        "ar_sr": None,
        "compression_ratio": _mc.compute_compression_ratio(source, summary),
        "lengths": {
            "source": len(source),
            "summary": len(summary),
            "reference": len(reference) if reference else None,
        },
    }

    if reference and reference.strip():
        result["ar_sr"] = _compute_block(reference, summary, subset, device)

    if notes:
        result["notes"] = notes

    return result
