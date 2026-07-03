"""calibration.py — управление калибровкой профилей TSM (бриф §6).

Калибровка ПРИНАДЛЕЖИТ TSM: portal лишь даёт оператору задать параметры и
выборку пар «оригинал–авторский реферат» (фильтр source/tag), зовёт TSM
``/calibrate`` и отслеживает выполнение (фоновая задача, статус в БД). Считать
метрики и пороги portal не может и не должен.

Вызов TSM ``/calibrate`` синхронный и ДОЛГИЙ (BERTScore по корпусу), поэтому
исполняется в фоне. Прервать его на стороне TSM portal не может, так что
калибровка не отменяется на полпути (в отличие от прогонов/экспериментов).
Готовый профиль сразу доступен в ``/api/profiles`` и в настройках диагностики
(§4) — специального связывания не нужно.
"""

from __future__ import annotations

import logging

from .clients import UpstreamError

logger = logging.getLogger("portal.calibration")


def run_calibration(db, tsm, calibration_id: int, params: dict) -> None:
    """Запустить калибровку в TSM, ведя статус/итог в portal_runs.

    ``params`` передаются в TSM ``/calibrate`` КАК ЕСТЬ (владелец контракта —
    TSM); в ответе — ``profile_id`` и сводка (corpus_size, outliers_removed,
    method, normality_p), которая сохраняется в ``result``.
    """
    db.start_run(calibration_id)
    try:
        result = tsm.calibrate(params)
    except UpstreamError as exc:
        logger.warning("Калибровка %d: TSM недоступен: %s", calibration_id, exc)
        db.fail_run(calibration_id, str(exc))
        return
    except Exception as exc:                           # noqa: BLE001
        logger.exception("Калибровка %d: ошибка", calibration_id)
        db.fail_run(calibration_id, f"{type(exc).__name__}: {exc}")
        return
    db.finish_run(calibration_id, result)
    logger.info("Калибровка %d завершена: профиль %s",
                calibration_id, result.get("profile_id"))
