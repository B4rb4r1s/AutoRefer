"""
_bridge.py — Подключение соседних модулей (TSM) и корневых пакетов (DATA, shared)
как namespace-пакетов.

KGS и TSM — две части одной диссертационной методики. После переезда (ADR-0003)
модули лежат в `AutoRefer/modules/{KGS,TSM,...}`, а data/shared — в корне репо.
Этот модуль добавляет в `sys.path` ОБА уровня:
  * каталог modules/  — чтобы резолвились соседние модули (`from TSM.src...`);
  * корень репозитория — чтобы резолвились `data` и `shared`.

Usage:
    from src import _bridge  # noqa: F401 — side-effect
    from TSM.src.q_kernel import q_kernel, g_funk
    from TSM.tsm_db import prepare_dataframe_from_db
    from shared.contracts.calibration import CalibrationProfile

Никаких `__init__.py` добавлять не требуется: с Python 3.3+ директории без
`__init__.py` автоматически становятся namespace-пакетами (PEP 420).
"""

import sys
from pathlib import Path

# .../AutoRefer/modules/KGS/src/_bridge.py
#   parents[2] = .../AutoRefer/modules   (соседние модули: TSM, KWE, portal)
#   parents[3] = .../AutoRefer           (корень: DATA, shared)
_HERE = Path(__file__).resolve()
_MODULES_ROOT = _HERE.parents[2]
_REPO_ROOT = _HERE.parents[3]

for _p in (_MODULES_ROOT, _REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# Экспортируем корни для диагностических целей (имя WORKSPACE_ROOT сохранено
# для обратной совместимости — теперь это корень репозитория).
WORKSPACE_ROOT = _REPO_ROOT
MODULES_ROOT = _MODULES_ROOT
