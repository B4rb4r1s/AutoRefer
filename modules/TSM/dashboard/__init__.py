"""Дашборд TSM (Dash + Plotly). Часть TSM, отдельный порт (8050).

Переиспользует ядро/калибровку/профили/БД из пакета `src` (математику не
дублирует). Бутстрап sys.path, чтобы `from src.* import ...` работал при любом cwd.
"""

import sys
from pathlib import Path

_TSM_ROOT = Path(__file__).resolve().parents[1]  # modules/TSM
if str(_TSM_ROOT) not in sys.path:
    sys.path.insert(0, str(_TSM_ROOT))
