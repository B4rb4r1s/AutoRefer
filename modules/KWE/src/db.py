"""
Доступ к общей БД проекта — реэкспорт `Database` из корневого `data/db.py`
(бриф §8: все модули читают/пишут через общий слой данных).

Каталог `data/` ищется вверх по дереву от этого файла — работает и в
локальной раскладке (modules/KWE), и в контейнерной (/app).
"""
import sys
from pathlib import Path


def _find_data_dir() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "data"
        if (candidate / "db.py").exists():
            return candidate
    raise ImportError(
        "Каталог data/ с db.py не найден вверх по дереву от " + str(here))


_data_dir = _find_data_dir()
if str(_data_dir) not in sys.path:
    sys.path.insert(0, str(_data_dir))

from db import Database  # noqa: E402,F401
