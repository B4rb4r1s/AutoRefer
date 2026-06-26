"""Единый словарь типов сравнений (устраняет дубль из docs/plan.md §3.4).

Две исторические номенклатуры для одних и тех же трёх сравнений:
  * БД-канон (similarity_metrics.comparison_type, CHECK в data/schema.sql):
      text_vs_author | text_vs_machine | author_vs_machine
  * TSM-датафреймы (tsm_engine/app/composite_metric):
      OT-AR | OT-SR | AR-SR
Маппинг между ними раньше жил только в TSM/tsm_db.py. Теперь — здесь, как
единый источник истины.

Обозначения: ОТ — оригинальный текст, АР — авторский реферат, СР — машинный
(«сводный») реферат.
"""
from __future__ import annotations

from enum import Enum


class ComparisonType(str, Enum):
    """Канонический тип сравнения (значение совпадает с БД)."""

    TEXT_VS_AUTHOR = "text_vs_author"        # ОТ ↔ АР (OT-AR)
    TEXT_VS_MACHINE = "text_vs_machine"      # ОТ ↔ СР (OT-SR)
    AUTHOR_VS_MACHINE = "author_vs_machine"  # АР ↔ СР (AR-SR)


# Краткие TSM-коды, используемые в датафреймах/отчётах.
TSM_CODE_BY_TYPE: dict[ComparisonType, str] = {
    ComparisonType.TEXT_VS_AUTHOR: "OT-AR",
    ComparisonType.TEXT_VS_MACHINE: "OT-SR",
    ComparisonType.AUTHOR_VS_MACHINE: "AR-SR",
}

TYPE_BY_TSM_CODE: dict[str, ComparisonType] = {
    code: ctype for ctype, code in TSM_CODE_BY_TYPE.items()
}


def to_tsm_code(ctype: ComparisonType | str) -> str:
    """Канонический тип → краткий TSM-код (OT-AR/OT-SR/AR-SR)."""
    return TSM_CODE_BY_TYPE[ComparisonType(ctype)]


def from_tsm_code(code: str) -> ComparisonType:
    """Краткий TSM-код → канонический тип сравнения."""
    try:
        return TYPE_BY_TSM_CODE[code]
    except KeyError as e:  # noqa: BLE001
        raise ValueError(
            f"Неизвестный TSM-код сравнения: {code!r}. "
            f"Ожидается один из {sorted(TYPE_BY_TSM_CODE)}."
        ) from e
