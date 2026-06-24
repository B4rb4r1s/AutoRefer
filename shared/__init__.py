"""shared — общие контракты и типы AutoRefer (Фаза 1, contract-first).

Пакет НЕ тянет тяжёлых зависимостей (только pydantic + stdlib), чтобы его можно
было импортировать и в портале, и в раннере экспериментов, и в скриптах
экспорта OpenAPI без stanza/torch.

Здесь — единый источник истины для:
  * типов сравнений (БД ↔ TSM-коды), см. contracts.comparisons;
  * схемы калибровочного профиля,             contracts.calibration;
  * контрактов API KWE/KGS,                    contracts.kwe / contracts.kgs;
  * манифеста эксперимента E1–E5,              contracts.experiment.
"""
from __future__ import annotations

# Семантическая версия набора контрактов (Фаза 1: «контракты версионированы»).
CONTRACTS_VERSION = "1.0.0"
