"""config.py — значения по умолчанию TSM (бриф §1, §3, §10).

Все настройки читаются из окружения. TSM-специфичные ключи — с префиксом
``TSM_`` (напр. ``TSM_H_SEM``); два общих ключа совместимы с корневым
``.env.example``: ``DB_DSN`` и ``BERTSCORE_DEVICE``.

Канон (бриф §1): равные веса 0.25×4, асимметричные ядра, α-перцентиль
(по умолчанию 20). Метрическая конвенция (бриф §3): ROUGE-L precision по
леммам, BERTScore F1, сжатие в символах.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_TSM_ROOT = Path(__file__).resolve().parents[1]  # modules/TSM


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="TSM_",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Семантическая метрика (бриф §3, §10) ────────────────────────────
    # Дефолт — канонический энкодер. Для CPU/демо: cointegrated/rubert-tiny2.
    encoder: str = "ai-forever/ruRoberta-large"
    bertscore_device: str = Field(
        default="cpu",
        validation_alias=AliasChoices("BERTSCORE_DEVICE", "TSM_BERTSCORE_DEVICE"),
    )
    # Слой энкодера для BERTScore. None → авто: тюнингованный слой из карты
    # bert_score, иначе последний слой из конфига модели.
    bertscore_num_layers: Optional[int] = None

    # ── Гиперпараметры ядра (бриф §2, §10) ──────────────────────────────
    # Начальные значения; реальные берутся из калибровочного профиля.
    h_lex: float = 1.0    # лексическая ось симметрична
    h_sem: float = 2.0
    h_comp: float = 1.5
    beta: float = 2.0
    alpha: float = 20.0   # перцентиль отсечения

    # ── Метрическая конвенция (бриф §3) ─────────────────────────────────
    rouge: str = "rougeL"
    rouge_measure: str = "precision"
    compression_unit: str = "chars"
    lemmatize: bool = True

    # ── Хранилище и сервис ──────────────────────────────────────────────
    profiles_dir: Path = _TSM_ROOT / "profiles"
    # Строго этот DSN (без remote-first логики data/db.py). None → запись метрик
    # отключена (диагноз считается в памяти и возвращается в ответе).
    db_dsn: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("DB_DSN", "TSM_DB_DSN"),
    )
    port: int = 8020

    # ── Имена метрик в общей БД (действующая конвенция similarity_metrics) ─
    @property
    def metric_name_lex(self) -> str:
        return "ROUGE-L-P"

    @property
    def metric_name_sem(self) -> str:
        return "BERTScore-F1"

    @property
    def metric_name_comp(self) -> str:
        return f"compression_ratio_{self.compression_unit}"


settings = Settings()
