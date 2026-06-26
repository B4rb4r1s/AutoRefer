"""
config.py — Конфигурация для KGS (Keyword-Guided Summarization).

Загружает параметры из YAML, предоставляет типизированный доступ через dataclass.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class ModelConfig:
    name: str = "Qwen/Qwen2.5-7B-Instruct"
    max_seq_len: int = 32768
    torch_dtype: str = "bfloat16"
    cache_dir: str = ".hf_cache"
    enable_thinking: bool = False


@dataclass
class DatabaseConfig:
    host: str = "10.36.60.78"
    port: int = 5533
    dbname: str = "articles"
    user: str = "user"
    password: str = "1234"

    @property
    def dsn(self) -> str:
        return (
            f"postgresql://{self.user}:{self.password}"
            f"@{self.host}:{self.port}/{self.dbname}"
        )


@dataclass
class KeywordsConfig:
    source: str = "author"                # "author" или "extracted"
    extraction_method: Optional[str] = None  # имя метода (для source="extracted")
    max_keywords: int = 20
    min_score: float = 0.0


@dataclass
class PromptConfig:
    system_prompt_base: str = (
        "Ты — опытный научный редактор. Твоя задача — составить краткий реферат "
        "научной статьи на русском языке. Реферат должен:\n"
        "1) передавать цель исследования, методы, результаты и выводы;\n"
        "2) быть написан в безличной научной форме;\n"
        "3) содержать от 100 до 200 слов;\n"
        "4) не содержать ничего кроме самого текста реферата — "
        "никаких заголовков, нумерованных пунктов, пояснений."
    )
    system_prompt_keywords_addendum: str = (
        "\nОпирайся на Ключевые слова из запроса пользователя:\n"
        "- вес показывает, насколько слово важно для текста реферата;\n"
        "- допускается использовать НЕ ВСЕ ключевые слова, а только необходимые."
    )


@dataclass
class GenerationConfig:
    max_new_tokens: int = 800
    min_new_tokens: int = 30
    temperature: float = 0.3
    top_p: float = 0.9
    top_k: int = 40
    repetition_penalty: float = 1.1
    do_sample: bool = True
    num_beams: int = 1

    # Связь theta.target_words с model.generate(): если enforce_length=True
    # и theta.target_words задан, max_new_tokens/min_new_tokens вычисляются
    # как (target ± length_buffer_words) * tokens_per_word с safety floor 30.
    # Это даёт реальный контроль длины (а не только текстовый хинт в промпте),
    # но буфер достаточно широк, чтобы диагностика c5/c6 не теряла сигнал
    # переполнения/недостатка длины.
    enforce_length: bool = True
    length_buffer_words: int = 100
    tokens_per_word: float = 2.0


@dataclass
class MetricsConfig:
    # Энкодер BERTScore (семантическая ось). Канон Ф2.3 — русскоязычный.
    # Имя записывается в калибровочный профиль (CalibrationParams.encoder); при
    # загрузке профиля имя сверяется с этим значением (fail-fast), чтобы μ/σ
    # семантической оси не рассинхронились с энкодером на инференсе.
    bertscore_encoder: str = "ai-forever/ruRoberta-large"
    # Fallback: если bertscore_encoder пуст, BERTScore выбирает дефолт по языку.
    bertscore_lang: str = "ru"
    # num_layers для нестандартного model_type (ruRoberta-large нет в дефолтной
    # карте bert_score). None → bert_score выберет сам (для известных моделей).
    bertscore_num_layers: Optional[int] = None


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    keywords: KeywordsConfig = field(default_factory=KeywordsConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)


def _apply_dict(dc: Any, d: Dict[str, Any]) -> None:
    """Рекурсивно обновляет поля dataclass из словаря."""
    for k, v in d.items():
        if hasattr(dc, k):
            setattr(dc, k, v)


def load_config(
    path: str | Path,
    overrides: Optional[Dict[str, Any]] = None,
) -> Config:
    """Загружает конфигурацию из YAML с опциональными override'ами.

    Overrides: "section.key=value" → {"section.key": value}
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    cfg = Config()

    for section_name in ("model", "database", "keywords", "prompt", "generation", "metrics"):
        section_data = raw.get(section_name, {})
        if section_data:
            _apply_dict(getattr(cfg, section_name), section_data)

    if overrides:
        for key, value in overrides.items():
            if "." in key:
                section, attr = key.split(".", 1)
                if hasattr(cfg, section):
                    setattr(getattr(cfg, section), attr, value)
            else:
                for section_name in ("model", "database", "keywords", "prompt", "generation", "metrics"):
                    sec = getattr(cfg, section_name)
                    if hasattr(sec, key):
                        setattr(sec, key, value)
                        break

    return cfg


def parse_overrides(args: list[str]) -> Dict[str, Any]:
    """Парсит CLI-аргументы вида key=value в словарь."""
    overrides = {}
    for arg in args:
        if "=" not in arg:
            continue
        key, val = arg.split("=", 1)
        # Попытка привести к числу/bool
        if val.lower() in ("true", "false"):
            val = val.lower() == "true"
        else:
            try:
                val = int(val)
            except ValueError:
                try:
                    val = float(val)
                except ValueError:
                    pass
        overrides[key] = val
    return overrides
