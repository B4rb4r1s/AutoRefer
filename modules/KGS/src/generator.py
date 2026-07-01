"""generator.py — интерфейс генератора (изоляция LLM, бриф §3).

Все обращения к модели — за ОДНОЙ сигнатурой `generate(messages, decoding) -> text`.
Цикл (loop.py) не содержит прямых обращений к модели.

Ф0: рабочий ``DummyGenerator`` (фиксированные ответы для тестов логики без GPU)
и СКЕЛЕТ ``TransformersGenerator`` (тело — Ф1: AutoModelForCausalLM, bfloat16,
конфигурируемое устройство). ``ModelRegistry`` перечисляет доступные/загруженные
модели для /models и /load_model.
"""

from __future__ import annotations

from typing import Dict, List, Protocol

# Перечень моделей, которые планируется поддерживать (пополняется; бриф §12.3).
DEFAULT_AVAILABLE_MODELS = [
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen3-8B",
    "ai-sage/GigaChat3-10B-A1.8B-bf16",
    "yandex/YandexGPT-5-Lite-8B-instruct",
    "google/gemma-3-4b-it",
]


class Generator(Protocol):
    """Единая точка вызова локальной LLM (бриф §3)."""

    id: str
    backend: str

    def generate(self, messages: List[Dict[str, str]], decoding: dict) -> str: ...


class DummyGenerator:
    """Заглушка генератора: детерминированный реферат без модели (бриф §9).

    Длину подгоняет под hint `decoding['max_new_tokens']` / целевую длину, если
    передана, — этого достаточно, чтобы dummy-TSM выдавал разные классы и
    политика реагировала. Реальной генерации нет.
    """

    backend = "dummy"

    _SENTENCE = (
        "В работе рассматривается предметная область и предлагается метод "
        "решения поставленной задачи с описанием результатов."
    )

    def __init__(self, model_id: str = "dummy"):
        self.id = model_id

    def generate(self, messages: List[Dict[str, str]], decoding: dict) -> str:
        target_words = int(decoding.get("target_words") or 40)
        words: List[str] = []
        while len(words) < target_words:
            words.extend(self._SENTENCE.split())
        return " ".join(words[:target_words])


class TransformersGenerator:
    """Реальный генератор на Transformers (СКЕЛЕТ → Ф1).

    Ф1 реализует: ленивую загрузку AutoModelForCausalLM/AutoTokenizer, dtype
    bfloat16, устройство из конфига, применение чат-шаблона модели, декодирование
    с параметрами `decoding`, обработку отказов (пустой ответ/тайм-аут/не тот
    язык) повторной попыткой без расхода итерации.
    """

    backend = "transformers"

    def __init__(self, model_id: str, device: str, torch_dtype: str = "bfloat16",
                 max_seq_len: int = 32768):
        self.id = model_id
        self.device = device
        self.torch_dtype = torch_dtype
        self.max_seq_len = max_seq_len
        self._model = None
        self._tokenizer = None

    def load(self) -> None:  # pragma: no cover — Ф1
        raise NotImplementedError("Загрузка Transformers-модели — Ф1")

    def generate(self, messages: List[Dict[str, str]], decoding: dict) -> str:  # pragma: no cover — Ф1
        raise NotImplementedError("Генерация через Transformers — Ф1")


class ModelRegistry:
    """Реестр моделей для /models и /load_model.

    Ф0: хранит перечень известных моделей и отметку «загружена». Реальная
    загрузка весов — Ф1 (load_model → 501 до неё). В dummy-режиме единственная
    «загруженная» модель — ``dummy``.
    """

    def __init__(self, default_model: str, dummy: bool = False):
        self.default_model = "dummy" if dummy else default_model
        self.dummy = dummy
        # id → загружена ли
        self._loaded: Dict[str, bool] = {}
        known = ["dummy"] if dummy else list(DEFAULT_AVAILABLE_MODELS)
        if default_model not in known:
            known.append(default_model)
        for m in known:
            self._loaded[m] = (m == self.default_model)

    def list(self) -> List[Dict[str, object]]:
        backend = "dummy" if self.dummy else "transformers"
        return [
            {"id": mid, "loaded": loaded,
             "backend": "dummy" if mid == "dummy" else backend}
            for mid, loaded in self._loaded.items()
        ]

    def is_loaded(self, model_id: str) -> bool:
        return self._loaded.get(model_id, False)
