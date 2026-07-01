"""generator.py — интерфейс генератора (изоляция LLM, бриф §3).

Все обращения к модели — за ОДНОЙ сигнатурой `generate(messages, decoding) -> text`.
Цикл (loop.py) не содержит прямых обращений к модели и не знает про Transformers.

- ``DummyGenerator`` — фиксированные ответы для тестов логики без GPU (бриф §9).
- ``TransformersGenerator`` — реальный бэкенд (Ф1): AutoModelForCausalLM, веса
  bfloat16, конфигурируемое устройство, версия весов фиксируется
  (`revision`) для воспроизводимости; чат-шаблон конкретной модели; обработка
  отказов генерации (пустой ответ / слишком короткий / не на целевом языке /
  исключение) — повторная попытка с теми же параметрами БЕЗ расхода итерации.
- ``GeneratorService`` — ленивая загрузка/выбор модели (перечень для /models,
  загрузка для /load_model). Тяжёлые импорты (torch/transformers) — только внутри
  ``TransformersGenerator.load()``; импорт модуля их не тянет.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Protocol

# Перечень моделей, которые планируется поддерживать (пополняется; бриф §12.3).
DEFAULT_AVAILABLE_MODELS = [
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen3-8B",
    "ai-sage/GigaChat3-10B-A1.8B-bf16",
    "yandex/YandexGPT-5-Lite-8B-instruct",
    "google/gemma-3-4b-it",
]

# Диапазон кириллицы (проверка целевого языка ru).
_CYRILLIC = (0x0400, 0x04FF)


class GenerationError(RuntimeError):
    """Отказ генерации после исчерпания повторов (пустой/короткий/не тот язык)."""


class Generator(Protocol):
    """Единая точка вызова локальной LLM (бриф §3)."""

    id: str
    backend: str

    def generate(self, messages: List[Dict[str, str]], decoding: dict) -> str: ...


class DummyGenerator:
    """Заглушка генератора: детерминированный реферат без модели (бриф §9).

    Длину подгоняет под `decoding['target_words']` (или ~40 слов), — этого
    достаточно, чтобы dummy-TSM выдавал разные классы и политика реагировала.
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


def _cyrillic_ratio(text: str) -> float:
    """Доля кириллических букв среди всех буквенных символов (0..1)."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    cyr = sum(1 for c in letters if _CYRILLIC[0] <= ord(c) <= _CYRILLIC[1])
    return cyr / len(letters)


class TransformersGenerator:
    """Реальный генератор на Transformers (бриф §3).

    Веса грузятся лениво (``load``); dtype bfloat16, устройство и версия весов —
    из конфига. ``generate`` изолирует модель за сигнатурой «промпт → реферат» и
    обрабатывает отказы генерации повторной попыткой (не диагностический класс).
    """

    backend = "transformers"

    def __init__(self, settings, model_id: Optional[str] = None):
        self.id = model_id or settings.model_name
        self.device = settings.device
        self.torch_dtype = settings.torch_dtype
        self.max_seq_len = settings.max_seq_len
        self.revision = settings.revision
        self.trust_remote_code = settings.trust_remote_code
        self.hf_token = settings.hf_token
        self.cache_dir = settings.hf_cache_dir
        # Длина ответа
        self.enforce_length = settings.enforce_length
        self.length_buffer_words = settings.length_buffer_words
        self.tokens_per_word = settings.tokens_per_word
        self.default_max_new = settings.max_new_tokens
        self.default_min_new = settings.min_new_tokens
        # Отказы генерации
        self.max_retries = settings.gen_max_retries
        self.min_chars = settings.gen_min_chars
        self.lang = settings.gen_lang
        self.lang_min_ratio = settings.gen_lang_min_ratio
        self.timeout_s = settings.generation_timeout_s

        self._model = None
        self._tokenizer = None

    # ── Загрузка весов ───────────────────────────────────────────────────
    def load(self) -> "TransformersGenerator":
        """Загрузить токенизатор и модель (bfloat16, устройство/версия из конфига)."""
        import torch  # noqa: PLC0415 — тяжёлый импорт только при загрузке
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

        dtype = getattr(torch, self.torch_dtype, torch.bfloat16)
        common = {
            "revision": self.revision,
            "trust_remote_code": self.trust_remote_code,
            "token": self.hf_token,
            "cache_dir": self.cache_dir,
        }
        self._tokenizer = AutoTokenizer.from_pretrained(self.id, **common)
        model_kwargs = {**common, "torch_dtype": dtype}
        if self.device == "auto":
            model_kwargs["device_map"] = "auto"
        model = AutoModelForCausalLM.from_pretrained(self.id, **model_kwargs)
        if self.device != "auto":
            model = model.to(self.device)
        model.eval()
        self._model = model
        return self

    @property
    def loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def _ensure_loaded(self) -> None:
        if not self.loaded:
            self.load()

    # ── Вспомогательное (чистые функции — тестируются без torch) ──────────
    def _resolve_length(self, decoding: dict) -> tuple[int, int]:
        """Лимиты токенов из θ.target_words (реальный контроль длины, бриф §3).

        При enforce_length и заданной целевой длине s (слов) коридор
        (s ± buffer)·tokens_per_word даёт (min_new, max_new). Иначе — значения
        из decoding/конфига. Буфер широк, чтобы не терять сигнал c5/c6.
        """
        tw = decoding.get("target_words")
        if self.enforce_length and tw:
            tpw = self.tokens_per_word
            max_new = int((tw + self.length_buffer_words) * tpw)
            min_new = int(max(0, tw - self.length_buffer_words) * tpw)
        else:
            max_new = int(decoding.get("max_new_tokens", self.default_max_new))
            min_new = int(decoding.get("min_new_tokens", self.default_min_new))
        min_new = max(1, min_new)
        max_new = max(max_new, min_new + 1)
        return max_new, min_new

    def _is_acceptable(self, text: str) -> bool:
        """Прошёл ли ответ технические проверки (не отказ генерации)."""
        text = text.strip()
        if len(text) < self.min_chars:
            return False
        if self.lang == "ru" and _cyrillic_ratio(text) < self.lang_min_ratio:
            return False
        return True

    def _gen_kwargs(self, decoding: dict) -> dict:
        max_new, min_new = self._resolve_length(decoding)
        kwargs = {
            "do_sample": bool(decoding.get("do_sample", True)),
            "temperature": float(decoding.get("temperature", 0.3)),
            "top_p": float(decoding.get("top_p", 0.9)),
            "top_k": int(decoding.get("top_k", 40)),
            "repetition_penalty": float(decoding.get("repetition_penalty", 1.1)),
            "num_beams": int(decoding.get("num_beams", 1)),
            "max_new_tokens": max_new,
            "min_new_tokens": min_new,
        }
        if self.timeout_s:
            kwargs["max_time"] = float(self.timeout_s)
        return kwargs

    # ── Генерация ────────────────────────────────────────────────────────
    def _raw_generate(self, messages: List[Dict[str, str]], decoding: dict) -> str:
        """Один проход модели: чат-шаблон → токены → generate → новые токены."""
        import torch  # noqa: PLC0415

        self._ensure_loaded()
        tok, model = self._tokenizer, self._model
        if getattr(tok, "chat_template", None):
            prompt = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
        else:
            prompt = "\n\n".join(m["content"] for m in messages)
        inputs = tok(
            prompt, return_tensors="pt", truncation=True, max_length=self.max_seq_len,
        ).to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, **self._gen_kwargs(decoding))
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        return tok.decode(new_tokens, skip_special_tokens=True).strip()

    def generate(self, messages: List[Dict[str, str]], decoding: dict) -> str:
        """«Промпт → реферат» с обработкой отказов (бриф §3).

        Повторяет с теми же параметрами при пустом/коротком/не на целевом языке
        ответе или исключении — до gen_max_retries раз. Это техническая
        обработка, НЕ диагностический класс: расход итерации решает цикл.
        """
        last = ""
        for _ in range(self.max_retries + 1):
            try:
                text = self._raw_generate(messages, decoding)
            except Exception:  # noqa: BLE001 — тайм-аут/сбой генерации → повтор
                continue
            if self._is_acceptable(text):
                return text
            last = text
        raise GenerationError(
            f"Генерация не дала приемлемого ответа за {self.max_retries + 1} "
            f"попыток (последний фрагмент: {last[:80]!r})"
        )


class GeneratorService:
    """Загрузка/выбор модели: перечень для /models, загрузка для /load_model.

    Ленивая: веса грузятся только при первом обращении к модели. В dummy-режиме
    все модели — ``DummyGenerator`` (без GPU/весов).
    """

    def __init__(self, settings):
        self.settings = settings
        self.dummy = settings.dummy
        self.default_model = "dummy" if settings.dummy else settings.model_name
        self._cache: Dict[str, Generator] = {}
        self._current: Optional[str] = None

    def _known_ids(self) -> List[str]:
        if self.dummy:
            return ["dummy"]
        known = list(DEFAULT_AVAILABLE_MODELS)
        if self.settings.model_name not in known:
            known.append(self.settings.model_name)
        # Уже загруженные кастомные модели тоже показываем.
        for mid in self._cache:
            if mid not in known:
                known.append(mid)
        return known

    def list(self) -> List[Dict[str, object]]:
        backend = "dummy" if self.dummy else "transformers"
        return [
            {"id": mid, "loaded": mid in self._cache,
             "backend": "dummy" if mid == "dummy" else backend}
            for mid in self._known_ids()
        ]

    def is_loaded(self, model_id: str) -> bool:
        return model_id in self._cache

    def ensure(self, model_id: Optional[str] = None) -> Generator:
        """Вернуть генератор для модели (загрузив при необходимости) и сделать его текущим."""
        mid = model_id or self._current or self.default_model
        gen = self._cache.get(mid)
        if gen is None:
            gen = DummyGenerator(mid) if self.dummy else TransformersGenerator(
                self.settings, mid).load()
            self._cache[mid] = gen
        self._current = mid
        return gen

    def current(self) -> Generator:
        return self.ensure()

    def load(self, model_id: str) -> Generator:
        """Загрузить конкретную модель и сделать её текущей (для /load_model, Ф5)."""
        return self.ensure(model_id)
