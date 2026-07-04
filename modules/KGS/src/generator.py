"""generator.py — интерфейс генератора (изоляция LLM, бриф §3).

Все обращения к модели — за ОДНОЙ сигнатурой `generate(messages, decoding) -> text`.
Цикл (loop.py) не содержит прямых обращений к модели и не знает про бэкенд.

Бэкенды (все реализуют один протокол — добавить новый = добавить класс):
- ``DummyGenerator``        — фиксированные ответы для тестов без GPU (§9);
- ``TransformersGenerator`` — локальные веса в образе (bfloat16, устройство/версия
  из конфига), чат-шаблон применяется у нас;
- ``OllamaGenerator``       — генерация в отдельном сервисе Ollama по HTTP
  (`/api/chat`); чат-шаблон применяет сам Ollama; KGS-образ остаётся лёгким.

Общая обработка отказов генерации (пустой/короткий/не на целевом языке/исключение
→ повтор с теми же параметрами БЕЗ расхода итерации) — в базе ``_RetryingGenerator``.
Тяжёлые импорты (torch/transformers) — только внутри ``TransformersGenerator.load()``.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Protocol

import httpx

# Перечни поддерживаемых моделей (пополняются; бриф §12.3).
DEFAULT_AVAILABLE_MODELS = [
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen3-8B",
    "ai-sage/GigaChat3-10B-A1.8B-bf16",
    "yandex/YandexGPT-5-Lite-8B-instruct",
    "google/gemma-3-4b-it",
]
DEFAULT_OLLAMA_MODELS = [
    "qwen2.5:7b-instruct",
    "qwen2.5:14b-instruct",
    "gemma2:9b",
    "llama3.1:8b",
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


def _cyrillic_ratio(text: str) -> float:
    """Доля кириллических букв среди всех буквенных символов (0..1)."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    cyr = sum(1 for c in letters if _CYRILLIC[0] <= ord(c) <= _CYRILLIC[1])
    return cyr / len(letters)


class DummyGenerator:
    """Заглушка генератора: детерминированный реферат без модели (бриф §9)."""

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


class _RetryingGenerator:
    """Общая логика реальных бэкендов: контроль длины из θ и обработка отказов.

    Подкласс реализует ``_raw_generate(messages, decoding) -> str`` (один проход
    бэкенда). ``generate`` повторяет его при отказе БЕЗ расхода итерации — это
    техническая обработка, а не диагностический класс (бриф §3).
    """

    backend = "base"

    def __init__(self, settings, model_id: str):
        self.id = model_id
        # Контроль длины (θ.target_words → лимит токенов).
        self.enforce_length = settings.enforce_length
        self.length_buffer_words = settings.length_buffer_words
        self.tokens_per_word = settings.tokens_per_word
        self.default_max_new = settings.max_new_tokens
        self.default_min_new = settings.min_new_tokens
        # Обработка отказов.
        self.max_retries = settings.gen_max_retries
        self.min_chars = settings.gen_min_chars
        self.lang = settings.gen_lang
        self.lang_min_ratio = settings.gen_lang_min_ratio

    def _resolve_length(self, decoding: dict) -> tuple[int, int]:
        """Лимиты токенов (max_new, min_new) из θ.target_words (бриф §3)."""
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

    def _raw_generate(self, messages: List[Dict[str, str]], decoding: dict) -> str:
        raise NotImplementedError

    def generate(self, messages: List[Dict[str, str]], decoding: dict) -> str:
        last = ""
        last_error: Optional[Exception] = None
        for _ in range(self.max_retries + 1):
            try:
                text = self._raw_generate(messages, decoding)
            except Exception as exc:  # noqa: BLE001 — сбой/тайм-аут → повтор без расхода итерации
                last_error = exc
                continue
            if self._is_acceptable(text):
                return text
            last = text
        # Если бэкенд НИ РАЗУ не ответил (все попытки — исключение), сообщаем
        # настоящую причину (недоступность ollama, 404 модели, тайм-аут), а не
        # пустой фрагмент — иначе диагностировать невозможно.
        if not last and last_error is not None:
            raise GenerationError(
                f"Генерация не удалась за {self.max_retries + 1} попыток — "
                f"{type(last_error).__name__}: {last_error}"
            ) from last_error
        raise GenerationError(
            f"Генерация не дала приемлемого ответа за {self.max_retries + 1} "
            f"попыток (последний фрагмент: {last[:80]!r})"
        )


class TransformersGenerator(_RetryingGenerator):
    """Реальный генератор на Transformers (локальные веса в образе; бриф §3)."""

    backend = "transformers"

    def __init__(self, settings, model_id: Optional[str] = None):
        super().__init__(settings, model_id or settings.model_name)
        self.device = settings.device
        self.torch_dtype = settings.torch_dtype
        self.max_seq_len = settings.max_seq_len
        self.revision = settings.revision          # фиксирует версию весов
        self.trust_remote_code = settings.trust_remote_code
        self.hf_token = settings.hf_token
        self.cache_dir = settings.hf_cache_dir
        self.timeout_s = settings.generation_timeout_s
        self._model = None
        self._tokenizer = None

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

    def _raw_generate(self, messages: List[Dict[str, str]], decoding: dict) -> str:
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


class OllamaGenerator(_RetryingGenerator):
    """Генератор через сервис Ollama по HTTP (бриф §3, Ф1.5).

    Ollama сам применяет чат-шаблон модели, поэтому шлём `messages` как есть.
    Параметры декодирования отображаются в `options` Ollama. `num_predict` —
    только верхний лимит длины (нижнего порога нет — сигнал c6 приходит от TSM
    через ось сжатия). Веса живут в отдельном контейнере: KGS-образ лёгкий.
    """

    backend = "ollama"

    def __init__(self, settings, model_id: Optional[str] = None):
        super().__init__(settings, model_id or settings.ollama_model)
        self.url = settings.ollama_url.rstrip("/")
        self.keep_alive = settings.ollama_keep_alive
        self.timeout_s = settings.ollama_timeout_s
        self.seed = settings.ollama_seed

    def load(self) -> "OllamaGenerator":
        """No-op: модель загружает сам Ollama (по запросу / `ollama pull`)."""
        return self

    def _options(self, decoding: dict) -> dict:
        max_new, _ = self._resolve_length(decoding)  # у Ollama нет нижнего порога
        opts = {
            "temperature": float(decoding.get("temperature", 0.3)),
            "top_p": float(decoding.get("top_p", 0.9)),
            "top_k": int(decoding.get("top_k", 40)),
            "repeat_penalty": float(decoding.get("repetition_penalty", 1.1)),
            "num_predict": max_new,
        }
        if self.seed is not None:
            opts["seed"] = int(self.seed)
        return opts

    @staticmethod
    def _parse_chat(data: dict) -> str:
        try:
            return data["message"]["content"].strip()
        except (KeyError, TypeError) as exc:
            raise GenerationError(f"Неожиданный ответ Ollama /api/chat: {data!r}") from exc

    def _raw_generate(self, messages: List[Dict[str, str]], decoding: dict) -> str:
        payload = {
            "model": self.id,
            "messages": messages,
            "stream": False,
            "options": self._options(decoding),
            "keep_alive": self.keep_alive,
        }
        resp = httpx.post(f"{self.url}/api/chat", json=payload, timeout=self.timeout_s)
        if resp.status_code != 200:
            raise GenerationError(
                f"Ollama /api/chat вернул {resp.status_code}: {resp.text[:200]}"
            )
        return self._parse_chat(resp.json())


_BACKENDS = ("dummy", "transformers", "ollama")


class GeneratorService:
    """Загрузка/выбор модели с учётом бэкенда (для /models и /load_model).

    Мультибэкенд: бэкенд выбирается НА ЗАПРОС; кэш генераторов ключуется парой
    (backend, model_id), веса грузятся лениво при первом обращении. `KGS_DUMMY`
    форсирует бэкенд `dummy` (для тестов/офлайна) независимо от запроса.
    """

    def __init__(self, settings):
        self.settings = settings
        self.dummy = settings.dummy
        self.default_backend = "dummy" if settings.dummy else settings.backend
        if self.default_backend not in _BACKENDS:
            raise ValueError(
                f"Неизвестный backend {self.default_backend!r} "
                f"(ожидается 'transformers' | 'ollama' | 'dummy')"
            )
        self._cache: Dict[tuple, Generator] = {}

    def known_backends(self) -> List[str]:
        return ["dummy"] if self.dummy else list(_BACKENDS)

    def resolve_backend(self, backend: Optional[str] = None) -> str:
        if self.dummy:
            return "dummy"                    # KGS_DUMMY форсирует dummy
        b = backend or self.default_backend
        if b not in _BACKENDS:
            raise ValueError(f"Неизвестный backend {b!r} (ожидается {_BACKENDS})")
        return b

    def default_model_for(self, backend: str) -> str:
        if backend == "dummy":
            return "dummy"
        if backend == "ollama":
            return self.settings.ollama_model
        return self.settings.model_name

    @property
    def default_model(self) -> str:
        return self.default_model_for(self.default_backend)

    def _ollama_tags(self) -> List[str]:
        """Реально скачанные модели ollama (`GET /api/tags`). Best-effort:
        при недоступности сервиса — пустой список (список выше даст статику)."""
        try:
            resp = httpx.get(
                f"{self.settings.ollama_url.rstrip('/')}/api/tags", timeout=5.0)
            resp.raise_for_status()
            return [m["name"] for m in resp.json().get("models", []) if m.get("name")]
        except Exception:  # noqa: BLE001 — сеть/формат: молча откатываемся на статику
            return []

    def _known_ids(self, backend: str) -> List[str]:
        if backend == "dummy":
            base = ["dummy"]
        elif backend == "ollama":
            # Реальный перечень скачанных моделей ollama; если сервис недоступен
            # (тесты/офлайн) — статический список по умолчанию.
            base = self._ollama_tags() or list(DEFAULT_OLLAMA_MODELS)
        else:
            base = list(DEFAULT_AVAILABLE_MODELS)
        d = self.default_model_for(backend)
        if d not in base:
            base.append(d)
        for (b, mid) in self._cache:  # уже загруженные кастомные модели
            if b == backend and mid not in base:
                base.append(mid)
        return base

    def list(self, backend: Optional[str] = None) -> List[Dict[str, object]]:
        b = self.resolve_backend(backend)
        return [
            {"id": mid, "loaded": (b, mid) in self._cache, "backend": b}
            for mid in self._known_ids(b)
        ]

    def is_loaded(self, model_id: str, backend: Optional[str] = None) -> bool:
        return (self.resolve_backend(backend), model_id) in self._cache

    def _build(self, backend: str, model_id: str) -> Generator:
        if backend == "dummy":
            return DummyGenerator(model_id)
        if backend == "ollama":
            return OllamaGenerator(self.settings, model_id).load()
        return TransformersGenerator(self.settings, model_id).load()

    def ensure(self, model_id: Optional[str] = None,
               backend: Optional[str] = None) -> Generator:
        """Вернуть генератор для (backend, model), загрузив при необходимости."""
        b = self.resolve_backend(backend)
        mid = model_id or self.default_model_for(b)
        key = (b, mid)
        gen = self._cache.get(key)
        if gen is None:
            gen = self._build(b, mid)
            self._cache[key] = gen
        return gen

    def load(self, model_id: str, backend: Optional[str] = None) -> Generator:
        """Загрузить конкретную модель выбранного бэкенда (для /load_model).

        Для ollama модель при необходимости СКАЧИВАЕТСЯ (`/api/pull`), чтобы её
        можно было добавить из UI без `docker compose exec ollama ollama pull`.
        Операция долгая (веса); прогоны (`ensure`) веса не тянут.
        """
        b = self.resolve_backend(backend)
        if b == "ollama":
            self._pull_ollama(model_id or self.default_model_for(b))
        return self.ensure(model_id, backend)

    def _pull_ollama(self, model_id: str) -> None:
        """Скачать модель в ollama (`POST /api/pull`), если её ещё нет."""
        if model_id in self._ollama_tags():
            return
        url = f"{self.settings.ollama_url.rstrip('/')}/api/pull"
        try:
            resp = httpx.post(
                url, json={"name": model_id, "stream": False},
                timeout=self.settings.ollama_pull_timeout_s)
        except httpx.HTTPError as exc:
            raise RuntimeError(f"ollama /api/pull недоступен: {exc}") from exc
        if resp.status_code != 200:
            raise RuntimeError(
                f"ollama /api/pull вернул {resp.status_code}: {resp.text[:200]}")
        data = resp.json() if resp.content else {}
        if isinstance(data, dict) and data.get("error"):
            raise RuntimeError(f"ollama pull: {data['error']}")
