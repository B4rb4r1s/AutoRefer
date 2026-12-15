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
→ повтор БЕЗ расхода итерации) — в базе ``_RetryingGenerator``.
Тяжёлые импорты (torch/transformers) — только внутри ``TransformersGenerator.load()``.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Protocol

import httpx

from .accounting import BudgetExceeded, GenerationError, Ledger, accounting, current, digest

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
# Облачные модели (OpenRouter). Стартовый набор для сравнения локальных и
# облачных технологий; уточняйте под доступное вашему ключу через
# KGS_OPENROUTER_MODELS (CSV). Каталог провайдера меняется во времени.
DEFAULT_OPENROUTER_MODELS = [
    # "deepseek/deepseek-chat-v3-0324:free",
    # "meta-llama/llama-3.3-70b-instruct:free",
    # "google/gemini-2.0-flash-exp:free",
    # "qwen/qwen-2.5-72b-instruct:free",
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "qwen/qwen3-next-80b-a3b-instruct:free",
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",

]

# Диапазон кириллицы (проверка целевого языка ru).
_CYRILLIC = (0x0400, 0x04FF)

# Блоки рассуждения reasoning-моделей, попадающие ИНЛАЙН в текст ответа
# (некоторые модели/версии оборачивают размышление в <think>…</think> прямо в
# content). Их надо вырезать, иначе в реферат уходит рассуждение, а при обрыве
# по длине (незакрытый тег) — обрезок рассуждения без ответа.
_THINK_BLOCK = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.S | re.I)
_THINK_OPEN = re.compile(r"<think(?:ing)?>.*$", re.S | re.I)
_LANGUAGE_REMINDER = {
    "ru": "Напиши только готовый реферат на русском языке. Не добавляй рассуждения или вводные фразы.",
    "en": "Write only the finished abstract in English. Omit reasoning and introductory phrases.",
}


def _strip_think(text: str) -> str:
    """Убрать инлайн-блоки размышления из текста ответа (см. выше)."""
    text = _THINK_BLOCK.sub("", text or "")
    text = _THINK_OPEN.sub("", text)          # незакрытый блок (обрыв по длине)
    return text.strip()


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


def _latin_ratio(text: str) -> float:
    """Доля латинских букв среди всех буквенных символов (0..1) — проверка EN."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    lat = sum(1 for c in letters
              if ("a" <= c.lower() <= "z"))
    return lat / len(letters)


def _script_ratio(text: str, lang: str) -> float:
    """Доля букв целевого письма для языка: en → латиница, иначе кириллица."""
    return _latin_ratio(text) if lang == "en" else _cyrillic_ratio(text)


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
        self.request_limit = settings.max_generation_requests
        self.min_chars = settings.gen_min_chars
        self.lang = settings.gen_lang
        self.lang_min_ratio = settings.gen_lang_min_ratio
        # Режим размышления (reasoning) по умолчанию; перекрывается на запрос
        # через decoding["think"] (ось исследования). Для реферирования обычно
        # выключено — иначе ответ уходит в отдельный канал/бюджет размышления.
        self.enable_thinking = settings.enable_thinking
        # Эскалация лимита токенов при обрыве по длине с пустым ответом.
        self.length_escalate_factor = settings.gen_length_escalate_factor
        self.length_escalate_tries = settings.gen_length_escalate_tries
        self.length_escalate_cap = settings.gen_length_escalate_cap

    def _escalated_limits(self, base_limit: int) -> list[int]:
        """Последовательность лимитов токенов: базовый, затем ×factor до капа.

        Используется бэкендами, когда пустой ответ вызван обрывом по длине
        (done_reason/finish_reason=length): повтор с тем же бюджетом бесполезен,
        а повышение даёт модели дойти до ответа. Кап — не ниже базового лимита.
        """
        cap = max(base_limit, self.length_escalate_cap)
        limits = [base_limit]
        cur = base_limit
        for _ in range(self.length_escalate_tries):
            if cur >= cap:
                break
            cur = min(int(cur * self.length_escalate_factor), cap)
            limits.append(cur)
        return limits

    def _effective_think(self, decoding: dict) -> bool:
        """Итоговое решение о размышлении: запрос перекрывает дефолт конфига."""
        v = decoding.get("think")
        return self.enable_thinking if v is None else bool(v)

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

    def _raw_generate(self, messages: List[Dict[str, str]], decoding: dict) -> str:
        raise NotImplementedError

    def generate(self, messages: List[Dict[str, str]], decoding: dict) -> str:
        ledger = current.get()
        if ledger is None:
            seed = decoding.get("seed")
            ledger = Ledger(digest(messages), self.id, self.backend, self.request_limit,
                            seed if seed is not None else getattr(self, "seed", None) or 0, 0)
            with accounting(ledger):
                return self.generate(messages, decoding)
        lang = decoding.get("lang") or self.lang
        retry_messages = messages
        failure = "модель не вернула текст"
        last_error: Optional[Exception] = None
        for _ in range(self.max_retries + 1):
            ledger.check()
            before = len(ledger.attempts)
            try:
                text = self._raw_generate(retry_messages, decoding)
            except BudgetExceeded:
                raise
            except Exception as exc:  # noqa: BLE001 — сбой/тайм-аут → повтор без расхода итерации
                if len(ledger.attempts) > before:
                    ledger.attempts[-1]["error"] = type(exc).__name__
                ledger.reason = "retry_" + type(exc).__name__
                last_error = exc
                failure = f"{type(exc).__name__}: {exc}"
                continue
            last_error = None
            chars = len(text.strip())
            if chars < self.min_chars:
                if len(ledger.attempts) > before:
                    ledger.attempts[-1]["rejected"] = "short_response"
                ledger.reason = "short_response"
                failure = f"слишком короткий ответ ({chars} симв., минимум {self.min_chars})"
                continue
            if lang not in _LANGUAGE_REMINDER:
                return text
            ratio = _script_ratio(text, lang)
            if ratio >= self.lang_min_ratio:
                return text
            if len(ledger.attempts) > before:
                ledger.attempts[-1]["rejected"] = "language"
            ledger.reason = "language_retry"
            failure = (f"не пройдена проверка языка {lang}: "
                       f"доля букв требуемого письма {ratio:.0%}, минимум {self.lang_min_ratio:.0%}")
            if retry_messages is messages and messages:
                user = messages[-1]
                retry_messages = [*messages[:-1], {
                    **user, "content": f"{user['content']}\n\n{_LANGUAGE_REMINDER[lang]}",
                }]
        raise GenerationError(
            f"{self.backend}/{self.id}: генерация не удалась "
            f"(попыток: {self.max_retries + 1}). {failure}"
        ) from last_error

    def _send(self, url, body, *, ollama=False, **kwargs):
        """One dispatch per HTTP call, including unsupported-parameter fallbacks."""
        ledger = current.get()
        if ledger is None:
            raise RuntimeError("Generation outside accounting scope")
        while True:
            payload = {k: v for k, v in body.items() if k not in ledger.unsupported}
            options = payload
            if ollama:
                options = payload["options"] = dict(body["options"])
            options.pop("seed", None)
            params = {k: v for k, v in payload.items() if k not in ("messages", "model", "options")}
            if ollama:
                params.update(options)
            with ledger.dispatch(body["messages"], params, self.timeout_s) as attempt:
                if attempt["seed"] is not None:
                    options["seed"] = attempt["seed"]
                resp = httpx.post(url, json=payload, timeout=self.timeout_s, **kwargs)
                attempt["status"] = resp.status_code
                if resp.status_code in (400, 422):
                    rejected = next((name for name in ("think", "reasoning", "seed")
                                     if (name in payload or name in options)
                                     and name in resp.text.lower()), None)
                    if rejected:
                        ledger.unsupported.add(rejected)
                        attempt["unsupported"] = rejected
                        ledger.reason = "without_" + rejected
                        continue
                if resp.status_code != 200:
                    raise GenerationError(f"{self.backend} HTTP {resp.status_code}: {resp.text[:200]}")
                data = resp.json()
                usage = data.get("usage") or {}
                cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                choice = (data.get("choices") or [{}])[0]
                attempt.update(
                    response_model=data.get("model"), fingerprint=data.get("system_fingerprint"),
                    finish_reason=data.get("done_reason") or choice.get("finish_reason"),
                    prompt_tokens=data.get("prompt_eval_count", usage.get("prompt_tokens")),
                    completion_tokens=data.get("eval_count", usage.get("completion_tokens")),
                    cached_tokens=cached, total_tokens=usage.get("total_tokens"),
                    cache_hit=data.get("cache_hit", cached > 0 if cached is not None else None))
                return data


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

    def _build_prompt(self, tok, messages: List[Dict[str, str]], decoding: dict) -> str:
        """Применить чат-шаблон; для reasoning-моделей (Qwen3 и т.п.) прокинуть
        enable_thinking. Не все шаблоны принимают этот аргумент — тогда без него."""
        if not getattr(tok, "chat_template", None):
            return "\n\n".join(m["content"] for m in messages)
        base = {"tokenize": False, "add_generation_prompt": True}
        try:
            return tok.apply_chat_template(
                messages, enable_thinking=self._effective_think(decoding), **base)
        except TypeError:                      # шаблон без параметра размышления
            return tok.apply_chat_template(messages, **base)

    def _raw_generate(self, messages: List[Dict[str, str]], decoding: dict) -> str:
        import torch  # noqa: PLC0415

        self._ensure_loaded()
        tok, model = self._tokenizer, self._model
        prompt = self._build_prompt(tok, messages, decoding)
        # Явно заданное окно ограничивает усечение входа; None → max_seq_len.
        num_ctx = decoding.get("num_ctx")
        max_len = int(num_ctx) if num_ctx else self.max_seq_len
        inputs = tok(
            prompt, return_tensors="pt", truncation=True, max_length=max_len,
        ).to(model.device)
        params = self._gen_kwargs(decoding)
        with torch.no_grad(), current.get().dispatch(
            messages, dict(params, input_limit=max_len, revision=self.revision),
            self.timeout_s, supports_seed=False
        ) as attempt:
            attempt["prompt_tokens"] = int(inputs["input_ids"].shape[1])
            out = model.generate(**inputs, **params)
            attempt["completion_tokens"] = len(out[0]) - attempt["prompt_tokens"]
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        # Снимаем инлайн-<think> (локальные reasoning-модели могут его оставить).
        return _strip_think(tok.decode(new_tokens, skip_special_tokens=True))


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
        # Контекстное окно: fallback/cap/таймаут резолва максимума модели.
        self.num_ctx_fallback = settings.ollama_num_ctx_fallback
        self.num_ctx_cap = settings.ollama_num_ctx_cap
        self.show_timeout_s = settings.ollama_show_timeout_s
        self._max_ctx: Optional[int] = None          # кэш максимума модели

    def load(self) -> "OllamaGenerator":
        """No-op: модель загружает сам Ollama (по запросу / `ollama pull`)."""
        return self

    def _fetch_max_ctx(self) -> Optional[int]:
        """Максимальное контекстное окно модели из /api/show (model_info)."""
        try:
            resp = httpx.post(f"{self.url}/api/show", json={"name": self.id},
                              timeout=self.show_timeout_s)
            if resp.status_code != 200:
                return None
            info = resp.json().get("model_info") or {}
            for key, val in info.items():             # напр. qwen2.context_length
                if key.endswith("context_length") and val:
                    return int(val)
        except Exception:                              # noqa: BLE001 — сеть/формат
            return None
        return None

    def _model_max_ctx(self) -> int:
        """Максимум окна модели (кэш); при недоступности /api/show — fallback."""
        ledger = current.get()
        if self._max_ctx is not None and ledger is not None:
            ledger.context_cache_hits += 1
        if self._max_ctx is None:
            if ledger is None:
                self._max_ctx = self._fetch_max_ctx() or self.num_ctx_fallback
            else:
                with ledger.service("ollama/show") as event:
                    value = self._fetch_max_ctx()
                    event["fallback"] = value is None
                    self._max_ctx = value or self.num_ctx_fallback
        return self._max_ctx

    def _resolve_num_ctx(self, decoding: dict) -> int:
        """Окно из запроса: None → максимум модели; иначе явное. Ограничено cap."""
        requested = decoding.get("num_ctx")
        ctx = int(requested) if requested else self._model_max_ctx()
        if self.num_ctx_cap:
            ctx = min(ctx, int(self.num_ctx_cap))
        return ctx

    def _options(self, decoding: dict, num_predict: Optional[int] = None) -> dict:
        max_new, _ = self._resolve_length(decoding)  # у Ollama нет нижнего порога
        opts = {
            "temperature": float(decoding.get("temperature", 0.3)),
            "top_p": float(decoding.get("top_p", 0.9)),
            "top_k": int(decoding.get("top_k", 40)),
            "repeat_penalty": float(decoding.get("repetition_penalty", 1.1)),
            "num_predict": int(num_predict) if num_predict else max_new,
            "num_ctx": self._resolve_num_ctx(decoding),   # окно вход+выход
        }
        seed = decoding.get("seed", self.seed)
        if seed is not None:
            opts["seed"] = int(seed)
        return opts

    def _post_chat(self, payload: dict) -> dict:
        return self._send(f"{self.url}/api/chat", payload, ollama=True)

    @staticmethod
    def _extract(data: dict) -> str:
        """Финальный ответ из /api/chat.

        Читаем `message.content` (сняв инлайн-<think>). Если пусто — это, как
        правило, reasoning-модель: ответ ушёл в отдельный канал `thinking` либо
        бюджет `num_predict` исчерпан на размышлении (`done_reason=length`).
        Сообщаем причину — иначе диагностировать «пустой фрагмент» невозможно.
        """
        if not isinstance(data, dict) or "message" not in data:
            raise GenerationError(f"Неожиданный ответ Ollama /api/chat: {data!r}")
        content = _strip_think((data["message"] or {}).get("content") or "")
        if content:
            return content
        done = data.get("done_reason")
        thinking = ((data["message"] or {}).get("thinking") or "").strip()
        hint = ("ответ ушёл в размышление (thinking) без финального content"
                if thinking else "модель вернула пустой content")
        raise GenerationError(
            f"Ollama: пустой ответ — {hint}; done_reason={done!r}. "
            f"Отключите размышление (think=false) или увеличьте num_predict.")

    @staticmethod
    def _truncated_empty(data: dict) -> bool:
        """Пустой content из-за обрыва по длине (есть смысл поднять бюджет)."""
        msg = data.get("message") or {}
        content = _strip_think(msg.get("content") or "")
        return not content and data.get("done_reason") == "length"

    def _raw_generate(self, messages: List[Dict[str, str]], decoding: dict) -> str:
        think = self._effective_think(decoding)
        base_limit, _ = self._resolve_length(decoding)
        data = None
        # Пустой ответ из-за обрыва по длине → повышаем num_predict и повторяем
        # (обычный повтор с тем же бюджетом бесполезен: анализ снова его съест).
        for limit in self._escalated_limits(base_limit):
            if current.get() is not None:
                current.get().check()
            payload = {
                "model": self.id,
                "messages": messages,
                "stream": False,
                "think": think,                          # reasoning вкл/выкл
                "options": self._options(decoding, num_predict=limit),
                "keep_alive": self.keep_alive,
            }
            data = self._post_chat(payload)
            if not self._truncated_empty(data):
                break
            if current.get() is not None:
                current.get().reason = "length_escalation"
        return self._extract(data)


class OpenAICompatGenerator(_RetryingGenerator):
    """Генератор через внешний OpenAI-совместимый API (OpenRouter и др.).

    Схема OpenAI (`POST {base_url}/chat/completions`, `messages` как есть,
    авторизация `Bearer`); чат-шаблон применяет провайдер. Ключ берётся строго
    из настроек (окружение) и в образ/код не вшивается. Длина θ.target_words →
    `max_tokens`. Обработка отказов — общая база `_RetryingGenerator`.

    Научная оговорка (Глава 4): облачная модель недетерминирована и
    версионируется на стороне сервиса — фиксируется в провенансе прогона
    (provider+model+дата), как бэкенд/квантование у локальных моделей.
    """

    backend = "openrouter"

    def __init__(self, settings, model_id: Optional[str] = None):
        super().__init__(settings, model_id or settings.openrouter_model)
        self.url = settings.openrouter_url.rstrip("/")
        self.api_key = settings.openrouter_api_key
        self.timeout_s = settings.openrouter_timeout_s
        self.referer = settings.openrouter_referer
        self.title = settings.openrouter_title

    def load(self) -> "OpenAICompatGenerator":
        """No-op генерации (она у провайдера); проверяем лишь наличие ключа."""
        if not self.api_key:
            raise GenerationError(
                "OPENROUTER_API_KEY не задан — облачный бэкенд недоступен. "
                "Ключ берётся из окружения контейнера KGS: положите его в файл "
                "`.env` в КОРНЕ проекта (рядом с docker-compose.yaml) — именно "
                "его читает compose. Файл `.env.example` — только шаблон, он не "
                "читается никем и ключей содержать не должен. После правки: "
                "`docker compose up -d kgs`.")
        return self

    def _headers(self) -> dict:
        h = {"Authorization": f"Bearer {self.api_key}",
             "Content-Type": "application/json"}
        if self.referer:
            h["HTTP-Referer"] = self.referer      # атрибуция OpenRouter (опц.)
        if self.title:
            h["X-Title"] = self.title
        return h

    def _body(self, messages: List[Dict[str, str]], decoding: dict,
              max_tokens: Optional[int] = None) -> dict:
        max_new, _ = self._resolve_length(decoding)   # нижнего порога у API нет
        body = {
            "model": self.id,
            "messages": messages,
            "stream": False,
            "temperature": float(decoding.get("temperature", 0.3)),
            "top_p": float(decoding.get("top_p", 0.9)),
            "max_tokens": int(max_tokens) if max_tokens else max_new,
        }
        seed = decoding.get("seed")
        if seed is not None:
            body["seed"] = int(seed)    # детерминизм — если провайдер поддерживает
        # Управление размышлением (OpenRouter: reasoning.enabled). Для провайдера
        # без поддержки поле снимается по 400 (_raw_generate).
        body["reasoning"] = {"enabled": self._effective_think(decoding)}
        return body

    @staticmethod
    def _extract(data: dict) -> str:
        """Финальный content из ответа OpenAI-совместимого API.

        Сняв инлайн-<think>; при пустом content — часто reasoning-модель кладёт
        рассуждение в отдельное поле `reasoning`, а `content` оставляет пустым
        (или обрыв по `finish_reason=length`). Сообщаем причину."""
        try:
            choice = data["choices"][0]
            msg = choice["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise GenerationError(
                f"Неожиданный ответ OpenAI-совместимого API: {str(data)[:200]}"
            ) from exc
        content = _strip_think(msg.get("content") or "")
        if content:
            return content
        finish = choice.get("finish_reason")
        reasoning = (msg.get("reasoning") or "").strip()
        hint = ("ответ ушёл в reasoning без финального content"
                if reasoning else "провайдер вернул пустой content")
        raise GenerationError(
            f"OpenAI-совместимый API: пустой ответ — {hint}; "
            f"finish_reason={finish!r}. Отключите размышление или увеличьте max_tokens.")

    @staticmethod
    def _truncated_empty(data: dict) -> bool:
        """Пустой content из-за обрыва по длине (finish_reason=length)."""
        try:
            choice = data["choices"][0]
        except (KeyError, IndexError, TypeError):
            return False
        content = _strip_think((choice.get("message") or {}).get("content") or "")
        return not content and choice.get("finish_reason") == "length"

    def _post(self, body: dict) -> dict:
        return self._send(f"{self.url}/chat/completions", body, headers=self._headers())

    def _raw_generate(self, messages: List[Dict[str, str]], decoding: dict) -> str:
        base_limit, _ = self._resolve_length(decoding)
        data = None
        # Пустой ответ из-за обрыва по длине → повышаем max_tokens и повторяем.
        for limit in self._escalated_limits(base_limit):
            data = self._post(self._body(messages, decoding, max_tokens=limit))
            if not self._truncated_empty(data):
                break
            if current.get() is not None:
                current.get().reason = "length_escalation"
        return self._extract(data)


_BACKENDS = ("dummy", "transformers", "ollama", "openrouter")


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
                f"(ожидается 'transformers' | 'ollama' | 'openrouter' | 'dummy')"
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
        if backend == "openrouter":
            return self.settings.openrouter_model
        return self.settings.model_name

    def _openrouter_models(self) -> List[str]:
        """Курируемый список облачных моделей: CSV из env или дефолт."""
        csv = self.settings.openrouter_models
        if csv:
            return [m.strip() for m in csv.split(",") if m.strip()]
        return list(DEFAULT_OPENROUTER_MODELS)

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
        elif backend == "openrouter":
            base = self._openrouter_models()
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
        if backend == "openrouter":
            return OpenAICompatGenerator(self.settings, model_id).load()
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
