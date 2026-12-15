"""Per-run accounting at the backend dispatch boundary, isolated across requests."""
from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from time import perf_counter


class GenerationError(RuntimeError):
    """No acceptable answer after retries."""


class BudgetExceeded(GenerationError):
    """The next dispatch would exceed the physical budget."""


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


@dataclass
class Ledger:
    document: str
    model: str
    backend: str
    limit: int | None
    seed: int
    repeat: int
    profile_id: str | None = None
    revision: str | None = None
    iteration: int = 0
    context_cache_hits: int = 0
    reason: str = "initial"
    attempts: list[dict] = field(default_factory=list)
    services: list[dict] = field(default_factory=list)
    unsupported: set[str] = field(default_factory=set)

    # Fixed experimental draws occupy one physical request each.
    single_dispatch: bool = False
    seed_offset: int = 0
    verbatim: bool = False

    def report(self):
        return dict(generation_requests=len(self.attempts), service_requests=len(self.services),
                    attempts=self.attempts, services=self.services, request_limit=self.limit,
                    seed_base=self.seed, repeat=self.repeat, document_hash=self.document,
                    context_cache_hits=self.context_cache_hits,
                    unsupported_parameters=sorted(self.unsupported))

    def check(self):
        if self.single_dispatch and len(self.attempts) > self.iteration:
            raise BudgetExceeded("Повтор требует отдельного шага эксперимента")
        if self.limit is not None and len(self.attempts) >= self.limit:
            raise BudgetExceeded(f"Исчерпан лимит запросов генерации ({self.limit})")

    @contextmanager
    def dispatch(self, messages, params, timeout, *, supports_seed=True):
        self.check()
        number = len(self.attempts)
        base = digest([self.seed, self.document, self.model, self.repeat])
        seed = (int(base[:8], 16) + self.seed_offset + number) % (2**31)
        if not supports_seed:
            self.unsupported.add("seed")
        sent = seed if supports_seed and (self.single_dispatch or "seed" not in self.unsupported) else None
        row = dict(attempt=number + 1, iteration=self.iteration, reason=self.reason,
                   model=self.model, backend=self.backend, profile_id=self.profile_id,
                   profile_revision=self.revision, seed=sent, planned_seed=seed,
                   message_hash=digest(messages), parameters=dict(params), timeout_s=timeout,
                   prompt_tokens=None, completion_tokens=None, cached_tokens=None,
                   total_tokens=None, available_tokens=None, cache_hit=None,
                   started_at=datetime.now(timezone.utc).isoformat())
        self.attempts.append(row)
        start = perf_counter()
        try:
            yield row
        except Exception as exc:
            row["error"] = type(exc).__name__
            raise
        finally:
            row["seconds"] = perf_counter() - start
            prompt, completion = row["prompt_tokens"], row["completion_tokens"]
            if prompt is not None and completion is not None and row["total_tokens"] is None:
                row["total_tokens"] = prompt + completion
            if prompt is not None and params.get("num_ctx") is not None:
                row["available_tokens"] = max(0, params["num_ctx"] - prompt)

    @contextmanager
    def service(self, name):
        row = dict(service=name, iteration=self.iteration)
        self.services.append(row)
        start = perf_counter()
        try:
            yield row
        except Exception as exc:
            row["error"] = type(exc).__name__
            raise
        finally:
            row["seconds"] = perf_counter() - start


# Generators are shared by concurrent runs. Never store a budget on a generator.
current: ContextVar[Ledger | None] = ContextVar("ledger", default=None)


@contextmanager
def accounting(ledger):
    token = current.set(ledger)
    try:
        yield ledger
    finally:
        current.reset(token)
