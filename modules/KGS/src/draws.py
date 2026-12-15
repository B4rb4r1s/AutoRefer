"""One backend dispatch per experimental draw, including failed draws."""
from dataclasses import dataclass

import httpx

from .accounting import BudgetExceeded, GenerationError, Ledger, accounting, digest
from .generator import _RetryingGenerator


@dataclass(frozen=True)
class Draw:
    text: str
    error: str | None = None


def new_ledger(generator, document, budget, settings, *, limit=None, profile=None,
               repeat=0, seed=None, verbatim=False):
    caps = [limit, settings.max_generation_requests]
    if isinstance(generator, _RetryingGenerator):
        caps.append(generator.request_limit)
    if any(n is not None and n < budget for n in caps):
        raise BudgetExceeded("Лимит генератора или конфигурации меньше бюджета опыта")
    return Ledger(digest(document), generator.id, generator.backend, budget,
                  seed if seed is not None else getattr(generator, "seed", None) or 0,
                  repeat, profile, single_dispatch=True, verbatim=verbatim)


def draw(generator, ledger, index, request, reason):
    ledger.iteration = index
    ledger.reason = reason if index else "initial"
    messages, decoding = request
    if index != len(ledger.attempts):
        raise RuntimeError("Нарушена нумерация отправок")
    with accounting(ledger):
        try:
            if isinstance(generator, _RetryingGenerator):
                text = generator.generate_once(messages, decoding)
            else:
                # The offline generator contract is exactly one draw, no internal retries.
                with ledger.dispatch(messages, decoding, None) as attempt:
                    text = generator.generate(messages, dict(decoding, seed=attempt["seed"]))
        except BudgetExceeded:
            raise
        except (GenerationError, httpx.HTTPError, TimeoutError, ValueError, TypeError,
                AttributeError, KeyError) as exc:
            if len(ledger.attempts) == index:
                raise  # configuration failure before dispatch
            error = type(exc).__name__
            ledger.attempts[-1]["error"] = error
            return Draw("", error)
    if len(ledger.attempts) != index + 1:
        raise RuntimeError("Ожидалась ровно одна отправка")
    return Draw(text)
