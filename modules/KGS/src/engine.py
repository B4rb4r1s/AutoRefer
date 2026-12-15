"""Task-independent control loop. Only the scheduler knows the physical horizon."""
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Callable, Protocol

from .accounting import BudgetExceeded, GenerationError
from .selection import select_candidate


class Step(Protocol):
    iteration: int
    q: float | None
    action: str
    theta_changed: bool | None
    request_changed: bool | None


@dataclass(frozen=True)
class Decision:
    state: Any
    action: str
    # Failed observations may require another draw with exactly the same input.
    retry: bool = False


@dataclass(frozen=True)
class End:
    reason: str
    iteration: int


@dataclass(frozen=True)
class Cycle:
    request: Callable[[Any, Step | None], Any]
    generate: Callable[[int, Any], Any]
    diagnose: Callable[[int, Any, Any, float, list], Step]
    signal: Callable[[list, bool], str | None]
    policy: Callable[[list], Decision]
    admissible: Callable[[Step], bool]
    effective: Callable[[Any], Any] = lambda request: request

    def select(self, records, strategy):
        return select_candidate(records, strategy, admissible=self.admissible)

    def run(self, initial, horizon: int, records: list, *, fixed=False, first=None) -> End:
        """A fixed run records the first stop but keeps sampling its unchanged request.

        Evaluate the proposed transition even at a fixed prefix boundary. Neither
        the policy nor its signal receives the remaining fixed budget.
        """
        if horizon < 1 or records:
            raise ValueError("Expected a positive horizon and an empty trajectory")
        state = initial
        request = self.request(state, None)
        frozen = None
        for i in range(horizon):
            if i == 0 and first is not None:
                record = deepcopy(first)
            else:
                start = perf_counter()
                try:
                    output = self.generate(i, request)
                except GenerationError as exc:
                    if not records or fixed:
                        raise
                    reason = "request_budget" if isinstance(exc, BudgetExceeded) else "generation_failed"
                    return End(reason, i)
                record = self.diagnose(i, state, output, perf_counter() - start, records)
            records.append(record)
            if frozen:
                continue
            terminal = not fixed and i + 1 == horizon
            reason = self.signal(records, terminal)
            if not reason and terminal:
                reason = "t_max_reached"
            if not reason:
                decision = self.policy(records)
                record.action = decision.action
                if decision.retry:
                    continue
                proposed = self.request(decision.state, record)
                record.theta_changed = decision.state != state
                record.request_changed = self.effective(proposed) != self.effective(request)
                if record.request_changed:
                    state, request = decision.state, proposed
                    continue
                reason = "unchanged_request" if record.theta_changed else "stuck_theta"
                record.action += " [запрос не изменился]"
            frozen = End(reason, i)
            if not fixed:
                return frozen
        return frozen or End("budget", horizon - 1)
