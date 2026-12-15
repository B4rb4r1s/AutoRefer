"""Final selection is independent of stopping and control."""
from math import isfinite
from typing import Iterable, Literal, Protocol, TypeVar


Strategy = Literal["R0", "R1"]


class Candidate(Protocol):
    iteration: int
    q: float | None


T = TypeVar("T", bound=Candidate)


def in_target(record):
    return record.diag_class == "c1"


def select_candidate(records: Iterable[T], strategy: Strategy = "R0", *,
                     admissible=in_target) -> T:
    """Rank completed, scored candidates. Unscored single-pass uses its sole result."""
    if strategy not in ("R0", "R1"):
        raise ValueError(f"Unknown strategy {strategy}")
    valid = (r for r in records if r is not None and r.q is not None and isfinite(r.q)
             and 0 <= r.q <= 1 and getattr(r, "status", "done") != "error"
             and not getattr(r, "error", None))
    selected = max(valid, key=lambda r: (strategy == "R1" and admissible(r),
                                         r.q, -r.iteration), default=None)
    if selected is None:
        raise ValueError("Нет кандидатов с конечной Q")
    return selected
