"""Portable findings for read-only inspection and the production gate."""

from dataclasses import dataclass
from typing import Literal

Status = Literal["PASS", "WARN", "FAIL", "NOT_CHECKED"]


@dataclass(frozen=True)
class Check:
    """One named requirement. A mandatory check needs an explicit PASS."""

    id: str
    description: str
    status: Status
    expected: object
    observed: object = None
    diagnostic: str = ""
    mandatory: bool = True


def diagnostic(error: Exception) -> str:
    """Keep the error category and errno without leaking arguments or paths."""
    if isinstance(error, OSError) and error.errno is not None:
        return f"{type(error).__name__} (errno {error.errno})"
    return type(error).__name__
