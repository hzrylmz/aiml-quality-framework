"""Common result object returned by every validator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class NotApplicable(Exception):
    """Raised by a check that cannot run here (e.g. no production model yet); the test is skipped."""


@dataclass
class ValidationResult:
    name: str
    success: bool
    severity: str
    message: str = ""
    details: dict[str, Any] = field(default_factory=dict)
    skipped: bool = False          # the check did not apply; the message says why

    def failure_message(self) -> str:
        return f"[{self.severity}] {self.name}: {self.message}"
