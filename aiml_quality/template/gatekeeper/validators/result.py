"""Tüm doğrulayıcıların döndürdüğü ortak sonuç nesnesi."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ValidationResult:
    name: str
    success: bool
    severity: str
    message: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def failure_message(self) -> str:
        return f"[{self.severity}] {self.name}: {self.message}"
