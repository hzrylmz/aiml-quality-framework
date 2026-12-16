"""configs/gatekeeper_rules.yaml okuma ve pytest parametrelerine dönüştürme."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import pytest

from shared.config_loader import load_yaml

RULES_FILE = "configs/gatekeeper_rules.yaml"


@lru_cache(maxsize=1)
def load_rules() -> dict[str, Any]:
    return load_yaml(RULES_FILE)


def rule_params(section: str) -> list:
    """YAML bölümündeki her kuralı, severity marker'ı taşıyan bir pytest.param'a çevirir.

    Test id'si kuralın 'name' alanıdır -> raporlarda ve -k filtrelerinde kullanılır.
    """
    return [
        pytest.param(rule, id=rule["name"], marks=pytest.mark.severity(rule.get("severity", "NO-GO")))
        for rule in load_rules().get(section) or []
    ]
