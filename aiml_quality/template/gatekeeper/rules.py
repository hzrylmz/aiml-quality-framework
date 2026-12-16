"""Reads configs/gatekeeper_rules.yaml and turns rules into pytest parameters."""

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
    """Turns every rule in a YAML section into a pytest.param carrying a severity marker.

    The test id is the rule's 'name' -> used in reports and -k filters.
    """
    return [
        pytest.param(rule, id=rule["name"], marks=pytest.mark.severity(rule.get("severity", "NO-GO")))
        for rule in load_rules().get(section) or []
    ]
