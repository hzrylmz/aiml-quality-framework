"""Reads configs/gatekeeper_rules.yaml and turns rules into pytest parameters."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import pytest

from shared.config_loader import load_yaml

RULES_FILE = "configs/gatekeeper_rules.yaml"


class RulesConfigError(ValueError):
    """The rules YAML is not valid (e.g. duplicate or missing rule names)."""


def rule_sections(rules: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Every list of named rules in the YAML: {section label: rules}."""
    return {
        "data_quality": rules.get("data_quality") or [],
        "business_rules": rules.get("business_rules") or [],
        "model_gate.checks": (rules.get("model_gate") or {}).get("checks") or [],
    }


def check_unique_names(rules: dict[str, Any]) -> None:
    """Rule names are test ids and report keys, so they must be present and unique across all sections."""
    seen: dict[str, list[str]] = {}
    for section, items in rule_sections(rules).items():
        for i, rule in enumerate(items):
            name = rule.get("name") if isinstance(rule, dict) else None
            if not name:
                raise RulesConfigError(f"{RULES_FILE}: {section}[{i}] has no 'name'")
            seen.setdefault(str(name), []).append(section)
    duplicates = {name: sections for name, sections in seen.items() if len(sections) > 1}
    if duplicates:
        listed = "; ".join(f"'{name}' in {', '.join(sections)}" for name, sections in duplicates.items())
        raise RulesConfigError(
            f"{RULES_FILE}: rule names must be unique across data_quality, business_rules "
            f"and model_gate.checks. Duplicates: {listed}"
        )


@lru_cache(maxsize=1)
def load_rules() -> dict[str, Any]:
    rules = load_yaml(RULES_FILE)
    check_unique_names(rules)
    return rules


def rule_params(section: str) -> list:
    """Turns every rule in a YAML section into a pytest.param carrying a severity marker.

    The test id is the rule's 'name' -> used in reports and -k filters.
    An empty section gives one skipped 'no_rules' test with a plain reason,
    instead of pytest's "got empty parameter set" row named NOTSET.
    """
    rules = load_rules().get(section) or []
    if not rules:
        return [pytest.param(None, id="no_rules", marks=pytest.mark.skip(
            reason=f"No rules in the {section} section of {RULES_FILE}"))]
    return [
        pytest.param(rule, id=rule["name"], marks=pytest.mark.severity(rule.get("severity", "NO-GO")))
        for rule in rules
    ]
