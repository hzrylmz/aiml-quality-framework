"""Great Expectations (v1.x) wrapper.

Each YAML rule is turned into an Expectation class from gx.expectations
and run against the DataFrame inside an ephemeral GX context, so the
project needs no great_expectations/ folder or persistent context.
"""

from __future__ import annotations

import os
from typing import Any

import pandas as pd

from gatekeeper.validators.result import ValidationResult

# Disable GX anonymous usage statistics
os.environ.setdefault("GX_ANALYTICS_ENABLED", "False")

import great_expectations as gx  # noqa: E402


def _to_class_name(snake: str) -> str:
    """expect_column_values_to_not_be_null -> ExpectColumnValuesToNotBeNull"""
    return "".join(part.capitalize() for part in snake.split("_"))


class GXValidator:
    """Binds the DataFrame to a GX batch once and runs rules one by one."""

    def __init__(self, df: pd.DataFrame, name: str = "gatekeeper"):
        self.df = df
        self.context = gx.get_context(mode="ephemeral")
        source = self.context.data_sources.add_pandas(name=f"{name}_source")
        asset = source.add_dataframe_asset(name=f"{name}_asset")
        batch_definition = asset.add_batch_definition_whole_dataframe(f"{name}_batch")
        self.batch = batch_definition.get_batch(batch_parameters={"dataframe": df})

    @staticmethod
    def build_expectation(expectation: str, kwargs: dict[str, Any] | None = None):
        class_name = _to_class_name(expectation)
        cls = getattr(gx.expectations, class_name, None)
        if cls is None:
            raise ValueError(
                f"Unknown GX expectation: '{expectation}' ({class_name}). "
                "Valid names: https://greatexpectations.io/expectations/"
            )
        return cls(**(kwargs or {}))

    def validate_rule(self, rule: dict[str, Any]) -> ValidationResult:
        expectation = self.build_expectation(rule["expectation"], rule.get("kwargs"))
        result = self.batch.validate(expectation)
        raw = result.result or {}
        details = {
            k: raw[k]
            for k in (
                "observed_value",
                "element_count",
                "unexpected_count",
                "unexpected_percent",
                "partial_unexpected_list",
                "details",
            )
            if k in raw
        }
        if result.exception_info and result.exception_info.get("raised_exception"):
            details["exception"] = result.exception_info.get("exception_message")

        if result.success:
            message = "OK"
        elif "exception" in details:
            message = f"GX error: {details['exception']}"
        elif "unexpected_count" in details:
            message = (
                f"{details['unexpected_count']} unexpected values "
                f"({details.get('unexpected_percent', 0):.2f}%); "
                f"sample: {details.get('partial_unexpected_list', [])[:5]}"
            )
        else:
            message = f"Observed value: {details.get('observed_value')}"

        return ValidationResult(
            name=rule["name"],
            success=bool(result.success),
            severity=rule.get("severity", "NO-GO"),
            message=message,
            details=_json_safe(details),
        )


def _json_safe(obj: Any) -> Any:
    """Simplifies numpy/pandas types so they can be written to reports."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return obj.item()
        except (ValueError, TypeError):
            pass
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)
