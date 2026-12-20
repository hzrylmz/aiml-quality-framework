"""Custom / cross-column business rules with pandas.

Two rule types are supported:
    expression : a DataFrame.eval expression that must be True for every row.
                 If 'when' is given, the rule only applies to rows matching it.
    custom     : a Python function registered with @BusinessValidator.register.

To add a custom rule:

    @BusinessValidator.register("my_rule")
    def my_rule(df, **params) -> pd.Series | tuple[bool, str]:
        ...

    - Returning a boolean pd.Series: rows that are False count as violations.
    - Returning (bool, message): a table-level pass/fail decision.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable

import pandas as pd

from gatekeeper.validators.result import ValidationResult

RuleFn = Callable[..., "pd.Series | tuple[bool, str]"]


class BusinessValidator:
    _registry: dict[str, RuleFn] = {}

    def __init__(self, df: pd.DataFrame):
        self.df = df

    # ------------------------------------------------------------- registry
    @classmethod
    def register(cls, name: str) -> Callable[[RuleFn], RuleFn]:
        def decorator(fn: RuleFn) -> RuleFn:
            cls._registry[name] = fn
            return fn

        return decorator

    @classmethod
    def available_rules(cls) -> list[str]:
        return sorted(cls._registry)

    # ------------------------------------------------------------- execution
    def validate_rule(self, rule: dict[str, Any]) -> ValidationResult:
        rule_type = rule.get("type", "expression")
        if rule_type == "expression":
            outcome = self._run_expression(rule)
        elif rule_type == "custom":
            fn = self._registry.get(rule["function"])
            if fn is None:
                raise ValueError(
                    f"Unregistered custom rule: {rule['function']!r}. "
                    f"Available: {self.available_rules()}"
                )
            outcome = fn(self.df, **(rule.get("params") or {}))
        else:
            raise ValueError(f"Unknown rule type: {rule_type!r}")

        if isinstance(outcome, tuple):
            success, message = outcome
            return ValidationResult(rule["name"], bool(success), rule.get("severity", "NO-GO"), message)

        return self._from_mask(rule, outcome)

    def _run_expression(self, rule: dict[str, Any]) -> pd.Series:
        df = self.df
        if rule.get("when"):
            df = df[df.eval(rule["when"])]
        mask = df.eval(rule["rule"])
        if not isinstance(mask, pd.Series) or mask.dtype != bool:
            raise ValueError(f"Expression '{rule['rule']}' must produce a row-wise True/False result.")
        return mask

    def _from_mask(self, rule: dict[str, Any], mask: pd.Series) -> ValidationResult:
        mask = mask.fillna(False).astype(bool)
        checked = int(mask.size)
        violations = int((~mask).sum())
        ratio = violations / checked if checked else 0.0
        allowed = float(rule.get("max_violation_ratio", 0.0))
        success = ratio <= allowed
        sample_idx = mask[~mask].index[:5].tolist()
        message = (
            f"{violations}/{checked} rows violate ({ratio * 100:.2f}%, allowed {allowed * 100:.2f}%)"
            + ("" if success else f"; sample index: {sample_idx}")
        )
        return ValidationResult(
            name=rule["name"],
            success=success,
            severity=rule.get("severity", "NO-GO"),
            message=message,
            details={
                "checked_rows": checked,
                "violations": violations,
                "violation_ratio": round(ratio, 6),
                "max_violation_ratio": allowed,
                "sample_violation_index": [str(i) for i in sample_idx],
            },
        )


# ====================================================================
# Built-in custom rules — add your own below
# ====================================================================


@BusinessValidator.register("no_future_dates")
def no_future_dates(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    """The given date columns must not contain dates after today (any time today is fine).
    Values that are not dates are not checked here."""
    today = pd.Timestamp.now().normalize()
    mask = pd.Series(True, index=df.index)
    for col in columns:
        values = pd.to_datetime(df[col], errors="coerce")
        if values.dt.tz is not None:
            values = values.dt.tz_localize(None)
        mask &= values.isna() | (values.dt.normalize() <= today)
    return mask


@BusinessValidator.register("valid_dates")
def valid_dates(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    """Every value that is present in the given columns must be a date (row level).
    Missing values are left to a not-null rule; "not-a-date" or "2026-13-45" are violations."""
    mask = pd.Series(True, index=df.index)
    for col in columns:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")          # mixed formats are parsed one by one
            parsed = pd.to_datetime(df[col], errors="coerce")
        mask &= df[col].isna() | parsed.notna()
    return mask


@BusinessValidator.register("min_class_ratio")
def min_class_ratio(df: pd.DataFrame, column: str, min_ratio: float) -> tuple[bool, str]:
    """Every class of the target must make up at least min_ratio of the rows (imbalance check)."""
    dist = df[column].value_counts(normalize=True)
    worst_class, worst_ratio = dist.idxmin(), float(dist.min())
    success = worst_ratio >= min_ratio
    return success, (
        f"Least represented class '{worst_class}': {worst_ratio * 100:.2f}% "
        f"(minimum {min_ratio * 100:.2f}%)"
    )


@BusinessValidator.register("freshness")
def freshness(df: pd.DataFrame, column: str, max_age_days: float) -> tuple[bool, str]:
    """The newest date in a column must be at most max_age_days old (stale data check)."""
    values = pd.to_datetime(df[column], errors="coerce")
    if values.dt.tz is not None:
        values = values.dt.tz_localize(None)
    newest = values.max()
    if pd.isna(newest):
        return False, f"'{column}' has no valid dates"
    age = max((pd.Timestamp.now().normalize() - newest.normalize()).days, 0)   # calendar days
    return age <= max_age_days, (
        f"Newest '{column}': {newest:%Y-%m-%d}, {age} day{'' if age == 1 else 's'} old (maximum {max_age_days:g})"
    )
