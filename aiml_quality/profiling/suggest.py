"""Suggested Gatekeeper rules from a data profile.

Only structural checks that the data itself supports are suggested: schema,
row count, missing values, uniqueness, allowed values, ranges and future
dates. Business rules cannot be read from the data and are left to people.

The output is a YAML file in the format of configs/gatekeeper_rules.yaml. It
is never applied automatically: it describes the data as it is today,
including any errors it already has, so it must be reviewed first.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date
from typing import Any

import yaml

from aiml_quality.profiling.stats import MAX_CATEGORIES, ColumnProfile, DataProfile

RANGE_MARGIN = 0.10        # numeric ranges are widened by 10% of the observed span on each side
MAX_MISSING_FOR_RULE = 0.20


@dataclass
class Suggestion:
    section: str           # data_quality | business_rules
    rule: dict[str, Any]
    why: str


def _slug(name: str) -> str:
    return re.sub(r"[^0-9a-zA-Z]+", "_", name).strip("_").lower() or "column"


def _nice_bounds(lo: float, hi: float, integer: bool, non_negative: bool) -> tuple[float, float]:
    """Widen [lo, hi] by RANGE_MARGIN of the span and round outwards to a readable step."""
    span = hi - lo or abs(hi) or 1.0
    margin = span * RANGE_MARGIN
    step = 10 ** math.floor(math.log10(margin)) if margin > 0 else 1
    if integer:
        step = max(step, 1)
    low = math.floor((lo - margin) / step) * step
    high = math.ceil((hi + margin) / step) * step
    if non_negative:
        low = max(low, 0)
    if integer:
        return int(low), int(high)
    digits = max(0, -math.floor(math.log10(step)))
    return round(low, digits), round(high, digits)


def _mostly(present_ratio: float) -> float:
    """A tolerance a little below today's share of present values, in steps of 0.05."""
    return max(0.0, math.floor((present_ratio - 0.02) * 20) / 20)


def _column_rules(col: ColumnProfile) -> list[Suggestion]:
    out: list[Suggestion] = []
    slug = _slug(col.name)
    severity_id = "NO-GO" if col.looks_like_id else "CONDITIONAL GO"

    # ---------------------------------------------------------------- missing values
    if col.missing == 0:
        out.append(Suggestion("data_quality", {
            "name": f"{slug}_not_null", "expectation": "expect_column_values_to_not_be_null",
            "kwargs": {"column": col.name}, "severity": severity_id,
        }, "no missing values today"))
    elif col.missing_ratio <= MAX_MISSING_FOR_RULE:
        present = 1 - col.missing_ratio
        out.append(Suggestion("data_quality", {
            "name": f"{slug}_mostly_present", "expectation": "expect_column_values_to_not_be_null",
            "kwargs": {"column": col.name, "mostly": _mostly(present)}, "severity": "CONDITIONAL GO",
        }, f"{present:.1%} present today"))

    if col.count == 0:
        return out

    # ---------------------------------------------------------------- uniqueness
    if col.looks_like_id:
        duplicates = col.count - col.distinct
        why = "every value is unique today" if not duplicates else (
            f"looks like an identifier but has {duplicates} duplicate value(s) today: check them before using this rule"
        )
        out.append(Suggestion("data_quality", {
            "name": f"{slug}_unique", "expectation": "expect_column_values_to_be_unique",
            "kwargs": {"column": col.name}, "severity": "NO-GO",
        }, why))
        return out

    # ---------------------------------------------------------------- allowed values
    few_numbers = col.kind == "numeric" and col.stats.get("integer") and col.distinct <= 10
    if col.kind in ("categorical", "boolean") and col.distinct <= MAX_CATEGORIES or few_numbers:
        values = sorted((v["value"] for v in col.top_values), key=lambda v: (str(type(v)), v))
        rare = col.rare_values()
        why = f"{col.distinct} distinct value(s) today"
        if rare:
            why += f"; rare, check before keeping them: {', '.join(map(str, rare))}"
        out.append(Suggestion("data_quality", {
            "name": f"{slug}_allowed_values", "expectation": "expect_column_values_to_be_in_set",
            "kwargs": {"column": col.name, "value_set": values},
            "severity": "NO-GO" if few_numbers and col.distinct == 2 else "CONDITIONAL GO",
        }, why))
        return out

    # ---------------------------------------------------------------- ranges
    lo, hi = col.stats.get("min"), col.stats.get("max")
    if col.kind == "numeric" and lo is not None and col.distinct > 1:
        low, high = _nice_bounds(lo, hi, bool(col.stats["integer"]), non_negative=lo >= 0)
        why = f"observed {lo:g} .. {hi:g}, widened by {RANGE_MARGIN:.0%} and rounded"
        if col.stats.get("infinite"):
            why += f"; {col.stats['infinite']} infinite value(s) today fail this rule: fix them at the source"
        out.append(Suggestion("data_quality", {
            "name": f"{slug}_range", "expectation": "expect_column_values_to_be_between",
            "kwargs": {"column": col.name, "min_value": low, "max_value": high}, "severity": "CONDITIONAL GO",
        }, why))
    return out


def suggest(profile: DataProfile) -> list[Suggestion]:
    rows = profile.rows
    half = max(rows // 2, 1)
    step = 10 ** math.floor(math.log10(half))
    min_rows = half // step * step          # about half of today's rows, rounded down (2000 -> 1000)
    out = [
        Suggestion("data_quality", {
            "name": "row_count_min", "expectation": "expect_table_row_count_to_be_between",
            "kwargs": {"min_value": min_rows}, "severity": "NO-GO",
        }, f"{rows} rows today; alerts when a batch has less than about half of that"),
        Suggestion("data_quality", {
            "name": "schema_required_columns", "expectation": "expect_table_columns_to_match_set",
            "kwargs": {"column_set": [c.name for c in profile.columns], "exact_match": False}, "severity": "NO-GO",
        }, f"all {len(profile.columns)} columns must be present; extra columns are allowed"),
    ]
    for col in profile.columns:
        out.extend(_column_rules(col))

    dates = [c for c in profile.columns if c.kind == "datetime" and c.count and not c.stats.get("future")]
    if dates:
        out.append(Suggestion("business_rules", {
            "name": "no_future_dates", "type": "custom", "function": "no_future_dates",
            "params": {"columns": [c.name for c in dates]}, "max_violation_ratio": 0.0, "severity": "NO-GO",
        }, "no date is in the future today"))
    return out


# ---------------------------------------------------------------- YAML output
def _flow(value: Any) -> str:
    """One-line YAML for a value; dumped inside a mapping so scalars get no document-end marker."""
    text = yaml.safe_dump({"v": value}, default_flow_style=True, sort_keys=False, allow_unicode=True, width=10_000)
    return text.strip()[len("{v: "):-1]


def _rule_yaml(s: Suggestion) -> str:
    lines = [f"  - name: {s.rule['name']}", f"    # {s.why}"]
    for key, value in s.rule.items():
        if key == "name":
            continue
        lines.append(f"    {key}: {_flow(value)}")
    return "\n".join(lines)


def to_yaml(profile: DataProfile, suggestions: list[Suggestion]) -> str:
    header = f"""# =====================================================================
# SUGGESTED GATEKEEPER RULES
# Generated by `aiml-quality profile` from {profile.source}
# ({profile.rows} rows, {len(profile.columns)} columns) on {date.today().isoformat()}.
# ---------------------------------------------------------------------
# REVIEW BEFORE USE. These rules describe the data as it is today,
# including any errors it already has: a wrong value in today's data
# becomes an allowed value here. Check every rule (and the 'rare' notes),
# then copy what you keep into configs/gatekeeper_rules.yaml.
#
# Only structural checks are suggested. Business rules (relations between
# columns, domain limits) cannot be read from the data: add them yourself.
# Severities are a starting point.
# =====================================================================
"""
    parts = [header]
    for section in ("data_quality", "business_rules"):
        items = [s for s in suggestions if s.section == section]
        if items:
            parts.append(f"{section}:\n" + "\n\n".join(_rule_yaml(s) for s in items) + "\n")
    return "\n".join(parts)
