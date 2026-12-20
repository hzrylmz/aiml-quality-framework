"""Built-in business rules."""

import sys
from pathlib import Path

import pandas as pd

TEMPLATE = Path(__file__).resolve().parent.parent / "aiml_quality" / "template"
sys.path.insert(0, str(TEMPLATE))

from gatekeeper.validators.business_validator import BusinessValidator  # noqa: E402


def freshness(dates, max_age_days=30):
    df = pd.DataFrame({"updated": dates})
    rule = {"name": "fresh", "type": "custom", "function": "freshness",
            "params": {"column": "updated", "max_age_days": max_age_days}, "severity": "CONDITIONAL GO"}
    return BusinessValidator(df).validate_rule(rule)


def test_freshness():
    today = pd.Timestamp.now().normalize()
    fresh = freshness([today - pd.Timedelta(days=400), today - pd.Timedelta(days=2)])
    assert fresh.success and "2 days old" in fresh.message

    stale = freshness([today - pd.Timedelta(days=90), today - pd.Timedelta(days=45)])
    assert not stale.success and "45 days old (maximum 30)" in stale.message

    assert freshness(["2020-01-01", None]).success is False                       # strings are parsed
    assert freshness(pd.Series([today], dtype="datetime64[ns]").dt.tz_localize("UTC")).success
    assert not freshness([None, "not a date"]).success


def test_no_future_dates_allows_any_time_today():
    today = pd.Timestamp.now().normalize()
    df = pd.DataFrame({"d": [today + pd.Timedelta(hours=23, minutes=59, seconds=59),
                             today + pd.Timedelta(days=1), "not a date"]})
    rule = {"name": "nf", "type": "custom", "function": "no_future_dates", "params": {"columns": ["d"]}}
    result = BusinessValidator(df).validate_rule(rule)
    assert result.details["violations"] == 1 and result.details["sample_violation_index"] == ["1"]


def test_valid_dates():
    df = pd.DataFrame({"d": ["2026-01-01", "not-a-date", None, "2026-13-45"]})
    rule = {"name": "v", "type": "custom", "function": "valid_dates", "params": {"columns": ["d"]}}
    result = BusinessValidator(df).validate_rule(rule)
    assert not result.success and result.details["sample_violation_index"] == ["1", "3"]


def test_date_rules_accept_mixed_valid_formats():
    """QA F02: two valid ISO formats in one column are both dates."""
    df = pd.DataFrame({"d": ["2026-01-01", "2026-01-02T12:30:00Z", None]})
    rule = {"name": "v", "type": "custom", "function": "valid_dates", "params": {"columns": ["d"]}}
    assert BusinessValidator(df).validate_rule(rule).success
    future = {"name": "f", "type": "custom", "function": "no_future_dates", "params": {"columns": ["d"]}}
    assert BusinessValidator(df).validate_rule(future).success
