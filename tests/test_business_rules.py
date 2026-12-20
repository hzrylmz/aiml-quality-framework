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
