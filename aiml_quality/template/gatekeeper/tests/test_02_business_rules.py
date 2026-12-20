"""Custom / cross-column business rules (pandas).

Rules: configs/gatekeeper_rules.yaml -> business_rules
  * 'expression' rules are added through YAML only.
  * For 'custom' rules, write a function in gatekeeper/validators/business_validator.py,
    register it with @BusinessValidator.register("name") and reference it from YAML.

If you need a one-off rule that cannot be expressed in YAML, you can also
write a test directly, as in the example at the bottom.
"""

import pytest

from gatekeeper.rules import rule_params

STAGE = "business_rules"


@pytest.mark.parametrize("rule", rule_params("business_rules"))
def test_business_rule(rule, business_validator, check_result):
    check_result(business_validator.validate_rule(rule))


# ---------------------------------------------------------------------------
# Example: an inline custom rule. The severity marker is passed to the decision engine.
# ---------------------------------------------------------------------------
@pytest.mark.severity("CONDITIONAL GO")
def test_example_inline_rule_tenure_consistency(dataset, record_property):
    """tenure_months must not exceed the months between signup_date and last_activity_date.
    An example for the sample data: skipped when your data does not have these columns."""
    needed = {"tenure_months", "signup_date", "last_activity_date"}
    if not needed <= set(dataset.columns):
        pytest.skip(f"example rule for the sample data; columns not in this dataset: {sorted(needed - set(dataset.columns))}")
    months_between = (dataset["last_activity_date"] - dataset["signup_date"]).dt.days / 30.44
    violations = int((dataset["tenure_months"] > months_between.round() + 1).sum())
    record_property("message", f"{violations} rows have tenure_months inconsistent with the date range")
    assert violations == 0, f"{violations} rows have inconsistent tenure_months"
