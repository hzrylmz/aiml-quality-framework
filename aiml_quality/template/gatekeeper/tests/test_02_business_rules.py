"""Özel / çapraz kolon iş kuralları (Pandas).

Kurallar: configs/gatekeeper_rules.yaml -> business_rules
  * 'expression' kuralları sadece YAML ile eklenir.
  * 'custom' kurallar için gatekeeper/validators/business_validator.py içinde
    @BusinessValidator.register("ad") ile fonksiyon yazıp YAML'dan çağırın.

YAML ile ifade edilemeyen tek seferlik bir kural gerekiyorsa en alttaki
örnekteki gibi doğrudan bir test de yazabilirsiniz.
"""

import pytest

from gatekeeper.rules import rule_params

STAGE = "business_rules"


@pytest.mark.parametrize("rule", rule_params("business_rules"))
def test_business_rule(rule, business_validator, record_property):
    result = business_validator.validate_rule(rule)
    record_property("message", result.message)
    record_property("details", result.details)
    assert result.success, result.failure_message()


# ---------------------------------------------------------------------------
# Örnek: koda gömülü özel kural şablonu. severity marker'ı karar motoruna iletilir.
# ---------------------------------------------------------------------------
@pytest.mark.severity("KOŞULLU GO")
def test_example_inline_rule_tenure_consistency(dataset, record_property):
    """tenure_months, signup_date ile last_activity_date arasındaki aydan büyük olmamalı."""
    months_between = (dataset["last_activity_date"] - dataset["signup_date"]).dt.days / 30.44
    violations = int((dataset["tenure_months"] > months_between.round() + 1).sum())
    record_property("message", f"{violations} satırda tenure_months tarih aralığıyla tutarsız")
    assert violations == 0, f"{violations} satırda tenure_months tutarsız"
