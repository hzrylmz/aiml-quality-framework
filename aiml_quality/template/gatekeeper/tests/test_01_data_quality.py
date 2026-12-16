"""Yapısal veri kalitesi kontrolleri (Great Expectations).

Kurallar: configs/gatekeeper_rules.yaml -> data_quality
Yeni kural eklemek için sadece YAML'ı düzenleyin; bu dosyaya dokunmanız gerekmez.
"""

import pytest

from gatekeeper.rules import rule_params

STAGE = "data_quality"


@pytest.mark.parametrize("rule", rule_params("data_quality"))
def test_data_quality(rule, gx_validator, record_property):
    result = gx_validator.validate_rule(rule)
    record_property("message", result.message)
    record_property("details", result.details)
    assert result.success, result.failure_message()
