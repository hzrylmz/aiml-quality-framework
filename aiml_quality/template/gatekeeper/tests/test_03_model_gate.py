"""Model quality gate (scikit-learn).

If models/selected_model.pkl is missing, every test in this file is SKIPPED
automatically and the decision engine only lists them as notes. Once a model
is added, the checks under configs/gatekeeper_rules.yaml -> model_gate.checks
(performance, overfitting, drift, segments, leakage) become active.

To create a sample model: python train_sample_model.py
"""

import pytest

from gatekeeper.rules import load_rules
from gatekeeper.validators import ModelValidator

STAGE = "model_gate"
MODEL_CFG = load_rules()["model_gate"]

pytestmark = pytest.mark.skipif(
    not ModelValidator.model_exists(MODEL_CFG),
    reason=f"{MODEL_CFG['model_path']} not found - model tests activate once a model is added",
)


def _check_params():
    return [
        pytest.param(c, id=c["name"], marks=pytest.mark.severity(c.get("severity", "NO-GO")))
        for c in MODEL_CFG.get("checks") or []
    ]


@pytest.mark.severity("NO-GO")
def test_model_loads_and_predicts(model_validator, dataset, record_property):
    """The model must load and produce predictions for the data schema (smoke test)."""
    model = model_validator.model
    assert hasattr(model, "predict"), "The model object has no predict() method"
    features = model_validator.prepare(dataset).drop(columns=[model_validator.label]).head(20)
    preds = model.predict(features)
    record_property("message", f"Predictions produced for {len(preds)} samples")
    assert len(preds) == len(features)


@pytest.mark.parametrize("check_cfg", _check_params())
def test_model_check(check_cfg, model_validator, record_property):
    result = model_validator.validate_check(check_cfg)
    record_property("message", result.message)
    record_property("details", result.details)
    assert result.success, result.failure_message()
