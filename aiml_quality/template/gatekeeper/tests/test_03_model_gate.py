"""Model quality gate (scikit-learn).

If models/selected_model.pkl is missing, every test in this file is SKIPPED
automatically and the decision engine only lists them as notes. Once a model
is added, the checks under configs/gatekeeper_rules.yaml -> model_gate.checks
(train/test overlap, performance, overfitting, drift, segments, leakage, ...) become active.

With model_gate.require_data_go: true (default), the model tests are also SKIPPED
when data_quality or business_rules already has a NO-GO failure: metrics computed on
data that failed the gate are not meaningful. CONDITIONAL GO violations do not block
them. Skipped tests do not change the decision; the reason is listed as a note.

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


@pytest.fixture(autouse=True)
def _require_data_go(engine):
    """Skips model tests when an earlier stage has a NO-GO failure (test files run in order)."""
    if not MODEL_CFG.get("require_data_go", True):
        return
    blocking = engine.blocking_failures(stages=("data_quality", "business_rules"))
    if blocking:
        names = ", ".join(r.name for r in blocking)
        pytest.skip(f"data_quality/business_rules has NO-GO failures ({names})")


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
def test_model_check(check_cfg, model_validator, check_result):
    check_result(model_validator.validate_check(check_cfg))
