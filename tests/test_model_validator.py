"""Model validator tests for the three task types, with small in-memory models."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

TEMPLATE = Path(__file__).resolve().parent.parent / "aiml_quality" / "template"
sys.path.insert(0, str(TEMPLATE))

from gatekeeper.validators.model_validator import ModelValidator  # noqa: E402


def make_validator(task_type: str, df: pd.DataFrame, model) -> ModelValidator:
    cfg = {"model_path": "unused.pkl", "label": "y", "task_type": task_type, "cat_features": ["seg"]}
    validator = ModelValidator(cfg, df=df)
    model.fit(df[["x"]], df["y"])
    validator._model = model
    validator.features = lambda d: d[["x"]]
    return validator


@pytest.fixture
def data() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    x = rng.normal(size=600)
    return pd.DataFrame({"x": x, "seg": rng.choice(["a", "b"], 600), "noise": rng.normal(size=600)}).assign(
        reg=3 * x + rng.normal(scale=0.5, size=600),
        cls=np.select([x < -0.5, x < 0.5], ["low", "mid"], "high"),
    )


def test_multiclass_metrics(data):
    v = make_validator("multiclass", data.rename(columns={"cls": "y"}), LogisticRegression())
    result = v.validate_check(
        {"name": "perf", "type": "performance",
         "params": {"min": {"f1": 0.7, "precision": 0.7, "recall": 0.7, "roc_auc": 0.9}, "max": {"log_loss": 1.0}}}
    )
    assert result.success, result.message
    with pytest.raises(ValueError, match="does not apply to task_type 'multiclass'"):
        v.validate_check({"name": "b", "type": "performance", "params": {"max": {"brier": 0.2}}})


def test_regression_metrics_and_segment_max_value(data):
    v = make_validator("regression", data.rename(columns={"reg": "y"}), LinearRegression())
    assert v.validate_check({"name": "p", "type": "performance", "params": {"min": {"r2": 0.9}, "max": {"mae": 1.0}}}).success
    seg = v.validate_check(
        {"name": "s", "type": "segment_performance", "params": {"metric": "mae", "max_value": 1.0}}
    )
    assert seg.success and set(seg.details["segments"]) == {"seg=a", "seg=b"}
    strict = v.validate_check(
        {"name": "s", "type": "segment_performance", "params": {"metric": "mae", "max_value": 0.01}}
    )
    assert not strict.success
    with pytest.raises(ValueError, match="does not apply to task_type 'regression'"):
        v.validate_check({"name": "a", "type": "performance", "params": {"min": {"roc_auc": 0.5}}})


def test_calibration_ece_and_bins(data):
    binary = data.assign(y=(data["x"] + np.random.default_rng(1).normal(size=len(data)) > 0).astype(int))
    v = make_validator("binary", binary, LogisticRegression())
    result = v.validate_check({"name": "cal", "type": "calibration", "params": {"max_ece": 0.1, "bins": 5}})
    assert result.success, result.message
    bins = result.details["calibration_bins"]
    assert sum(b["n"] for b in bins) == len(v.splits()[1])          # every test row lands in one bin
    assert all(0 <= b["mean_predicted"] <= 1 and 0 <= b["observed_rate"] <= 1 for b in bins)
    strict = v.validate_check({"name": "cal", "type": "calibration", "params": {"max_ece": 0.0}})
    assert not strict.success


def test_calibration_uses_the_positive_class_of_string_labels(data):
    labelled = data.assign(y=np.where(data["x"] > 0, "yes", "no"))
    v = make_validator("binary", labelled, LogisticRegression())
    result = v.validate_check({"name": "cal", "type": "calibration", "params": {"max_ece": 0.2}})
    assert result.success, result.message


def test_calibration_only_applies_to_binary(data):
    v = make_validator("regression", data.rename(columns={"reg": "y"}), LinearRegression())
    result = v.validate_check({"name": "cal", "type": "calibration"})
    assert result.success and "Only applies to binary" in result.message
