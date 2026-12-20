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
    assert result.skipped and "Only applies to binary" in result.message


def test_production_comparison(data, tmp_path: Path):
    import pickle

    binary = data.assign(y=(data["x"] + np.random.default_rng(2).normal(scale=0.5, size=len(data)) > 0).astype(int))
    v = make_validator("binary", binary, LogisticRegression())
    check = {"name": "prod", "type": "production_comparison",
             "params": {"metrics": ["roc_auc"], "max_relative_degradation": 0.02,
                        "production_model_path": str(tmp_path / "production.pkl")}}

    first = v.validate_check(check)                                    # no production model yet
    assert first.skipped and "No production model" in first.message

    good = LogisticRegression().fit(binary[["x"]], binary["y"])         # as good as the new model
    pickle.dump(good, open(tmp_path / "production.pkl", "wb"))
    assert v.validate_check(check).success

    # A new model that is clearly worse than production on the same test data
    from sklearn.dummy import DummyClassifier

    worse = make_validator("binary", binary, DummyClassifier(strategy="prior"))
    result = worse.validate_check(check)
    assert not result.success and "vs production" in result.message
    assert result.details["roc_auc"]["relative_change"] < -0.02


def test_checks_that_do_not_apply_are_skipped(data):
    v = make_validator("regression", data.rename(columns={"reg": "y"}), LinearRegression())
    for check_type in ("calibration", "leakage"):
        result = v.validate_check({"name": "c", "type": check_type})
        assert result.skipped and "Only applies to binary" in result.message


def test_train_test_overlap_by_id_and_by_row(tmp_path: Path):
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"customer_id": np.arange(200), "x": rng.normal(size=200), "y": rng.integers(0, 2, 200)})
    cfg = {"model_path": "unused.pkl", "label": "y", "drop_columns": ["customer_id"]}

    def check(frame, **params):
        return ModelValidator(cfg, df=frame).validate_check(
            {"name": "overlap", "type": "train_test_overlap", "params": params}
        )

    clean = check(df, id_columns=["customer_id"])
    assert clean.success and clean.details["overlapping_rows"] == 0, clean.message

    # Several rows per customer: a random split puts the same customer on both sides,
    # even though customer_id is in drop_columns
    repeated = pd.concat([df, df.assign(x=df["x"] + 1)], ignore_index=True)
    by_id = check(repeated, id_columns=["customer_id"])
    assert not by_id.success and by_id.details["overlapping_rows"] > 0
    assert by_id.details["sample"] and "customer_id" in by_id.details["sample"][0]
    assert check(repeated, id_columns=["customer_id"], max_overlap_ratio=1.0).success
    assert check(repeated).success                       # rows differ in x: no identical records

    duplicated = pd.concat([df, df], ignore_index=True)  # identical records
    assert not check(duplicated).success

    # Separate train / test files
    df.iloc[:150].to_parquet(tmp_path / "train.parquet")
    df.iloc[140:].to_parquet(tmp_path / "test.parquet")  # 10 shared rows
    files = ModelValidator({**cfg, "train_path": str(tmp_path / "train.parquet"),
                            "test_path": str(tmp_path / "test.parquet")})
    result = files.validate_check({"name": "o", "type": "train_test_overlap", "params": {"id_columns": ["customer_id"]}})
    assert not result.success and result.details["overlapping_rows"] == 10

    with pytest.raises(ValueError, match="id_columns not found"):
        check(df, id_columns=["no_such_column"])
