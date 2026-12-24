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


def binary_data(data: pd.DataFrame) -> pd.DataFrame:
    return data.assign(y=(data["x"] + np.random.default_rng(2).normal(scale=0.5, size=len(data)) > 0).astype(int))


def test_performance_confidence_uses_the_pessimistic_bound(data):
    v = make_validator("binary", binary_data(data), LogisticRegression())

    def check(**params):
        return v.validate_check({"name": "perf", "type": "performance", "params": params})

    first = check(min={"roc_auc": 0.5}, max={"brier": 0.5}, confidence=0.95)
    assert first.success and "95% CI" in first.message
    score = first.details["scores"]["roc_auc"]
    low, high = first.details["intervals"]["roc_auc"]
    assert low < score < high
    assert check(min={"roc_auc": 0.5}, max={"brier": 0.5}, confidence=0.95).details == first.details  # reproducible

    # A threshold just under the score passes on the point estimate, but not on the lower bound
    limit = round(score - 0.005, 4)
    assert check(min={"roc_auc": limit}).success
    strict = check(min={"roc_auc": limit}, confidence=0.95)
    assert not strict.success and "lower bound" in strict.message

    brier = first.details["scores"]["brier"]
    upper = check(max={"brier": round(brier + 0.002, 4)}, confidence=0.95)
    assert not upper.success and "upper bound" in upper.message

    with pytest.raises(ValueError, match="confidence must be between 0 and 1"):
        check(min={"roc_auc": 0.5}, confidence=95)


def test_production_comparison_with_paired_bootstrap(data, tmp_path: Path):
    import pickle

    from sklearn.dummy import DummyClassifier

    binary = binary_data(data)
    path = tmp_path / "production.pkl"
    check = {"name": "prod", "type": "production_comparison",
             "params": {"metrics": ["roc_auc"], "max_relative_degradation": 0.02,
                        "production_model_path": str(path), "confidence": 0.95}}

    v = make_validator("binary", binary, LogisticRegression())
    pickle.dump(LogisticRegression().fit(binary[["x"]], binary["y"]), open(path, "wb"))
    same = v.validate_check(check)                          # the same model: no difference at all
    assert same.success and same.details["roc_auc"]["change_interval"] == [0.0, 0.0]

    worse = make_validator("binary", binary, DummyClassifier(strategy="prior")).validate_check(check)
    assert not worse.success and "95% CI" in worse.message

    # Production uses x only, the new model x + noise: a small difference. With a margin between
    # the point estimate and the pessimistic end, the plain check passes and the paired one fails.
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import make_pipeline

    only_x = make_pipeline(ColumnTransformer([("x", "passthrough", ["x"])]), LogisticRegression())
    pickle.dump(only_x.fit(binary[["x", "noise"]], binary["y"]), open(path, "wb"))
    new = make_validator("binary", binary, LogisticRegression())
    new.features = lambda d: d[["x", "noise"]]
    new._model = LogisticRegression().fit(binary[["x", "noise"]], binary["y"])
    probe = new.validate_check(check).details["roc_auc"]
    change, (low, high) = probe["relative_change"], probe["change_interval"]
    assert low < change < high and low < 0
    margin = round(-low / 2 if change >= 0 else (-change - low) / 2, 4)
    params = {**check["params"], "max_relative_degradation": margin}
    assert new.validate_check({**check, "params": {**params, "confidence": None}}).success
    assert not new.validate_check({**check, "params": params}).success


# ---------------------------------------------------------------- unmeasurable values never pass
from gatekeeper.validators.model_validator import psi  # noqa: E402


def test_nan_scores_and_intervals_never_pass(data):
    v = make_validator("binary", binary_data(data), LogisticRegression())
    one_class = binary_data(data).assign(y=0)
    v._splits = (v.splits()[0], one_class.iloc[:20])          # test set with one class only
    v._pred_cache.clear()
    with pytest.raises(ValueError, match="cannot be computed"):
        v.validate_check({"name": "auc", "type": "performance", "params": {"min": {"roc_auc": 0.99}}})

    nineteen_to_one = one_class.iloc[:20].copy()
    nineteen_to_one.iloc[0, nineteen_to_one.columns.get_loc("y")] = 1
    v._splits, _ = (v.splits()[0], nineteen_to_one), v._pred_cache.clear()
    # The QA case: 19 negatives and 1 positive, min roc_auc 0.99. Resamples without the positive
    # are left out; the interval comes from the rest and is finite, and the check fails.
    tiny = v.validate_check({"name": "auc", "type": "performance",
                             "params": {"min": {"roc_auc": 0.99}, "confidence": 0.95, "n_bootstrap": 100}})
    assert not tiny.success and np.isfinite(tiny.details["intervals"]["roc_auc"]).all(), tiny.message



def test_empty_thresholds_are_config_errors(data):
    v = make_validator("binary", binary_data(data), LogisticRegression())
    for check in ({"type": "performance", "params": {}},
                  {"type": "performance", "params": {"min": {}, "max": {}}},
                  {"type": "train_test_gap", "params": {"metrics": []}},
                  {"type": "production_comparison", "params": {"metrics": []}}):
        with pytest.raises(ValueError, match="needs at least one"):
            v.validate_check({"name": "c", **check})


def test_drift_without_values_does_not_pass(data):
    assert np.isnan(psi(pd.Series([np.nan] * 5), pd.Series([1.0, 2.0])))
    df = binary_data(data).assign(empty=np.nan)
    v = make_validator("binary", df, LogisticRegression())
    result = v.validate_check({"name": "d", "type": "feature_drift", "params": {"columns": ["x", "empty"]}})
    assert not result.success and "cannot compare" in result.message and result.details["no_values"] == ["empty"]


def test_segments_are_measured_or_skipped(data):
    # Regression, one segment with a constant target: MAE can be computed and must be checked
    df = pd.DataFrame({"x": np.zeros(40), "seg": "a", "y": 100.0})
    v = make_validator("regression", df, LinearRegression())
    v._model = type("Zero", (), {"predict": lambda self, X: np.zeros(len(X))})()
    result = v.validate_check({"name": "s", "type": "segment_performance",
                               "params": {"metric": "mae", "max_value": 1, "min_segment_size": 1}})
    assert not result.success and "mae=100.0" in result.message

    # Binary roc_auc: segments that are too small or have one class are skipped, never passed
    b = make_validator("binary", binary_data(data), LogisticRegression())
    none = b.validate_check({"name": "s", "type": "segment_performance",
                             "params": {"metric": "roc_auc", "min_value": 0.99, "min_segment_size": 10_000}})
    assert none.skipped and "No segment could be measured" in none.message

    # A metric that does not fit the task is rejected even when no segment is measured
    with pytest.raises(ValueError, match="does not apply"):
        v.validate_check({"name": "s", "type": "segment_performance",
                          "params": {"metric": "roc_auc", "min_value": 0.8, "min_segment_size": 10_000}})


def test_overlap_matches_int_and_float_ids(tmp_path: Path):
    pd.DataFrame({"id": [1, 2, 3], "x": [0.1, 0.2, 0.3], "y": [0, 1, 0]}).to_parquet(tmp_path / "train.parquet")
    for dtype in ("int64", "float64"):
        test = pd.DataFrame({"id": [2, 4], "x": [0.5, 0.6], "y": [1, 0]}).astype({"id": dtype})
        test.to_parquet(tmp_path / "test.parquet")
        v = ModelValidator({"model_path": "unused.pkl", "label": "y", "drop_columns": ["id"],
                            "train_path": str(tmp_path / "train.parquet"), "test_path": str(tmp_path / "test.parquet")})
        result = v.validate_check({"name": "o", "type": "train_test_overlap", "params": {"id_columns": ["id"]}})
        assert not result.success and result.details["overlapping_rows"] == 1, (dtype, result.message)


# ---------------------------------------------------------------- time-based split and periods
from gatekeeper.validators.model_validator import split_data  # noqa: E402


def dated(n: int = 600) -> pd.DataFrame:
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"date": pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 180, n), unit="D"),
                       "x": rng.normal(size=n)})
    return df.assign(y=(df["x"] + rng.normal(scale=0.5, size=n) > 0).astype(int))


def test_split_by_time():
    df = dated()
    random_train, random_test = split_data(df, {"test_size": 0.3, "random_state": 42})
    assert random_test.equals(df.sample(frac=0.3, random_state=42))        # unchanged without time_column

    train, test = split_data(df, {"test_size": 0.3, "time_column": "date"})
    assert train["date"].max() < test["date"].min()                        # the past trains, the future tests
    assert len(train) + len(test) == len(df) and 0.25 < len(test) / len(df) < 0.35

    with pytest.raises(ValueError, match="missing or invalid dates"):
        split_data(df.assign(date=df["date"].where(df.index > 0)), {"time_column": "date"})
    with pytest.raises(ValueError, match="too few distinct dates"):
        split_data(df.assign(date=pd.Timestamp("2026-01-01")), {"time_column": "date"})
    with pytest.raises(ValueError, match="not a column"):
        split_data(df, {"time_column": "nope"})


def test_period_performance_finds_the_period_that_got_worse():
    df = dated()
    late = df["date"] >= pd.Timestamp("2026-06-01")
    df.loc[late, "y"] = np.random.default_rng(5).integers(0, 2, late.sum())  # the model stops working in June
    cfg = {"model_path": "unused.pkl", "label": "y", "task_type": "binary", "time_column": "date",
           "drop_columns": ["date"], "test_size": 0.5}
    v = ModelValidator(cfg, df=df)
    train = v.splits()[0]
    v._model = LogisticRegression().fit(train[["x"]], train["y"])
    v.features = lambda d: d[["x"]]

    result = v.validate_check({"name": "p", "type": "period_performance",
                               "params": {"metric": "roc_auc", "min_value": 0.7}})
    assert not result.success and "2026-06" in result.message and "2026-04" not in result.message
    assert list(result.details["periods"]) == sorted(result.details["periods"])  # in time order

    quarters = v.validate_check({"name": "p", "type": "period_performance",
                                 "params": {"metric": "roc_auc", "min_value": 0.5, "period": "Q"}})
    assert set(quarters.details["periods"]) <= {"2026Q1", "2026Q2", "2026Q3"}

    too_small = v.validate_check({"name": "p", "type": "period_performance",
                                  "params": {"metric": "roc_auc", "min_value": 0.5, "min_period_size": 10_000}})
    assert too_small.skipped and "No period could be measured" in too_small.message

    v.config = {**cfg, "time_column": None}
    with pytest.raises(ValueError, match="needs a date column"):
        v.validate_check({"name": "p", "type": "period_performance", "params": {"metric": "roc_auc", "min_value": 0.5}})


class ColumnScores:
    """A stub model whose probabilities are a column of the frame (picklable: module level)."""

    def __init__(self, column: str):
        self.column = column

    def predict(self, X):
        return (X[self.column] > 0.5).astype(int).to_numpy()

    def predict_proba(self, X):
        p = X[self.column].to_numpy()
        return np.c_[1 - p, p]


def test_production_comparison_by_segment(tmp_path: Path):
    """Overall within the margin, one segment clearly worse: the segment fails the check."""
    import pickle

    rng = np.random.default_rng(7)
    n = 4000
    seg = np.where(rng.uniform(size=n) < 0.8, "a", "b")
    x = rng.normal(size=n)
    y = (x + rng.normal(scale=1.0, size=n) > 0).astype(int)
    sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
    prod = sig(x + rng.normal(scale=0.8, size=n))                             # decent everywhere
    new = np.where(seg == "a", sig(x + rng.normal(scale=0.3, size=n)),        # better on a,
                   sig(x + rng.normal(scale=3.0, size=n)))                    # much worse on b
    df = pd.DataFrame({"seg": seg, "prod": prod, "new": new, "y": y})
    pickle.dump(ColumnScores("prod"), open(tmp_path / "prod.pkl", "wb"))
    v = ModelValidator({"model_path": "x", "label": "y", "task_type": "binary", "test_size": 0.5}, df=df)
    v._model = ColumnScores("new")
    v.features = lambda d: d[["prod", "new"]]
    params = {"metrics": ["roc_auc"], "max_relative_degradation": 0.02,
              "production_model_path": str(tmp_path / "prod.pkl")}

    def check(**extra):
        return v.validate_check({"name": "c", "type": "production_comparison", "params": {**params, **extra}})

    assert check().success                                           # overall -1.2%: within 2%
    by_segment = check(segments=["seg"])
    assert not by_segment.success and "seg=b roc_auc" in by_segment.message and "seg=a" not in by_segment.message
    assert by_segment.details["roc_auc"]["segments"]["seg=b"]["relative_change"] < -0.15

    with_ci = check(segments=["seg"], confidence=0.95, n_bootstrap=200)
    assert "seg=b roc_auc" in with_ci.message
    assert with_ci.details["roc_auc"]["segments"]["seg=b"]["change_interval"][1] < -0.02  # clearly worse
    assert "seg=a" not in with_ci.message

    small = check(segments=["seg"], min_segment_size=10_000)
    assert small.success and set(small.details["not_measured"]) == {"seg=a", "seg=b"}
    with pytest.raises(ValueError, match="segment column 'nope'"):
        check(segments=["nope"])


def test_business_cost(tmp_path: Path):
    # 10 rows: 4 positives. Probabilities chosen so that the counts at 0.5 are known.
    proba = np.array([0.9, 0.8, 0.6, 0.3, 0.7, 0.4, 0.2, 0.1, 0.1, 0.05])
    y = np.array(["yes", "yes", "yes", "yes", "no", "no", "no", "no", "no", "no"])
    df = pd.DataFrame({"p": proba, "y": y})
    v = ModelValidator({"model_path": "x", "label": "y", "task_type": "binary", "test_size": 0.5}, df=df)
    v._splits = (df, df)                      # score every row

    class Model:
        classes_ = np.array(["no", "yes"])    # the positive class is "yes"

        def predict(self, X):
            return np.where(X["p"] >= 0.5, "yes", "no")

        def predict_proba(self, X):
            return np.c_[1 - X["p"], X["p"]]

    v._model = Model()
    v.features = lambda d: d[["p"]]

    def check(**params):
        return v.validate_check({"name": "c", "type": "business_cost",
                                 "params": {"cost_false_positive": 10, "cost_false_negative": 100, **params}})

    at_half = check()                          # tp 3, fp 1, fn 1, tn 5 -> (10 + 100) / 10 = 11
    assert at_half.details["counts"] == {"tp": 3, "fp": 1, "fn": 1, "tn": 5}
    assert at_half.details["cost_per_row"] == 11.0
    assert at_half.details["act_on_none"] == 40.0 and at_half.details["act_on_all"] == 6.0
    assert not at_half.success and "acting on every row" in at_half.message   # 11 >= 6
    best = at_half.details["best_threshold"]
    assert 0.2 < best <= 0.3 and at_half.details["best_cost_per_row"] == 2.0  # all 4 caught, 2 false alarms (0.7, 0.4)
    curve = dict((th, c) for th, c in at_half.details["cost_curve"])      # cost per row at 0.01 .. 0.99
    assert len(curve) == 99 and curve[0.5] == 11.0 and curve[0.25] == 2.0 and curve[0.99] == 40.0

    assert check(threshold=0.25).success
    assert not check(threshold=0.25, max_cost_per_row=1.5).success     # it costs 2.0
    benefit = check(threshold=0.25, cost_true_positive=-50)       # a caught positive earns 50
    assert benefit.details["cost_per_row"] == round((4 * -50 + 2 * 10) / 10, 4)

    with pytest.raises(ValueError, match="threshold must be between 0 and 1"):
        check(threshold=50)
    v.task_type = "regression"
    assert check().skipped


# ---------------------------------------------------------------- second QA round (next branch)
def test_leakage_never_passes_on_nan(data):
    df = binary_data(data).assign(empty=np.nan)
    v = make_validator("binary", df, LogisticRegression())
    v.features = lambda d: d[["x", "empty"]]
    result = v.validate_check({"name": "l", "type": "leakage"})
    assert result.success and result.details["no_values"] == ["empty"] and "x" in result.details["single_feature_auc"]
    one_class = ModelValidator({"model_path": "x", "label": "y", "task_type": "binary"}, df=df.assign(y=0))
    one_class.features = lambda d: d[["x"]]
    with pytest.raises(ValueError, match="single class"):
        one_class.validate_check({"name": "l", "type": "leakage"})


def test_non_finite_params_are_rejected(data):
    v = make_validator("binary", binary_data(data), LogisticRegression())
    for params in ({"min": {"accuracy": float("nan")}}, {"max_psi": float("inf")},
                   {"cost_false_positive": float("nan"), "cost_false_negative": 1}):
        check_type = "performance" if "min" in params else "feature_drift" if "max_psi" in params else "business_cost"
        with pytest.raises(ValueError, match="finite numbers"):
            v.validate_check({"name": "c", "type": check_type, "params": params})


def test_business_cost_rejects_nan_probabilities_and_finds_the_exact_minimum():
    df = pd.DataFrame({"p": [0.5001, 0.5002], "y": [0, 1]})
    v = ModelValidator({"model_path": "x", "label": "y", "task_type": "binary", "test_size": 0.5}, df=df)
    v._splits = (df, df)
    v._model = ColumnScores("p")
    v.features = lambda d: d[["p"]]
    exact = v.validate_check({"name": "c", "type": "business_cost", "params": {
        "cost_false_positive": 10, "cost_false_negative": 10, "threshold": 0.5002}})
    assert exact.details["cost_per_row"] == 0.0 and exact.details["best_cost_per_row"] == 0.0
    assert 0.5001 < exact.details["best_threshold"] <= 0.5002

    def cost_at(threshold):
        return v.validate_check({"name": "c", "type": "business_cost", "params": {
            "cost_false_positive": 10, "cost_false_negative": 10, "threshold": threshold}}).details

    # The suggestion is usable as it is printed and gives the cost it promises (QA F03 / F05)
    edges = pd.DataFrame({"p": [0.0, 1.0], "y": [0, 1]})
    v._splits, _ = (edges, edges), v._pred_cache.clear()
    suggested = cost_at(0.5)["best_threshold"]
    assert 0 < suggested < 1 and cost_at(suggested)["cost_per_row"] == 0.0
    rng = np.random.default_rng(9)
    noisy = pd.DataFrame({"p": rng.uniform(size=600), "y": rng.integers(0, 2, 600)})
    noisy["p"] = (noisy["p"] + noisy["y"]) / 2
    v._splits, _ = (noisy, noisy), v._pred_cache.clear()
    first = v.validate_check({"name": "c", "type": "business_cost", "params": {
        "cost_false_positive": 10, "cost_false_negative": 30, "threshold": 0.5}}).details
    again = v.validate_check({"name": "c", "type": "business_cost", "params": {
        "cost_false_positive": 10, "cost_false_negative": 30, "threshold": first["best_threshold"]}}).details
    assert again["cost_per_row"] == first["best_cost_per_row"]
    assert str(first["best_threshold"]) in f"{first['best_threshold']}" and len(str(first["best_threshold"])) <= 8

    nan = pd.DataFrame({"p": [0.9, np.nan], "y": [1, 0]})
    v._splits, _ = (nan, nan), v._pred_cache.clear()
    with pytest.raises(ValueError, match="NaN / infinite probabilities"):
        v.validate_check({"name": "c", "type": "business_cost",
                          "params": {"cost_false_positive": 1, "cost_false_negative": 1}})


def test_missing_predict_proba_is_an_error_not_a_skip(data):
    class PredictOnly:
        def predict(self, X):
            return (X["x"] > 0).astype(int).to_numpy()

    df = dated()
    v = ModelValidator({"model_path": "x", "label": "y", "task_type": "binary", "time_column": "date",
                        "drop_columns": ["date"], "cat_features": []}, df=df.assign(seg="a"))
    v._model = PredictOnly()
    v.features = lambda d: d[["x"]]
    for check in ({"type": "segment_performance", "params": {"metric": "roc_auc", "min_value": 0.5, "columns": ["seg"]}},
                  {"type": "period_performance", "params": {"metric": "roc_auc", "min_value": 0.5}}):
        with pytest.raises(ValueError, match="requires the model to implement predict_proba"):
            v.validate_check({"name": "c", **check})


def test_period_performance_rejects_invalid_dates():
    df = dated()
    cfg = {"model_path": "x", "label": "y", "task_type": "binary", "drop_columns": ["date"], "test_size": 0.5}
    v = ModelValidator(cfg, df=df)
    train, test = v.raw_splits()
    test = test.assign(date=test["date"].astype(object))
    test.iloc[:5, test.columns.get_loc("date")] = "invalid"
    v._raw_splits, v._splits = (train, test), (v.prepare(train), v.prepare(test))
    v._model = LogisticRegression().fit(train[["x"]], train["y"])
    v.features = lambda d: d[["x"]]
    with pytest.raises(ValueError, match="5 of .* test rows have no valid date"):
        v.validate_check({"name": "p", "type": "period_performance",
                          "params": {"metric": "accuracy", "min_value": 0.5, "column": "date"}})


def test_production_segments_follow_the_compared_split(tmp_path: Path):
    import pickle

    train = pd.DataFrame({"seg": ["vulnerable"] * 40 + ["majority"] * 60, "y": [1] * 40 + [0] * 60})
    train = train.assign(new=np.where(train["seg"] == "vulnerable", 0.0, 0.0), prod=np.where(train["y"] == 1, 0.9, 0.1))
    test = pd.DataFrame({"seg": ["a"] * 50 + ["b"] * 50, "y": [1, 0] * 50, "new": [0.9, 0.1] * 50, "prod": [0.9, 0.1] * 50})
    pickle.dump(ColumnScores("prod"), open(tmp_path / "prod.pkl", "wb"))
    v = ModelValidator({"model_path": "x", "label": "y", "task_type": "binary"})
    v._raw_splits = v._splits = (train, test)
    v._model = ColumnScores("new")
    v.features = lambda d: d[["new", "prod"]]
    result = v.validate_check({"name": "c", "type": "production_comparison", "params": {
        "metrics": ["accuracy"], "split": "train", "segments": ["seg"], "max_relative_degradation": 0.5,
        "production_model_path": str(tmp_path / "prod.pkl")}})
    assert set(result.details["accuracy"]["segments"]) == {"seg=vulnerable", "seg=majority"}
    assert not result.success and "seg=vulnerable accuracy" in result.message


def test_overlap_keeps_large_integer_ids_exact(tmp_path: Path):
    pd.DataFrame({"id": [9007199254740992], "x": [0.1], "y": [0]}).to_parquet(tmp_path / "train.parquet")
    pd.DataFrame({"id": [9007199254740993.0], "x": [0.2], "y": [1]}).astype({"id": "float64"})  # (float cannot hold it)
    pd.DataFrame({"id": [9007199254740993], "x": [0.2], "y": [1]}).to_parquet(tmp_path / "test.parquet")
    v = ModelValidator({"model_path": "x", "label": "y", "train_path": str(tmp_path / "train.parquet"),
                        "test_path": str(tmp_path / "test.parquet")})
    assert v.validate_check({"name": "o", "type": "train_test_overlap", "params": {"id_columns": ["id"]}}).success
    whole_float = pd.DataFrame({"id": [9007199254740992.0], "x": [0.2], "y": [1]})
    whole_float.to_parquet(tmp_path / "test.parquet")
    v = ModelValidator({"model_path": "x", "label": "y", "train_path": str(tmp_path / "train.parquet"),
                        "test_path": str(tmp_path / "test.parquet")})
    assert not v.validate_check({"name": "o", "type": "train_test_overlap", "params": {"id_columns": ["id"]}}).success


def test_invalid_test_size_is_rejected():
    for size in (0, -0.1, 1, 1.5, "0.3"):
        with pytest.raises(ValueError, match="test_size must be between 0 and 1"):
            split_data(dated(), {"test_size": size, "time_column": "date"})


def test_separate_files_are_what_the_sample_trainer_fits_on(tmp_path: Path):
    """The trainer used to split the dataset even when train_path / test_path were given."""
    import pickle
    import shutil
    import subprocess

    import yaml

    project = tmp_path / "demo"
    shutil.copytree(TEMPLATE, project, ignore=shutil.ignore_patterns("__pycache__", "*.parquet", "*.pkl"))
    subprocess.run([sys.executable, "create_sample_data.py"], cwd=project, check=True, capture_output=True)
    df = pd.read_parquet(project / "data" / "processed_data.parquet")
    df.iloc[:800].assign(age=30).to_parquet(project / "data" / "train.parquet")
    df.iloc[800:].assign(age=60).to_parquet(project / "data" / "test.parquet")
    rules_file = project / "configs" / "gatekeeper_rules.yaml"
    rules = yaml.safe_load(rules_file.read_text())
    rules["model_gate"].update(train_path="data/train.parquet", test_path="data/test.parquet")
    rules_file.write_text(yaml.safe_dump(rules, sort_keys=False))
    subprocess.run([sys.executable, "train_sample_model.py"], cwd=project, check=True, capture_output=True)
    model = pickle.load(open(project / "models" / "selected_model.pkl", "rb"))
    imputer = model.named_steps["prep"].named_transformers_["num"]
    age = list(imputer.feature_names_in_).index("age")
    assert imputer.statistics_[age] == 30          # fitted on the train file only, never on the test file
