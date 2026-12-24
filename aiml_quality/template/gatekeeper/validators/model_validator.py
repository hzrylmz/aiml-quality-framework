"""Model quality gate (scikit-learn + numpy, no heavy external dependency).

Activates when models/selected_model.pkl exists. The model must be
scikit-learn compatible: predict(); predict_proba() for roc_auc in classification.

task_type: binary | multiclass | regression. For multiclass, precision / recall / f1
are macro-averaged and roc_auc is one-vs-rest.

Supported check types (configs/gatekeeper_rules.yaml -> model_gate.checks):
    performance          Metric thresholds on the test set (min / max)
    train_test_gap       Metric degradation from train to test (overfitting)
    feature_drift        Feature distribution shift between train and test (PSI)
    label_drift          Target distribution shift (PSI)
    segment_performance  Performance bound (min_value / max_value) per categorical segment
    period_performance   Performance bound per time period (month, quarter, year) of the test set
    leakage              A single column predicting the target suspiciously well (data leakage)
    calibration          Predicted probabilities match observed rates (ECE); binary only
    production_comparison  The new model is not worse than the one in production
    train_test_overlap   Test rows (or IDs) that also appear in the train set (contamination)
    business_cost        Cost of the model's errors at the production threshold; binary only

performance and production_comparison take an optional `confidence` (e.g. 0.95): the test rows
are resampled with replacement (bootstrap) and the threshold is applied to the pessimistic end of
the confidence interval, so a small test set cannot pass on luck.

To add a check type: write a function and register it with @ModelValidator.register("type_name").

SECURITY: loading pickle files can execute code. Only use models that you
trained yourself or that come from a source you trust.
"""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn import metrics as skm

from gatekeeper.validators.result import NotApplicable, ValidationResult
from shared.config_loader import project_root
from shared.data_loader import DataLoader
from shared.dates import parse_dates

# metric name -> (function, needs probabilities, higher is better)
METRICS: dict[str, tuple[Callable, bool, bool]] = {
    "accuracy": (skm.accuracy_score, False, True),
    "balanced_accuracy": (skm.balanced_accuracy_score, False, True),
    "precision": (skm.precision_score, False, True),
    "recall": (skm.recall_score, False, True),
    "f1": (skm.f1_score, False, True),
    "f1_macro": (lambda y, p: skm.f1_score(y, p, average="macro", zero_division=0), False, True),
    "roc_auc": (skm.roc_auc_score, True, True),
    "log_loss": (skm.log_loss, True, False),
    "brier": (skm.brier_score_loss, True, False),
    "r2": (skm.r2_score, False, True),
    "mae": (skm.mean_absolute_error, False, False),
    "rmse": (lambda y, p: float(np.sqrt(skm.mean_squared_error(y, p))), False, False),
    "mape": (skm.mean_absolute_percentage_error, False, False),
}


AVERAGED = {"precision", "recall", "f1"}       # binary average, macro for multiclass
TASK_METRICS = {
    "regression": {"r2", "mae", "rmse", "mape"},
    "binary": set(METRICS) - {"r2", "mae", "rmse", "mape"},
    "multiclass": set(METRICS) - {"r2", "mae", "rmse", "mape", "brier"},
}


def psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    """Population Stability Index. <0.1 stable, 0.1-0.2 moderate, >0.2 significant shift.
    NaN when either side has no values: there is no distribution to compare."""
    expected, actual = expected.dropna(), actual.dropna()
    if expected.empty or actual.empty:
        return float("nan")
    if pd.api.types.is_numeric_dtype(expected) and expected.nunique() > bins:
        edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        e = pd.cut(expected, edges).value_counts(normalize=True, sort=False)
        a = pd.cut(actual, edges).value_counts(normalize=True, sort=False)
    else:
        cats = sorted(set(expected.astype(str)) | set(actual.astype(str)))
        e = expected.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0)
        a = actual.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0)
    e, a = np.clip(e.to_numpy(float), 1e-4, None), np.clip(a.to_numpy(float), 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def split_data(df: pd.DataFrame, cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train_df, test_df) of one dataset, shared by the Gatekeeper and train_sample_model.py.

    Without time_column: a random split (test_size, random_state).
    With time_column: the newest test_size share of the rows is the test set and every
    train row is older, like a model trained on the past and used on the future.
    """
    test_size = cfg.get("test_size", 0.3)
    if not isinstance(test_size, (int, float)) or not 0 < test_size < 1:
        raise ValueError(f"model_gate.test_size must be between 0 and 1 (e.g. 0.3), got {test_size!r}")
    time_column = cfg.get("time_column")
    if not time_column:
        test_df = df.sample(frac=test_size, random_state=cfg.get("random_state", 42))
        return df.drop(test_df.index), test_df
    if time_column not in df.columns:
        raise ValueError(f"time_column {time_column!r} is not a column of the data")
    times = parse_dates(df[time_column])
    if times.isna().any():
        raise ValueError(f"time_column {time_column!r} has {int(times.isna().sum())} missing or invalid dates")
    ordered = times.sort_values(kind="stable")
    cutoff = ordered.iloc[len(ordered) - max(1, round(len(ordered) * test_size))]
    test = times >= cutoff                     # rows on the cutoff date all go to test: no date on both sides
    if test.all():
        raise ValueError(f"Cannot split by {time_column!r}: too few distinct dates")
    return df[~test], df[test]


def _non_finite(value: Any, path: str = "params") -> str | None:
    """The path of the first NaN / infinity in a (nested) params value, else None."""
    if isinstance(value, float) and not np.isfinite(value):
        return path
    if isinstance(value, dict):
        return next((p for k, v in value.items() if (p := _non_finite(v, f"{path}.{k}"))), None)
    if isinstance(value, (list, tuple)):
        return next((p for i, v in enumerate(value) if (p := _non_finite(v, f"{path}[{i}]"))), None)
    return None


def load_splits(df: pd.DataFrame | None, cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train_df, test_df) as declared in model_gate: the train_path / test_path files when both
    are given, otherwise split_data() of the dataset. Shared by the Gatekeeper and
    train_sample_model.py, so the model is trained on exactly the train set that is checked."""
    if cfg.get("train_path") and cfg.get("test_path"):
        return DataLoader(cfg["train_path"]).load(), DataLoader(cfg["test_path"]).load()
    if df is None:
        raise ValueError("No dataset to split: give the dataset or model_gate.train_path / test_path")
    return split_data(df, cfg)


class ModelValidator:
    _checks: dict[str, Callable] = {}

    def __init__(self, config: dict[str, Any], df: pd.DataFrame | None = None):
        self.config = config
        self.model_path = self.resolve(config["model_path"])
        self.label = config["label"]
        self.task_type = config.get("task_type", "binary")
        self.cat_features = config.get("cat_features") or []
        self.drop_columns = config.get("drop_columns") or []
        self._df = df
        self._model = None
        self._raw_splits: tuple[pd.DataFrame, pd.DataFrame] | None = None
        self._splits: tuple[pd.DataFrame, pd.DataFrame] | None = None
        self._pred_cache: dict[str, dict[str, np.ndarray]] = {}

    # ------------------------------------------------------------ registry
    @classmethod
    def register(cls, check_type: str):
        def decorator(fn):
            cls._checks[check_type] = fn
            return fn

        return decorator

    # ------------------------------------------------------------ helpers
    @staticmethod
    def resolve(path: str | Path) -> Path:
        path = Path(path)
        return path if path.is_absolute() else project_root() / path

    @classmethod
    def model_exists(cls, config: dict[str, Any]) -> bool:
        return cls.resolve(config["model_path"]).exists()

    @property
    def model(self):
        if self._model is None:
            self._model = self.load(self.model_path)
        return self._model

    @staticmethod
    def load(path: Path):
        with path.open("rb") as f:
            return pickle.load(f)  # noqa: S301 - trusted source assumed

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drops columns the model does not use (ids, dates, ...); the label is kept."""
        return df.drop(columns=[c for c in self.drop_columns if c in df.columns])

    def raw_splits(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """(train_df, test_df) with every column, ids and dates included.
        Without separate files, split_data() splits the dataset (as train_sample_model.py does)."""
        if self._raw_splits is None:
            cfg = self.config
            df = self._df
            if df is None and not (cfg.get("train_path") and cfg.get("test_path")):
                df = DataLoader("data/processed_data.parquet").load()
            self._raw_splits = load_splits(df, cfg)
        return self._raw_splits

    def splits(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """(train_df, test_df) as the model sees them: drop_columns removed, the label kept."""
        if self._splits is None:
            train_df, test_df = self.raw_splits()
            self._splits = (self.prepare(train_df), self.prepare(test_df))
        return self._splits

    def features(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.drop(columns=[self.label])

    def predict(self, model, split: str) -> dict[str, np.ndarray]:
        """Predictions of any model on a split: {'y', 'pred', 'proba'}."""
        df = self.splits()[0 if split == "train" else 1]
        X, y = self.features(df), df[self.label].to_numpy()
        out = {"y": y, "pred": np.asarray(model.predict(X)), "proba": None}
        if self.task_type != "regression" and hasattr(model, "predict_proba"):
            proba = np.asarray(model.predict_proba(X))
            out["proba"] = proba[:, 1] if self.task_type == "binary" else proba
        return out

    def predictions(self, split: str) -> dict[str, np.ndarray]:
        """split: 'train' | 'test' -> {'y', 'pred', 'proba'} of the model under test; results are cached."""
        if split not in self._pred_cache:
            self._pred_cache[split] = self.predict(self.model, split)
        return self._pred_cache[split]

    def check_metric(self, metric: str) -> None:
        """Raises ValueError for an unknown metric or one that does not fit task_type."""
        if metric not in METRICS:
            raise ValueError(f"Unknown metric: {metric!r}. Supported: {sorted(METRICS)}")
        allowed = TASK_METRICS.get(self.task_type)
        if allowed is None:
            raise ValueError(f"Unknown task_type: {self.task_type!r} (binary | multiclass | regression)")
        if metric not in allowed:
            raise ValueError(f"Metric {metric!r} does not apply to task_type {self.task_type!r}. Use: {sorted(allowed)}")

    def score(self, metric: str, y, pred, proba) -> float:
        """The metric's value. A value that cannot be computed (NaN, e.g. roc_auc with one class
        in y) raises ValueError instead of being returned: NaN passes every threshold."""
        self.check_metric(metric)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            value = self._score(metric, y, pred, proba)
        if not np.isfinite(value):
            raise ValueError(f"{metric} cannot be computed on this data (e.g. only one class in y)")
        return value

    def _score(self, metric: str, y, pred, proba) -> float:
        fn, needs_proba, _ = METRICS[metric]
        if metric in AVERAGED:
            average = "macro" if self.task_type == "multiclass" else "binary"
            return float(fn(y, pred, average=average, zero_division=0))
        if needs_proba:
            if proba is None:
                raise ValueError(f"'{metric}' requires the model to implement predict_proba()")
            if self.task_type == "multiclass":
                labels = getattr(self.model, "classes_", None)
                if metric == "roc_auc":
                    return float(skm.roc_auc_score(y, proba, multi_class="ovr", labels=labels))
                return float(fn(y, proba, labels=labels))
            return float(fn(y, proba))
        return float(fn(y, pred))

    def bootstrap(self, metric: str, *preds: dict[str, np.ndarray], n_bootstrap: int = 1000) -> np.ndarray:
        """Scores of `metric` on n_bootstrap resamples of the rows, shape (resamples, len(preds)).
        Several prediction sets (e.g. the new and the production model) get the same resampled
        rows (paired bootstrap). Resamples a metric cannot be computed on (one class only) are left out."""
        rng = np.random.default_rng(self.config.get("random_state", 42))
        n, rows = len(preds[0]["y"]), []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _ in range(n_bootstrap):
                idx = rng.integers(0, n, n)
                try:
                    rows.append([
                        self.score(metric, p["y"][idx], p["pred"][idx], None if p["proba"] is None else p["proba"][idx])
                        for p in preds
                    ])
                except ValueError:
                    continue
        if len(rows) < n_bootstrap / 2:
            raise ValueError(f"Bootstrap of {metric!r} failed on most resamples: the test set is too small")
        return np.asarray(rows)

    @staticmethod
    def interval(samples: np.ndarray, confidence: float) -> tuple[float, float]:
        """Two-sided percentile interval."""
        if not 0 < confidence < 1:
            raise ValueError(f"confidence must be between 0 and 1 (e.g. 0.95), got {confidence!r}")
        alpha = (1 - confidence) / 2
        low, high = np.quantile(samples, [alpha, 1 - alpha])
        return float(low), float(high)

    def require_proba(self, metric: str, preds: dict) -> None:
        """A metric on probabilities with a model that gives none is a rule / model mismatch:
        an error, not a group that 'could not be measured'."""
        if METRICS[metric][1] and preds["proba"] is None:
            raise ValueError(f"'{metric}' requires the model to implement predict_proba()")

    def score_split(self, metric: str, split: str) -> float:
        p = self.predictions(split)
        return self.score(metric, p["y"], p["pred"], p["proba"])

    # ------------------------------------------------------------ execution
    def validate_check(self, check_cfg: dict[str, Any]) -> ValidationResult:
        check_type = check_cfg["type"]
        fn = self._checks.get(check_type)
        if fn is None:
            raise ValueError(f"Unknown model check type: {check_type!r}. Available: {sorted(self._checks)}")
        params = check_cfg.get("params") or {}
        bad = _non_finite(params)
        if bad:
            raise ValueError(f"{check_cfg['name']}: params must be finite numbers, got NaN / infinity at {bad}")
        try:
            success, message, details = fn(self, **params)
        except NotApplicable as exc:
            return ValidationResult(check_cfg["name"], True, check_cfg.get("severity", "NO-GO"), str(exc), skipped=True)
        return ValidationResult(
            name=check_cfg["name"],
            success=bool(success),
            severity=check_cfg.get("severity", "NO-GO"),
            message=message,
            details=details,
        )


# ======================================================================
# Checks — each returns (success, message, details)
# ======================================================================


@ModelValidator.register("performance")
def _performance(
    v: ModelValidator,
    min: dict | None = None,
    max: dict | None = None,
    split: str = "test",
    confidence: float | None = None,
    n_bootstrap: int = 1000,
):
    """Metric thresholds. With confidence, a min limit applies to the lower end of the
    bootstrap interval and a max limit to the upper end."""
    if not min and not max:
        raise ValueError("performance needs at least one threshold under min or max")
    failures, scores, intervals = [], {}, {}

    def describe(metric: str) -> str:
        text = f"{metric}={scores[metric]}"
        if metric in intervals:
            low, high = intervals[metric]
            text += f" ({confidence:.0%} CI {low:.3f}–{high:.3f})"
        return text

    for metric in [*(min or {}), *(max or {})]:
        if metric in scores:
            continue
        scores[metric] = round(v.score_split(metric, split), 4)
        if confidence is not None:
            p = v.predictions(split)
            low, high = v.interval(v.bootstrap(metric, p, n_bootstrap=n_bootstrap)[:, 0], confidence)
            intervals[metric] = [round(low, 4), round(high, 4)]
    for metric, limit in (min or {}).items():
        value = intervals[metric][0] if metric in intervals else scores[metric]
        if value < limit:
            failures.append(describe(metric) + (f": lower bound < {limit}" if metric in intervals else f" < {limit}"))
    for metric, limit in (max or {}).items():
        value = intervals[metric][1] if metric in intervals else scores[metric]
        if value > limit:
            failures.append(describe(metric) + (f": upper bound > {limit}" if metric in intervals else f" > {limit}"))
    message = "; ".join(failures) if failures else ", ".join(describe(m) for m in scores)
    details = {"split": split, "scores": scores, "min": min, "max": max}
    if intervals:
        details.update({"confidence": confidence, "intervals": intervals, "n_bootstrap": n_bootstrap})
    return not failures, message, details


@ModelValidator.register("train_test_gap")
def _train_test_gap(v: ModelValidator, metrics: list[str], max_relative_degradation: float = 0.1):
    if not metrics:
        raise ValueError("train_test_gap needs at least one metric")
    failures, details = [], {}
    for metric in metrics:
        train, test = v.score_split(metric, "train"), v.score_split(metric, "test")
        higher_better = METRICS[metric][2]
        degradation = (train - test) / abs(train) if higher_better else (test - train) / abs(train or 1e-9)
        details[metric] = {"train": round(train, 4), "test": round(test, 4), "degradation": round(degradation, 4)}
        if degradation > max_relative_degradation:
            failures.append(f"{metric}: train={train:.3f} test={test:.3f} (degradation {degradation * 100:.1f}%)")
    message = "; ".join(failures) if failures else (
        ", ".join(f"{m} degradation {d['degradation'] * 100:.1f}%" for m, d in details.items())
    )
    details["max_relative_degradation"] = max_relative_degradation
    return not failures, message, details


@ModelValidator.register("feature_drift")
def _feature_drift(v: ModelValidator, max_psi: float = 0.2, columns: list[str] | None = None, bins: int = 10):
    train, test = v.splits()
    cols = columns or list(v.features(train).columns)
    if not cols:
        raise ValueError("feature_drift has no columns to compare")
    scores = {c: round(psi(train[c], test[c], bins), 4) for c in cols}
    empty = [c for c, s in scores.items() if np.isnan(s)]
    scores = {c: s for c, s in scores.items() if c not in empty}
    drifted = {c: s for c, s in scores.items() if s > max_psi}
    problems = []
    if drifted:
        problems.append(f"Drifted columns (PSI > {max_psi}): {drifted}")
    if empty:
        problems.append(f"No values in train or test, cannot compare: {empty}")
    worst = max(scores, key=scores.get) if scores else None
    message = "; ".join(problems) if problems else f"Highest PSI: {worst}={scores[worst]}"
    return not problems, message, {"psi": scores, "no_values": empty, "max_psi": max_psi}


@ModelValidator.register("label_drift")
def _label_drift(v: ModelValidator, max_psi: float = 0.1):
    train, test = v.splits()
    score = round(psi(train[v.label], test[v.label]), 4)
    if np.isnan(score):
        return False, "The target has no values in train or test", {"psi": None, "max_psi": max_psi}
    return score <= max_psi, f"Target PSI={score} (threshold {max_psi})", {"psi": score, "max_psi": max_psi}


def _grouped_performance(v, groups, metric, min_value, max_value, min_size, what: str):
    """Shared by segment_performance and period_performance. groups: {label: row positions in the test set}.
    Groups that are too small or where the metric cannot be computed are listed as not measured;
    NotApplicable when none can be measured."""
    if min_value is None and max_value is None:
        raise ValueError(f"{what}_performance needs min_value and / or max_value")
    p = v.predictions("test")
    v.require_proba(metric, p)
    failures, details, not_measured = [], {}, {}
    for label, idx in groups.items():
        if len(idx) < min_size:
            not_measured[label] = f"n={len(idx)} < min_{what}_size"
            continue
        proba = p["proba"][idx] if p["proba"] is not None else None
        try:
            value = round(v.score(metric, p["y"][idx], p["pred"][idx], proba), 4)
        except ValueError as exc:      # e.g. roc_auc in a group with one class
            not_measured[label] = str(exc)
            continue
        details[label] = {"n": int(len(idx)), metric: value}
        if (min_value is not None and value < min_value) or (max_value is not None and value > max_value):
            failures.append(f"{label}: {metric}={value} (n={len(idx)})")
    if not details:
        raise NotApplicable(f"No {what} could be measured: {not_measured or f'no {what}s'}")
    bounds = " and ".join(b for b in (
        f">= {min_value}" if min_value is not None else "", f"<= {max_value}" if max_value is not None else ""
    ) if b)
    message = "; ".join(failures) if failures else f"All {len(details)} measured {what}s have {metric} {bounds}"
    if not_measured:
        message += f" ({len(not_measured)} not measured)"
    return not failures, message, {
        f"{what}s": details, "not_measured": not_measured, "min_value": min_value, "max_value": max_value,
    }


@ModelValidator.register("segment_performance")
def _segment_performance(
    v: ModelValidator,
    metric: str,
    min_value: float | None = None,
    max_value: float | None = None,
    columns: list[str] | None = None,
    min_segment_size: int = 30,
):
    """Every segment must reach min_value (e.g. roc_auc, r2) and / or stay under max_value (e.g. mae)."""
    v.check_metric(metric)
    test = v.splits()[1]
    groups = {
        f"{col}={segment}": idx
        for col in columns or [c for c in v.cat_features if c in test.columns]
        for segment, idx in test.groupby(col, observed=True).indices.items()
    }
    return _grouped_performance(v, groups, metric, min_value, max_value, min_segment_size, "segment")


@ModelValidator.register("period_performance")
def _period_performance(
    v: ModelValidator,
    metric: str,
    min_value: float | None = None,
    max_value: float | None = None,
    column: str | None = None,
    period: str = "M",
    min_period_size: int = 30,
):
    """Every time period of the test set (period: M = month, Q = quarter, Y = year) must reach
    min_value and / or stay under max_value: a model that is fine on average can still be
    getting worse in the newest periods. column defaults to model_gate.time_column."""
    v.check_metric(metric)
    column = column or v.config.get("time_column")
    if not column:
        raise ValueError("period_performance needs a date column: set model_gate.time_column or params.column")
    test = v.raw_splits()[1]
    if column not in test.columns:
        raise ValueError(f"period_performance: {column!r} is not a column of the test data")
    dates = parse_dates(test[column])
    invalid = int(dates.isna().sum())
    if invalid:       # their rows would silently drop out of every period
        raise ValueError(f"period_performance: {invalid} of {len(dates)} test rows have no valid date in {column!r}")
    periods = dates.dt.to_period(period).reset_index(drop=True)
    groups = {str(label): idx for label, idx in sorted(periods.groupby(periods).indices.items())}   # row positions
    return _grouped_performance(v, groups, metric, min_value, max_value, min_period_size, "period")


@ModelValidator.register("leakage")
def _leakage(v: ModelValidator, max_single_feature_auc: float = 0.95):
    """If a single column separates the target almost perfectly, data leakage is suspected."""
    if v.task_type != "binary":
        raise NotApplicable("Only applies to binary classification")
    train = v.splits()[0]
    y = train[v.label]
    if y.nunique() < 2:
        raise ValueError("leakage: the train target has a single class, single-column AUC cannot be computed")
    scores, empty = {}, []
    for col in v.features(train).columns:
        x = train[col]
        if not pd.api.types.is_numeric_dtype(x):
            x = x.astype(str).map(y.groupby(x.astype(str)).mean())  # target mean encoding
        if x.isna().all():
            empty.append(col)
            continue
        x = x.fillna(x.median())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            auc = float(skm.roc_auc_score(y, x))
        if not np.isfinite(auc):
            raise ValueError(f"leakage: AUC of {col!r} cannot be computed")
        scores[col] = round(max(auc, 1 - auc), 4)
    if not scores:
        raise ValueError(f"leakage: no column could be measured (no values: {empty})")
    suspicious = {c: s for c, s in scores.items() if s > max_single_feature_auc}
    worst = max(scores, key=scores.get)
    message = (
        f"Suspected leakage (single-column AUC > {max_single_feature_auc}): {suspicious}" if suspicious
        else f"Strongest single column: {worst} AUC={scores[worst]}"
    )
    return not suspicious, message, {"single_feature_auc": scores, "no_values": empty, "max": max_single_feature_auc}


@ModelValidator.register("calibration")
def _calibration(v: ModelValidator, max_ece: float = 0.05, bins: int = 10, split: str = "test"):
    """Expected Calibration Error: the gap between predicted probability and observed positive rate,
    averaged over equal-width probability bins and weighted by bin size. The bins feed the
    calibration chart in the HTML report."""
    if v.task_type != "binary":
        raise NotApplicable("Only applies to binary classification")
    p = v.predictions(split)
    if p["proba"] is None:
        raise ValueError("'calibration' requires the model to implement predict_proba()")
    classes = getattr(v.model, "classes_", None)
    positive = classes[1] if classes is not None and len(classes) == 2 else 1
    y = (p["y"] == positive).astype(float)
    proba = p["proba"].astype(float)

    edges = np.linspace(0.0, 1.0, bins + 1)
    which = np.clip(np.digitize(proba, edges[1:-1]), 0, bins - 1)
    rows, ece = [], 0.0
    for b in range(bins):
        mask = which == b
        n = int(mask.sum())
        if not n:
            continue
        predicted, observed = float(proba[mask].mean()), float(y[mask].mean())
        ece += n / len(y) * abs(observed - predicted)
        rows.append({
            "from": round(float(edges[b]), 3), "to": round(float(edges[b + 1]), 3), "n": n,
            "mean_predicted": round(predicted, 4), "observed_rate": round(observed, 4),
        })
    ece = round(ece, 4)
    return ece <= max_ece, f"ECE={ece} (max {max_ece})", {
        "ece": ece, "max_ece": max_ece, "split": split, "calibration_bins": rows,
    }


@ModelValidator.register("production_comparison")
def _production_comparison(
    v: ModelValidator,
    metrics: list[str],
    production_model_path: str = "models/production_model.pkl",
    max_relative_degradation: float = 0.0,
    split: str = "test",
    confidence: float | None = None,
    n_bootstrap: int = 1000,
    segments: list[str] | None = None,
    min_segment_size: int = 30,
):
    """The new model must not be worse than the model in production on the same data.

    With confidence, both models are scored on the same bootstrap resamples (paired) and the
    pessimistic end of the relative change must stay within max_relative_degradation
    (a non-inferiority test): a lucky test split cannot hide a worse model.

    With segments (columns, e.g. [contract_type]) every segment of at least min_segment_size rows
    is compared too: a better overall score can hide a segment that got worse. Segments are small,
    so their intervals are wide: a segment fails only when it is clearly worse, i.e. even the
    optimistic end of its interval (with confidence) or its score (without) is beyond the margin.

    Skipped while there is no production model (first release). After a release,
    copy the model that went live to production_model_path.
    """
    if not metrics:
        raise ValueError("production_comparison needs at least one metric")
    for metric in metrics:
        v.check_metric(metric)
    path = v.resolve(production_model_path)
    if not path.exists():
        raise NotApplicable(f"No production model at {production_model_path} yet: nothing to compare with")
    production = v.load(path)
    new_all, prod_all = v.predictions(split), v.predict(production, split)

    def subset(p: dict, idx) -> dict:
        return {k: (None if a is None else a[idx]) for k, a in p.items()}

    def compare(metric: str, idx=None, segment: bool = False) -> dict:
        new_p, prod_p = (new_all, prod_all) if idx is None else (subset(new_all, idx), subset(prod_all, idx))
        new = v.score(metric, new_p["y"], new_p["pred"], new_p["proba"])
        old = v.score(metric, prod_p["y"], prod_p["pred"], prod_p["proba"])
        sign = 1 if METRICS[metric][2] else -1
        change = (new - old) / abs(old or 1e-9) * sign   # > 0 means better
        out = {"new": round(new, 4), "production": round(old, 4), "relative_change": round(change, 4)}
        worst = best = change
        text = f"{change:+.1%}"
        if confidence is not None:
            pairs = v.bootstrap(metric, new_p, prod_p, n_bootstrap=n_bootstrap)
            changes = (pairs[:, 0] - pairs[:, 1]) / np.maximum(np.abs(pairs[:, 1]), 1e-9) * sign
            worst, best = v.interval(changes, confidence)
            out["change_interval"] = [round(worst, 4), round(best, 4)]
            text += f", {confidence:.0%} CI {worst:+.1%} to {best:+.1%}"
        out["text"] = f"new {new:.4f} vs production {old:.4f} ({text})"
        # overall: not worse even at the pessimistic end; a segment: clearly worse fails
        out["worse"] = -(best if segment else worst) > max_relative_degradation
        return out

    for metric in metrics:
        v.require_proba(metric, new_all)
        v.require_proba(metric, prod_all)
    # segment membership of the same split the scores come from
    raw_split = v.raw_splits()[0 if split == "train" else 1].reset_index(drop=True) if segments else None
    failures, lines, details, not_measured = [], [], {}, {}
    for metric in metrics:
        overall = compare(metric)
        lines.append(f"{metric}: {overall.pop('text')}")
        if overall.pop("worse"):
            failures.append(lines[-1])
        details[metric] = overall
        for col in segments or []:
            if col not in raw_split.columns:
                raise ValueError(f"production_comparison: segment column {col!r} is not in the {split} data")
            for segment, idx in raw_split.groupby(col, observed=True).indices.items():
                label = f"{col}={segment}"
                if len(idx) < min_segment_size:
                    not_measured[label] = f"n={len(idx)} < min_segment_size"
                    continue
                try:
                    result = compare(metric, idx, segment=True)
                except ValueError as exc:          # e.g. roc_auc in a segment with one class
                    not_measured[f"{label} {metric}"] = str(exc)
                    continue
                text, worse = result.pop("text"), result.pop("worse")
                details[metric].setdefault("segments", {})[label] = {"n": int(len(idx)), **result}
                if worse:
                    failures.append(f"{label} {metric}: {text}")
    message = "; ".join(failures or lines)
    if segments and not failures:
        measured = len(next(iter(details.values())).get("segments", {}))
        message += f"; no segment worse ({measured} compared" + (f", {len(not_measured)} not measured)" if not_measured else ")")
    details.update({"production_model_path": production_model_path, "max_relative_degradation": max_relative_degradation})
    if confidence is not None:
        details.update({"confidence": confidence, "n_bootstrap": n_bootstrap})
    if segments:
        details["not_measured"] = not_measured
    return not failures, message, details


@ModelValidator.register("train_test_overlap")
def _train_test_overlap(v: ModelValidator, id_columns: list[str] | None = None, max_overlap_ratio: float = 0.0):
    """Test rows that also appear in the train set make the test scores look better than they are.
    With id_columns the rows are matched on those columns (the same customer in both sets),
    otherwise on every column (duplicated records). drop_columns do not matter here."""
    train, test = v.raw_splits()
    if id_columns:
        missing = [c for c in id_columns if c not in train.columns or c not in test.columns]
        if missing:
            raise ValueError(f"id_columns not found in the train / test data: {missing}")
        keys, what = list(id_columns), ", ".join(id_columns)
    else:
        keys, what = [c for c in test.columns if c in train.columns], "every column"
    if test.empty:
        raise NotApplicable("The test set is empty")
    train_keys, test_keys = train[keys].copy(), test[keys].copy()
    for c in keys:      # the same ID read as int in one file and float in the other: 2 == 2.0
        a, b = train_keys[c], test_keys[c]
        if not (pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b)) or a.dtype == b.dtype:
            continue
        whole = all((s.dropna() % 1 == 0).all() for s in (a, b) if pd.api.types.is_float_dtype(s))
        target = "Int64" if whole else "float64"   # whole numbers stay exact integers (large IDs)
        train_keys[c], test_keys[c] = a.astype(target), b.astype(target)
    train_hash = set(pd.util.hash_pandas_object(train_keys, index=False))
    in_train = pd.util.hash_pandas_object(test_keys, index=False).isin(train_hash).to_numpy()
    overlap, rows = int(in_train.sum()), len(test)
    ratio = overlap / rows
    success = ratio <= max_overlap_ratio
    sample = test.loc[in_train, keys].head(5).astype(str).to_dict("records")
    message = (
        f"{overlap}/{rows} test rows ({ratio * 100:.2f}%) also in the train set, matched on {what} "
        f"(allowed {max_overlap_ratio * 100:.2f}%)"
    )
    return success, message, {
        "matched_on": keys, "test_rows": rows, "overlapping_rows": overlap,
        "overlap_ratio": round(ratio, 6), "max_overlap_ratio": max_overlap_ratio, "sample": sample,
    }


@ModelValidator.register("business_cost")
def _business_cost(
    v: ModelValidator,
    cost_false_positive: float,
    cost_false_negative: float,
    cost_true_positive: float = 0.0,
    cost_true_negative: float = 0.0,
    threshold: float = 0.5,
    max_cost_per_row: float | None = None,
    split: str = "test",
):
    """What the model's decisions cost at the threshold it will use in production.

    Each test row is a decision: positive when the probability is >= threshold. A cost per
    outcome (a benefit as a negative cost) gives the cost per row. The model must cost less than
    both trivial policies, acting on no row and acting on every row, and at most max_cost_per_row
    when given. The threshold with the lowest cost on the test set is reported to help choose one.
    """
    if v.task_type != "binary":
        raise NotApplicable("Only applies to binary classification")
    if not 0 < threshold < 1:
        raise ValueError(f"threshold must be between 0 and 1, got {threshold!r}")
    p = v.predictions(split)
    if p["proba"] is None:
        raise ValueError("'business_cost' requires the model to implement predict_proba()")
    classes = getattr(v.model, "classes_", None)
    positive = classes[1] if classes is not None and len(classes) == 2 else 1
    actual = p["y"] == positive
    proba = p["proba"].astype(float)
    if not np.isfinite(proba).all():
        raise ValueError(f"business_cost: the model returned {int((~np.isfinite(proba)).sum())} NaN / infinite probabilities")
    costs = (cost_true_positive, cost_false_positive, cost_false_negative, cost_true_negative)

    def outcome(decide):
        tp, fp = int((decide & actual).sum()), int((decide & ~actual).sum())
        fn, tn = int((~decide & actual).sum()), int((~decide & ~actual).sum())
        per_row = (tp * costs[0] + fp * costs[1] + fn * costs[2] + tn * costs[3]) / len(actual)
        return per_row, {"tp": tp, "fp": fp, "fn": fn, "tn": tn}

    cost, counts = outcome(proba >= threshold)
    act_on_none, _ = outcome(np.zeros(len(actual), bool))
    act_on_all, _ = outcome(np.ones(len(actual), bool))
    # Exact cheapest threshold: every distinct probability is a candidate (act when proba >= it)
    order = np.argsort(-proba, kind="stable")
    ranked, hits = proba[order], actual[order]
    last = np.r_[np.nonzero(np.diff(ranked))[0], len(ranked) - 1]     # last row of each distinct value
    tp, fp = np.cumsum(hits)[last], np.cumsum(~hits)[last]
    positives, n = int(actual.sum()), len(actual)
    curve = (tp * costs[0] + fp * costs[1] + (positives - tp) * costs[2] + (n - positives - fp) * costs[3]) / n
    best = int(np.argmin(curve))
    best_cost = float(curve[best])
    # The cheapest decisions hold for any threshold between this probability and the next lower
    # one: suggest a short number inside that range, inside (0, 1), that gives exactly this cost.
    upper = float(ranked[last][best])
    lower = float(ranked[last][best + 1]) if best + 1 < len(last) else 0.0
    middle = (upper + lower) / 2
    best_threshold = middle
    for digits in range(2, 10):
        candidate = round(middle, digits)
        if lower < candidate <= upper and 0 < candidate < 1:
            best_threshold = candidate
            break
    if not 0 < best_threshold < 1 or act_on_none < best_cost:
        best_threshold, best_cost = None, min(act_on_none, best_cost)

    # Cost at thresholds 0.01 .. 0.99, for the cost curve in the HTML report
    grid = np.round(np.arange(1, 100) / 100, 2)
    acts = np.searchsorted(-ranked, -grid, side="right")            # rows with proba >= each grid value
    tp_g = np.r_[0, np.cumsum(hits)][acts]
    fp_g = acts - tp_g
    curve_g = (tp_g * costs[0] + fp_g * costs[1] + (positives - tp_g) * costs[2] + (n - positives - fp_g) * costs[3]) / n
    cost_curve = [[float(g), round(float(c), 4)] for g, c in zip(grid, curve_g)]

    problems = []
    baseline = min(act_on_none, act_on_all)
    if cost >= baseline:
        cheaper = "acting on no row" if act_on_none <= act_on_all else "acting on every row"
        problems.append(f"costs {cost:.2f} per row, not less than {cheaper} ({baseline:.2f})")
    if max_cost_per_row is not None and cost > max_cost_per_row:
        problems.append(f"costs {cost:.2f} per row > {max_cost_per_row}")
    lowest = (f"lowest cost {best_cost:.2f} at threshold {best_threshold}" if best_threshold is not None
              else f"lowest cost {best_cost:.2f} by acting on no row")
    summary = (
        f"{cost:.2f} per row at threshold {threshold} (act on none {act_on_none:.2f}, act on all "
        f"{act_on_all:.2f}); {lowest}"
    )
    message = ("; ".join(problems) + " | " + summary) if problems else summary
    return not problems, message, {
        "threshold": threshold, "cost_per_row": round(cost, 4), "total_cost": round(cost * len(actual), 2),
        "counts": counts, "act_on_none": round(act_on_none, 4), "act_on_all": round(act_on_all, 4),
        "best_threshold": best_threshold, "best_cost_per_row": round(best_cost, 4),
        "costs": {"true_positive": costs[0], "false_positive": costs[1],
                  "false_negative": costs[2], "true_negative": costs[3]},
        "max_cost_per_row": max_cost_per_row, "cost_curve": cost_curve,
    }
