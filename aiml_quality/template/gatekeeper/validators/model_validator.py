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
    leakage              A single column predicting the target suspiciously well (data leakage)
    calibration          Predicted probabilities match observed rates (ECE); binary only
    production_comparison  The new model is not worse than the one in production
    train_test_overlap   Test rows (or IDs) that also appear in the train set (contamination)

To add a check type: write a function and register it with @ModelValidator.register("type_name").

SECURITY: loading pickle files can execute code. Only use models that you
trained yourself or that come from a source you trust.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn import metrics as skm

from gatekeeper.validators.result import NotApplicable, ValidationResult
from shared.config_loader import project_root
from shared.data_loader import DataLoader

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
    """Population Stability Index. <0.1 stable, 0.1-0.2 moderate, >0.2 significant shift."""
    expected, actual = expected.dropna(), actual.dropna()
    if expected.empty or actual.empty:
        return 0.0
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
        Without separate files, the same split as train_sample_model.py is used."""
        if self._raw_splits is None:
            cfg = self.config
            if cfg.get("train_path") and cfg.get("test_path"):
                train_df = DataLoader(cfg["train_path"]).load()
                test_df = DataLoader(cfg["test_path"]).load()
            else:
                df = self._df if self._df is not None else DataLoader("data/processed_data.parquet").load()
                test_df = df.sample(frac=cfg.get("test_size", 0.3), random_state=cfg.get("random_state", 42))
                train_df = df.drop(test_df.index)
            self._raw_splits = (train_df, test_df)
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

    def score(self, metric: str, y, pred, proba) -> float:
        if metric not in METRICS:
            raise ValueError(f"Unknown metric: {metric!r}. Supported: {sorted(METRICS)}")
        allowed = TASK_METRICS.get(self.task_type)
        if allowed is None:
            raise ValueError(f"Unknown task_type: {self.task_type!r} (binary | multiclass | regression)")
        if metric not in allowed:
            raise ValueError(f"Metric {metric!r} does not apply to task_type {self.task_type!r}. Use: {sorted(allowed)}")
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

    def score_split(self, metric: str, split: str) -> float:
        p = self.predictions(split)
        return self.score(metric, p["y"], p["pred"], p["proba"])

    # ------------------------------------------------------------ execution
    def validate_check(self, check_cfg: dict[str, Any]) -> ValidationResult:
        check_type = check_cfg["type"]
        fn = self._checks.get(check_type)
        if fn is None:
            raise ValueError(f"Unknown model check type: {check_type!r}. Available: {sorted(self._checks)}")
        try:
            success, message, details = fn(self, **(check_cfg.get("params") or {}))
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
def _performance(v: ModelValidator, min: dict | None = None, max: dict | None = None, split: str = "test"):
    failures, scores = [], {}
    for metric, limit in (min or {}).items():
        scores[metric] = round(v.score_split(metric, split), 4)
        if scores[metric] < limit:
            failures.append(f"{metric}={scores[metric]} < {limit}")
    for metric, limit in (max or {}).items():
        scores[metric] = round(v.score_split(metric, split), 4)
        if scores[metric] > limit:
            failures.append(f"{metric}={scores[metric]} > {limit}")
    message = "; ".join(failures) if failures else ", ".join(f"{k}={s}" for k, s in scores.items())
    return not failures, message, {"split": split, "scores": scores, "min": min, "max": max}


@ModelValidator.register("train_test_gap")
def _train_test_gap(v: ModelValidator, metrics: list[str], max_relative_degradation: float = 0.1):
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
    scores = {c: round(psi(train[c], test[c], bins), 4) for c in cols}
    drifted = {c: s for c, s in scores.items() if s > max_psi}
    worst = max(scores, key=scores.get) if scores else None
    message = (
        f"Drifted columns (PSI > {max_psi}): {drifted}" if drifted
        else f"Highest PSI: {worst}={scores.get(worst)}" if worst else "No columns"
    )
    return not drifted, message, {"psi": scores, "max_psi": max_psi}


@ModelValidator.register("label_drift")
def _label_drift(v: ModelValidator, max_psi: float = 0.1):
    train, test = v.splits()
    score = round(psi(train[v.label], test[v.label]), 4)
    return score <= max_psi, f"Target PSI={score} (threshold {max_psi})", {"psi": score, "max_psi": max_psi}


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
    if min_value is None and max_value is None:
        raise ValueError("segment_performance needs min_value and / or max_value")
    test = v.splits()[1]
    p = v.predictions("test")
    failures, details = [], {}
    for col in columns or [c for c in v.cat_features if c in test.columns]:
        for segment, idx in test.groupby(col, observed=True).indices.items():
            if len(idx) < min_segment_size or len(np.unique(p["y"][idx])) < 2:
                continue
            proba = p["proba"][idx] if p["proba"] is not None else None
            value = round(v.score(metric, p["y"][idx], p["pred"][idx], proba), 4)
            details[f"{col}={segment}"] = {"n": int(len(idx)), metric: value}
            if (min_value is not None and value < min_value) or (max_value is not None and value > max_value):
                failures.append(f"{col}={segment}: {metric}={value} (n={len(idx)})")
    bounds = " and ".join(b for b in (
        f">= {min_value}" if min_value is not None else "", f"<= {max_value}" if max_value is not None else ""
    ) if b)
    message = "; ".join(failures) if failures else f"All {len(details)} segments have {metric} {bounds}"
    return not failures, message, {"segments": details, "min_value": min_value, "max_value": max_value}


@ModelValidator.register("leakage")
def _leakage(v: ModelValidator, max_single_feature_auc: float = 0.95):
    """If a single column separates the target almost perfectly, data leakage is suspected."""
    if v.task_type != "binary":
        raise NotApplicable("Only applies to binary classification")
    train = v.splits()[0]
    y = train[v.label]
    scores = {}
    for col in v.features(train).columns:
        x = train[col]
        if not pd.api.types.is_numeric_dtype(x):
            x = x.astype(str).map(y.groupby(x.astype(str)).mean())  # target mean encoding
        x = x.fillna(x.median())
        auc = skm.roc_auc_score(y, x)
        scores[col] = round(max(auc, 1 - auc), 4)
    suspicious = {c: s for c, s in scores.items() if s > max_single_feature_auc}
    worst = max(scores, key=scores.get)
    message = (
        f"Suspected leakage (single-column AUC > {max_single_feature_auc}): {suspicious}" if suspicious
        else f"Strongest single column: {worst} AUC={scores[worst]}"
    )
    return not suspicious, message, {"single_feature_auc": scores, "max": max_single_feature_auc}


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
):
    """The new model must not be worse than the model in production on the same data.

    Skipped while there is no production model (first release). After a release,
    copy the model that went live to production_model_path.
    """
    path = v.resolve(production_model_path)
    if not path.exists():
        raise NotApplicable(f"No production model at {production_model_path} yet: nothing to compare with")
    production = v.load(path)
    new_p, prod_p = v.predictions(split), v.predict(production, split)
    failures, details = [], {}
    for metric in metrics:
        new = v.score(metric, new_p["y"], new_p["pred"], new_p["proba"])
        old = v.score(metric, prod_p["y"], prod_p["pred"], prod_p["proba"])
        higher_better = METRICS[metric][2]
        change = (new - old) / abs(old or 1e-9) * (1 if higher_better else -1)   # > 0 means better
        details[metric] = {"new": round(new, 4), "production": round(old, 4), "relative_change": round(change, 4)}
        if -change > max_relative_degradation:
            failures.append(f"{metric}: new {new:.4f} vs production {old:.4f} ({change:+.1%})")
    message = "; ".join(failures) if failures else ", ".join(
        f"{m}: new {d['new']} vs production {d['production']} ({d['relative_change']:+.1%})" for m, d in details.items()
    )
    details.update({"production_model_path": production_model_path, "max_relative_degradation": max_relative_degradation})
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
    train_hash = set(pd.util.hash_pandas_object(train[keys], index=False))
    in_train = pd.util.hash_pandas_object(test[keys], index=False).isin(train_hash).to_numpy()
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
