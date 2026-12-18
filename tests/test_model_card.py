"""Model card tests: what is read from different kinds of models, and the profile command."""

import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from aiml_quality.cli import main
from aiml_quality.profiling.model_card import inspect_model, render_model_card, suggested_model_gate


@pytest.fixture
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n), "kind": rng.choice(["a", "b"], n)})
    df["y"] = (df["x"] + (df["kind"] == "a") > 0.5).astype(int)
    df["cls"] = np.select([df["x"] < -0.5, df["x"] < 0.5], ["low", "mid"], "high")
    df["reg"] = 3 * df["x"] + rng.normal(scale=0.1, size=n)
    return df


def save(model, path: Path) -> Path:
    with path.open("wb") as f:
        pickle.dump(model, f)
    return path


def test_pipeline_card(frame, tmp_path: Path):
    model = Pipeline([
        ("prep", ColumnTransformer([("num", "passthrough", ["x", "z"]),
                                    ("cat", OneHotEncoder(handle_unknown="ignore"), ["kind"])])),
        ("model", RandomForestClassifier(n_estimators=20, max_depth=3, random_state=0)),
    ]).fit(frame[["x", "z", "kind"]], frame["y"])
    card = inspect_model(save(model, tmp_path / "m.pkl"))
    assert (card.estimator, card.task, card.inputs) == ("RandomForestClassifier", "binary", ["x", "z", "kind"])
    assert card.categorical_inputs == ["kind"] and card.classes == [0, 1]
    assert card.importance_kind == "feature_importances_"
    assert abs(sum(v for _, v in card.importances) - 1) < 1e-6 and card.importances[0][0].endswith("x")
    rf_step = next(s for s in card.steps if s.cls == "RandomForestClassifier")
    assert rf_step.changed == {"max_depth": 3, "n_estimators": 20, "random_state": 0}
    assert "task_type: binary" in suggested_model_gate(card) and "cat_features: [kind]" in suggested_model_gate(card)
    assert len(card.sha256) == 64 and card.trained_with
    html = render_model_card(card, "tr")
    assert "Model kartı" in html and "RandomForestClassifier" in html


def test_multiclass_and_regression(frame, tmp_path: Path):
    multi = inspect_model(save(LogisticRegression(max_iter=500).fit(frame[["x", "z"]], frame["cls"]), tmp_path / "c.pkl"))
    assert multi.task == "multiclass" and multi.classes == ["high", "low", "mid"] and multi.importance_kind == "coef_"
    reg = inspect_model(save(LinearRegression().fit(frame[["x", "z"]], frame["reg"]), tmp_path / "r.pkl"))
    assert reg.task == "regression" and reg.importances[0][0] == "x"


def test_numpy_trained_model_and_joblib(frame, tmp_path: Path):
    model = LinearRegression().fit(frame[["x", "z"]].to_numpy(), frame["reg"])
    path = tmp_path / "m.joblib"
    joblib.dump(model, path)
    card = inspect_model(path)
    assert "no_input_names" in card.notes and card.inputs == []
    assert "does not record its input column names" in render_model_card(card)


def test_version_mismatch_is_reported(frame, tmp_path: Path):
    card = inspect_model(save(LinearRegression().fit(frame[["x"]], frame["reg"]), tmp_path / "m.pkl"))
    card.trained_with, card.notes = "0.0.1", ["version_mismatch"]
    assert "Trained with scikit-learn 0.0.1" in render_model_card(card)


def test_not_a_model(tmp_path: Path):
    with pytest.raises(ValueError, match="does not hold a model"):
        inspect_model(save({"a": 1}, tmp_path / "x.pkl"))


def test_profile_command_with_a_model(frame, tmp_path: Path, capsys):
    path = save(LogisticRegression().fit(frame[["x"]], frame["y"]), tmp_path / "selected_model.pkl")
    out = tmp_path / "profiling"
    assert main(["profile", str(path), "--output-dir", str(out), "--language", "en"]) == 0
    printed = capsys.readouterr().out
    assert "pickle" in printed and "Model card written" in printed
    assert (out / "selected_model_model_card.html").exists()
