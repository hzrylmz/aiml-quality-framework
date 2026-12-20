"""Trains a sample model and saves it as models/selected_model.pkl.

Purpose: to try out the model gate tests (test_03_model_gate.py). In a real
project, replace this file with your own training pipeline and save its
model as models/selected_model.pkl.

The model is a scikit-learn Pipeline that takes the raw DataFrame columns
(including categoricals) directly. It uses the same train/test split as the Gatekeeper.
It follows model_gate in configs/gatekeeper_rules.yaml: label, task_type
(binary | multiclass | regression), cat_features and drop_columns. To try a
regression or multiclass model, paste a block from configs/examples/ and rerun this script.

Usage:
    python train_sample_model.py
"""

from __future__ import annotations

import pickle

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from gatekeeper.rules import load_rules
from gatekeeper.validators.model_validator import load_splits
from shared.config_loader import project_root
from shared.data_loader import DataLoader


def main() -> None:
    rules = load_rules()
    cfg = rules["model_gate"]
    df = DataLoader(rules["dataset"]["path"]).load()

    # The same train / test sets as the Gatekeeper (train_path / test_path, or the dataset split
    # at random or by time_column) -> the model never sees the test set
    train_df, test_df = load_splits(df, cfg)

    drop = [c for c in cfg.get("drop_columns", []) if c in train_df.columns] + [cfg["label"]]
    cat_cols = [c for c in cfg.get("cat_features", []) if c in train_df.columns]
    num_cols = [c for c in train_df.columns if c not in drop and c not in cat_cols]

    task = cfg.get("task_type", "binary")
    forest = RandomForestRegressor if task == "regression" else RandomForestClassifier
    estimator = forest(n_estimators=200, max_depth=4, min_samples_leaf=25, random_state=42, n_jobs=-1)

    model = Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [
                        ("num", SimpleImputer(strategy="median"), num_cols),
                        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
                    ]
                ),
            ),
            ("model", estimator),
        ]
    )
    X_train, y_train = train_df[num_cols + cat_cols], train_df[cfg["label"]]
    X_test, y_test = test_df[num_cols + cat_cols], test_df[cfg["label"]]
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    if task == "regression":
        summary = f"r2={r2_score(y_test, pred):.3f}  mae={mean_absolute_error(y_test, pred):.2f}"
    else:
        summary = f"accuracy={accuracy_score(y_test, pred):.3f}"
    out = project_root() / cfg["model_path"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        pickle.dump(model, f)
    print(f"Model saved: {out}  ({task}, label: {cfg['label']})")
    print(f"Test {summary}")
    print("Next: pytest gatekeeper/tests -v  (model tests are now active)")


if __name__ == "__main__":
    main()
