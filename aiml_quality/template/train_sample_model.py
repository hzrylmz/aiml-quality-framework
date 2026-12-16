"""Trains a sample churn model and saves it as models/selected_model.pkl.

Purpose: to try out the model gate tests (test_03_model_gate.py). In a real
project, replace this file with your own training pipeline and save its
model as models/selected_model.pkl.

The model is a scikit-learn Pipeline that takes the raw DataFrame columns
(including categoricals) directly. It uses the same train/test split as the Gatekeeper.

Usage:
    python train_sample_model.py
"""

from __future__ import annotations

import pickle

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from gatekeeper.rules import load_rules
from shared.config_loader import project_root
from shared.data_loader import DataLoader


def main() -> None:
    rules = load_rules()
    cfg = rules["model_gate"]
    df = DataLoader(rules["dataset"]["path"]).load()

    # Same split as the Gatekeeper's ModelValidator -> the model never sees the test set
    test_df = df.sample(frac=cfg.get("test_size", 0.3), random_state=cfg.get("random_state", 42))
    train_df = df.drop(test_df.index)

    drop = [c for c in cfg.get("drop_columns", []) if c in df.columns] + [cfg["label"]]
    cat_cols = [c for c in cfg.get("cat_features", []) if c in df.columns]
    num_cols = [c for c in df.columns if c not in drop and c not in cat_cols]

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
            ("clf", RandomForestClassifier(
                n_estimators=200, max_depth=4, min_samples_leaf=25, random_state=42, n_jobs=-1
            )),
        ]
    )
    X_train, y_train = train_df[num_cols + cat_cols], train_df[cfg["label"]]
    X_test, y_test = test_df[num_cols + cat_cols], test_df[cfg["label"]]
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    out = project_root() / cfg["model_path"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        pickle.dump(model, f)
    print(f"Model saved: {out}")
    print(f"Test accuracy={acc:.3f}  roc_auc={auc:.3f}")
    print("Next: pytest gatekeeper/tests -v  (model tests are now active)")


if __name__ == "__main__":
    main()
