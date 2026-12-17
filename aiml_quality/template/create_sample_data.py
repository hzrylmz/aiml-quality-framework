"""Generates a sample data/processed_data.parquet (customer churn scenario).

The default model predicts churn (binary). The same data also serves the
examples in configs/examples/: monthly_charges (regression) and contract_type (multiclass).

Usage:
    python create_sample_data.py                 # clean data  -> expected decision: GO
    python create_sample_data.py --inject-errors # faulty data -> expected decision: NO-GO
    python create_sample_data.py --rows 5000
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT = Path(__file__).resolve().parent / "data" / "processed_data.parquet"


def generate(rows: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    today = pd.Timestamp.today().normalize()

    signup = today - pd.to_timedelta(rng.integers(60, 6 * 365, rows), unit="D")
    days_active = ((today - signup).days.to_numpy() * rng.uniform(0.3, 1.0, rows)).astype(int)
    last_activity = signup + pd.to_timedelta(days_active, unit="D")
    tenure = np.maximum(np.round(days_active / 30.44), 0).astype(int)

    age = rng.integers(18, 80, rows)
    income = np.round(rng.normal(45_000, 15_000, rows).clip(8_000, None), 0)

    # Older, higher-income customers prefer longer contracts (target of the multiclass example)
    scores = np.column_stack([
        np.zeros(rows),                                                    # monthly
        -1.0 + 0.08 * (age - 45) + 0.00004 * (income - 45_000),           # yearly
        -2.6 + 0.15 * (age - 45) + 0.00008 * (income - 45_000),           # two_year
    ]) + rng.gumbel(size=(rows, 3))
    contract = np.array(["monthly", "yearly", "two_year"])[scores.argmax(axis=1)]

    # Charges depend on the contract and age (target of the regression example)
    base = np.select([contract == "monthly", contract == "yearly"], [95.0, 70.0], 50.0)
    monthly = np.round((base + 0.5 * (age - 45) + rng.normal(0, 12, rows)).clip(20, 150), 2)
    total = np.round(monthly * np.maximum(tenure, 1) * rng.uniform(1.0, 1.05, rows), 2)
    income[rng.random(rows) < 0.02] = np.nan  # 2% missing income -> the 'mostly: 0.95' rule passes

    # Churn probability: monthly contracts, short tenure and high charges increase the risk
    logit = (
        -1.2
        + 1.3 * (contract == "monthly")
        - 0.6 * (contract == "two_year")
        - 0.04 * tenure
        + 0.012 * (monthly - 80)
        - 0.01 * (age - 45)
    )
    churn = (rng.random(rows) < 1 / (1 + np.exp(-logit))).astype(int)

    return pd.DataFrame(
        {
            "customer_id": [f"C{i:06d}" for i in range(1, rows + 1)],
            "age": age,
            "income": income,
            "tenure_months": tenure,
            "monthly_charges": monthly,
            "total_charges": total,
            "contract_type": contract,
            "signup_date": signup,
            "last_activity_date": last_activity,
            "churn": churn,
        }
    )


def inject_errors(df: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    """Injects typical errors the quality gate must catch."""
    rng = np.random.default_rng(seed)
    df = df.copy()
    n = len(df)
    pick = lambda k: rng.choice(n, k, replace=False)  # noqa: E731

    df.loc[pick(5), "customer_id"] = df.loc[0, "customer_id"]          # NO-GO: duplicate id
    df.loc[pick(10), "age"] = 150                                        # NO-GO: age out of range
    df.loc[pick(int(n * 0.15)), "income"] = np.nan                       # CONDITIONAL GO: missing income
    df.loc[pick(20), "contract_type"] = "weekly"                         # CONDITIONAL GO: unknown value
    idx = pick(8)
    df.loc[idx, "last_activity_date"] = df.loc[idx, "signup_date"] - pd.Timedelta(days=30)  # NO-GO
    df.loc[pick(3), "signup_date"] = pd.Timestamp.today() + pd.Timedelta(days=90)           # NO-GO: future date
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inject-errors", action="store_true", help="Inject deliberate data errors")
    args = parser.parse_args()

    df = generate(args.rows, args.seed)
    if args.inject_errors:
        df = inject_errors(df)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUTPUT, index=False)
    print(f"Sample data written: {OUTPUT}  ({len(df)} rows, churn rate {df['churn'].mean() * 100:.1f}%)")
    if args.inject_errors:
        print("WARNING: deliberate errors injected -> expected decision NO-GO")


if __name__ == "__main__":
    main()
