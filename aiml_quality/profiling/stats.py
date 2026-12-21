"""Column statistics for the data profile (pandas + numpy only)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

KINDS = ("numeric", "categorical", "datetime", "boolean", "text")
MAX_CATEGORIES = 20        # up to this many distinct values a string column is categorical
HIST_BINS = 20
TOP_VALUES = 10
RARE_SHARE = 0.02          # a category seen in fewer rows than this is reported as rare
ALERT_CODES = (
    "duplicates", "high_missing", "constant", "identifier", "almost_unique", "high_cardinality",
    "rare_values", "skewed", "zeros", "outliers", "future_dates", "infinite",
)


@dataclass
class Alert:
    code: str              # see ALERT_CODES
    column: str | None     # None for dataset-level alerts
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class ColumnProfile:
    name: str
    kind: str
    dtype: str
    count: int
    missing: int
    distinct: int
    stats: dict[str, Any] = field(default_factory=dict)
    histogram: list[dict[str, Any]] = field(default_factory=list)   # numeric / datetime: from, to, n
    top_values: list[dict[str, Any]] = field(default_factory=list)  # categorical / boolean / text: value, n
    other: int = 0                                                  # rows outside top_values
    alerts: list[Alert] = field(default_factory=list)

    @property
    def rows(self) -> int:
        return self.count + self.missing

    @property
    def missing_ratio(self) -> float:
        return self.missing / self.rows if self.rows else 0.0

    @property
    def looks_like_id(self) -> bool:
        return any(a.code in ("identifier", "almost_unique") for a in self.alerts)

    def rare_values(self) -> list[Any]:
        alert = next((a for a in self.alerts if a.code == "rare_values"), None)
        return alert.params["values"] if alert else []


@dataclass
class DataProfile:
    source: str
    rows: int
    file_bytes: int | None
    memory_bytes: int
    duplicate_rows: int
    columns: list[ColumnProfile]
    sample: pd.DataFrame
    alerts: list[Alert] = field(default_factory=list)

    @property
    def missing_cells(self) -> int:
        return sum(c.missing for c in self.columns)

    def kind_counts(self) -> dict[str, int]:
        return {k: sum(c.kind == k for c in self.columns) for k in KINDS}

    def all_alerts(self) -> list[Alert]:
        return self.alerts + [a for c in self.columns for a in c.alerts]


def load(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix in (".csv", ".txt"):
        return pd.read_csv(path)
    raise ValueError(f"Unsupported file type {suffix!r}: use .parquet or .csv")


def _kind(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    values = series.dropna()
    if values.nunique() <= MAX_CATEGORIES:
        return "categorical"
    lengths = values.astype(str).str.len()
    return "text" if lengths.mean() > 30 else "categorical"


def _number(value: Any) -> Any:
    """JSON / YAML friendly scalar."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def _histogram(values: np.ndarray, bins: int) -> list[dict[str, Any]]:
    if len(values) == 0:
        return []
    lo, hi = float(values.min()), float(values.max())
    if lo == hi:
        return [{"from": lo, "to": hi, "n": int(len(values))}]
    counts, edges = np.histogram(values, bins=bins, range=(lo, hi))
    return [{"from": float(edges[i]), "to": float(edges[i + 1]), "n": int(n)} for i, n in enumerate(counts)]


def _numeric(col: ColumnProfile, values: pd.Series) -> None:
    v = values.astype(float).to_numpy()
    # inf / -inf (often a division by zero) is reported, and left out of the statistics
    infinite = int(np.isinf(v).sum())
    if infinite:
        col.alerts.append(Alert("infinite", col.name, {"n": infinite, "ratio": infinite / len(v)}))
        v = v[np.isfinite(v)]
    if len(v) == 0:
        col.stats = {k: None for k in ("min", "max", "mean", "median", "std", "q1", "q3", "skew")}
        col.stats.update(zeros=0, negatives=0, outliers=0, integer=False, infinite=infinite)
        return
    q1, median, q3 = np.percentile(v, [25, 50, 75])
    iqr = q3 - q1
    outliers = int(((v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0
    is_int = bool(np.all(np.mod(v, 1) == 0))
    col.stats = {
        "min": _number(v.min()), "max": _number(v.max()), "mean": _number(v.mean()),
        "median": _number(median), "std": _number(v.std(ddof=1)) if len(v) > 1 else 0.0,
        "q1": _number(q1), "q3": _number(q3), "zeros": int((v == 0).sum()),
        "negatives": int((v < 0).sum()), "outliers": outliers, "integer": is_int,
        "skew": _number(pd.Series(v).skew()) if len(v) > 2 else 0.0, "infinite": infinite,
    }
    bins = min(HIST_BINS, col.distinct) if is_int else HIST_BINS
    col.histogram = _histogram(v, max(bins, 1))
    if col.distinct <= TOP_VALUES:   # few distinct numbers (e.g. a 0/1 target): also list them
        counts = values[np.isfinite(values.astype(float))].value_counts()
        col.top_values = [{"value": _number(k), "n": int(n)} for k, n in counts.items()]


def _datetime(col: ColumnProfile, values: pd.Series) -> None:
    # Parquet often stores datetime64[us]; histogram edges are built in nanoseconds
    ns = values.dt.as_unit("ns").astype("int64").to_numpy().astype(float)
    col.stats = {"min": values.min().isoformat(), "max": values.max().isoformat()}
    col.histogram = [
        {"from": pd.Timestamp(int(b["from"]), tz=values.dt.tz).isoformat(),
         "to": pd.Timestamp(int(b["to"]), tz=values.dt.tz).isoformat(), "n": b["n"]}
        for b in _histogram(ns, HIST_BINS)
    ]
    today = pd.Timestamp.now(tz=values.dt.tz).normalize() + pd.Timedelta(days=1)
    future = int((values >= today).sum())
    col.stats["future"] = future
    if future:
        col.alerts.append(Alert("future_dates", col.name, {"n": future}))


def _categorical(col: ColumnProfile, values: pd.Series) -> None:
    counts = values.astype(str).value_counts() if col.kind == "text" else values.value_counts()
    col.top_values = [{"value": _number(k), "n": int(n)} for k, n in counts.head(TOP_VALUES).items()]
    col.other = int(counts.iloc[TOP_VALUES:].sum())
    if col.kind == "text":
        lengths = values.astype(str).str.len()
        col.stats = {"min_length": int(lengths.min()), "max_length": int(lengths.max()),
                     "mean_length": float(lengths.mean())}


def profile_column(name: str, series: pd.Series) -> ColumnProfile:
    values = series.dropna()
    col = ColumnProfile(
        name=str(name), kind=_kind(series), dtype=str(series.dtype),
        count=int(len(values)), missing=int(series.isna().sum()), distinct=int(values.nunique()),
    )
    if col.count:
        if col.kind == "numeric":
            _numeric(col, values)
        elif col.kind == "datetime":
            _datetime(col, values)
        else:
            _categorical(col, values)

    # ------------------------------------------------------------ alerts
    if col.missing_ratio >= 0.05:
        col.alerts.append(Alert("high_missing", col.name, {"ratio": col.missing_ratio}))
    if col.distinct == 1:
        col.alerts.append(Alert("constant", col.name, {"value": _number(values.iloc[0])}))
    # free text is often unique too, but it is not an identifier
    id_candidate = col.count > 1 and col.kind in ("numeric", "categorical") and (
        col.kind != "numeric" or col.stats.get("integer")
    )
    if id_candidate and col.distinct == col.count:
        col.alerts.append(Alert("identifier", col.name))
    elif id_candidate and col.distinct >= 0.98 * col.count:
        # nearly every value is unique: an identifier with duplicates
        col.alerts.append(Alert("almost_unique", col.name, {"duplicates": col.count - col.distinct}))
    elif col.kind == "categorical" and col.distinct > 50:
        col.alerts.append(Alert("high_cardinality", col.name, {"distinct": col.distinct}))
    if col.kind in ("categorical", "boolean") and 1 < col.distinct <= MAX_CATEGORIES:
        rare = [v["value"] for v in col.top_values if v["n"] / col.count < RARE_SHARE]
        if rare:
            col.alerts.append(Alert("rare_values", col.name, {"values": rare, "share": RARE_SHARE}))
    if col.kind == "numeric" and col.count > 2 and not col.looks_like_id:
        if abs(col.stats.get("skew") or 0) > 2:
            col.alerts.append(Alert("skewed", col.name, {"skew": col.stats["skew"]}))
        if col.stats["zeros"] / col.count > 0.5 and col.distinct > 2:
            col.alerts.append(Alert("zeros", col.name, {"ratio": col.stats["zeros"] / col.count}))
        if col.stats["outliers"] / col.count > 0.05:
            col.alerts.append(Alert("outliers", col.name, {"ratio": col.stats["outliers"] / col.count}))
    return col


def profile(df: pd.DataFrame, source: str = "", file_bytes: int | None = None) -> DataProfile:
    columns = [profile_column(name, df[name]) for name in df.columns]
    try:
        duplicates = int(df.duplicated().sum())
    except TypeError:          # unhashable cells (lists, dicts)
        duplicates = 0
    result = DataProfile(
        source=source, rows=int(len(df)), file_bytes=file_bytes,
        memory_bytes=int(df.memory_usage(deep=True).sum()), duplicate_rows=duplicates,
        columns=columns, sample=df.head(10),
    )
    if duplicates:
        result.alerts.append(Alert("duplicates", None, {"n": duplicates, "ratio": duplicates / max(len(df), 1)}))
    return result


def profile_file(path: str | Path) -> DataProfile:
    path = Path(path)
    return profile(load(path), source=str(path), file_bytes=path.stat().st_size)
