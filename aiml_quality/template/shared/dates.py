"""One way to read a column as dates, used by every date rule and check."""

from __future__ import annotations

import warnings

import pandas as pd


def parse_dates(values: pd.Series) -> pd.Series:
    """Dates of a column; NaT for what is missing or not a date.

    Each value is parsed on its own (format="mixed"), so different valid formats in one
    column ("2026-01-01", "2026-01-02T12:30:00Z") are all dates. Time-zoned values keep their
    local time; naive and time-zoned values mixed in one column are read in UTC.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            parsed = pd.to_datetime(values, errors="coerce", format="mixed")
        except (ValueError, TypeError):
            parsed = None
        if parsed is None or not pd.api.types.is_datetime64_any_dtype(parsed):
            parsed = pd.to_datetime(values, errors="coerce", format="mixed", utc=True)
    if parsed.dt.tz is not None:
        parsed = parsed.dt.tz_localize(None)
    return parsed
