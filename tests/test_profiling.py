"""Data profiling tests: statistics, alerts, suggested rules, the HTML report and the CLI command."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from aiml_quality.cli import main
from aiml_quality.profiling import profile, render, run, suggest, to_yaml
from aiml_quality.profiling.stats import profile_column
from aiml_quality.profiling.suggest import _nice_bounds

TEMPLATE = Path(__file__).resolve().parent.parent / "aiml_quality" / "template"


@pytest.fixture
def df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 500
    frame = pd.DataFrame({
        "id": [f"ID{i:05d}" for i in range(n)],
        "age": rng.integers(18, 80, n),
        "income": rng.normal(50_000, 10_000, n),
        "segment": rng.choice(["a", "b", "c"], n, p=[0.6, 0.39, 0.01]),
        "flag": rng.integers(0, 2, n),
        "constant": "x",
        "joined": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 300, n), unit="D"),
    })
    frame.loc[:59, "income"] = np.nan                                  # 12% missing
    frame["joined"] = frame["joined"].astype("datetime64[us]")         # as parquet often stores it
    return frame


def alerts(p, column):
    return {a.code for a in p.all_alerts() if a.column == column}


def test_kinds_counts_and_alerts(df):
    p = profile(df)
    kinds = {c.name: c.kind for c in p.columns}
    assert kinds == {"id": "categorical", "age": "numeric", "income": "numeric", "segment": "categorical",
                     "flag": "numeric", "constant": "categorical", "joined": "datetime"}
    income = next(c for c in p.columns if c.name == "income")
    assert (income.missing, income.count) == (60, 440)
    assert alerts(p, "id") == {"identifier"}
    assert "high_missing" in alerts(p, "income")
    assert "constant" in alerts(p, "constant")
    assert "rare_values" in alerts(p, "segment")


def test_free_text_is_not_an_identifier():
    text = pd.DataFrame({"comment": [f"a fairly long free text comment, number {i}" for i in range(100)]})
    p = profile(text)
    assert p.columns[0].kind == "text" and not p.columns[0].looks_like_id
    assert not any(s.rule["name"].endswith("_unique") for s in suggest(p))


def test_duplicate_ids_and_future_dates_are_flagged(df):
    df.loc[1, "id"] = df.loc[0, "id"]
    df.loc[2, "joined"] = pd.Timestamp.now() + pd.Timedelta(days=30)
    p = profile(df)
    assert "almost_unique" in alerts(p, "id")
    assert "future_dates" in alerts(p, "joined")


def test_infinite_values_are_reported_not_a_crash():
    """A ratio divided by zero gives inf: report it, keep the statistics finite, let the range rule catch it."""
    ratio = pd.Series([0.5, 1.0, 2.0, np.inf, -np.inf, 1.5] * 5)
    col = profile_column("ratio", ratio)
    assert "infinite" in [a.code for a in col.alerts]
    assert col.stats["infinite"] == 10 and col.stats["max"] == 2.0 and col.stats["min"] == 0.5
    assert all(np.isfinite([b["from"] for b in col.histogram] + [b["to"] for b in col.histogram]))
    df = pd.DataFrame({"ratio": ratio, "all_inf": [np.inf] * 30, "code": [1, 2, np.inf] * 10})
    p = profile(df)
    rules = {s.rule["name"]: s for s in suggest(p)}
    assert rules["ratio_range"].rule["kwargs"]["max_value"] < 10 and "infinite" in rules["ratio_range"].why
    assert np.inf not in rules["code_allowed_values"].rule["kwargs"]["value_set"]
    assert "sonsuz" in render(p, suggest(p), None, language="tr")


def test_datetime_histogram_uses_real_dates(df):
    col = profile_column("joined", df["joined"])
    assert col.histogram[0]["from"].startswith("2024-01")             # not 1970: microseconds handled


def test_nice_bounds():
    assert _nice_bounds(18, 79, integer=True, non_negative=True) == (11, 86)
    assert _nice_bounds(20.0, 138.45, integer=False, non_negative=True) == (0, 160)
    low, high = _nice_bounds(-5.0, 5.0, integer=False, non_negative=False)
    assert low < -5 and high > 5


def test_suggested_rules_are_valid_yaml_with_unique_names(df):
    p = profile(df)
    text = to_yaml(p, suggest(p))
    data = yaml.safe_load(text)
    names = [r["name"] for section in ("data_quality", "business_rules") for r in data.get(section) or []]
    assert len(names) == len(set(names))
    by_name = {r["name"]: r for r in data["data_quality"]}
    assert by_name["id_unique"]["severity"] == "NO-GO"
    assert by_name["income_mostly_present"]["kwargs"]["mostly"] == 0.85
    assert by_name["flag_allowed_values"]["kwargs"]["value_set"] == [0, 1]
    assert "age_range" in by_name and "constant_allowed_values" in by_name
    assert "rare, check before keeping them: c" in text
    assert data["business_rules"][0]["params"] == {"columns": ["joined"]}
    assert "REVIEW BEFORE USE" in text


def test_report_is_escaped_localized_and_can_leave_out_sample_rows(df):
    df.loc[0, "segment"] = "<script>alert(1)</script>"
    p = profile(df)
    html = render(p, suggest(p), "profiling/x.yaml", language="tr")
    assert "<script>alert(1)</script>" not in html and "&lt;script&gt;" in html
    assert "Veri profili" in html and "Önerilen kurallar" in html
    assert "ID00003" in html                                           # a sample row
    assert "ID00003" not in render(p, None, None, sample=False)


def test_cli_profile_writes_report_and_rules(tmp_path: Path, df):
    data = tmp_path / "data.parquet"
    df.to_parquet(data)
    out = tmp_path / "profiling"
    assert main(["profile", str(data), "--output-dir", str(out), "--language", "en"]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["data_profile.html", "data_suggested_rules.yaml"]
    assert main(["profile", str(tmp_path / "missing.parquet"), "--output-dir", str(out)]) == 1


def test_cli_profile_without_a_path_uses_the_project_dataset(tmp_path: Path, df, monkeypatch, capsys):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "gatekeeper_rules.yaml").write_text(
        "dataset:\n  path: data/my_data.parquet\nreport:\n  language: tr\n", encoding="utf-8"
    )
    (tmp_path / "data").mkdir()
    df.to_parquet(tmp_path / "data" / "my_data.parquet")
    monkeypatch.chdir(tmp_path)
    assert main(["profile"]) == 0
    assert "data/my_data.parquet" in capsys.readouterr().out
    html = (tmp_path / "profiling" / "my_data_profile.html").read_text(encoding="utf-8")
    assert "Veri profili" in html                                       # project language is used too


def test_cli_profile_without_a_path_outside_a_project(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["profile"]) == 1
    assert "no data file given" in capsys.readouterr().err


def test_suggested_rules_pass_on_their_data_and_catch_errors(tmp_path: Path):
    """End to end: rules suggested from clean data give GO on it and NO-GO on faulty data."""
    project = tmp_path / "demo"
    shutil.copytree(TEMPLATE, project, ignore=shutil.ignore_patterns("__pycache__", "*.parquet", "*.pkl"))

    def sh(*args):
        return subprocess.run([sys.executable, *args], cwd=project, capture_output=True, text=True)

    sh("create_sample_data.py")
    written = run(project / "data" / "processed_data.parquet", project / "profiling", language="en")
    rules_file = project / "configs" / "gatekeeper_rules.yaml"
    rules = yaml.safe_load(rules_file.read_text())
    suggested = yaml.safe_load(written["rules"].read_text())
    rules["data_quality"], rules["business_rules"] = suggested["data_quality"], suggested["business_rules"]
    rules_file.write_text(yaml.safe_dump(rules, sort_keys=False))

    clean = sh("-m", "pytest", "gatekeeper/tests", "-q", "-p", "no:cacheprovider")
    assert clean.returncode == 0, clean.stdout[-2000:]
    assert '"decision": "GO"' in (project / "reports/gatekeeper/latest_report.json").read_text()

    sh("create_sample_data.py", "--inject-errors")
    faulty = sh("-m", "pytest", "gatekeeper/tests", "-q", "-p", "no:cacheprovider")
    assert faulty.returncode == 1
    report = json.loads((project / "reports/gatekeeper/latest_report.json").read_text())
    assert report["decision"] == "NO-GO"
    failed = {r["name"] for r in report["results"] if r["outcome"] == "failed"}
    assert {"customer_id_unique", "no_future_dates", "age_range", "contract_type_allowed_values",
            "income_mostly_present"} <= failed
