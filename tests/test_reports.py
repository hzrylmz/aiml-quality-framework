"""Decision engine report tests: formats, overwrite / keep_last retention and HTML output."""

import json
import sys
from pathlib import Path

import pytest

TEMPLATE = Path(__file__).resolve().parent.parent / "aiml_quality" / "template"
sys.path.insert(0, str(TEMPLATE))

from shared.decision_engine import DecisionEngine, TestResult  # noqa: E402


def make_engine(tmp_path: Path, **kwargs) -> DecisionEngine:
    engine = DecisionEngine(project_name="demo", output_dir=tmp_path, **kwargs)
    engine.add(TestResult("ok_rule", "t::ok", "data_quality", "passed", "NO-GO", "OK"))
    engine.add(TestResult("warn_rule", "t::warn", "business_rules", "failed", "KOŞULLU GO", "3 rows <b>bad</b>"))
    engine.add(TestResult("model", "t::model", "model_gate", "skipped", "NO-GO", "no model"))
    return engine


def names(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir())


def test_default_writes_json_and_html_only_and_overwrites(tmp_path: Path):
    for _ in range(3):
        paths = make_engine(tmp_path).write_reports()
    assert set(paths) == {"json", "html"}
    assert names(tmp_path) == ["latest_report.html", "latest_report.json"]
    data = json.loads((tmp_path / "latest_report.json").read_text(encoding="utf-8"))
    assert data["decision"] == "CONDITIONAL GO"


def test_keep_last_retains_newest_runs(tmp_path: Path):
    for i in range(4):
        (tmp_path / f"gatekeeper_report_20260101_00000{i}.json").write_text(
            json.dumps({"decision": "GO", "generated_at": f"2026-01-01T00:00:0{i}"})
        )
    make_engine(tmp_path, keep_last=2).write_reports()
    stamped = [n for n in names(tmp_path) if n.startswith("gatekeeper_report_")]
    assert len({n.rsplit(".", 1)[0] for n in stamped}) == 2       # 2 runs kept
    assert "gatekeeper_report_20260101_000003.json" in stamped   # newest old run survives
    html = (tmp_path / "latest_report.html").read_text(encoding="utf-8")
    assert html.count('class="run ') == 2                         # timeline: previous + current


def test_disabling_a_format_removes_its_files(tmp_path: Path):
    make_engine(tmp_path, formats=["json", "html", "md"]).write_reports()
    assert "latest_report.md" in names(tmp_path)
    make_engine(tmp_path, formats=["json"]).write_reports()
    assert names(tmp_path) == ["latest_report.json"]


def test_html_is_escaped_and_localized(tmp_path: Path):
    make_engine(tmp_path, language="tr").write_reports()
    html = (tmp_path / "latest_report.html").read_text(encoding="utf-8")
    assert "<b>bad</b>" not in html and "&lt;b&gt;bad&lt;/b&gt;" in html
    assert "KOŞULLU GO" in html and "İş kuralları" in html


def test_invalid_format_is_rejected(tmp_path: Path):
    with pytest.raises(ValueError):
        DecisionEngine(output_dir=tmp_path, formats=["pdf"])
