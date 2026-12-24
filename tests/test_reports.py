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


def test_partial_run_writes_separate_report_and_keeps_latest(tmp_path: Path):
    make_engine(tmp_path, keep_last=3).write_reports()
    latest = (tmp_path / "latest_report.json").read_text(encoding="utf-8")

    partial = make_engine(tmp_path, keep_last=3)
    partial.partial_reasons = ["only some test files selected"]
    paths = partial.write_reports()
    assert {p.name for p in paths.values()} == {"partial_report.json", "partial_report.html"}
    assert (tmp_path / "latest_report.json").read_text(encoding="utf-8") == latest   # untouched
    assert len([n for n in names(tmp_path) if n.startswith("gatekeeper_report_")]) == 2  # no stamped copy
    data = json.loads((tmp_path / "partial_report.json").read_text(encoding="utf-8"))
    assert data["partial_run"] is True and "only some test files selected" in data["partial_note"]
    assert "PARTIAL RUN" in (tmp_path / "partial_report.html").read_text(encoding="utf-8")

    make_engine(tmp_path).write_reports()                       # a full run clears the partial report
    assert not any(n.startswith("partial_report") for n in names(tmp_path))


def test_blocking_failures_by_stage(tmp_path: Path):
    engine = make_engine(tmp_path)
    assert engine.blocking_failures() == []                    # the only failure is CONDITIONAL GO
    engine.add(TestResult("bad", "t::bad", "data_quality", "failed", "NO-GO"))
    assert [r.name for r in engine.blocking_failures(("data_quality", "business_rules"))] == ["bad"]
    assert engine.blocking_failures(("model_gate",)) == []


def test_rule_names_must_be_unique():
    from gatekeeper.rules import RulesConfigError, check_unique_names

    ok = {"data_quality": [{"name": "a"}], "business_rules": [{"name": "b"}], "model_gate": {"checks": [{"name": "c"}]}}
    check_unique_names(ok)
    dup = {"data_quality": [{"name": "a"}], "model_gate": {"checks": [{"name": "a"}]}}
    with pytest.raises(RulesConfigError, match="'a' in data_quality, model_gate.checks"):
        check_unique_names(dup)
    with pytest.raises(RulesConfigError, match=r"business_rules\[0\] has no 'name'"):
        check_unique_names({"business_rules": [{"type": "expression"}]})


def test_calibration_chart_is_rendered(tmp_path: Path):
    engine = make_engine(tmp_path)
    bins = [{"from": 0.0, "to": 0.5, "n": 40, "mean_predicted": 0.2, "observed_rate": 0.25},
            {"from": 0.5, "to": 1.0, "n": 20, "mean_predicted": 0.7, "observed_rate": 0.65}]
    engine.add(TestResult("calibration_curve", "t::cal", "model_gate", "passed", "CONDITIONAL GO", "ECE=0.05",
                          details={"ece": 0.05, "max_ece": 0.1, "split": "test", "calibration_bins": bins}))
    engine.write_reports()
    html = (tmp_path / "latest_report.html").read_text(encoding="utf-8")
    assert html.count('class="hit"') == 2 and 'class="cal-table"' in html
    make_engine(tmp_path).write_reports()                       # no calibration result -> no chart section
    assert 'class="card cal"' not in (tmp_path / "latest_report.html").read_text(encoding="utf-8")


def test_check_charts_and_summary_are_rendered(tmp_path: Path):
    """Performance, grouped, drift, cost and production results get a chart; the summary only uses measured numbers."""
    engine = make_engine(tmp_path, language="tr")
    engine.add(TestResult("perf", "t::perf", "model_gate", "passed", "NO-GO", "ok", details={
        "split": "test", "scores": {"roc_auc": 0.72}, "min": {"roc_auc": 0.65}, "max": None,
        "intervals": {"roc_auc": [0.68, 0.76]}}))
    engine.add(TestResult("seg", "t::seg", "model_gate", "failed", "CONDITIONAL GO", "x", details={
        "segments": {"a": {"n": 50, "roc_auc": 0.7}, "b": {"n": 40, "roc_auc": 0.5}},
        "not_measured": {}, "min_value": 0.55, "max_value": None}))
    engine.add(TestResult("drift", "t::drift", "model_gate", "passed", "CONDITIONAL GO", "x", details={
        "psi": {"age": 0.03, "income": 0.01}, "no_values": [], "max_psi": 0.2}))
    engine.add(TestResult("cost", "t::cost", "model_gate", "passed", "CONDITIONAL GO", "x", details={
        "threshold": 0.3, "cost_per_row": 4.9, "act_on_none": 7.0, "act_on_all": 7.6, "best_threshold": 0.28,
        "best_cost_per_row": 4.4, "cost_curve": [[g / 100, 5.0] for g in range(1, 100)]}))
    engine.add(TestResult("prod", "t::prod", "model_gate", "passed", "NO-GO", "x", details={
        "roc_auc": {"new": 0.72, "production": 0.70, "relative_change": 0.03, "change_interval": [0.01, 0.05]},
        "max_relative_degradation": 0.02}))
    engine.write_reports()
    html = (tmp_path / "latest_report.html").read_text(encoding="utf-8")
    assert "Modele bir bakış" in html and "Karar eşiğine göre hata maliyeti" in html
    assert html.count('class="cal-plot viz"') == 2 + 5          # glance (performance, cost) + one per check
    assert 'class="dot bad"' in html                           # segment b fails its threshold
    assert "En zayıf segment: b, roc_auc 0.5 (n=40)" in html
    assert "roc_auc 0.72; eşiğin (0.65) 0.07 üzerinde" in html
    assert "+3.0%" in html and "Ham detaylar (JSON)" in html


def test_json_report_has_no_nan(tmp_path: Path):
    engine = DecisionEngine(project_name="demo", output_dir=tmp_path)
    engine.add(TestResult("auc", "t::auc", "model_gate", "failed", "NO-GO", "roc_auc=nan",
                          details={"scores": {"roc_auc": float("nan")}, "ci": [float("-inf"), 1.0]}))
    engine.write_reports()
    data = json.loads((tmp_path / "latest_report.json").read_text(), parse_constant=lambda c: pytest.fail(c))
    details = data["results"][0]["details"]
    assert details == {"scores": {"roc_auc": None}, "ci": [None, 1.0]}


def test_stage_decisions(tmp_path: Path):
    engine = DecisionEngine(project_name="demo", output_dir=tmp_path)
    engine.add(TestResult("a", "t::a", "data_quality", "passed", "NO-GO"))
    engine.add(TestResult("b", "t::b", "business_rules", "failed", "CONDITIONAL GO"))
    engine.add(TestResult("c", "t::c", "model_gate", "skipped", "NO-GO"))
    assert engine.stage_decisions() == {"data_quality": "GO", "business_rules": "CONDITIONAL GO", "model_gate": "NOT RUN"}
    engine.add(TestResult("d", "t::d", "model_gate", "error", "NO-GO"))
    assert engine.stage_decisions()["model_gate"] == "NO-GO"


def test_evidence_in_every_report(tmp_path: Path):
    from shared.evidence import collect

    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "gatekeeper_rules.yaml").write_text("x: 1\n")
    (tmp_path / "data.csv").write_text("a\n1\n")
    rules = {"dataset": {"path": "data.csv"}, "model_gate": {"model_path": "models/m.pkl", "checks": [
        {"type": "production_comparison", "params": {}}]}}
    ev = collect(rules, tmp_path, ["gatekeeper/tests"])
    files = ev["files"]
    import hashlib
    assert files["data"]["sha256"] == hashlib.sha256(b"a\n1\n").hexdigest()
    assert len(files["data"]["sha256"]) == 64 and files["data"]["size_bytes"] == 4
    assert files["model"] == {"path": "models/m.pkl", "exists": False}
    assert files["production_model"]["path"] == "models/production_model.pkl"
    assert ev["code"] is None or "commit" in ev["code"]
    assert "python" in ev["versions"] and ev["command"] == "pytest gatekeeper/tests"

    engine = DecisionEngine(project_name="demo", output_dir=tmp_path / "out", formats=["json", "html", "md"])
    engine.add(TestResult("a", "t::a", "data_quality", "passed", "NO-GO"))
    engine.evidence = ev
    engine.write_reports()
    data = json.loads((tmp_path / "out" / "latest_report.json").read_text())
    assert data["stages"] == {"data_quality": "GO"} and data["evidence"]["files"]["data"]["exists"]
    short = files["data"]["sha256"][:12]
    assert short in (tmp_path / "out" / "latest_report.html").read_text()
    md = (tmp_path / "out" / "latest_report.md").read_text()
    assert "## Evidence" in md and short in md and "## Decision by stage" in md


def test_evidence_errors_are_shown(tmp_path: Path):
    from shared.evidence import collect

    (tmp_path / ".aiml-quality.json").write_text("[]")              # a broken manifest
    ev = collect({"dataset": {"path": "missing.csv"}}, tmp_path, [])
    assert "python" in ev["versions"] and "errors" not in ev        # the broken part is skipped, the rest kept
    ev["errors"] = {"code": "TimeoutExpired: git"}
    ev["changed_during_run"] = ["data"]
    engine = DecisionEngine(project_name="demo", output_dir=tmp_path / "out", formats=["json", "html", "md"])
    engine.add(TestResult("a", "t::a", "data_quality", "passed", "NO-GO"))
    engine.evidence = ev
    engine.write_reports()
    for fmt in ("html", "md"):
        text = (tmp_path / "out" / f"latest_report.{fmt}").read_text()
        assert "Could not collect" in text and "TimeoutExpired" in text and "Changed during the run" in text


def test_one_unreadable_file_keeps_the_other_fingerprints_and_counts_as_changed(tmp_path: Path, monkeypatch):
    """QA F01 / F04: a file that cannot be read is reported on its own and can never pass as unchanged."""
    from shared import evidence

    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "gatekeeper_rules.yaml").write_text("x: 1\n")
    (tmp_path / "data.csv").write_text("a\n1\n")
    rules = {"dataset": {"path": "data.csv"}, "model_gate": {"model_path": "m.pkl"}}
    real_open = Path.open

    def failing_open(self, *args, **kwargs):
        if self.name == "data.csv":
            raise PermissionError("denied")
        return real_open(self, *args, **kwargs)

    before = evidence.fingerprints(rules, tmp_path)
    monkeypatch.setattr(Path, "open", failing_open)
    after = evidence.fingerprints(rules, tmp_path)
    assert "sha256" in after["rules"] and "PermissionError" in after["data"]["error"]
    assert evidence.changed_files(before, after) == ["data"]
    assert evidence.changed_files(after, after) == ["data"]          # unreadable both times: not verified


@pytest.mark.parametrize("stage_results, decision", [
    ([("data_quality", "failed", "NO-GO"), ("model_gate", "skipped", "NO-GO")], "NO-GO"),
    ([("data_quality", "failed", "CONDITIONAL GO"), ("model_gate", "passed", "NO-GO")], "CONDITIONAL GO"),
    ([("data_quality", "passed", "NO-GO"), ("model_gate", "failed", "NO-GO")], "NO-GO"),
])
def test_hero_shows_the_overall_decision_not_the_last_stage(tmp_path: Path, stage_results, decision):
    """0.6.0 bug: the stage loop overwrote the overall decision shown at the top of the HTML report."""
    import re

    engine = DecisionEngine(project_name="demo", output_dir=tmp_path)
    for i, (stage, outcome, severity) in enumerate(stage_results):
        engine.add(TestResult(f"r{i}", f"t::r{i}", stage, outcome, severity, "x"))
    engine.write_reports()
    html = (tmp_path / "latest_report.html").read_text(encoding="utf-8")
    hero = re.search(r'<div class="value">([^<]*)', html).group(1)
    assert hero == decision
    assert re.search(r"<title>([^·<]*) ·", html).group(1).strip() == decision
