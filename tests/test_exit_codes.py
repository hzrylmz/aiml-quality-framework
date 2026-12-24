"""The gate's exit code follows the decision: 0 = GO, 1 = NO-GO, 10 = CONDITIONAL GO."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

TEMPLATE = Path(__file__).resolve().parent.parent / "aiml_quality" / "template"


def test_exit_code_follows_decision(tmp_path: Path):
    project = tmp_path / "demo"
    shutil.copytree(TEMPLATE, project, ignore=shutil.ignore_patterns("__pycache__", "*.parquet", "*.pkl"))

    def sh(*args):
        return subprocess.run([sys.executable, *args], cwd=project, capture_output=True, text=True)

    def gate(severity: str, max_age: int) -> int:
        rules_file = project / "configs" / "gatekeeper_rules.yaml"
        rules = yaml.safe_load(rules_file.read_text())
        rule = next(r for r in rules["data_quality"] if r["name"] == "age_range")
        rule["severity"], rule["kwargs"]["max_value"] = severity, max_age
        rules_file.write_text(yaml.safe_dump(rules, sort_keys=False))
        return sh("-m", "pytest", "gatekeeper/tests", "-q", "-p", "no:cacheprovider", "-k", "age_range").returncode

    sh("create_sample_data.py")
    assert gate("NO-GO", 100) == 0              # GO
    assert gate("CONDITIONAL GO", 30) == 10     # only a CONDITIONAL GO violation
    assert gate("NO-GO", 30) == 1               # NO-GO

    # pytest's own errors keep their code
    assert sh("-m", "pytest", "gatekeeper/tests", "-q", "-p", "no:cacheprovider", "--no-such-option").returncode == 4


def test_errors_outside_the_rules_are_never_go(tmp_path: Path):
    """Teardown and collection errors are NO-GO; an extra test file cannot pass for a full run."""
    project = tmp_path / "demo"
    shutil.copytree(TEMPLATE, project, ignore=shutil.ignore_patterns("__pycache__", "*.parquet", "*.pkl"))
    tests_dir = project / "gatekeeper" / "tests"
    report = project / "reports" / "gatekeeper" / "latest_report.json"

    def gate(*args):
        return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *args],
                              cwd=project, capture_output=True, text=True)

    subprocess.run([sys.executable, "create_sample_data.py"], cwd=project, check=True, capture_output=True)

    # A fixture that fails in teardown
    (tests_dir / "test_09_teardown.py").write_text(
        "import pytest\n\n@pytest.fixture\ndef broken():\n    yield\n    raise RuntimeError('cleanup failed')\n\n"
        "def test_cleanup(broken):\n    assert True\n"
    )
    run = gate("gatekeeper/tests")
    assert run.returncode == 1, run.stdout[-1500:]
    data = json.loads(report.read_text())
    assert data["decision"] == "NO-GO"
    assert any(r["outcome"] == "error" and "teardown failed" in r["message"] for r in data["results"])
    (tests_dir / "test_09_teardown.py").unlink()

    # A file that cannot be collected, with --continue-on-collection-errors
    (tests_dir / "test_09_broken.py").write_text("raise RuntimeError('collection failed')\n")
    run = gate("gatekeeper/tests", "--continue-on-collection-errors")
    assert run.returncode == 1 and "NO-GO" in run.stdout, run.stdout[-1500:]
    assert gate("gatekeeper/tests").returncode == 2          # pytest's own interrupted code
    (tests_dir / "test_09_broken.py").unlink()

    # One stage plus an extra file: partial, latest_report keeps the previous full run
    assert gate("gatekeeper/tests").returncode == 0
    before = report.read_text()
    (tests_dir / "extra_checks.py").write_text("def test_extra():\n    assert True\n")
    run = gate("gatekeeper/tests/test_02_business_rules.py", "gatekeeper/tests/extra_checks.py")
    assert "PARTIAL RUN" in run.stdout, run.stdout[-1500:]
    assert report.read_text() == before
    assert json.loads((report.parent / "partial_report.json").read_text())["partial_run"] is True


def test_a_check_that_crashes_is_no_go_whatever_its_severity(tmp_path: Path):
    project = tmp_path / "demo"
    shutil.copytree(TEMPLATE, project, ignore=shutil.ignore_patterns("__pycache__", "*.parquet", "*.pkl"))
    subprocess.run([sys.executable, "create_sample_data.py"], cwd=project, check=True, capture_output=True)
    rules_file = project / "configs" / "gatekeeper_rules.yaml"
    rules = yaml.safe_load(rules_file.read_text())
    rules["business_rules"].append({"name": "typo_in_column", "type": "expression", "rule": "no_such_column > 0",
                                    "severity": "CONDITIONAL GO"})
    rules_file.write_text(yaml.safe_dump(rules, sort_keys=False))
    run = subprocess.run([sys.executable, "-m", "pytest", "gatekeeper/tests", "-q", "-p", "no:cacheprovider"],
                         cwd=project, capture_output=True, text=True)
    assert run.returncode == 1, run.stdout[-1500:]
    data = json.loads((project / "reports/gatekeeper/latest_report.json").read_text())
    typo = next(r for r in data["results"] if r["name"] == "typo_in_column")
    assert typo["outcome"] == "error" and typo["severity"] == "NO-GO" and "Check could not run" in typo["message"]


def test_new_data_needs_only_yaml(tmp_path: Path):
    """With other data and its own YAML rules, the sample's example test is skipped, not failed."""
    import pandas as pd

    project = tmp_path / "demo"
    shutil.copytree(TEMPLATE, project, ignore=shutil.ignore_patterns("__pycache__", "*.parquet", "*.pkl"))
    pd.DataFrame({"x": range(200), "y": [0, 1] * 100}).to_parquet(project / "data" / "mine.parquet")
    rules_file = project / "configs" / "gatekeeper_rules.yaml"
    rules = yaml.safe_load(rules_file.read_text())
    rules["dataset"]["path"] = "data/mine.parquet"
    rules["data_quality"] = [{"name": "rows", "expectation": "expect_table_row_count_to_be_between",
                              "kwargs": {"min_value": 100}, "severity": "NO-GO"}]
    rules["business_rules"] = []
    rules_file.write_text(yaml.safe_dump(rules, sort_keys=False))
    run = subprocess.run([sys.executable, "-m", "pytest", "gatekeeper/tests", "-q", "-p", "no:cacheprovider", "-rs"],
                         cwd=project, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout[-1500:]
    assert "example rule for the sample data" in run.stdout


def test_a_file_changed_during_the_run_is_no_go(tmp_path: Path):
    """The evidence is fingerprinted at the start; a data file rewritten mid-run is a NO-GO error."""
    project = tmp_path / "demo"
    shutil.copytree(TEMPLATE, project, ignore=shutil.ignore_patterns("__pycache__", "*.parquet", "*.pkl"))
    subprocess.run([sys.executable, "create_sample_data.py"], cwd=project, check=True, capture_output=True)
    (project / "gatekeeper" / "tests" / "test_99_mutate.py").write_text(
        "import pandas as pd\n\ndef test_mutate():\n"
        "    p = 'data/processed_data.parquet'\n    pd.read_parquet(p).assign(age=150).to_parquet(p)\n"
    )
    run = subprocess.run([sys.executable, "-m", "pytest", "gatekeeper/tests", "-q", "-p", "no:cacheprovider"],
                         cwd=project, capture_output=True, text=True)
    assert run.returncode == 1, run.stdout[-1500:]
    data = json.loads((project / "reports/gatekeeper/latest_report.json").read_text())
    assert data["decision"] == "NO-GO" and data["evidence"]["changed_during_run"] == ["data"]
    assert any(r["name"] == "files_unchanged_during_run" and r["outcome"] == "error" for r in data["results"])


def test_a_file_that_cannot_be_read_after_the_run_is_no_go(tmp_path: Path):
    """QA F01: a model rewritten and made unreadable mid-run used to keep GO."""
    import os

    project = tmp_path / "demo"
    shutil.copytree(TEMPLATE, project, ignore=shutil.ignore_patterns("__pycache__", "*.parquet", "*.pkl"))
    subprocess.run([sys.executable, "create_sample_data.py"], cwd=project, check=True, capture_output=True)
    subprocess.run([sys.executable, "train_sample_model.py"], cwd=project, check=True, capture_output=True)
    (project / "gatekeeper" / "tests" / "test_99_lock.py").write_text(
        "import os\n\ndef test_lock():\n    p = 'models/selected_model.pkl'\n"
        "    open(p, 'wb').write(b'changed')\n    os.chmod(p, 0)\n"
    )
    try:
        run = subprocess.run([sys.executable, "-m", "pytest", "gatekeeper/tests", "-q", "-p", "no:cacheprovider"],
                             cwd=project, capture_output=True, text=True)
    finally:
        os.chmod(project / "models" / "selected_model.pkl", 0o600)
    data = json.loads((project / "reports/gatekeeper/latest_report.json").read_text())
    if os.access(project / "models" / "selected_model.pkl", os.R_OK) and os.geteuid() == 0:
        pytest.skip("running as root: chmod 0 does not stop reads")
    assert run.returncode == 1, run.stdout[-1500:]
    assert data["decision"] == "NO-GO" and "model" in data["evidence"]["changed_during_run"]


def test_empty_rule_section_is_skipped_with_a_plain_reason(tmp_path: Path):
    """No business rules is allowed: the stage shows NOT RUN with a readable reason, not pytest's NOTSET row."""
    project = tmp_path / "demo"
    shutil.copytree(TEMPLATE, project, ignore=shutil.ignore_patterns("__pycache__", "*.parquet", "*.pkl"))
    rules_file = project / "configs" / "gatekeeper_rules.yaml"
    rules = yaml.safe_load(rules_file.read_text())
    rules["business_rules"] = []
    rules_file.write_text(yaml.safe_dump(rules, sort_keys=False))
    subprocess.run([sys.executable, "create_sample_data.py"], cwd=project, check=True, capture_output=True)

    run = subprocess.run([sys.executable, "-m", "pytest", "gatekeeper/tests/test_02_business_rules.py", "-q",
                          "-p", "no:cacheprovider", "-k", "test_business_rule"],
                         cwd=project, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout[-1500:]
    data = json.loads((project / "reports" / "gatekeeper" / "partial_report.json").read_text())
    rows = [r for r in data["results"] if r["stage"] == "business_rules"]
    assert [(r["name"], r["outcome"]) for r in rows] == [("no_rules", "skipped")]
    assert rows[0]["message"] == "No rules in the business_rules section of configs/gatekeeper_rules.yaml"
    assert data["stages"]["business_rules"] == "NOT RUN"
