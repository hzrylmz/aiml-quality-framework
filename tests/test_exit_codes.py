"""The gate's exit code follows the decision: 0 = GO, 1 = NO-GO, 10 = CONDITIONAL GO."""

import shutil
import subprocess
import sys
from pathlib import Path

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
