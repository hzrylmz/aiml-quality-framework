"""Watcher tests: drift decision, alert validation / evaluation and, with Evidently installed, a full run."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

TEMPLATE = Path(__file__).resolve().parent.parent / "aiml_quality" / "template"
sys.path.insert(0, str(TEMPLATE))

from watcher.monitors.drift_monitor import (  # noqa: E402
    ColumnDrift,
    DriftMonitor,
    _validate_alerts,
    is_drifted,
)


def test_drift_direction_depends_on_method():
    assert is_drifted("K-S p_value", 0.01, 0.05)            # low p-value -> drift
    assert not is_drifted("K-S p_value", 0.40, 0.05)
    assert is_drifted("Wasserstein distance (normed)", 0.3, 0.1)  # high distance -> drift
    assert not is_drifted("Jensen-Shannon distance", 0.02, 0.1)


@pytest.mark.parametrize(
    "alert, error",
    [
        ({"type": "column_drift", "column": "x"}, "has no 'name'"),
        ({"name": "a", "type": "colum_drift"}, "type must be one of"),
        ({"name": "a", "type": "column_drift"}, "needs a 'column'"),
        ({"name": "a", "type": "dataset_drift"}, "needs 'max_drift_share'"),
        ({"name": "a", "type": "dataset_drift", "max_drift_share": 0.3, "severity": "high"}, "severity must be"),
        ({"name": "a", "type": "dataset_drift", "max_drift_share": 0.3, "owner": ["x"]}, "owner must be text"),
    ],
)
def test_invalid_alerts_are_rejected(alert, error):
    with pytest.raises(ValueError, match=error):
        _validate_alerts([alert])


def test_duplicate_alert_names_are_rejected():
    alert = {"name": "a", "type": "dataset_drift", "max_drift_share": 0.3}
    with pytest.raises(ValueError, match="used more than once"):
        _validate_alerts([alert, alert])


def test_alert_evaluation():
    monitor = DriftMonitor.__new__(DriftMonitor)
    monitor.alerts_cfg = [
        {"name": "ds", "type": "dataset_drift", "max_drift_share": 0.3, "severity": "critical",
         "owner": "ML team", "action": "Retrain within 2 days"},
        {"name": "a_drift", "type": "column_drift", "column": "a", "severity": "warning"},
        {"name": "b_drift", "type": "column_drift", "column": "b", "severity": "critical"},
    ]
    columns = {
        "a": ColumnDrift("K-S p_value", 0.05, 0.001, True),
        "b": ColumnDrift("K-S p_value", 0.05, 0.6, False),
        "c": ColumnDrift("K-S p_value", 0.05, 0.3, False),
    }
    fired = monitor._evaluate(columns, drift_share=1 / 3)
    assert [(a.name, a.severity) for a in fired] == [("ds", "critical"), ("a_drift", "warning")]
    assert (fired[0].owner, fired[0].action) == ("ML team", "Retrain within 2 days")
    assert (fired[1].owner, fired[1].action) == ("", "")                 # optional


def _evidently_available() -> bool:
    try:
        import evidently  # noqa: F401
    except ImportError:  # not installed, or Evidently 0.7 with pandas 3
        return False
    return True


@pytest.mark.skipif(not _evidently_available(), reason='needs pip install "aiml-quality-framework[watcher]"')
def test_watcher_end_to_end(tmp_path: Path):
    project = tmp_path / "demo"
    shutil.copytree(TEMPLATE, project, ignore=shutil.ignore_patterns("__pycache__"))

    def run(*args):
        return subprocess.run([sys.executable, *args], cwd=project, capture_output=True, text=True)

    run("create_sample_data.py")
    run("create_sample_data.py", "--live")
    calm = run("-m", "watcher.run_monitoring")
    assert calm.returncode == 0, calm.stdout + calm.stderr
    assert json.loads((project / "reports/watcher/latest_alerts.json").read_text())["status"] == "ok"

    run("create_sample_data.py", "--live", "--drift")
    drifted = run("-m", "watcher.run_monitoring")
    assert drifted.returncode == 1, drifted.stdout + drifted.stderr
    data = json.loads((project / "reports/watcher/latest_alerts.json").read_text())
    assert data["status"] == "critical"
    assert {a["name"] for a in data["alerts"]} == {"dataset_drift", "monthly_charges_drift"}
    assert all(a["owner"] and a["action"] for a in data["alerts"])      # from the sample YAML
    assert "owner: ML team" in drifted.stdout
    assert (project / "reports/watcher/latest_drift_report.html").stat().st_size > 0


@pytest.mark.parametrize("content, error", [
    ("current_data: { path: data/live_data.parquet }\n", "'reference_data.path' is missing"),
    ("reference_data: [unterminated\n", "is not valid YAML"),
    ("reference_data: bad\ncurrent_data: { path: x.parquet }\n", "'reference_data.path' is missing"),
    ("reference_data: { path: a.parquet }\ncurrent_data: { path: b.parquet }\nalerts: { name: bad }\n",
     "'alerts' must be a list"),
    ("reference_data: { path: a.parquet }\ncurrent_data: { path: b.parquet }\nalerts: [bad]\n",
     "alerts[0] must be a mapping"),
    ("- just a list\n", "expected a mapping"),
])
def test_config_errors_exit_with_2(tmp_path: Path, content: str, error: str):
    """A broken config means 'could not run' (2), never 'critical drift' (1)."""
    project = tmp_path / "demo"
    shutil.copytree(TEMPLATE, project, ignore=shutil.ignore_patterns("__pycache__", "*.parquet", "*.pkl"))
    (project / "configs" / "watcher_alerts.yaml").write_text(content)
    run = subprocess.run([sys.executable, "-m", "watcher.run_monitoring"], cwd=project, capture_output=True, text=True)
    assert run.returncode == 2 and error in run.stderr, run.stderr[-1500:]
