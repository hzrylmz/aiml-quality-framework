"""Drift monitoring with Evidently AI.

Compares the production batch (current_data) with the reference data, writes
Evidently's HTML drift report and a JSON summary to reports/watcher/, and
returns the alerts from configs/watcher_alerts.yaml that fired.

Needs the watcher extra: pip install "aiml-quality-framework[watcher]"
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from shared.config_loader import load_yaml, project_root
from shared.data_loader import DataLoader

ALERTS_FILE = "configs/watcher_alerts.yaml"
ALERT_TYPES = ("dataset_drift", "column_drift")
SEVERITIES = ("critical", "warning")


@dataclass
class DriftAlert:
    name: str
    severity: str
    message: str
    value: float | None = None
    details: dict[str, Any] = field(default_factory=dict)
    owner: str = ""          # who responds to the alert (from the YAML)
    action: str = ""         # what they do first (from the YAML)


@dataclass
class ColumnDrift:
    method: str
    threshold: float
    score: float
    drifted: bool


@dataclass
class DriftResult:
    alerts: list[DriftAlert]
    columns: dict[str, ColumnDrift]
    drift_share: float
    reports: dict[str, Path] = field(default_factory=dict)

    @property
    def status(self) -> str:
        severities = {a.severity for a in self.alerts}
        return "critical" if "critical" in severities else "warning" if severities else "ok"


def is_drifted(method: str, score: float, threshold: float) -> bool:
    """p-value tests drift when the p-value is low, distances when the distance is high."""
    return score <= threshold if "p_value" in method else score >= threshold


def _validate_shape(config: Any, where: str) -> None:
    """Wrong types in a valid YAML file are config errors (exit 2), not crashes."""
    if not isinstance(config, dict):
        raise ValueError(f"{where}: expected a mapping of settings, got {type(config).__name__}")
    for key in ("reference_data", "current_data"):
        section = config.get(key)
        if not isinstance(section, dict) or not isinstance(section.get("path"), str) or not section["path"]:
            raise ValueError(f"{where}: '{key}.path' is missing (expected {key}: {{path: <file>}})")
    for key, kind in (("report", dict), ("alerts", list), ("ignore_columns", list)):
        if config.get(key) is not None and not isinstance(config[key], kind):
            raise ValueError(f"{where}: '{key}' must be a {'mapping' if kind is dict else 'list'}")
    for i, alert in enumerate(config.get("alerts") or []):
        if not isinstance(alert, dict):
            raise ValueError(f"{where}: alerts[{i}] must be a mapping (name, type, severity, ...)")


def _validate_alerts(alerts: list[dict[str, Any]]) -> None:
    seen = set()
    for i, alert in enumerate(alerts):
        where = f"{ALERTS_FILE}: alerts[{i}]"
        name = alert.get("name")
        if not name:
            raise ValueError(f"{where} has no 'name'")
        if name in seen:
            raise ValueError(f"{where}: alert name {name!r} is used more than once")
        seen.add(name)
        if alert.get("type") not in ALERT_TYPES:
            raise ValueError(f"{where} ({name}): type must be one of {ALERT_TYPES}, got {alert.get('type')!r}")
        if alert.get("severity", "warning") not in SEVERITIES:
            raise ValueError(f"{where} ({name}): severity must be one of {SEVERITIES}")
        for key in ("owner", "action"):
            if key in alert and not isinstance(alert[key], str):
                raise ValueError(f"{where} ({name}): {key} must be text")
        if alert["type"] == "column_drift" and not alert.get("column"):
            raise ValueError(f"{where} ({name}): column_drift needs a 'column'")
        if alert["type"] == "dataset_drift" and alert.get("max_drift_share") is None:
            raise ValueError(f"{where} ({name}): dataset_drift needs 'max_drift_share'")


class DriftMonitor:
    def __init__(self, config_path: str = ALERTS_FILE):
        try:
            self.config = load_yaml(config_path)
        except yaml.YAMLError as exc:
            raise ValueError(f"{config_path} is not valid YAML: {exc}") from None
        _validate_shape(self.config, config_path)
        self.alerts_cfg: list[dict[str, Any]] = self.config.get("alerts") or []
        _validate_alerts(self.alerts_cfg)
        self.reference = DataLoader(self.config["reference_data"]["path"])
        self.current = DataLoader(self.config["current_data"]["path"])
        self.output_dir = project_root() / (self.config.get("report") or {}).get("output_dir", "reports/watcher")

    # ------------------------------------------------------------ data
    def _frames(self):
        if not self.current.exists():
            raise FileNotFoundError(
                f"Production data not found: {self.current.path}\n"
                "To generate a sample batch: python create_sample_data.py --live"
            )
        reference, current = self.reference.load(), self.current.load()
        ignore = set(self.config.get("ignore_columns") or [])
        missing = [c for c in reference.columns if c not in current.columns and c not in ignore]
        if missing:
            raise ValueError(f"Columns missing in the production data: {missing}")
        columns = [c for c in reference.columns if c not in ignore]
        for alert in self.alerts_cfg:
            if alert["type"] == "column_drift" and alert["column"] not in columns:
                raise ValueError(f"Alert {alert['name']!r}: column {alert['column']!r} is not compared ({columns})")
        return reference[columns], current[columns]

    # ------------------------------------------------------------ run
    def run(self) -> DriftResult:
        """Runs the drift report, writes it to reports/watcher/ and returns the alerts that fired."""
        os.environ.setdefault("DO_NOT_TRACK", "1")  # no Evidently usage telemetry
        try:
            from evidently import Report
            from evidently.presets import DataDriftPreset
        except ImportError as exc:
            # Evidently 0.7 does not work with pandas 3; the watcher extra pins pandas<3
            raise ImportError(
                f"Evidently could not be imported ({exc}). Install the Watcher dependencies with: "
                'pip install "aiml-quality-framework[watcher]"  (Evidently, pandas<3)'
            ) from exc

        reference, current = self._frames()
        overrides = [a for a in self.alerts_cfg if a["type"] == "column_drift"]
        preset = DataDriftPreset(
            per_column_method={a["column"]: a["method"] for a in overrides if a.get("method")} or None,
            per_column_threshold={a["column"]: a["threshold"] for a in overrides if a.get("threshold") is not None}
            or None,
        )
        snapshot = Report([preset]).run(current_data=current, reference_data=reference)

        columns: dict[str, ColumnDrift] = {}
        for metric in snapshot.dict()["metrics"]:
            cfg = metric["config"]
            if cfg.get("type", "").endswith("ValueDrift"):
                score = float(metric["value"])
                columns[cfg["column"]] = ColumnDrift(
                    method=cfg["method"],
                    threshold=float(cfg["threshold"]),
                    score=round(score, 6),
                    drifted=is_drifted(cfg["method"], score, float(cfg["threshold"])),
                )
        drift_share = sum(c.drifted for c in columns.values()) / len(columns) if columns else 0.0

        result = DriftResult(alerts=self._evaluate(columns, drift_share), columns=columns, drift_share=drift_share)
        result.reports = self._write(snapshot, result, len(reference), len(current))
        return result

    def _evaluate(self, columns: dict[str, ColumnDrift], drift_share: float) -> list[DriftAlert]:
        fired = []
        for alert in self.alerts_cfg:
            severity = alert.get("severity", "warning")
            if alert["type"] == "dataset_drift":
                limit = float(alert["max_drift_share"])
                if drift_share > limit:
                    drifted = [c for c, d in columns.items() if d.drifted]
                    fired.append(DriftAlert(
                        alert["name"], severity,
                        f"{len(drifted)} of {len(columns)} columns drifted "
                        f"({drift_share:.0%} > {limit:.0%}): {', '.join(drifted)}",
                        round(drift_share, 4), {"drifted_columns": drifted, "max_drift_share": limit},
                        alert.get("owner", ""), alert.get("action", ""),
                    ))
            else:
                col = columns[alert["column"]]
                if col.drifted:
                    fired.append(DriftAlert(
                        alert["name"], severity,
                        f"{alert['column']} drifted: {col.method}={col.score:.4g} (threshold {col.threshold})",
                        col.score, asdict(col), alert.get("owner", ""), alert.get("action", ""),
                    ))
        return fired

    def _write(self, snapshot, result: DriftResult, reference_rows: int, current_rows: int) -> dict[str, Path]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        html = self.output_dir / "latest_drift_report.html"
        summary = self.output_dir / "latest_alerts.json"
        snapshot.save_html(str(html))
        data = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "status": result.status,                       # ok | warning | critical
            "reference": {"path": str(self.reference.path), "rows": reference_rows},
            "current": {"path": str(self.current.path), "rows": current_rows},
            "drift_share": round(result.drift_share, 4),
            "alerts": [asdict(a) for a in result.alerts],
            "columns": {name: asdict(c) for name, c in result.columns.items()},
        }
        summary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"html": html, "json": summary}
