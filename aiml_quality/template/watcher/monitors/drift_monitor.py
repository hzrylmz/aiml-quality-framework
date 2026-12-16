"""Drift monitoring placeholder (a ready skeleton for the Evidently AI integration).

Integration steps:
    1. pip install "aiml-quality-framework[watcher]"   (or: pip install evidently)
    2. In run(), compare reference vs current with an Evidently Report / DataDriftPreset
    3. Check the thresholds in configs/watcher_alerts.yaml -> alerts and return the triggered alerts
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from shared.config_loader import load_yaml
from shared.data_loader import DataLoader

ALERTS_FILE = "configs/watcher_alerts.yaml"


@dataclass
class DriftAlert:
    name: str
    severity: str
    message: str
    value: float | None = None
    details: dict[str, Any] = field(default_factory=dict)


class DriftMonitor:
    def __init__(self, config_path: str = ALERTS_FILE):
        self.config = load_yaml(config_path)
        self.reference = DataLoader(self.config["reference_data"]["path"])
        self.current = DataLoader(self.config["current_data"]["path"])

    def run(self) -> list[DriftAlert]:
        """Compares reference and current data and returns the triggered alerts."""
        raise NotImplementedError(
            "DriftMonitor is not implemented yet. For the Evidently AI integration, "
            "follow the steps in watcher/monitors/drift_monitor.py."
        )
