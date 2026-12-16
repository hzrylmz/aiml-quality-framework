"""Drift izleme placeholder'ı (Evidently AI entegrasyonu için hazır iskelet).

Entegrasyon adımları:
    1. pip install evidently
    2. run() içinde Evidently Report / DataDriftPreset ile reference vs current karşılaştırın
    3. configs/watcher_alerts.yaml -> alerts eşiklerini kontrol edip alarm listesini döndürün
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
        """reference ve current veriyi karşılaştırıp tetiklenen alarmları döndürür."""
        raise NotImplementedError(
            "DriftMonitor henüz uygulanmadı. Evidently AI entegrasyonu için "
            "watcher/monitors/drift_monitor.py dosyasındaki adımları izleyin."
        )
