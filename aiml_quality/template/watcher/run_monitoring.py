"""Zamanlanmış izleme görevi (placeholder).

İleride cron / Airflow / GitHub Actions schedule ile çalıştırılacak:
    python -m watcher.run_monitoring
"""

from __future__ import annotations

import sys

from shared.config_loader import load_yaml
from watcher.monitors.drift_monitor import ALERTS_FILE, DriftMonitor


def main() -> int:
    config = load_yaml(ALERTS_FILE)
    print(f"[watcher] Zamanlama: {config.get('schedule', {}).get('cron')}")
    print(f"[watcher] Tanımlı alarm sayısı: {len(config.get('alerts') or [])}")
    try:
        alerts = DriftMonitor().run()
    except NotImplementedError as exc:
        print(f"[watcher] Placeholder: {exc}")
        return 0
    for alert in alerts:
        print(f"[watcher] ALARM [{alert.severity}] {alert.name}: {alert.message}")
    return 1 if alerts else 0


if __name__ == "__main__":
    sys.exit(main())
