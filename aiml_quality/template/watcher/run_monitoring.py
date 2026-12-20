"""Drift monitoring job: run it on a schedule (cron, Airflow, Azure ML, GitHub Actions ...).

    python -m watcher.run_monitoring

Exit code: 0 = no critical alert, 1 = at least one critical alert, 2 = could not run.
"""

from __future__ import annotations

import sys

from watcher.monitors.drift_monitor import DriftMonitor


def main() -> int:
    try:
        result = DriftMonitor().run()
    except (ImportError, FileNotFoundError, ValueError) as exc:
        print(f"[watcher] ERROR: {exc}", file=sys.stderr)
        return 2

    drifted = [name for name, c in result.columns.items() if c.drifted]
    print(f"[watcher] Status : {result.status.upper()}")
    print(f"[watcher] Drift  : {len(drifted)} of {len(result.columns)} columns ({result.drift_share:.0%})"
          + (f": {', '.join(drifted)}" if drifted else ""))
    for alert in result.alerts:
        print(f"[watcher] ALERT [{alert.severity}] {alert.name}: {alert.message}")
        if alert.owner or alert.action:
            print(f"[watcher]       owner: {alert.owner or '-'} | action: {alert.action or '-'}")
    for fmt, path in result.reports.items():
        print(f"[watcher] {fmt.upper():<6} : {path}")
    return 1 if result.status == "critical" else 0


if __name__ == "__main__":
    sys.exit(main())
