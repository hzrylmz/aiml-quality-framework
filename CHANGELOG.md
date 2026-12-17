# Changelog

## 0.2.0

- **HTML report:** a self-contained `latest_report.html` with the decision, summary tiles, "needs attention" list, run history and a filterable, searchable results table. Follows the viewer's light / dark theme and works offline.
- **Report settings** in `configs/gatekeeper_rules.yaml` → `report`:
  - `formats`: any of `json`, `html`, `md` (default `[json, html]`; Markdown is now optional)
  - `keep_last`: `0` (default) overwrites `latest_report.*` on every run; `N` also keeps the last N timestamped reports and shows them as a timeline in the HTML report
- Report files of formats removed from `formats` are cleaned up automatically.
- Readable stage names (Data quality, Business rules, Model gate) in reports.

**Upgrading from 0.1.0:** projects created with 0.1.0 keep writing JSON + Markdown with timestamped copies. To get the new behaviour, copy `shared/decision_engine.py`, `shared/html_report.py` and `gatekeeper/tests/conftest.py` from a fresh `aiml-quality init` into your project, and add `formats` / `keep_last` under `report` in your YAML.

## 0.1.0

- First release: `aiml-quality init`, Gatekeeper (Great Expectations, pandas business rules, scikit-learn model gate), GO / CONDITIONAL GO / NO-GO decision engine, English and Turkish reports, Watcher skeleton.
