# AI/ML Quality Gate Project

This project was created with `aiml-quality init`.

## Quick start

```bash
python create_sample_data.py          # sample data (data/processed_data.parquet)
aiml-quality profile                  # data profile + suggested rules -> profiling/
pytest gatekeeper/tests -v            # quality gate -> reports/gatekeeper/latest_report.html
python train_sample_model.py          # (optional) sample model -> model tests activate
aiml-quality profile models/selected_model.pkl   # (optional) model card -> profiling/
```

After going live, the Watcher compares production data with the training data
(needs `pip install "aiml-quality-framework[watcher]"`):

```bash
python create_sample_data.py --live   # sample production batch (add --drift for a drifted one)
python -m watcher.run_monitoring      # drift report -> reports/watcher/latest_drift_report.html
```

## Adapting it to your project

1. Put your own data at `data/processed_data.parquet` (or change `dataset.path` in `configs/gatekeeper_rules.yaml`).
2. Run `aiml-quality profile`, review `profiling/*_suggested_rules.yaml`, and copy the rules you keep into `configs/gatekeeper_rules.yaml`; adjust the thresholds and add your business rules.
3. Save your trained model as `models/selected_model.pkl` (scikit-learn compatible: `predict` / `predict_proba`). For a regression or multiclass model, start from `configs/examples/`. After a release, copy the live model to `models/production_model.pkl`: later models must not be worse than it.
4. Run `pytest gatekeeper/tests -v` to get the decision: **GO / CONDITIONAL GO / NO-GO**. The exit code follows it (`0` / `10` / `1`), so CI can deploy, wait for an approval or stop.
5. For monitoring, point `configs/watcher_alerts.yaml` at your production data and run `python -m watcher.run_monitoring` on a schedule (exit code `1` = critical alert).

For Turkish reports, set `report.language: tr` in `configs/gatekeeper_rules.yaml`.

**New version of the framework?** `pip install -U aiml-quality-framework`, then `aiml-quality upgrade --dry-run`
and `aiml-quality upgrade`: files you changed and `configs/*.yaml` are kept.

| Folder | Purpose |
|---|---|
| `configs/` | All rules and thresholds (separate from code) |
| `shared/` | Data loading, YAML loading, decision engine |
| `gatekeeper/validators/` | GX, pandas and scikit-learn wrappers |
| `gatekeeper/tests/` | pytest tests that run the rules |
| `watcher/` | Post-production drift monitoring with Evidently |
| `reports/` | Generated decision reports |
| `profiling/` | Data profiles and model cards (`aiml-quality profile`, git-ignored) |
| `.aiml-quality.json` | Fingerprints used by `aiml-quality upgrade` (commit it) |

Full documentation: https://github.com/hzrylmz/aiml-quality-framework
