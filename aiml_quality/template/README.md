# AI/ML Quality Gate Project

This project was created with `aiml-quality init`.

## Quick start

```bash
python create_sample_data.py          # sample data (data/processed_data.parquet)
pytest gatekeeper/tests -v            # quality gate -> reports/gatekeeper/latest_report.html
python train_sample_model.py          # (optional) sample model -> model tests activate
python -m watcher.run_monitoring      # monitoring pipeline (placeholder)
```

## Adapting it to your project

1. Put your own data at `data/processed_data.parquet` (or change `dataset.path` in `configs/gatekeeper_rules.yaml`).
2. Adjust the column names and thresholds in `configs/gatekeeper_rules.yaml` to match your data.
3. Save your trained model as `models/selected_model.pkl` (scikit-learn compatible: `predict` / `predict_proba`).
4. Run `pytest gatekeeper/tests -v` to get the decision: **GO / CONDITIONAL GO / NO-GO**.

For Turkish reports, set `report.language: tr` in `configs/gatekeeper_rules.yaml`.

| Folder | Purpose |
|---|---|
| `configs/` | All rules and thresholds (separate from code) |
| `shared/` | Data loading, YAML loading, decision engine |
| `gatekeeper/validators/` | GX, pandas and scikit-learn wrappers |
| `gatekeeper/tests/` | pytest tests that run the rules |
| `watcher/` | Post-production drift monitoring (Evidently skeleton; `pip install evidently`) |
| `reports/` | Generated decision reports |

Full documentation: https://github.com/hzrylmz/aiml-quality-framework
