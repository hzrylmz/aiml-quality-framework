# Changelog

## Unreleased

- An empty rule section (for example `business_rules: []`) now shows one skipped `no_rules` row, "No rules in the business_rules section of configs/gatekeeper_rules.yaml", instead of pytest's "got empty parameter set" row named NOTSET. The stage is still NOT RUN and the decision is unchanged.

## 0.7.0

- **Charts in the HTML report.** Clicking a result now opens a chart chosen by what the check measured, with the raw JSON kept under a collapsed "Raw details":
  - performance: each metric as a dot with its 95% interval, the threshold and the area that fails it;
  - segment and period performance: one row per group, the failing ones in red;
  - feature drift and leakage: one row per column, highest first;
  - production comparison: the change of each metric and segment with its interval and the allowed degradation;
  - business cost: the cost per row at every threshold, with the threshold in use, the cheapest one and the two trivial policies.
- **"Model at a glance" section** under the issues: a short summary computed from the results (the metric closest to its threshold, the weakest segment and period, the cost against the trivial policies, the largest drift, the change against production), the performance chart and the cost curve. Every sentence is a measured number; no text is generated.
- `business_cost` details include `cost_curve`: the cost per row at thresholds 0.01 .. 0.99.
- The report is still one self-contained file: the charts are inline SVG, it works offline, in dark mode and as a CI artifact.

**Upgrading from 0.6.x:** `pip install -U aiml-quality-framework`, then `aiml-quality upgrade` in your project (it updates `shared/html_report.py`, `shared/decision_engine.py` and `gatekeeper/validators/model_validator.py`).

## 0.6.2

- **Fix: `aiml-quality profile` stopped with "supplied range ... is not finite" when a numeric column had infinite values** (`inf` / `-inf`, typically a ratio divided by zero). The profile now reports them as a new alert (`infinite`: count and share) and computes the statistics and histogram from the finite values. The suggested range rule is built from the finite values, so it fails on the infinite ones until they are fixed at the source. Infinite values are no longer listed as allowed values. Found on a real project's data.

**Upgrading from 0.6.1:** `pip install -U aiml-quality-framework`. The fix is in the `aiml-quality profile` command itself, so `aiml-quality upgrade` has nothing to change in your project.

## 0.6.1

- **Fix: the HTML report showed the last stage's decision at the top instead of the overall decision.** The loop that draws the "Decision by stage" pills reused the variable that holds the overall decision, so the large decision label and the browser tab title showed the decision of the last stage: "NOT RUN" when the data failed and the model tests were skipped, or **"GO" when the data was CONDITIONAL GO and the model GO**. The colour, the sentence under it, the terminal, the JSON, the Markdown report and the exit code were always right. Found while preparing the user guide; covered by a new test.

**Upgrading from 0.6.0:** `pip install -U aiml-quality-framework`, then `aiml-quality upgrade` in your project (it updates `shared/html_report.py` and `shared/decision_engine.py`).

## 0.6.0

- **Split by time:** `model_gate.time_column` (default `null`, a random split as before). With a date column, the newest `test_size` share of the rows is the test set and every train row is older, as when the model is trained on the past and used on the future. `train_sample_model.py` and the Gatekeeper now share one split function (`split_data`), so they cannot drift apart.
- **Performance per period:** the new `period_performance` check applies a metric bound to every month, quarter or year of the test set (`period: M | Q | Y`, `min_period_size`), so a model that is fine on average but getting worse in the newest periods is caught. Included as a commented example in the default rules.
- **Champion-challenger by segment:** `production_comparison` takes `segments` (e.g. `[contract_type]`) and compares the new and the production model inside every segment of at least `min_segment_size` rows, so a better overall score cannot hide a segment that got worse. Segments are small and their intervals wide, so a segment fails only when it is clearly worse (even the optimistic end of its interval is beyond `max_relative_degradation`). On in the default rules.
- **Business cost and threshold:** the new `business_cost` check (binary) prices each outcome (`cost_false_positive`, `cost_false_negative`, optional `cost_true_positive` / `cost_true_negative`, a benefit as a negative cost) and checks the model at the production `threshold`: it must cost less than acting on no row and acting on every row, and at most `max_cost_per_row` if given. The report shows the cheapest threshold on the test set. In the default rules with example costs.
- **Evidence and decision by stage in every report:** JSON (`evidence`, `stages`), HTML and Markdown now record what the decision was made on: SHA-256 fingerprints of the rules, data, model, production model and train / test files, the git commit, branch and uncommitted changes, library versions and the command; and the decision of each stage on its own (`GO`, `CONDITIONAL GO`, `NO-GO` or `NOT RUN`). New template file `shared/evidence.py` (added by `aiml-quality upgrade`).
- **Watcher alert owner and action:** each alert can name an `owner` and an `action` (optional text). They are printed under the alert and written to `latest_alerts.json`. The sample `watcher_alerts.yaml` fills them in.
- **Fixes from a second independent QA review of this release:**
  - Every number in a model check's `params` must be finite: a `.nan` threshold, cost or limit is an error (a NaN minimum used to pass a model with accuracy 0).
  - `leakage` raises when the train target has one class or no column can be measured, instead of passing with AUC NaN.
  - `business_cost` rejects NaN probabilities, and its cheapest threshold is exact (every distinct probability is tried) instead of a 0.01 grid.
  - A metric on probabilities with a model that has no `predict_proba()` is an error in `segment_performance`, `period_performance` and `production_comparison`, not a skipped group.
  - `period_performance` raises when test rows have no valid date, instead of leaving them out.
  - `production_comparison` with `split: train` groups segments by the train rows (it used the test rows' segments).
  - `train_sample_model.py` trains on `train_path` when train / test files are given (it split the dataset and could train on the test rows). The Gatekeeper and the trainer share `load_splits()`.
  - The evidence is fingerprinted when the run starts; a data, model or rules file that changes during the run is a NO-GO error (`files_unchanged_during_run`). A part of the evidence that cannot be collected no longer drops the rest and is shown in every report format.
  - `train_test_overlap` keeps large integer IDs exact when one file has them as whole-number floats.
  - `test_size` must be between 0 and 1.
  - Watcher: wrong types in a valid YAML file (e.g. `reference_data: bad`, `alerts: {name: bad}`) exit with `2` and a clear message.
  - New built-in business rule `valid_dates`: present values must be dates. `no_future_dates` does not check that.
- **Fixes from a third QA round (verification of the above):**
  - A data, model or rules file that cannot be read when the run ends counts as changed (NO-GO): a model rewritten and made unreadable mid-run used to keep GO. Each file is fingerprinted on its own, so one unreadable file no longer drops the fingerprints of the others.
  - Dates are read value by value (`shared/dates.py`): a column with different valid formats is no longer partly invalid in `valid_dates`, `no_future_dates`, `freshness`, `time_column` and `period_performance`.
  - `business_cost` suggests a threshold strictly between 0 and 1 that gives exactly the reported lowest cost when used as `threshold` (it could suggest 1, which the check rejects, or a rounded value with a different cost).

**Upgrading from 0.5.0:** `pip install -U aiml-quality-framework`, then in your project `aiml-quality upgrade --dry-run` and `aiml-quality upgrade`. The fixes and two new framework files (`shared/evidence.py`, `shared/dates.py`) come with it; `configs/*.yaml` is never changed. To use the new checks, add them to your config by hand (see `docs/configuration.md` or a fresh `aiml-quality init`): `time_column` and `period_performance`, `segments` under `production_comparison`, `business_cost`, `valid_dates`, and `owner` / `action` on Watcher alerts.

Behaviour changes to check:
- A `.nan` / `.inf` anywhere in a model check's `params`, a `test_size` outside (0, 1), or a model without `predict_proba()` used with a probability metric is now an error (NO-GO) instead of passing or being skipped.
- `train_sample_model.py` trains on `train_path` when train and test files are given; retrain if you used it that way.
- Every report has `stages` and `evidence`; a data, model or rules file that changes or cannot be read during the run makes the decision NO-GO.

## 0.5.0

- **Exit code follows the decision:** `pytest gatekeeper/tests` now exits with `0` = GO, `1` = NO-GO and `10` = CONDITIONAL GO (it used to be `1` for both failures), so a pipeline can deploy, stop or wait for an approval without reading the report. pytest's own error codes (`2`–`5`) are unchanged. CI steps still fail on CONDITIONAL GO; allow it with `pytest gatekeeper/tests || [ $? -eq 10 ]`.
- **Train / test contamination:** the new `train_test_overlap` model check fails when test rows also appear in the train set, matched on `id_columns` (the same customer on both sides) or on whole rows. It uses the data before `drop_columns`. Added to the default rules and the regression / multiclass examples by `customer_id`, as `NO-GO`.
- **Freshness:** the new built-in business rule `freshness` fails when the newest date in a column is older than `max_age_days` (a stale extract). Added to the default rules for `last_activity_date` (30 days, `CONDITIONAL GO`).
- **Confidence intervals:** `performance` and `production_comparison` take an optional `confidence` (e.g. `0.95`). The test rows are resampled (bootstrap, `n_bootstrap`, default 1000, seeded with `random_state`) and the threshold applies to the pessimistic end of the interval: the lower end for `min`, the upper end for `max`. `production_comparison` scores both models on the same resamples (paired bootstrap, a non-inferiority test). The report shows the intervals. On in the default rules and the regression / multiclass examples.
- **Fail-safe fixes** (from an independent QA review):
  - A check that could not run is now an error and `NO-GO`, whatever its severity: an exception inside a check, a failing teardown (it used to be ignored and could give GO), a test file that cannot be collected with `--continue-on-collection-errors` (it used to exit with `0`).
  - The exit code only follows the decision when the report accounts for every failure pytest counted; otherwise pytest's own code is kept.
  - A partial run that adds an extra test file next to a subset of the gate can no longer be written as a full run.
  - Metrics that cannot be computed (NaN, e.g. `roc_auc` with one class) raise instead of passing every threshold; bootstrap intervals use only the resamples a metric can be computed on. The JSON report writes `null` instead of `NaN`.
  - `segment_performance` measures every segment large enough (it used to skip regression segments with a constant target) and is `SKIPPED` when no segment can be measured instead of passing with "All 0 segments". The metric is validated first.
  - `feature_drift` / `label_drift` fail on a column with no values in train or test instead of reporting PSI 0.
  - `performance`, `train_test_gap` and `production_comparison` reject an empty threshold or metric list.
  - `train_test_overlap` matches the same numeric ID read as int in one file and float in the other.
  - `no_future_dates` allows any time today, as documented (it compared with the current time).
  - Watcher: a missing `reference_data` / `current_data` path or invalid YAML exits with `2` (could not run) instead of `1` (critical drift).
  - The sample's inline example test is skipped when your data does not have its columns, so a new dataset needs only YAML.

**Upgrading from 0.4.0:** `pip install -U aiml-quality-framework`, then in your project `aiml-quality upgrade --dry-run` and `aiml-quality upgrade`. The fixes come with the framework files. `configs/*.yaml` is never changed, so to use the new checks add them by hand (see `docs/configuration.md` or a fresh `aiml-quality init`): `train_test_overlap` under `model_gate.checks`, `freshness` under `business_rules`, `confidence: 0.95` under the `performance` and `production_comparison` params.

Behaviour changes to check in your pipeline:
- CONDITIONAL GO now exits with `10` instead of `1`. A CI step still fails on it; allow it with `pytest gatekeeper/tests || [ $? -eq 10 ]` if you want to continue.
- A check that crashes (e.g. a misspelt column) is now `NO-GO` even when its rule is `CONDITIONAL GO`, and a metric that cannot be computed no longer passes. A gate that used to give GO or CONDITIONAL GO can now give NO-GO: that is the point, read the reason in the report.

## 0.4.0

- **Data profiling:** `aiml-quality profile <file.parquet|csv>` writes a self-contained HTML profile and suggested Gatekeeper rules to `profiling/`. The report uses the decision report's look: summary tiles, column types, alerts (duplicate IDs, missing values, rare categories, future dates, …), missing values, and a card per column with statistics and a chart (histograms with the median, frequency bars, duplicated IDs), with hover details, a table view, light / dark themes and English / Turkish text. No new dependency: pandas and numpy only.
- **Suggested rules** (`<name>_suggested_rules.yaml`): schema, row count, missing values, uniqueness, allowed values, ranges and future dates, each with the reason it was suggested. They are never applied automatically. Tested to give GO on the data they come from and to catch the sample data's injected errors.
- Without a path, inside a project, it profiles `dataset.path` of `configs/gatekeeper_rules.yaml`.
- Options: `--output-dir`, `--language en|tr` (default: the project's `report.language`), `--no-rules`, `--no-sample` (leaves the first 10 rows out, for personal data).
- Generated projects git-ignore `profiling/`.
- **Model card:** `aiml-quality profile models/selected_model.pkl` (or `.joblib`) writes `profiling/<name>_model_card.html`: model type, task, expected columns, pipeline with the parameters set, classes, built-in feature importance, a scikit-learn version check, a SHA-256 fingerprint and suggested `model_gate` settings.
- **Comparison with the production model:** the new `production_comparison` check scores the new model and `models/production_model.pkl` on the same test data and fails when a metric is more than `max_relative_degradation` worse. Included in the default rules; `SKIPPED` until a production model exists.
- Checks that do not apply are now `SKIPPED` with their reason instead of passing: `calibration` and `leakage` on non-binary models, `production_comparison` without a production model. Custom checks can raise `NotApplicable` for the same.
- **`aiml-quality upgrade`:** updates a generated project to the installed version. Framework files you never changed are replaced, files you changed are kept with the new version saved as `<file>.new` (`--force`: replaced, yours saved as `<file>.old`), `configs/*.yaml` is never touched, new files are added; `--dry-run` shows the plan. `init` now writes `.aiml-quality.json` with the fingerprints this needs.
- GitHub Actions moved to their Node.js 24 versions.

**Upgrading from 0.3.0:** `pip install -U aiml-quality-framework`, then in your project `aiml-quality upgrade --dry-run`. Projects from before 0.4.0 have no `.aiml-quality.json`, so changed files are listed as kept: merge the `.new` files, or run `aiml-quality upgrade --force` and compare with the `.old` files. Your `configs/*.yaml` keeps working as it is.

## 0.3.0

- **Model tests wait for the data:** if `data_quality` or `business_rules` has a `NO-GO` failure, the model tests are `SKIPPED` with the failing rule names as the reason. `CONDITIONAL GO` violations do not block them, and the decision is unchanged. Controlled by `model_gate.require_data_go` (default `true`).
- **Partial runs:** a run with `-k`, `-m`, `--deselect`, a single file or test, or one stopped early by `-x` is flagged as `PARTIAL RUN` in the terminal and in every report (`partial_run` / `partial_reasons` in JSON) and is written to `partial_report.*`, so it never overwrites `latest_report.*` or the run history. A full run removes stale `partial_report.*` files.
- **Unique rule names:** a missing or duplicate `name` across `data_quality`, `business_rules` and `model_gate.checks` now stops the run with a clear error instead of pytest silently renaming the test ids.
- The YAML-driven tests share a `check_result` fixture instead of repeating `record_property` + `assert`.
- **Regression and multiclass examples:** `configs/examples/regression.yaml` and `multiclass.yaml` hold ready `model_gate` blocks; `train_sample_model.py` now follows `task_type` and trains a regressor or a multiclass classifier. The sample data has learnable `monthly_charges` and `contract_type` columns for them.
- **Multiclass fixes:** `precision`, `recall` and `f1` are macro-averaged (they used to fail), `roc_auc` / `log_loss` use the model's class order. A metric that does not fit `task_type` is rejected with a clear message.
- `segment_performance` accepts `max_value` for lower-is-better metrics such as `mae`.
- **Calibration check and chart:** the new `calibration` check type measures the Expected Calibration Error of a binary model (`max_ece`, `bins`); the default rules include it as `calibration_curve` (CONDITIONAL GO). The HTML report draws a calibration chart for it, with hover details, the bins as a table, and light / dark themes. No new dependency.
- **Watcher (Evidently AI):** `python -m watcher.run_monitoring` compares production data with the reference data, writes Evidently's HTML drift report and `latest_alerts.json` to `reports/watcher/`, and evaluates `dataset_drift` / `column_drift` alerts from `configs/watcher_alerts.yaml` (`critical` / `warning`, optional per-column `method` and `threshold`). Exit code `1` on a critical alert, `2` if it cannot run. Evidently telemetry is switched off.
- `create_sample_data.py --live` writes a production batch to `data/live/current_batch.parquet`; `--live --drift` writes a drifted one.
- The `watcher` extra now also installs `pandas<3`: Evidently 0.7 does not work with pandas 3 yet.
- The README of generated projects now describes the Watcher and the regression / multiclass examples.

**Upgrading from 0.2.0:** copy `gatekeeper/rules.py`, `gatekeeper/tests/` (`conftest.py` and the three test files), `shared/decision_engine.py` and `shared/html_report.py` from a fresh `aiml-quality init` into your project. `require_data_go` defaults to `true` even if it is missing from your YAML.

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
