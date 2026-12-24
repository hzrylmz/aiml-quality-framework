# Configuration reference

All Gatekeeper behaviour is driven by `configs/gatekeeper_rules.yaml`. This page explains every section.

← [Back to README](../README.md)

- [Project, dataset and report](#project-dataset-and-report)
- [Severity](#severity)
- [Data quality rules (Great Expectations)](#data-quality-rules-great-expectations)
- [Business rules (pandas)](#business-rules-pandas)
- [Model gate (scikit-learn)](#model-gate-scikit-learn)
- [Running in CI](#running-in-ci)

---

## Project, dataset and report

```yaml
project:
  name: churn-model                 # shown in reports

dataset:
  path: data/processed_data.parquet # relative to the project root

report:
  output_dir: reports/gatekeeper
  language: en                      # en | tr
  formats: [json, html]             # any of: json, html, md
  keep_last: 0                      # 0 = overwrite latest_report.* on every run
```

**Formats**

| Format | File | For |
|---|---|---|
| `html` | `latest_report.html` | People: a self-contained page with the decision, summary, issues and filterable results |
| `json` | `latest_report.json` | Machines: CI reads the `decision` field from here |
| `md` | `latest_report.md` | Optional: paste into a PR comment or a GitHub Actions job summary |

**Retention.** With `keep_last: 0` (default) every run overwrites `latest_report.*`, so the folder only ever holds one report per format. With `keep_last: N`, a timestamped copy (`gatekeeper_report_<timestamp>.<fmt>`) is also kept for the last N runs and older ones are deleted; the HTML report then shows those runs as a "Recent runs" timeline. Files of formats you remove from `formats` are deleted on the next run.

**Partial runs.** When only part of the gate runs (`-k`, `-m` or `--deselect` leave tests out, a single file or test is selected, or `-x` stops the run early), the decision is flagged as `PARTIAL RUN` in the terminal and in every report, and the reports are written to `partial_report.*` instead. `latest_report.*`, the timestamped copies and the run history are left untouched, so a quick `pytest -k age_range` can never publish a misleading GO. The next full run deletes `partial_report.*`. In JSON, `partial_run` (true / false) and `partial_reasons` tell you which kind of run it was.

**Decision by stage.** Next to the overall decision, every report gives the decision of each stage on its own: `data_quality`, `business_rules`, `model_gate` (and `other` for plain pytest tests), each `GO`, `CONDITIONAL GO`, `NO-GO` or `NOT RUN` when all its tests were skipped. In JSON: `stages`. A reviewer sees at a glance whether the data or the model held the release back.

**Evidence.** Every report records what the decision was made on, so it can be traced back later (in JSON: `evidence`; in HTML and Markdown: an Evidence section at the end):

| Item | What is recorded |
|---|---|
| Rules, data, model, production model, train / test files | Path, SHA-256 fingerprint and size; "not found" when missing. The same fingerprint means the same bytes |
| Code | Git commit and branch, and whether there were uncommitted changes (nothing outside a git repository) |
| Versions | Python, the project template version (`.aiml-quality.json`), pandas, numpy, scikit-learn, Great Expectations, pytest |
| Command | The pytest command that produced the report |

Fingerprinting reads each file once; collecting the evidence can never fail the run. Keep the reports (CI artifacts, or `keep_last`) to keep the trail.

`report.language` controls the HTML / Markdown reports and the terminal summary. The JSON `decision` field is always one of `GO`, `CONDITIONAL GO` or `NO-GO`, regardless of language; `decision_label` contains the translated label.

## Severity

Every rule has a `severity`:

| Value | If the rule fails |
|---|---|
| `NO-GO` | Going live is **blocked** |
| `CONDITIONAL GO` | The violation is reported; can go live with approval |

The Turkish spelling `KOŞULLU GO` is accepted as well. A rule without a severity defaults to `NO-GO`.

**A check that could not run is `NO-GO`, whatever its severity.** That covers an exception inside a check (a misspelt column, an empty threshold list), a failing fixture in setup or teardown, and a test file that cannot be collected. The report lists it as an error with the reason. A check never passes on a value it could not measure: a metric that cannot be computed (e.g. `roc_auc` with one class in the test set) is an error, and a check with nothing to measure (no production model, no segment large enough) is `SKIPPED` with its reason.

## Rule names

Every rule needs a `name`, and names must be unique across `data_quality`, `business_rules` and `model_gate.checks`: the name is the test id (`pytest -k <name>`) and the key in reports. A missing or duplicate name stops the run with an error that lists the offending names and sections.

## Data quality rules (Great Expectations)

Write the name of any [GX expectation](https://greatexpectations.io/expectations/) in snake_case. `kwargs` is passed to the expectation class unchanged.

```yaml
data_quality:
  - name: customer_id_unique
    expectation: expect_column_values_to_be_unique
    kwargs: { column: customer_id }
    severity: NO-GO

  - name: income_mostly_present
    expectation: expect_column_values_to_not_be_null
    kwargs: { column: income, mostly: 0.95 }   # tolerate up to 5% missing
    severity: CONDITIONAL GO

  - name: email_format
    expectation: expect_column_values_to_match_regex
    kwargs: { column: email, regex: "^[^@]+@[^@]+\\.[^@]+$" }
    severity: CONDITIONAL GO
```

The rules run in an ephemeral GX context, so no `great_expectations/` folder is needed.

## Business rules (pandas)

### Expression rules (YAML only)

`rule` is a [`DataFrame.eval`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.eval.html) expression that must be `True` for every row.

```yaml
business_rules:
  - name: discount_not_above_price
    type: expression
    when: "discount > 0"              # optional: only check these rows
    rule: "discount <= price"
    max_violation_ratio: 0.0          # share of violating rows tolerated
    severity: NO-GO
```

### Custom Python rules

Register a function in `gatekeeper/validators/business_validator.py`:

```python
@BusinessValidator.register("monotonic_dates")
def monotonic_dates(df, column):
    return df[column].diff().dt.days.fillna(0) >= 0   # row-wise True/False
```

Then reference it from YAML:

```yaml
  - name: order_dates_monotonic
    type: custom
    function: monotonic_dates
    params: { column: order_date }
    severity: CONDITIONAL GO
```

A custom rule can return either:

- a boolean `pd.Series`, where rows that are `False` count as violations (and `max_violation_ratio` applies), or
- a `(bool, message)` tuple for a table-level pass/fail decision.

Built-in custom rules:

| `function` | What it checks | `params` |
|---|---|---|
| `no_future_dates` | No date after today in the given columns (row level); any time today is fine. Values that are not dates are not checked here: use `valid_dates` for that | `columns: [...]` |
| `valid_dates` | Every value that is present is a date: `not-a-date` or `2026-13-45` is a violation (row level). Missing values are left to a not-null rule. Each value is read on its own, so different valid formats in one column (`2026-01-01`, `2026-01-02T12:30:00Z`) are all dates; every date rule and check reads dates this way | `columns: [...]` |
| `min_class_ratio` | Every class of the target is at least `min_ratio` of the rows. Only classes present in the data are counted: a class that is missing entirely is caught by `expect_column_distinct_values_to_equal_set` | `column`, `min_ratio` |
| `freshness` | The newest date in a column is at most `max_age_days` old: catches a stale extract, such as a stuck ETL job or an old file delivered as new. Counted in calendar days from the day the gate runs, so a rerun on the same data months later fails | `column`, `max_age_days` |

```yaml
  - name: data_is_fresh
    type: custom
    function: freshness
    params: { column: last_activity_date, max_age_days: 30 }
    severity: CONDITIONAL GO
```

For a one-off rule, you can also write a plain pytest test with `@pytest.mark.severity("CONDITIONAL GO")`; see `test_02_business_rules.py`. Its example test belongs to the sample data and is skipped when your data does not have its columns; delete it once you have your own rules.

## Model gate (scikit-learn)

Save a trained, scikit-learn compatible model as `models/selected_model.pkl`. It needs `predict`, plus `predict_proba` for probability metrics. A `Pipeline` that includes categorical encoding is recommended; `train_sample_model.py` is an example.

```python
import pickle
with open("models/selected_model.pkl", "wb") as f:
    pickle.dump(model, f)
```

Until that file exists, every model test is `SKIPPED` and the decision is not affected.

The model tests are also `SKIPPED` when `data_quality` or `business_rules` already has a `NO-GO` failure: metrics computed on data that failed the gate are not meaningful. The skip reason (with the failing rule names) is listed as a note in the report, and the decision is still NO-GO because of the data failures. `CONDITIONAL GO` violations do not block the model tests. Set `require_data_go: false` to always run them. This relies on pytest running the test files in order, so do not combine it with plugins that shuffle or distribute tests (e.g. `pytest-randomly`, `pytest-xdist`).

> ⚠️ Loading pickle files can execute code. Only use models from a source you trust.

### Settings

```yaml
model_gate:
  model_path: models/selected_model.pkl
  require_data_go: true             # skip model tests if data has NO-GO failures
  label: churn
  task_type: binary                 # binary | multiclass | regression
  cat_features: [contract_type]
  drop_columns: [customer_id, signup_date, last_activity_date]
  train_path: null                  # optional separate files...
  test_path: null
  test_size: 0.3                    # ...otherwise the dataset is split
  random_state: 42
  time_column: null                 # null = random split; a date column = split by time
```

### Check types

| `type` | What it checks | Parameters |
|---|---|---|
| `performance` | Metric thresholds on the test set; with `confidence`, on the pessimistic end of the bootstrap interval | `min: {metric: value}`, `max: {metric: value}`, `split`, `confidence`, `n_bootstrap` (default 1000) |
| `train_test_gap` | Overfitting: relative degradation from train to test | `metrics: [...]`, `max_relative_degradation` |
| `feature_drift` | Feature distribution shift between train and test (PSI). A column with no values in train or test fails: there is nothing to compare | `max_psi`, `columns`, `bins` |
| `label_drift` | Target distribution shift (PSI) | `max_psi` |
| `period_performance` | Performance bound in every time period of the test set: a model that is fine on average can be getting worse in the newest months. Periods that are too small or where the metric cannot be computed are listed as not measured; a test row without a valid date in the column is an error, so no row drops out silently | `metric`, `min_value` and / or `max_value`, `period` (`M` month, default; `Q` quarter; `Y` year), `column` (default `time_column`), `min_period_size` (default 30) |
| `segment_performance` | Performance bound in every categorical segment. Segments smaller than `min_segment_size` or where the metric cannot be computed (e.g. `roc_auc` with one class) are listed as not measured; `SKIPPED` if no segment can be measured | `metric`, `min_value` and / or `max_value`, `columns`, `min_segment_size` |
| `leakage` | A single column that predicts the target suspiciously well (binary only) | `max_single_feature_auc` |
| `production_comparison` | The new model is not worse than the production model on the same test data. Skipped until the production model file exists | `metrics`, `max_relative_degradation` (default 0), `production_model_path` (default `models/production_model.pkl`), `split`, `confidence`, `n_bootstrap`, `segments`, `min_segment_size` (default 30) |
| `train_test_overlap` | Test rows that also appear in the train set (contamination), which make the test scores look better than they are. Matched on `id_columns` (the same customer on both sides), or on every column when left out (duplicated records). Uses the data before `drop_columns`, so ID columns the model does not see can be used | `id_columns`, `max_overlap_ratio` (default 0) |
| `business_cost` | What the model's decisions cost at the production `threshold` (binary only). Fails when the model costs as much as acting on no row or on every row, or more than `max_cost_per_row`. Reports the cheapest threshold; the HTML report draws the cost at every threshold | `cost_false_positive`, `cost_false_negative`, `cost_true_positive` / `cost_true_negative` (default 0; a benefit is negative), `threshold` (default 0.5), `max_cost_per_row`, `split` |
| `calibration` | Predicted probabilities match observed rates: Expected Calibration Error over equal-width probability bins (binary only). The HTML report draws it as a calibration chart with the bins as a table. | `max_ece`, `bins` (default 10), `split` |

**Metrics by `task_type`:**

| `task_type` | Metrics |
|---|---|
| `binary` | `accuracy`, `balanced_accuracy`, `precision`, `recall`, `f1`, `f1_macro`, `roc_auc`, `log_loss`, `brier` |
| `multiclass` | the same except `brier`; `precision` / `recall` / `f1` are macro-averaged and `roc_auc` is one-vs-rest |
| `regression` | `r2` (higher is better), `mae`, `rmse`, `mape` (lower is better) |

A metric that does not fit the task type (e.g. `roc_auc` for regression) stops the check with an error that lists the valid ones. Use `min` for higher-is-better metrics and `max` for lower-is-better ones; in `segment_performance` that is `min_value` / `max_value`.

**PSI guide:** below 0.1 is stable, 0.1–0.2 is a moderate shift, above 0.2 is a significant shift.

```yaml
  checks:
    - name: test_performance_threshold
      type: performance
      params:
        min: { accuracy: 0.75, roc_auc: 0.80 }
      severity: NO-GO

    - name: overfitting_gap
      type: train_test_gap
      params: { metrics: [roc_auc], max_relative_degradation: 0.15 }
      severity: CONDITIONAL GO
```

### Business cost and the threshold

Accuracy and AUC treat every error the same; the business does not. For churn, a false positive is a retention offer to a customer who would have stayed (cheap), a false negative is a customer lost without an offer (expensive). `business_cost` prices each outcome and checks the model at the threshold it will use in production:

```yaml
    - name: cost_of_errors
      type: business_cost
      params:
        cost_false_positive: 10
        cost_false_negative: 30
        threshold: 0.3            # probability >= 0.3 -> act (e.g. send an offer)
      severity: CONDITIONAL GO
```

- The model must cost less per row than both trivial policies: acting on no row and acting on every row. A model that does not beat them adds nothing, however good its AUC.
- `max_cost_per_row` adds a budget. A benefit is a negative cost: `cost_true_positive: -50` for a customer kept.
- The report gives the cost per row and in total, the counts of each outcome, both policies, and the threshold with the lowest cost on the test set. Use that to choose `threshold`; it is computed on the test set, so treat it as a guide rather than a tuned value.

On the sample data with a false negative at 100 and a false positive at 10, the default threshold of 0.5 costs 23.22 per row, more than sending an offer to every customer (7.65): the check fails and reports that a threshold of 0.061 would cost 6.58. With the default costs (10 / 30) and threshold 0.3 it costs 4.90, against 7.05 and 7.65 for the two policies; the cheapest threshold is 0.2759 (4.43). The cheapest threshold is exact: every distinct probability of the test set is tried, and the suggested value is a short number between 0 and 1 that gives exactly that cost when you set it as `threshold`.

### Splitting by time

By default the dataset is split at random. A model is used differently: trained on the past and run on the future. Set `time_column` and the newest `test_size` share of the rows becomes the test set, every train row older than every test row (rows on the cutoff date all go to the test set, so the test share can come out above `test_size` when many rows share a date). `test_size` must be between 0 and 1. `train_sample_model.py` uses the same split, so retrain after changing it. When `train_path` and `test_path` are both given, those files are the train and test sets and `time_column` does not split anything; the sample trainer fits on the train file too.

```yaml
model_gate:
  time_column: signup_date
  checks:
    - name: performance_by_month
      type: period_performance
      params: { metric: roc_auc, min_value: 0.60, period: M }
      severity: CONDITIONAL GO
```

A random split can hide what changes over time. On the sample data, a random split gives GO (roc_auc 0.726), while a split by `signup_date` gives NO-GO with five failed checks: the newest customers have a short tenure the model never saw in training (`tenure_months` PSI 6.4), roc_auc drops to 0.69 (its lower bound under 0.65), the overfitting gap grows to 16%, calibration slips just over its limit (ECE 0.052) and the `monthly` segment falls to roc_auc 0.54. That is the gate doing its job: the sample data was not built to stay stable over time.

The time column needs a valid date in every row; it is usually in `drop_columns` too, as the model should not use it. `period_performance` groups the test set by month (`M`), quarter (`Q`) or year (`Y`) and lists the periods in time order. Without `time_column` it can still group by any date column (`column: last_activity_date`), but with a random split every period mixes past and future rows.

### Confidence intervals

A score from one test set is an estimate: with 300 test rows, an AUC of 0.70 could just as well be 0.66 or 0.74. A threshold checked on the score alone can let a model through on a lucky split. Add `confidence` to `performance` or `production_comparison` and the check resamples the test rows with replacement (bootstrap, `n_bootstrap` times, seeded with `model_gate.random_state` so runs are repeatable) and applies the threshold to the pessimistic end of the interval:

```yaml
    - name: test_performance_threshold
      type: performance
      params:
        min: { accuracy: 0.60, roc_auc: 0.65 }   # the lower end of the interval must clear these
        confidence: 0.95
      severity: NO-GO
```

- A `min` limit applies to the lower end of the interval, a `max` limit to the upper end. The report shows each score with its interval, e.g. `roc_auc=0.726 (95% CI 0.680–0.770)`.
- In `production_comparison` both models are scored on the same resampled rows (paired bootstrap), which cancels out most of the noise of the test set. The new model passes when the pessimistic end of the relative change stays within `max_relative_degradation` (a non-inferiority test): `roc_auc: new 0.7260 vs production 0.7174 (+1.2%, 95% CI -0.1% to +2.5%)`.
- A wide interval means the test set is too small to tell: add test data rather than lowering the threshold. Leave `confidence` out to compare the plain score, as before.
- Each check with `confidence` takes about a second on a few thousand test rows.

### Train / test contamination

If the same customer (or the same record) is in both the train and the test set, the model has already seen part of the test: the scores look better than they will be in production, and every performance check passes. The default rules check this first:

```yaml
    - name: no_train_test_overlap
      type: train_test_overlap
      params: { id_columns: [customer_id], max_overlap_ratio: 0.0 }
      severity: NO-GO
```

It happens most when train and test come from separate files (`train_path` / `test_path`), or when the data has several rows per customer and the random split puts the same customer on both sides. In that case split by customer before training and give the two files. If several rows per customer are expected and acceptable (e.g. a time-based split where the same customers return), relax `max_overlap_ratio` or match on whole rows by leaving `id_columns` out.

### Comparing with the production model

A model can clear every fixed threshold and still be worse than the one already live. `production_comparison` scores both on the same test data:

```yaml
    - name: not_worse_than_production
      type: production_comparison
      params:
        production_model_path: models/production_model.pkl
        metrics: [roc_auc, accuracy]
        max_relative_degradation: 0.02     # at most 2% worse than production
      severity: NO-GO
```

Until `models/production_model.pkl` exists (the first release) the check is `SKIPPED` with that reason. After each release, copy the model that went live there: `cp models/selected_model.pkl models/production_model.pkl`. The report shows each metric for both models and the relative change.


**By segment.** A new model can be better overall and still worse for one group of customers: the overall score averages it away. Add `segments` and every segment of at least `min_segment_size` rows is compared too:

```yaml
      params:
        metrics: [roc_auc, accuracy]
        max_relative_degradation: 0.02
        confidence: 0.95
        segments: [contract_type]
```

Segments have fewer rows, so their intervals are wide (±5 to ±30% on the sample data). Holding each segment to the overall rule would fail almost every model, so a segment fails only when it is **clearly worse**: even the optimistic end of its interval (with `confidence`), or its score (without), is more than `max_relative_degradation` below production. The report lists every segment with both scores, the change and its interval; segments that are too small, or where the metric cannot be computed, are listed as not measured. Use `confidence` with `segments`: without it, a small segment's score alone decides.
### Regression and multiclass models

`configs/examples/` has a ready `model_gate` block for each, built on the same sample data:

| File | Predicts | Checks |
|---|---|---|
| `regression.yaml` | `monthly_charges` | `r2` / `mae` thresholds, error budget (`rmse`, `mape`), overfitting gap, drift, `mae` per contract type |
| `multiclass.yaml` | `contract_type` | `accuracy` / `roc_auc` thresholds, minority classes (`balanced_accuracy`, `f1_macro`), overfitting gap, drift |

To try one, replace the `model_gate` section of `configs/gatekeeper_rules.yaml` with the example block and run `python train_sample_model.py && pytest gatekeeper/tests`. The sample training script follows `task_type`, `label`, `cat_features` and `drop_columns`, so it trains a regressor or a multiclass classifier as needed. Note how the examples drop columns that would leak the target (`total_charges` is price × tenure, `churn` is an outcome of the price and the contract).

### Adding a check type

Write a function in `model_validator.py`, register it, and return `(success, message, details)`. Raise `NotApplicable("reason")` when the check cannot run in this situation: the test is then `SKIPPED` with that reason instead of passing.

```python
@ModelValidator.register("min_positive_rate")
def _min_positive_rate(v, min_rate: float):
    rate = float(v.predictions("test")["pred"].mean())
    return rate >= min_rate, f"positive rate={rate:.3f}", {"rate": rate}
```

## Data profiling

```bash
aiml-quality profile [data/processed_data.parquet] [--output-dir profiling] [--language en|tr] [--no-rules] [--no-sample]
```

Profiles one `.parquet` or `.csv` file. Without a path, inside a project, it profiles `dataset.path` of `configs/gatekeeper_rules.yaml`. It writes two files to `profiling/` (git-ignored in generated projects):

- **`<name>_profile.html`**: a self-contained report in the style of the decision report. Summary tiles, column types, alerts, missing values, and a card per column with its statistics and a chart: a histogram with the median for numbers and dates, frequency bars for categories, the duplicated values for an identifier. Every chart has hover details and a table view. The report language follows `report.language` in `configs/gatekeeper_rules.yaml` when run inside a project, else English.
- **`<name>_suggested_rules.yaml`**: Gatekeeper rules in the format of `gatekeeper_rules.yaml`, each with a comment saying why it was suggested.

| Alert | When |
|---|---|
| Duplicate IDs | almost every value is unique (98% or more), but some repeat |
| Missing | 5% or more of a column is missing |
| Rare values | a category is seen in fewer than 2% of the rows (often a typo or an invalid code) |
| Future dates | a date column has dates after today |
| Constant, high cardinality, skewed, zeros, outliers | the usual distribution checks |
| Duplicates | identical rows |

| Suggested rule | When |
|---|---|
| `row_count_min` | always: about half of today's rows |
| `schema_required_columns` | always: today's columns must be present, extra columns are allowed |
| `<col>_not_null` | no missing values today (`NO-GO` for identifiers) |
| `<col>_mostly_present` | up to 20% missing today; `mostly` is set a little below today's share |
| `<col>_unique` | identifiers (`NO-GO`); a note when today's data already has duplicates |
| `<col>_allowed_values` | categories (up to 20) and small integer codes such as a 0/1 target; rare values get a note |
| `<col>_range` | numbers: today's range widened by 10% and rounded (never below 0 for non-negative columns) |
| `no_future_dates` (business rule) | date columns with no future dates today |

**Review before use.** The rules describe the data as it is today, including any errors it already has: a wrong value today becomes an allowed value. They are never applied automatically. Most are suggested as `CONDITIONAL GO`; schema, row count, identifiers and binary codes as `NO-GO`. Business rules (relations between columns, domain limits) cannot be read from data.

### Model card

`aiml-quality profile models/selected_model.pkl` (also `.pickle`, `.joblib`) writes `profiling/<name>_model_card.html`:

- the model type and task (binary, multiclass or regression), its expected input columns and classes;
- the pipeline steps, each with only the parameters that differ from the defaults;
- what the model relies on: its built-in `feature_importances_`, or its absolute `coef_` normalised to sum to 1 (a quick view, not a causal explanation);
- a warning when the scikit-learn version it was trained with differs from the installed one, or when it was trained without column names;
- the file's SHA-256 fingerprint, and suggested `model_gate` settings (`task_type`, `cat_features`).

The model is loaded with pickle, which can execute code: only inspect models you trust.

**Privacy.** The report contains the first 10 rows (`--no-sample` leaves them out) and, in its charts, category values. Treat it like the data itself.

## Watcher (drift monitoring)

`configs/watcher_alerts.yaml` drives the Watcher. It needs the watcher extra (`pip install "aiml-quality-framework[watcher]"`, which installs Evidently and `pandas<3`, because Evidently 0.7 does not support pandas 3 yet).

```yaml
reference_data:
  path: data/processed_data.parquet       # the data the model was trained on
current_data:
  path: data/live/current_batch.parquet   # the latest production data
ignore_columns: [customer_id, signup_date, last_activity_date]
report:
  output_dir: reports/watcher

alerts:
  - name: dataset_drift
    type: dataset_drift
    max_drift_share: 0.3                  # more than 30% of the columns drifted
    severity: critical
    owner: ML team                        # optional: who responds
    action: Compare the drift report with the last release; retrain or roll back within 2 days
  - name: target_drift
    type: column_drift
    column: churn
    severity: critical
  - name: monthly_charges_drift
    type: column_drift
    column: monthly_charges
    method: psi                           # optional: override Evidently's test...
    threshold: 0.2                        # ...and its threshold for this column
    severity: warning
```

**How drift is decided.** Evidently picks a test per column: K-S (numeric) and chi-square (categorical) p-values when the reference has up to 1000 rows, Wasserstein and Jensen-Shannon distances above that. A p-value test drifts when the p-value is at or below the threshold, a distance when it is at or above it. `method` / `threshold` on a `column_drift` alert override this for that column, using any Evidently stat test name (`psi`, `ks`, `wasserstein`, `jensenshannon`, `chisquare`, ...).

| `type` | Fires when | Parameters |
|---|---|---|
| `dataset_drift` | The share of drifted columns is above `max_drift_share` | `max_drift_share` |
| `column_drift` | The column has drifted | `column`, optional `method`, `threshold` |

`severity` is `critical` or `warning`. Alert names must be unique; a wrong type, severity or column stops the run with a clear message.

**Owner and action.** An alert nobody owns tends to be ignored. Give each alert an `owner` (a team or a role) and an `action` (the first step to take). Both are optional text; they are printed under the alert and written to `latest_alerts.json`, so whoever reads the alert in a scheduler mail or a CI log knows who acts and how:

```text
[watcher] ALERT [critical] dataset_drift: 4 of 7 columns drifted (57% > 30%): age, monthly_charges, ...
[watcher]       owner: ML team | action: Compare the drift report with the last release; retrain or roll back within 2 days
```

**Output.** `reports/watcher/latest_drift_report.html` is Evidently's interactive report (self-contained, works offline). `latest_alerts.json` has the `status` (`ok`, `warning` or `critical`), the alerts, and the method, threshold, score and drift flag of every column.

**Exit codes** for schedulers: `0` = no critical alert, `1` = at least one critical alert, `2` = could not run (missing data, a config error or Evidently not installed). Evidently's usage telemetry is switched off (`DO_NOT_TRACK=1`) while the Watcher runs.

## Upgrading a project

```bash
aiml-quality upgrade --dry-run     # show what would change
aiml-quality upgrade               # apply
```

After `pip install -U aiml-quality-framework`, `aiml-quality upgrade` brings a generated project to the installed version:

| File | What happens |
|---|---|
| `configs/*.yaml` (your rules and settings) | Never touched. New settings all have defaults. |
| A framework file you never changed | Replaced with the new version |
| A framework file you changed (e.g. custom rules in `business_validator.py`) | Kept; the new version is written next to it as `<file>.new` to merge by hand |
| A file new in the template | Added |

`--force` replaces the files you changed too and saves your version as `<file>.old`.

"Changed by you" is decided with `.aiml-quality.json`, written by `init` and `upgrade` (commit it). Projects created before 0.4.0 do not have it, so every framework file that differs from the new version is treated as changed: run `--dry-run`, then either merge the `.new` files or use `--force` and compare with the `.old` files.

## Running in CI

```yaml
# GitHub Actions
- run: pip install aiml-quality-framework
- run: pytest gatekeeper/tests -v
- uses: actions/upload-artifact@v4
  if: always()
  with:
    name: gatekeeper-report
    path: reports/gatekeeper/
```

**Exit codes.** The exit code of `pytest gatekeeper/tests` is the decision, so a pipeline can branch on it without reading the report:

| Code | Meaning | Typical pipeline action |
|---|---|---|
| `0` | GO | Deploy |
| `1` | NO-GO | Stop |
| `10` | CONDITIONAL GO | Wait for an approval (e.g. a GitHub environment with required reviewers, an approval step in Azure ML) |
| `2`–`5` | pytest's own errors: interrupted, internal error, usage error, no tests collected | Stop and fix the run |

Any code other than `0` fails a CI step, so CONDITIONAL GO stops the pipeline unless you allow it. To continue on CONDITIONAL GO and leave the approval to a later step:

```bash
pytest gatekeeper/tests || [ $? -eq 10 ]
```

The decision is also in `reports/gatekeeper/latest_report.json` → `decision` (`GO`, `CONDITIONAL GO` or `NO-GO`, whatever the report language).
