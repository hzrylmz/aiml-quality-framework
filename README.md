<p align="center">
  <img src="https://raw.githubusercontent.com/hzrylmz/aiml-quality-framework/main/docs/assets/banner.svg" alt="aiml-quality-framework" width="100%">
</p>

<p align="center">
  <b>🇬🇧 English</b> · <a href="https://github.com/hzrylmz/aiml-quality-framework/blob/main/README.tr.md">🇹🇷 Türkçe</a>
</p>

<p align="center">
  <a href="https://github.com/hzrylmz/aiml-quality-framework/actions/workflows/ci.yml"><img src="https://github.com/hzrylmz/aiml-quality-framework/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/aiml-quality-framework/"><img src="https://img.shields.io/pypi/v/aiml-quality-framework?color=3775A9&logo=pypi&logoColor=white" alt="PyPI"></a>
  <img src="https://img.shields.io/badge/python-3.10%20%E2%80%93%203.14-3776AB?logo=python&logoColor=white" alt="Python 3.10–3.14">
  <img src="https://img.shields.io/badge/pytest-based-0A9EDC?logo=pytest&logoColor=white" alt="pytest">
  <img src="https://img.shields.io/badge/Great%20Expectations-1.x-FF6310" alt="Great Expectations 1.x">
  <img src="https://img.shields.io/badge/scikit--learn-model%20gate-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <a href="https://github.com/hzrylmz/aiml-quality-framework/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-22c55e" alt="MIT"></a>
</p>

<p align="center">
  <b>Is your model ready for production?</b><br>
  Test your data, business rules and model in a single pytest run and<br>
  get a <b>🟢 GO · 🟡 CONDITIONAL GO · 🔴 NO-GO</b> decision with a report.
</p>

<p align="center">
  <a href="#-get-started-in-30-seconds">Quick start</a> •
  <a href="#-how-it-works">How it works</a> •
  <a href="#-customize-it">Customize</a> •
  <a href="#%EF%B8%8F-roadmap">Roadmap</a>
</p>

---

## ✨ Why?

In ML projects, "is the model ready?" is often answered by looking at a notebook. **aiml-quality-framework** turns that decision into a process that is repeatable, auditable and runs in CI:

<table>
<tr>
<td width="33%" valign="top">

### 🧱 One-command setup
`aiml-quality init` scaffolds a modular, ready-to-run test suite into any project folder. It never overwrites your existing files.

</td>
<td width="33%" valign="top">

### 📜 Rules in YAML
Schema, null, range, business rule and model thresholds all live in `gatekeeper_rules.yaml`. Adding a rule requires no code.

</td>
<td width="33%" valign="top">

### 🚦 A clear decision
Every rule has a severity. The run ends with a **GO / CONDITIONAL GO / NO-GO** decision, an exit code for CI (`0` / `10` / `1`), a clickable HTML report with the decision of each stage, and the evidence it was made on.

</td>
</tr>
<tr>
<td valign="top">

### 🧪 Data quality
Schema, null, uniqueness and range checks with Great Expectations v1.x. No persistent GX context required.

</td>
<td valign="top">

### 🤖 Model gate
Performance thresholds with bootstrap confidence intervals, comparison with the production model (overall and by segment), business cost and threshold, calibration (with a chart in the report), overfitting, PSI drift, segment and per-period performance, train / test contamination and data leakage, with a random or time-based split. Binary, multiclass and regression models. Skipped automatically until a model exists.

</td>
<td valign="top">

### 🏗️ POM architecture
Tests never call libraries directly; validator classes sit in between. When a library changes, only one file changes.

</td>
</tr>
</table>

---

## 🚀 Get started in 30 seconds

```bash
# 1) Install (Python 3.10–3.14, a virtual environment is recommended)
python -m venv .venv && source .venv/bin/activate
pip install aiml-quality-framework

# 2) Scaffold the template in a new project
mkdir churn-quality && cd churn-quality
aiml-quality init

# 3) Run the quality gate on sample data
python create_sample_data.py
pytest gatekeeper/tests -v
```

When the tests finish, the decision and report paths are printed in the terminal:

```text
gatekeeper/tests/test_01_data_quality.py::test_data_quality[customer_id_unique] PASSED
gatekeeper/tests/test_02_business_rules.py::test_business_rule[no_future_dates] PASSED
gatekeeper/tests/test_03_model_gate.py::test_model_check[overfitting_gap] SKIPPED
...
============================== GATEKEEPER DECISION ==============================
Decision : GO
JSON  : reports/gatekeeper/latest_report.json
HTML  : reports/gatekeeper/latest_report.html
======================== 16 passed, 12 skipped in 1.50s ========================
```

### 🎬 Try three scenarios

| Command | Result |
|---|---|
| `python create_sample_data.py` → `pytest gatekeeper/tests` | 🟢 **GO**. There is no model yet, so the model tests are `SKIPPED`. |
| `python train_sample_model.py` → `pytest gatekeeper/tests` | 🟢 **GO**. The model checks run too (28 tests); only the comparison with the production model is `SKIPPED` until one exists. |
| `python create_sample_data.py --inject-errors` → `pytest gatekeeper/tests` | 🔴 **NO-GO**. Duplicate IDs, out-of-range ages, future dates and more are caught; the model tests are `SKIPPED` because the data already failed. |

### 🔭 Try the Watcher

After going live, the Watcher compares production data with the training data. It needs the watcher extra: `pip install "aiml-quality-framework[watcher]"`.

| Command | Result |
|---|---|
| `python create_sample_data.py --live` → `python -m watcher.run_monitoring` | 🟢 **OK**, exit code `0`. A new batch from the same population does not drift. |
| `python create_sample_data.py --live --drift` → `python -m watcher.run_monitoring` | 🔴 **CRITICAL**, exit code `1`. Older customers paying more: `age`, `monthly_charges` and more have drifted. |

Evidently's drift report is written to `reports/watcher/latest_drift_report.html`, the alerts to `latest_alerts.json`. Run it on a schedule (cron, Airflow, Azure ML, GitHub Actions); exit code `1` means a critical alert. Each alert can name its `owner` and first `action`, printed with the alert, so the person reading it knows what to do.

### 🔍 Profile your data

Starting with a new dataset? Profile it first:

```bash
aiml-quality profile                                  # inside a project: profiles dataset.path
aiml-quality profile data/processed_data.parquet      # or any .parquet / .csv file
aiml-quality profile models/selected_model.pkl        # a model card for a .pkl / .joblib model
```

| Output | What it is |
|---|---|
| `profiling/processed_data_profile.html` | Every column at a glance: types, missing values, distributions with hover details, statistics, and alerts such as duplicate IDs, rare categories or future dates. Same look as the decision report. |
| `profiling/selected_model_model_card.html` | For a model: its type, task, expected columns, pipeline with the parameters you set, classes, what it relies on (built-in feature importance), a scikit-learn version check, a SHA-256 fingerprint and suggested `model_gate` settings. |
| `profiling/processed_data_suggested_rules.yaml` | Ready-to-review Gatekeeper rules (schema, missing values, uniqueness, allowed values, ranges, future dates) in the format of `gatekeeper_rules.yaml`. |

The suggested rules describe the data **as it is today, including any errors it already has**, so they are never applied automatically: review them, then copy what you keep. Business rules cannot be read from data and stay yours to write. The report includes the first 10 rows; use `--no-sample` for personal data.

<p align="center">
  <img src="https://raw.githubusercontent.com/hzrylmz/aiml-quality-framework/main/docs/assets/profile-preview.png" alt="Data profile preview" width="85%">
</p>

### 📊 The HTML report

Open `reports/gatekeeper/latest_report.html` in any browser: decision, summary, the decision of each stage, recent runs, what needs attention, a "model at a glance" section (a summary computed from the results, performance against thresholds with confidence intervals, the cost of errors by threshold), the model's calibration chart, every check with filters and search, where clicking a check opens its chart (segments, periods, drift, leakage, production comparison), and the evidence: fingerprints of the data, model and rules, the git commit and library versions the decision was made on. It is a single self-contained file (works offline and as a CI artifact) and follows your light / dark theme.

<p align="center">
  <img src="https://raw.githubusercontent.com/hzrylmz/aiml-quality-framework/main/docs/assets/report-preview.png" alt="HTML decision report preview" width="85%">
</p>

<details>
<summary><b>📄 Markdown version</b> (optional, <code>formats: [json, html, md]</code>)</summary>

> # Gatekeeper Decision Report — churn-model
>
> **Decision: 🔴 NO-GO**
>
> | Total | Passed | Failed | Error | Skipped |
> |---:|---:|---:|---:|---:|
> | 25 | 8 | 7 | 0 | 10 |
>
> ## 🔴 Blocking violations (NO-GO)
>
> - **customer_id_unique** (`data_quality`) — 6 unexpected values (0.30%); sample: ['C000001', 'C000001', …]
> - **age_range** (`data_quality`) — 10 unexpected values (0.50%); sample: [150, 150, 150, …]
> - **activity_after_signup** (`business_rules`) — 11/2000 rows violate (0.55%, allowed 0.00%)
> - **no_future_dates** (`business_rules`) — 3/2000 rows violate (0.15%, allowed 0.00%)
>
> ## 🟡 Conditional violations (CONDITIONAL GO)
>
> - **income_mostly_present** (`data_quality`) — 339 unexpected values (16.95%)
> - **contract_type_allowed** (`data_quality`) — 20 unexpected values (1.00%); sample: ['weekly', …]
> - **test_example_inline_rule_tenure_consistency** (`business_rules`) — 11 rows have tenure_months inconsistent with the date range
>
> ## ⏭️ Skipped tests (do not affect the decision)
>
> - **test_performance_threshold** (`model_gate`) — data_quality/business_rules has NO-GO failures (customer_id_unique, age_range, …)
> - … and the other 9 model tests, for the same reason

</details>

---

## 🧭 How it works

The framework consists of two **independent** pipelines:

```mermaid
flowchart LR
    subgraph PRE["🛡️ GATEKEEPER · pre-production"]
        direction TB
        D[(Data<br/>parquet)] --> DQ[Data quality<br/>Great Expectations]
        D --> BR[Business rules<br/>pandas]
        M[(Model<br/>.pkl)] --> MG[Model gate<br/>scikit-learn]
        DQ & BR & MG --> DE{Decision<br/>engine}
        DE --> R[/HTML + JSON report/]
    end

    subgraph POST["🔭 WATCHER · post-production"]
        direction TB
        L[(Live data)] --> EV[Drift monitoring<br/>Evidently]
        EV --> A[/Alerts/]
    end

    PRE -- "🟢 GO" --> DEPLOY([🚀 Deploy]) --> POST
```

| | 🛡️ Gatekeeper (pre-production) | 🔭 Watcher (post-production) |
|---|---|---|
| **Question** | Can the model and data go live? | Is the live model degrading? |
| **When** | In CI/CD, on every model or data update | On a schedule (e.g. daily) |
| **Tools** | Great Expectations, pandas, scikit-learn | Evidently AI |
| **Rules** | `configs/gatekeeper_rules.yaml` | `configs/watcher_alerts.yaml` |
| **Output** | GO / CONDITIONAL GO / NO-GO report | Drift alerts |
| **Status** | ✅ Ready | ✅ Ready (notifications on the [roadmap](#%EF%B8%8F-roadmap)) |

### 🚦 Decision logic

Every rule has a `severity`: `NO-GO` (blocking) or `CONDITIONAL GO` (can go live with approval).

```mermaid
flowchart TD
    S([Tests finished]) --> Q1{Any failed test<br/>with NO-GO severity?}
    Q1 -- Yes --> NOGO[🔴 NO-GO]
    Q1 -- No --> Q2{Any failed test with<br/>CONDITIONAL GO severity?}
    Q2 -- Yes --> CGO[🟡 CONDITIONAL GO]
    Q2 -- No --> GO[🟢 GO]

    style NOGO fill:#450a0a,stroke:#ef4444,color:#fecaca
    style CGO fill:#422006,stroke:#eab308,color:#fef08a
    style GO fill:#052e16,stroke:#22c55e,color:#bbf7d0
```

Additional rules:

- **SKIPPED** tests do not affect the decision; they are listed as notes in the report.
- A failed test without a severity is treated as `NO-GO` (fail safe).
- A check that could not run (a missing data file, a misspelt column, an error in setup, teardown or collection) counts as `NO-GO`, whatever its severity. A value that cannot be measured (e.g. AUC with one class) never passes.
- A new model must not be worse than the one in production (`production_comparison`); this check is `SKIPPED` until `models/production_model.pkl` exists.
- Performance thresholds and the comparison with production are checked on the pessimistic end of a 95% bootstrap confidence interval (`confidence`), so a small or lucky test set cannot pass.
- Test rows must not also be in the train set (`train_test_overlap`, by `customer_id`): otherwise the test scores look better than they are.
- The data must be recent: its newest `last_activity_date` at most 30 days old (`freshness`, `CONDITIONAL GO`).
- If data quality or business rules have a `NO-GO` failure, the model tests are `SKIPPED` (`model_gate.require_data_go`, on by default). `CONDITIONAL GO` violations do not block them.
- A **partial run** (`-k`, `-m`, a single file or test, `-x`) is flagged as `PARTIAL RUN` and written to `partial_report.*`, so it never replaces `latest_report.*`.

### 🏗️ Page Object Model layers

```mermaid
flowchart LR
    Y[📜 YAML rule] --> T[🧪 pytest test<br/>+ severity marker]
    T --> V[🧩 Validator<br/>GX · Business · Model]
    V --> L[📚 Library<br/>GX · pandas · sklearn]
    V -. ValidationResult .-> H[🪝 conftest hook]
    H --> E[⚖️ DecisionEngine] --> RP[📄 Report]
```

Tests do only three things: pass the rule to a validator, record the result and assert on it. All library calls live inside the validator classes.

---

## 📂 Generated project structure

```
.
├── configs/
│   ├── gatekeeper_rules.yaml      # 📜 ALL rules: GX, business rules, model thresholds
│   ├── watcher_alerts.yaml        # 🔔 Drift alert rules
│   └── examples/                  # model_gate for regression / multiclass models
├── shared/
│   ├── config_loader.py           # YAML loading, project root
│   ├── data_loader.py             # Parquet reader
│   ├── decision_engine.py         # ⚖️ GO / CONDITIONAL GO / NO-GO + report files
│   └── html_report.py             # 📊 Self-contained HTML report
├── gatekeeper/
│   ├── rules.py                   # YAML → pytest parameters
│   ├── validators/                # 🧩 "Page Object" layer
│   │   ├── gx_validator.py        #    Great Expectations v1.x
│   │   ├── business_validator.py  #    pandas + @register custom rules
│   │   ├── model_validator.py     #    scikit-learn + PSI
│   │   └── result.py              #    Shared ValidationResult
│   └── tests/
│       ├── conftest.py            # 🪝 Fixtures + decision engine hooks
│       ├── test_01_data_quality.py
│       ├── test_02_business_rules.py
│       └── test_03_model_gate.py  # Auto-SKIPPED until a model exists
├── watcher/
│   ├── monitors/drift_monitor.py  # 🔭 Evidently drift report + alerts
│   └── run_monitoring.py
├── data/                          # processed_data.parquet, live/current_batch.parquet
├── models/                        # selected_model.pkl
├── reports/gatekeeper/            # 📄 latest_report.html / .json (overwritten each run)
├── reports/watcher/               # 📄 latest_drift_report.html / latest_alerts.json
├── profiling/                     # 🔍 aiml-quality profile output (git-ignored)
├── create_sample_data.py          # Sample churn data (--inject-errors, --live, --live --drift)
├── train_sample_model.py          # Sample sklearn model
├── pytest.ini
├── requirements.txt
└── .aiml-quality.json            # fingerprints used by aiml-quality upgrade (commit it)
```

---

## 🔧 Customize it

1. **Connect your data:** set `dataset.path` in `configs/gatekeeper_rules.yaml` and adjust the column names.
2. **Add data quality rules:** any [Great Expectations expectation](https://greatexpectations.io/expectations/), written in snake_case in YAML.
3. **Add business rules:** pandas expressions in YAML, or a Python function registered with `@BusinessValidator.register`.
4. **Connect your model:** save a scikit-learn compatible model as `models/selected_model.pkl`; the model tests activate automatically. For a regression or multiclass model, start from `configs/examples/`. After a release, copy the model that went live to `models/production_model.pkl`: the next model must be at least as good.
5. **Plug it into CI:** run `pytest gatekeeper/tests`. The exit code is the decision: `0` = GO, `1` = NO-GO, `10` = CONDITIONAL GO, so the pipeline can deploy, stop, or wait for an approval.

A quick example. Adding this rule to YAML is all it takes, no code needed:

```yaml
data_quality:
  - name: email_format
    expectation: expect_column_values_to_match_regex
    kwargs: { column: email, regex: "^[^@]+@[^@]+\\.[^@]+$" }
    severity: CONDITIONAL GO
```

📖 **The full reference** (rule types, model check types, metrics, custom rules, CI example, report language) is in **[docs/configuration.md](https://github.com/hzrylmz/aiml-quality-framework/blob/main/docs/configuration.md)**.

---

## ⌨️ CLI

| Command | Description |
|---|---|
| `aiml-quality init` | Copies the template into the current directory |
| `aiml-quality init <dir>` | Copies the template into the given directory (created if missing) |
| `aiml-quality init --force` | Overwrites existing files. Without this flag, existing files are kept and a warning is shown. |
| `aiml-quality upgrade` | Updates a project created with an older version: framework files you never changed are replaced, files you changed are kept (the new version is saved next to them as `<file>.new`), `configs/*.yaml` is never touched. `--dry-run` shows the plan first. |
| `aiml-quality profile` | Inside a project: profiles `dataset.path` of `configs/gatekeeper_rules.yaml` into `profiling/` |
| `aiml-quality profile <file>` | Profiles any `.parquet` / `.csv` file into `profiling/`: an HTML report and suggested rules |
| `aiml-quality profile models/selected_model.pkl` | A model card for a `.pkl` / `.pickle` / `.joblib` model (load only models you trust) |
| `aiml-quality profile <file> --no-sample` | The same, without the first 10 rows in the report |
| `aiml-quality --version` | Shows the version |

### 📦 Installation options

| Command | Installs |
|---|---|
| `pip install aiml-quality-framework` | Gatekeeper: pytest, pandas, numpy, pyarrow, pyyaml, great_expectations, scikit-learn |
| `pip install "aiml-quality-framework[watcher]"` | All of the above plus Evidently (for the Watcher). Evidently 0.7 does not support pandas 3 yet, so this also installs `pandas<3`. |

---

## 🗺️ Roadmap

- [x] Gatekeeper: data quality, business rules, model gate
- [x] GO / CONDITIONAL GO / NO-GO decision engine
- [x] Self-contained HTML report with filters and run history
- [x] `aiml-quality init` CLI
- [x] English and Turkish reports
- [x] Data profiling with suggested Gatekeeper rules
- [x] Watcher: drift reports and alert thresholds with Evidently AI
- [ ] Watcher: Teams / email notifications
- [x] Gatekeeper: calibration check and chart
- [x] Gatekeeper: comparison with the production model
- [x] Model card with the model's built-in feature importance
- [x] `aiml-quality upgrade` for existing projects
- [ ] Gatekeeper: model-agnostic explainability (permutation importance / SHAP)
- [x] Example configurations for regression and multiclass models
- [x] Exit code that follows the decision (0 GO, 1 NO-GO, 10 CONDITIONAL GO)
- [x] Bootstrap confidence intervals and paired comparison with the production model
- [x] Train / test contamination, freshness and date validity checks
- [x] Split by time and performance per period
- [x] Champion-challenger by segment
- [x] Business cost and threshold analysis
- [x] Evidence (fingerprints, git commit, versions) and decision by stage in every report
- [x] Watcher: alert owner and action
- [x] Charts per check, cost curve and a measured summary in the HTML report
- [ ] Watcher: data quality rules on each new batch
- [ ] Forecasting: rolling backtest by horizon

## 🛠️ Development

```bash
git clone https://github.com/hzrylmz/aiml-quality-framework.git
cd aiml-quality-framework
python -m venv .venv && source .venv/bin/activate
pip install -e .
pytest                      # unit tests; the Watcher end-to-end test also needs: pip install -e ".[watcher]"
```

The template itself lives in `aiml_quality/template/`. Changes made there are copied into new projects by the next `aiml-quality init`.

## 📄 License

[MIT](https://github.com/hzrylmz/aiml-quality-framework/blob/main/LICENSE)
