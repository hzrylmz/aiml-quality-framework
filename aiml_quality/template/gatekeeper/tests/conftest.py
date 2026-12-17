"""Gatekeeper pytest infrastructure.

* Session fixtures: rules, dataset and validators (loaded once).
* Every test's outcome + severity is recorded in the DecisionEngine.
* At the end of the session the decision report (JSON / HTML / Markdown) is written to reports/gatekeeper/.
"""

from __future__ import annotations

import pytest

from gatekeeper.rules import load_rules
from gatekeeper.validators import BusinessValidator, GXValidator, ModelValidator
from shared.config_loader import project_root
from shared.data_loader import DataLoader
from shared.decision_engine import DecisionEngine, TestResult

ENGINE_KEY = pytest.StashKey[DecisionEngine]()
REPORT_PATHS_KEY = pytest.StashKey[dict]()


# ============================================================ fixtures
@pytest.fixture(scope="session")
def rules() -> dict:
    return load_rules()


@pytest.fixture(scope="session")
def dataset(rules):
    return DataLoader(rules["dataset"]["path"]).load()


@pytest.fixture(scope="session")
def gx_validator(dataset) -> GXValidator:
    return GXValidator(dataset)


@pytest.fixture(scope="session")
def business_validator(dataset) -> BusinessValidator:
    return BusinessValidator(dataset)


@pytest.fixture(scope="session")
def model_validator(rules, dataset) -> ModelValidator:
    return ModelValidator(rules["model_gate"], df=dataset)


# ============================================================ hooks
def pytest_configure(config: pytest.Config) -> None:
    rules = load_rules()
    report_cfg = rules.get("report", {})
    config.stash[ENGINE_KEY] = DecisionEngine(
        project_name=rules.get("project", {}).get("name", "aiml-project"),
        output_dir=project_root() / report_cfg.get("output_dir", "reports/gatekeeper"),
        language=report_cfg.get("language", "en"),
        formats=report_cfg.get("formats") or ["json", "html"],
        keep_last=report_cfg.get("keep_last", 0),
    )


def _short(text: str, limit: int = 500) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo):
    outcome = yield
    report: pytest.TestReport = outcome.get_result()

    # One record per test: the 'call' phase, or a skip/error during setup
    if report.when == "call":
        status = "passed" if report.passed else "skipped" if report.skipped else "failed"
    elif report.when == "setup" and not report.passed:
        status = "skipped" if report.skipped else "error"
    else:
        return

    props = dict(item.user_properties)
    if status == "skipped" and isinstance(report.longrepr, tuple):
        message = report.longrepr[2].removeprefix("Skipped: ")
    elif status == "error" and call.excinfo is not None:
        message = f"Test setup failed: {call.excinfo.typename}: {call.excinfo.value}"
    else:
        message = props.get("message", "")

    marker = item.get_closest_marker("severity")
    engine = item.config.stash[ENGINE_KEY]
    engine.add(
        TestResult(
            name=item.callspec.id if hasattr(item, "callspec") else item.name,
            nodeid=item.nodeid,
            stage=getattr(item.module, "STAGE", "other"),
            outcome=status,
            severity=marker.args[0] if marker else "NO-GO",
            message=_short(message),
            duration_s=round(report.duration, 3),
            details=props.get("details", {}),
        )
    )


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    engine = session.config.stash.get(ENGINE_KEY, None)
    if engine is None or not engine.results:
        return
    session.config.stash[REPORT_PATHS_KEY] = engine.write_reports()


def pytest_terminal_summary(terminalreporter, exitstatus: int, config: pytest.Config) -> None:
    engine = config.stash.get(ENGINE_KEY, None)
    paths = config.stash.get(REPORT_PATHS_KEY, None)
    if engine is None or paths is None:
        return
    decision = engine.decide().value
    color = {"GO": {"green": True}, "CONDITIONAL GO": {"yellow": True}, "NO-GO": {"red": True}}[decision]
    terminalreporter.section(engine.t("terminal_title"), sep="=", bold=True, **color)
    terminalreporter.write_line(f"{engine.t('decision')} : {engine.decision_label()}", bold=True, **color)
    for fmt, path in paths.items():
        terminalreporter.write_line(f"{fmt.upper():<5} : {path}")
