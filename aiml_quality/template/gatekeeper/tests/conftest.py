"""Gatekeeper pytest infrastructure.

* Session fixtures: rules, dataset and validators (loaded once).
* Every test's outcome + severity is recorded in the DecisionEngine.
* Runs that cover only part of the gate (-k, -m, a single file or test, -x) are
  marked as partial and written to partial_report.* instead of latest_report.*.
* The report records the evidence of the decision (data / model / rules fingerprints, git commit,
  versions; see shared/evidence.py) and the decision of each stage.
* At the end of the session the decision report (JSON / HTML / Markdown) is written to reports/gatekeeper/
  and the exit code follows the decision: 0 = GO, 1 = NO-GO, 10 = CONDITIONAL GO.
"""

from __future__ import annotations

import fnmatch
from pathlib import Path

import pytest

from gatekeeper.rules import RulesConfigError, load_rules
from gatekeeper.validators import BusinessValidator, GXValidator, ModelValidator
from shared.config_loader import project_root
from shared.data_loader import DataLoader
from shared.decision_engine import DecisionEngine, TestResult
from shared.evidence import changed_files, fingerprints
from shared.evidence import collect as collect_evidence

ENGINE_KEY = pytest.StashKey[DecisionEngine]()
REPORT_PATHS_KEY = pytest.StashKey[dict]()
DESELECTED_KEY = pytest.StashKey[int]()
TESTS_DIR = Path(__file__).resolve().parent
_ENGINE: list[DecisionEngine] = []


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


@pytest.fixture
def engine(request) -> DecisionEngine:
    """The session's decision engine, holding the results recorded so far."""
    return request.config.stash[ENGINE_KEY]


@pytest.fixture
def check_result(record_property):
    """Records a ValidationResult's message and details for the report, then fails the test if it did not pass.
    A check that did not apply (e.g. no production model yet) is skipped with its reason."""

    def check(result) -> None:
        if getattr(result, "skipped", False):
            pytest.skip(result.message)
        record_property("message", result.message)
        record_property("details", result.details)
        assert result.success, result.failure_message()

    return check


# ============================================================ hooks
def pytest_configure(config: pytest.Config) -> None:
    try:
        rules = load_rules()
    except RulesConfigError as exc:
        raise pytest.UsageError(str(exc)) from None
    report_cfg = rules.get("report", {})
    config.stash[ENGINE_KEY] = DecisionEngine(
        project_name=rules.get("project", {}).get("name", "aiml-project"),
        output_dir=project_root() / report_cfg.get("output_dir", "reports/gatekeeper"),
        language=report_cfg.get("language", "en"),
        formats=report_cfg.get("formats") or ["json", "html"],
        keep_last=report_cfg.get("keep_last", 0),
    )
    config.stash[DESELECTED_KEY] = 0
    _ENGINE[:] = [config.stash[ENGINE_KEY]]      # collect reports carry no config


def pytest_deselected(items: list[pytest.Item]) -> None:
    if items:
        config = items[0].config
        config.stash[DESELECTED_KEY] = config.stash.get(DESELECTED_KEY, 0) + len(items)


def _test_files(config: pytest.Config) -> set[Path]:
    """Every test file of the gate, by the python_files patterns."""
    patterns = config.getini("python_files")
    return {
        path.resolve()
        for path in TESTS_DIR.rglob("*.py")
        if any(fnmatch.fnmatch(path.name, pattern) for pattern in patterns)
    }


def _partial_reasons(session: pytest.Session, engine: DecisionEngine) -> list[str]:
    """Why this run does not cover the whole gate; empty for a full run."""
    config = session.config
    reasons = []
    deselected = config.stash.get(DESELECTED_KEY, 0)
    if deselected:
        reasons.append(engine.t("partial_deselected").format(n=deselected))
    if any("::" in str(arg) for arg in config.args):
        reasons.append(engine.t("partial_nodeid"))
    collected = {Path(item.path).resolve() for item in session.items}
    if not deselected and not _test_files(config) <= collected:     # a gate file was left out
        reasons.append(engine.t("partial_files"))
    if len(engine.results) < len(session.items):
        reasons.append(engine.t("partial_stopped").format(ran=len(engine.results), total=len(session.items)))
    return reasons


def _short(text: str, limit: int = 500) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def pytest_collectreport(report: pytest.CollectReport) -> None:
    """A test file that cannot be collected (e.g. --continue-on-collection-errors) is a NO-GO error."""
    if report.failed:
        engine = _ENGINE[0] if _ENGINE else None
        if engine is None:
            return
        reason = str(report.longrepr).strip().splitlines()[-1] if report.longrepr else "collection error"
        engine.add(TestResult(Path(report.nodeid).name or report.nodeid, report.nodeid, "other", "error",
                              "NO-GO", _short(f"Collection failed: {reason}")))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo):
    outcome = yield
    report: pytest.TestReport = outcome.get_result()

    engine = item.config.stash[ENGINE_KEY]

    # A failing teardown turns the test's record into an error (fail safe: NO-GO)
    if report.when == "teardown":
        if report.failed and call.excinfo is not None:
            engine.mark_error(item.nodeid, f"Test teardown failed: {call.excinfo.typename}: {call.excinfo.value}")
        return

    # One record per test: the 'call' phase, or a skip/error during setup
    if report.when == "call":
        status = "passed" if report.passed else "skipped" if report.skipped else "failed"
        # A check that crashed (not a failed assert) could not run: an error, NO-GO
        if status == "failed" and call.excinfo is not None and not call.excinfo.errisinstance(AssertionError):
            status = "error"
    elif report.when == "setup" and not report.passed:
        status = "skipped" if report.skipped else "error"
    else:
        return

    props = dict(item.user_properties)
    if status == "skipped" and isinstance(report.longrepr, tuple):
        message = report.longrepr[2].removeprefix("Skipped: ")
    elif status == "error" and call.excinfo is not None:
        what = "Test setup failed" if report.when == "setup" else "Check could not run"
        message = f"{what}: {call.excinfo.typename}: {call.excinfo.value}"
    else:
        message = props.get("message", "")

    marker = item.get_closest_marker("severity")
    engine.add(
        TestResult(
            name=item.callspec.id if hasattr(item, "callspec") else item.name,
            nodeid=item.nodeid,
            stage=getattr(item.module, "STAGE", "other"),
            outcome=status,
            # errors (the test could not run) are NO-GO whatever the rule's severity
            severity=marker.args[0] if marker and status != "error" else "NO-GO",
            message=_short(message),
            duration_s=round(report.duration, 3),
            details=props.get("details", {}),
        )
    )


def pytest_sessionstart(session: pytest.Session) -> None:
    """Evidence is fingerprinted before any test runs: the files the decision is made on."""
    engine = session.config.stash.get(ENGINE_KEY, None)
    if engine is not None:
        engine.evidence = collect_evidence(load_rules(), project_root(), list(session.config.invocation_params.args))


def _check_files_unchanged(engine: DecisionEngine) -> None:
    """A data, model or rules file that changed during the run means the evidence (and the
    checks that read it before or after the change) cannot be trusted: a NO-GO error."""
    before = engine.evidence.get("files")
    if not before:
        return
    try:
        changed = changed_files(before, fingerprints(load_rules(), project_root()))
    except Exception as exc:  # noqa: BLE001 - the files cannot be verified: fail safe
        engine.evidence.setdefault("errors", {})["files_after_run"] = f"{type(exc).__name__}: {exc}"
        changed = list(before)
    if changed:
        engine.evidence["changed_during_run"] = changed
        paths = ", ".join(before[k]["path"] for k in changed)
        engine.add(TestResult("files_unchanged_during_run", "evidence::files_unchanged_during_run", "other",
                              "error", "NO-GO",
                              f"Changed while the gate was running, or could not be read to verify: {paths}. Run it again."))


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    engine = session.config.stash.get(ENGINE_KEY, None)
    if engine is None or not engine.results:
        return
    engine.partial_reasons = _partial_reasons(session, engine)
    _check_files_unchanged(engine)
    session.config.stash[REPORT_PATHS_KEY] = engine.write_reports()
    # The decision's code only when the report accounts for every failure pytest counted (it can
    # record more, e.g. a file that changed during the run);
    # otherwise (e.g. a collection error with --continue-on-collection-errors) pytest's own
    # code is kept, as are its other errors (2-5).
    recorded = sum(r.is_failure for r in engine.results)
    if exitstatus in (pytest.ExitCode.OK, pytest.ExitCode.TESTS_FAILED) and session.testsfailed <= recorded:
        session.exitstatus = engine.exit_code()


def pytest_terminal_summary(terminalreporter, exitstatus: int, config: pytest.Config) -> None:
    engine = config.stash.get(ENGINE_KEY, None)
    paths = config.stash.get(REPORT_PATHS_KEY, None)
    if engine is None or paths is None:
        return
    decision = engine.decide().value
    color = {"GO": {"green": True}, "CONDITIONAL GO": {"yellow": True}, "NO-GO": {"red": True}}[decision]
    terminalreporter.section(engine.t("terminal_title"), sep="=", bold=True, **color)
    label = engine.decision_label()
    if engine.partial_reasons:
        label += f"  ({engine.t('partial_run')})"
    terminalreporter.write_line(f"{engine.t('decision')} : {label}", bold=True, **color)
    if engine.partial_reasons:
        terminalreporter.write_line(f"⚠️  {engine.partial_note()}", yellow=True)
    for fmt, path in paths.items():
        terminalreporter.write_line(f"{fmt.upper():<5} : {path}")
