"""Gatekeeper pytest altyapısı.

* Session fixture'ları: kurallar, veri seti ve doğrulayıcılar (tek sefer yüklenir).
* Her testin sonucu + severity'si DecisionEngine'e kaydedilir.
* Oturum sonunda reports/gatekeeper/ altına JSON + Markdown karar raporu yazılır.
"""

from __future__ import annotations

import pytest

from gatekeeper.rules import load_rules
from gatekeeper.validators import BusinessValidator, GXValidator, ModelValidator
from shared.config_loader import project_root
from shared.data_loader import DataLoader
from shared.decision_engine import DecisionEngine, TestResult

ENGINE_KEY = pytest.StashKey[DecisionEngine]()
REPORT_PATHS_KEY = pytest.StashKey[tuple]()


# ============================================================ fixture'lar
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


# ============================================================ hook'lar
def pytest_configure(config: pytest.Config) -> None:
    rules = load_rules()
    output_dir = project_root() / rules.get("report", {}).get("output_dir", "reports/gatekeeper")
    project_name = rules.get("project", {}).get("name", "aiml-project")
    config.stash[ENGINE_KEY] = DecisionEngine(project_name=project_name, output_dir=output_dir)


def _short(text: str, limit: int = 500) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo):
    outcome = yield
    report: pytest.TestReport = outcome.get_result()

    # Her test için tek kayıt: 'call' aşaması ya da setup'ta skip/hata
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
        message = f"Test hazırlığı başarısız: {call.excinfo.typename}: {call.excinfo.value}"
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
    color = {"GO": {"green": True}, "KOŞULLU GO": {"yellow": True}, "NO-GO": {"red": True}}[decision]
    terminalreporter.section("GATEKEEPER KARARI", sep="=", bold=True, **color)
    terminalreporter.write_line(f"Karar : {decision}", bold=True, **color)
    terminalreporter.write_line(f"JSON  : {paths[0]}")
    terminalreporter.write_line(f"MD    : {paths[1]}")
