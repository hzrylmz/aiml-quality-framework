"""`aiml-quality upgrade`: untouched files are updated, your changes and settings are kept."""

import json
from pathlib import Path

from aiml_quality.cli import main
from aiml_quality.upgrade import MANIFEST, sha256

ENGINE = "shared/decision_engine.py"
VALIDATOR = "gatekeeper/validators/business_validator.py"
RULES = "configs/gatekeeper_rules.yaml"


def make_project(tmp_path: Path) -> Path:
    assert main(["init", str(tmp_path)]) == 0
    return tmp_path


def age(project: Path, rel: str) -> None:
    """Make a file look like an older template version that you never changed."""
    path = project / rel
    path.write_text(path.read_text() + "\n# old version\n")
    manifest = json.loads((project / MANIFEST).read_text())
    manifest["files"][rel] = sha256(path.read_bytes())
    (project / MANIFEST).write_text(json.dumps(manifest))


def test_init_writes_fingerprints(tmp_path: Path):
    project = make_project(tmp_path)
    manifest = json.loads((project / MANIFEST).read_text())
    assert manifest["files"][ENGINE] == sha256((project / ENGINE).read_bytes())


def test_fresh_project_is_up_to_date(tmp_path: Path, capsys):
    project = make_project(tmp_path)
    capsys.readouterr()
    assert main(["upgrade", str(project)]) == 0
    assert "Updated            : 0" in capsys.readouterr().out


def test_upgrade_updates_untouched_keeps_changed_and_settings(tmp_path: Path):
    project = make_project(tmp_path)
    age(project, ENGINE)
    (project / VALIDATOR).write_text((project / VALIDATOR).read_text() + "\n# my rule\n")
    (project / RULES).write_text((project / RULES).read_text() + "\n# my setting\n")
    (project / "configs/examples/regression.yaml").unlink()

    assert main(["upgrade", str(project)]) == 0
    assert "# old version" not in (project / ENGINE).read_text()                  # updated
    assert "# my rule" in (project / VALIDATOR).read_text()                         # kept
    assert (project / (VALIDATOR + ".new")).exists()
    assert "# my setting" in (project / RULES).read_text()                          # never touched
    assert not (project / (RULES + ".new")).exists()
    assert (project / "configs/examples/regression.yaml").exists()                  # added


def test_dry_run_changes_nothing(tmp_path: Path):
    project = make_project(tmp_path)
    age(project, ENGINE)
    before = (project / ENGINE).read_text()
    assert main(["upgrade", str(project), "--dry-run"]) == 0
    assert (project / ENGINE).read_text() == before


def test_project_without_fingerprints_is_handled_safely(tmp_path: Path):
    project = make_project(tmp_path)
    (project / MANIFEST).unlink()                                                   # a project from before 0.4.0
    (project / ENGINE).write_text("# from 0.3.0\n")
    assert main(["upgrade", str(project)]) == 0
    assert (project / ENGINE).read_text() == "# from 0.3.0\n"
    assert (project / (ENGINE + ".new")).exists()
    assert (project / MANIFEST).exists()

    assert main(["upgrade", str(project), "--force"]) == 0                          # take the new versions
    assert "class DecisionEngine" in (project / ENGINE).read_text()
    assert (project / (ENGINE + ".old")).read_text() == "# from 0.3.0\n"


def test_upgrade_outside_a_project(tmp_path: Path, capsys):
    assert main(["upgrade", str(tmp_path)]) == 1
    assert "not an aiml-quality project" in capsys.readouterr().err
