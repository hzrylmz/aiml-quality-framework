"""aiml-quality CLI testleri: şablon kopyalama ve üzerine yazmama davranışı."""

from pathlib import Path

from aiml_quality.cli import main

EXPECTED = [
    "pytest.ini",
    "requirements.txt",
    "create_sample_data.py",
    "train_sample_model.py",
    ".gitignore",
    "configs/gatekeeper_rules.yaml",
    "configs/watcher_alerts.yaml",
    "shared/decision_engine.py",
    "shared/data_loader.py",
    "gatekeeper/validators/gx_validator.py",
    "gatekeeper/validators/business_validator.py",
    "gatekeeper/validators/model_validator.py",
    "gatekeeper/tests/conftest.py",
    "gatekeeper/tests/test_01_data_quality.py",
    "gatekeeper/tests/test_02_business_rules.py",
    "gatekeeper/tests/test_03_model_gate.py",
    "watcher/monitors/drift_monitor.py",
    "watcher/run_monitoring.py",
    "data/.gitkeep",
    "models/.gitkeep",
    "reports/gatekeeper/.gitkeep",
    "reports/watcher/.gitkeep",
]


def test_init_creates_template(tmp_path: Path):
    assert main(["init", str(tmp_path)]) == 0
    for rel in EXPECTED:
        assert (tmp_path / rel).is_file(), f"eksik: {rel}"
    assert not list(tmp_path.rglob("__pycache__"))


def test_init_does_not_overwrite(tmp_path: Path, capsys):
    target = tmp_path / "pytest.ini"
    target.write_text("KULLANICI DOSYASI")
    assert main(["init", str(tmp_path)]) == 0
    assert target.read_text() == "KULLANICI DOSYASI"
    assert "UYARI" in capsys.readouterr().out


def test_init_force_overwrites(tmp_path: Path):
    target = tmp_path / "pytest.ini"
    target.write_text("ESKİ")
    assert main(["init", str(tmp_path), "--force"]) == 0
    assert "[pytest]" in target.read_text()
