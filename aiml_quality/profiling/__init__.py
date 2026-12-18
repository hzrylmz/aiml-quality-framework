"""Data profiling: `aiml-quality profile <file>` writes an HTML profile and suggested Gatekeeper rules."""

from __future__ import annotations

from pathlib import Path

import yaml

from aiml_quality.profiling.report import render
from aiml_quality.profiling.stats import DataProfile, profile, profile_file
from aiml_quality.profiling.suggest import Suggestion, suggest, to_yaml

__all__ = ["DataProfile", "Suggestion", "profile", "profile_file", "suggest", "to_yaml", "render", "run",
           "project_language", "project_dataset", "is_model_file"]

RULES_FILE = Path("configs") / "gatekeeper_rules.yaml"


def _project_rules(cwd: Path | None = None) -> dict:
    """configs/gatekeeper_rules.yaml of the project in cwd, or {} outside a project."""
    try:
        rules = yaml.safe_load(((cwd or Path.cwd()) / RULES_FILE).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {}
    return rules if isinstance(rules, dict) else {}


def project_language(cwd: Path | None = None) -> str:
    """The report language of the project in cwd (report.language), else English."""
    language = (_project_rules(cwd).get("report") or {}).get("language")
    return language if language in ("en", "tr") else "en"


def project_dataset(cwd: Path | None = None) -> Path | None:
    """The data file of the project in cwd (dataset.path), or None outside a project."""
    path = (_project_rules(cwd).get("dataset") or {}).get("path")
    return (cwd or Path.cwd()) / path if path else None


def is_model_file(path: str | Path) -> bool:
    from aiml_quality.profiling.model_card import MODEL_SUFFIXES

    return Path(path).suffix.lower() in MODEL_SUFFIXES


def run(path: str | Path, output_dir: str | Path = "profiling", language: str | None = None,
        rules: bool = True, sample: bool = True) -> dict[str, Path]:
    """Profiles one .parquet / .csv file ({"html", "rules"}), or writes a model card for a
    .pkl / .pickle / .joblib model ({"html"})."""
    path = Path(path)
    if is_model_file(path):
        from aiml_quality.profiling.model_card import inspect_model, render_model_card

        card = inspect_model(path)
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        html = out / f"{path.stem}_model_card.html"
        html.write_text(render_model_card(card, language or project_language()), encoding="utf-8")
        return {"html": html}
    result = profile_file(path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    suggestions = None
    if rules:
        suggestions = suggest(result)
        written["rules"] = out / f"{path.stem}_suggested_rules.yaml"
        written["rules"].write_text(to_yaml(result, suggestions), encoding="utf-8")
    written["html"] = out / f"{path.stem}_profile.html"
    rules_path = str(written["rules"]) if rules else None
    written["html"].write_text(render(result, suggestions, rules_path, language or project_language(), sample=sample),
                               encoding="utf-8")
    return written
