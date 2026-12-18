"""Data profiling: `aiml-quality profile <file>` writes an HTML profile and suggested Gatekeeper rules."""

from __future__ import annotations

from pathlib import Path

import yaml

from aiml_quality.profiling.report import render
from aiml_quality.profiling.stats import DataProfile, profile, profile_file
from aiml_quality.profiling.suggest import Suggestion, suggest, to_yaml

__all__ = ["DataProfile", "Suggestion", "profile", "profile_file", "suggest", "to_yaml", "render", "run",
           "project_language"]


def project_language(cwd: Path | None = None) -> str:
    """The report language of the project in cwd (configs/gatekeeper_rules.yaml), else English."""
    rules = (cwd or Path.cwd()) / "configs" / "gatekeeper_rules.yaml"
    try:
        language = (yaml.safe_load(rules.read_text(encoding="utf-8")) or {}).get("report", {}).get("language")
    except (OSError, yaml.YAMLError, AttributeError):
        return "en"
    return language if language in ("en", "tr") else "en"


def run(path: str | Path, output_dir: str | Path = "profiling", language: str | None = None,
        rules: bool = True, sample: bool = True) -> dict[str, Path]:
    """Profiles one .parquet / .csv file; returns {"html": ..., "rules": ...} paths."""
    path = Path(path)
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
