"""Evidence for a Gatekeeper decision: which data, model, rules, code and library versions it was made on.

Written into every report, so a decision can be traced back later ("which model did we let through,
on which data, with which rules?"). Files are identified by their SHA-256 fingerprint: the same
fingerprint means the same bytes. Nothing here can fail the run: what cannot be read is reported
as missing.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from importlib import metadata
from pathlib import Path
from typing import Any

RULES_FILE = "configs/gatekeeper_rules.yaml"
LIBRARIES = ("pandas", "numpy", "scikit-learn", "great-expectations", "pytest")


def fingerprint(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"path": str(path), "exists": False}
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return {"path": str(path), "exists": True, "sha256": digest.hexdigest(), "size_bytes": path.stat().st_size}


def git_state(root: Path) -> dict[str, Any] | None:
    """Commit, branch and whether there are uncommitted changes; None outside a git repository."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=5, check=True).stdout.strip()

    try:
        return {
            "commit": git("rev-parse", "HEAD"),
            "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "uncommitted_changes": bool(git("status", "--porcelain")),
        }
    except (OSError, subprocess.SubprocessError):
        return None


def versions(root: Path) -> dict[str, str]:
    out = {"python": platform.python_version()}
    try:
        out["aiml-quality (project template)"] = json.loads((root / ".aiml-quality.json").read_text())["version"]
    except (OSError, ValueError, KeyError):
        pass
    for name in LIBRARIES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return out


def collect(rules: dict[str, Any], root: Path, command: list[str]) -> dict[str, Any]:
    model_gate = rules.get("model_gate") or {}
    files = {"rules": RULES_FILE, "data": (rules.get("dataset") or {}).get("path")}
    files["model"] = model_gate.get("model_path")
    for check in model_gate.get("checks") or []:
        if check.get("type") == "production_comparison":
            files["production_model"] = (check.get("params") or {}).get("production_model_path", "models/production_model.pkl")
    if model_gate.get("train_path") and model_gate.get("test_path"):
        files["train_data"], files["test_data"] = model_gate["train_path"], model_gate["test_path"]

    def resolve(p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else root / path

    return {
        "files": {k: {**fingerprint(resolve(v)), "path": v} for k, v in files.items() if v},
        "code": git_state(root),
        "versions": versions(root),
        "command": " ".join(["pytest", *command]),
    }
