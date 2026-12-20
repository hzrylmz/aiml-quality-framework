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
    """SHA-256 and size of a file; 'error' when it exists but cannot be read."""
    try:
        if not path.is_file():
            return {"path": str(path), "exists": False}
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        return {"path": str(path), "exists": True, "sha256": digest.hexdigest(), "size_bytes": path.stat().st_size}
    except OSError as exc:
        return {"path": str(path), "exists": True, "error": f"{type(exc).__name__}: {exc}"}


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
        manifest = json.loads((root / ".aiml-quality.json").read_text())
        out["aiml-quality (project template)"] = str(manifest["version"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    for name in LIBRARIES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return out


def tracked_files(rules: dict[str, Any]) -> dict[str, str]:
    """{role: path} of the files a decision depends on."""
    model_gate = rules.get("model_gate") or {}
    files = {"rules": RULES_FILE, "data": (rules.get("dataset") or {}).get("path"), "model": model_gate.get("model_path")}
    for check in model_gate.get("checks") or []:
        if check.get("type") == "production_comparison":
            files["production_model"] = (check.get("params") or {}).get("production_model_path", "models/production_model.pkl")
    if model_gate.get("train_path") and model_gate.get("test_path"):
        files["train_data"], files["test_data"] = model_gate["train_path"], model_gate["test_path"]
    return {k: v for k, v in files.items() if v}


def fingerprints(rules: dict[str, Any], root: Path) -> dict[str, dict[str, Any]]:
    def resolve(p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else root / path

    return {k: {**fingerprint(resolve(v)), "path": v} for k, v in tracked_files(rules).items()}


def changed_files(before: dict[str, dict[str, Any]], after: dict[str, dict[str, Any]]) -> list[str]:
    """Roles whose file differs between two fingerprintings (changed, created or deleted), or that
    could not be read either time: a file that cannot be verified counts as changed."""
    out = []
    for key, first in before.items():
        last = after.get(key) or {}
        if "error" in first or "error" in last or first.get("sha256") != last.get("sha256"):
            out.append(key)
    return out


def collect(rules: dict[str, Any], root: Path, command: list[str]) -> dict[str, Any]:
    """Every part is collected on its own: one that fails is reported under 'errors', the rest is kept."""
    evidence: dict[str, Any] = {"command": " ".join(["pytest", *command])}
    errors: dict[str, str] = {}
    for key, fn in (("files", lambda: fingerprints(rules, root)), ("code", lambda: git_state(root)),
                    ("versions", lambda: versions(root))):
        try:
            evidence[key] = fn()
        except Exception as exc:  # noqa: BLE001 - evidence must never stop the run
            errors[key] = f"{type(exc).__name__}: {exc}"
    if errors:
        evidence["errors"] = errors
    return evidence
