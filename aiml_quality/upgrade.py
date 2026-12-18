"""`aiml-quality upgrade`: bring a generated project up to the installed template version.

Rules, safest first:
  * configs/*.yaml (your rules and settings) are never touched; new settings all have defaults.
  * A file you never changed is replaced with the new version.
  * A file you changed is kept; the new version is written next to it as <file>.new for you to merge.
    With force, it is replaced instead and your version is saved as <file>.old.
  * Files new in the template are added.

"Changed by you" is decided with .aiml-quality.json, which init and upgrade write: the fingerprint
of every template file as it was last copied. Projects created before 0.4.0 have no such file;
there every file that differs from the new template counts as changed (the safe side).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from aiml_quality import __version__

MANIFEST = ".aiml-quality.json"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def is_user_owned(rel: Path) -> bool:
    """Your settings: configs/*.yaml (the examples are framework files)."""
    parts = rel.parts
    return len(parts) == 2 and parts[0] == "configs" and rel.suffix in (".yaml", ".yml")


def write_manifest(project: Path, files: dict[str, str]) -> None:
    (project / MANIFEST).write_text(
        json.dumps({"version": __version__, "files": dict(sorted(files.items()))}, indent=2) + "\n",
        encoding="utf-8",
    )


def read_manifest(project: Path) -> dict:
    try:
        return json.loads((project / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


@dataclass
class Plan:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    kept: list[str] = field(default_factory=list)         # changed by you: new version written as <file>.new
    replaced: list[str] = field(default_factory=list)     # changed by you, force: your version saved as <file>.old
    yours: list[str] = field(default_factory=list)        # configs: never touched


def upgrade(project: Path, template_files: list[tuple[Path, bytes]], dry_run: bool = False,
            force: bool = False) -> Plan:
    manifest = read_manifest(project).get("files", {})
    plan = Plan()
    new_manifest: dict[str, str] = {}
    for rel, content in template_files:
        key, dest, new_hash = rel.as_posix(), project / rel, sha256(content)
        new_manifest[key] = new_hash
        if not dest.exists():
            plan.added.append(key)
            if not dry_run:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(content)
            continue
        current = sha256(dest.read_bytes())
        if current == new_hash:
            plan.unchanged.append(key)
        elif is_user_owned(rel):
            plan.yours.append(key)
        elif manifest.get(key) == current:      # still exactly as we copied it: safe to replace
            plan.updated.append(key)
            if not dry_run:
                dest.write_bytes(content)
        elif force:
            plan.replaced.append(key)
            if not dry_run:
                dest.with_name(dest.name + ".old").write_bytes(dest.read_bytes())
                dest.write_bytes(content)
        else:
            plan.kept.append(key)
            if not dry_run:
                dest.with_name(dest.name + ".new").write_bytes(content)
    if not dry_run:
        write_manifest(project, new_manifest)
    return plan


def print_plan(plan: Plan, project: Path, dry_run: bool) -> None:
    head = "Would upgrade" if dry_run else "Upgraded"
    print(f"{head} {project} to aiml-quality {__version__}")
    print(f"  Updated            : {len(plan.updated)}")
    print(f"  Added              : {len(plan.added)}")
    print(f"  Already up to date : {len(plan.unchanged)}")
    for title, items in (("Updated", plan.updated), ("Added", plan.added)):
        for item in items:
            print(f"    {title.lower():8} {item}")
    if plan.kept:
        print(f"  Kept, you changed them ({len(plan.kept)}): the new version is next to each as <file>.new")
        for item in plan.kept:
            print(f"    kept     {item}  ->  {item}.new")
    if plan.replaced:
        print(f"  Replaced with --force ({len(plan.replaced)}): your version is saved as <file>.old")
        for item in plan.replaced:
            print(f"    replaced {item}  (yours: {item}.old)")
    if plan.yours:
        print(f"  Your settings, not touched ({len(plan.yours)}): {', '.join(plan.yours)}")
    if plan.kept and not dry_run:
        print("Next: merge what you need from the .new files, then delete them")
        print("      (or run with --force to take the new versions and keep yours as .old).")
    if dry_run:
        print("Dry run: nothing was changed. Run without --dry-run to apply.")
