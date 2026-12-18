"""`aiml-quality` command line interface.

Usage:
    aiml-quality init [TARGET_DIR] [--force]
    aiml-quality upgrade [PROJECT_DIR] [--dry-run] [--force]
    aiml-quality profile [DATA_FILE | MODEL_FILE] [--output-dir profiling] [--language en|tr] [--no-rules] [--no-sample]
"""

from __future__ import annotations

import argparse
import sys
from importlib import resources
from pathlib import Path

from aiml_quality import __version__

# Temporary / build artifacts that are never copied from the template
IGNORED_NAMES = {"__pycache__", ".pytest_cache", ".DS_Store"}
IGNORED_SUFFIXES = {".pyc", ".pyo"}


def _template_root():
    return resources.files("aiml_quality").joinpath("template")


def _iter_template(node, rel: Path = Path()):
    """Walks the template tree, yielding (node, relative_path, is_dir)."""
    for child in sorted(node.iterdir(), key=lambda c: c.name):
        if child.name in IGNORED_NAMES or Path(child.name).suffix in IGNORED_SUFFIXES:
            continue
        child_rel = rel / child.name
        if child.is_dir():
            yield child, child_rel, True
            yield from _iter_template(child, child_rel)
        else:
            yield child, child_rel, False


def _template_files() -> list[tuple[Path, bytes]]:
    return [(rel, node.read_bytes()) for node, rel, is_dir in _iter_template(_template_root()) if not is_dir]


def init_project(target: Path, force: bool = False) -> int:
    template = _template_root()
    if not template.is_dir():
        print("ERROR: template directory not found inside the package. Please reinstall it.", file=sys.stderr)
        return 1

    target = target.resolve()
    target.mkdir(parents=True, exist_ok=True)

    created, overwritten, skipped = [], [], []
    for node, rel, is_dir in _iter_template(template):
        dest = target / rel
        if is_dir:
            dest.mkdir(parents=True, exist_ok=True)
            continue
        if dest.exists() and not force:
            skipped.append(rel)
            print(f"  WARNING: '{rel}' already exists, not overwritten.")
            continue
        existed = dest.exists()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(node.read_bytes())
        (overwritten if existed else created).append(rel)

    from aiml_quality.upgrade import MANIFEST, sha256, write_manifest

    # Fingerprints of the template files, so that `aiml-quality upgrade` can tell your changes apart
    if force or not (target / MANIFEST).exists():
        write_manifest(target, {rel.as_posix(): sha256(content) for rel, content in _template_files()})

    print()
    print(f"aiml-quality template created in: {target}")
    print(f"  Created files      : {len(created)}")
    if overwritten:
        print(f"  Overwritten        : {len(overwritten)} (--force)")
    if skipped:
        print(f"  Skipped (existing) : {len(skipped)}  -> use --force to overwrite")
    print()
    print("Next steps:")
    if target != Path.cwd().resolve():
        print(f"  cd {target}")
    print("  python create_sample_data.py        # generates sample data/processed_data.parquet")
    print("  pytest gatekeeper/tests -v          # runs the quality gate")
    print("  # Decision report: reports/gatekeeper/latest_report.html")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aiml-quality",
        description="Scaffolds an AI/ML Gatekeeper & Watcher test automation template and profiles data.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init", help="Copy the template into the target directory (default: current directory).")
    init.add_argument("target", nargs="?", default=".", help="Target directory (default: .)")
    init.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing files (default: warn and skip).",
    )
    upgrade = sub.add_parser(
        "upgrade",
        help="Update a generated project to this version: files you changed and configs/*.yaml are kept.",
    )
    upgrade.add_argument("project", nargs="?", default=".", help="Project directory (default: .)")
    upgrade.add_argument("--dry-run", action="store_true", help="Only show what would change")
    upgrade.add_argument("--force", action="store_true",
                         help="Also replace framework files you changed; your version is saved as <file>.old")

    profile = sub.add_parser(
        "profile",
        help="Profile a .parquet / .csv file (HTML report + suggested rules) or a model file (model card).",
    )
    profile.add_argument(
        "data", nargs="?",
        help="Data file (.parquet / .csv) or model file (.pkl / .pickle / .joblib). "
        "Default inside a project: dataset.path of configs/gatekeeper_rules.yaml",
    )
    profile.add_argument("--output-dir", default="profiling", help="Output folder (default: profiling)")
    profile.add_argument("--language", choices=["en", "tr"],
                         help="Report language (default: report.language of configs/gatekeeper_rules.yaml, else en)")
    profile.add_argument("--no-rules", action="store_true", help="Do not write suggested rules")
    profile.add_argument("--no-sample", action="store_true",
                         help="Leave the first 10 rows out of the report (e.g. for personal data)")
    return parser


def profile_data(data: str | None, output_dir: str, language: str | None, rules: bool, sample: bool = True) -> int:
    from aiml_quality.profiling import is_model_file, project_dataset, run

    if data is None:
        dataset = project_dataset()
        if dataset is None:
            print(
                "ERROR: no data file given, and there is no configs/gatekeeper_rules.yaml with dataset.path "
                "in this folder.\nUsage: aiml-quality profile <file.parquet|csv>  (or run it in a project folder)",
                file=sys.stderr,
            )
            return 1
        data = str(dataset.relative_to(Path.cwd()) if dataset.is_relative_to(Path.cwd()) else dataset)
        print(f"Data file           : {data}  (dataset.path in configs/gatekeeper_rules.yaml)")
    if is_model_file(data):
        print("NOTE: the model is loaded with pickle, which can execute code: only inspect models you trust.")
    try:
        written = run(data, output_dir, language=language, rules=rules, sample=sample)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if is_model_file(data):
        print(f"Model card written  : {written['html']}")
        return 0
    print(f"Profile written     : {written['html']}")
    if "rules" in written:
        print(f"Suggested rules     : {written['rules']}")
        print("  Review them before copying into configs/gatekeeper_rules.yaml:")
        print("  they describe today's data, including any errors it already has.")
    return 0


def upgrade_project(project: Path, dry_run: bool, force: bool = False) -> int:
    from aiml_quality.upgrade import print_plan, upgrade

    project = project.resolve()
    if not (project / "configs" / "gatekeeper_rules.yaml").exists():
        print(f"ERROR: {project} is not an aiml-quality project (no configs/gatekeeper_rules.yaml). "
              "Use 'aiml-quality init' to create one.", file=sys.stderr)
        return 1
    print_plan(upgrade(project, _template_files(), dry_run=dry_run, force=force), project, dry_run)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "init":
        return init_project(Path(args.target), force=args.force)
    if args.command == "upgrade":
        return upgrade_project(Path(args.project), dry_run=args.dry_run, force=args.force)
    if args.command == "profile":
        return profile_data(args.data, args.output_dir, args.language, rules=not args.no_rules,
                            sample=not args.no_sample)
    return 1


if __name__ == "__main__":
    sys.exit(main())
