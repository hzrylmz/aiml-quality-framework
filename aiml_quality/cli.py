"""`aiml-quality` komut satırı arayüzü.

Kullanım:
    aiml-quality init [HEDEF_KLASÖR] [--force]
"""

from __future__ import annotations

import argparse
import sys
from importlib import resources
from pathlib import Path

from aiml_quality import __version__

# Şablondan kopyalanmayacak geçici / derleme artıkları
IGNORED_NAMES = {"__pycache__", ".pytest_cache", ".DS_Store"}
IGNORED_SUFFIXES = {".pyc", ".pyo"}


def _template_root():
    return resources.files("aiml_quality").joinpath("template")


def _iter_template(node, rel: Path = Path()):
    """Şablon ağacını (dosya, göreli_yol) ve (klasör, göreli_yol) olarak gezer."""
    for child in sorted(node.iterdir(), key=lambda c: c.name):
        if child.name in IGNORED_NAMES or Path(child.name).suffix in IGNORED_SUFFIXES:
            continue
        child_rel = rel / child.name
        if child.is_dir():
            yield child, child_rel, True
            yield from _iter_template(child, child_rel)
        else:
            yield child, child_rel, False


def init_project(target: Path, force: bool = False) -> int:
    template = _template_root()
    if not template.is_dir():
        print("HATA: Paket içinde şablon dizini bulunamadı. Paketi yeniden kurun.", file=sys.stderr)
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
            print(f"  UYARI: '{rel}' zaten var, üzerine yazılmadı.")
            continue
        existed = dest.exists()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(node.read_bytes())
        (overwritten if existed else created).append(rel)

    print()
    print(f"aiml-quality şablonu oluşturuldu: {target}")
    print(f"  Oluşturulan dosya : {len(created)}")
    if overwritten:
        print(f"  Üzerine yazılan   : {len(overwritten)} (--force)")
    if skipped:
        print(f"  Atlanan (mevcut)  : {len(skipped)}  -> üzerine yazmak için --force kullanın")
    print()
    print("Sonraki adımlar:")
    if target != Path.cwd().resolve():
        print(f"  cd {target}")
    print("  python create_sample_data.py        # örnek data/processed_data.parquet üretir")
    print("  pytest gatekeeper/tests -v          # kalite kapısını çalıştırır")
    print("  # Karar raporu: reports/gatekeeper/latest_report.md")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aiml-quality",
        description="AI/ML Gatekeeper & Watcher test otomasyon şablonu üretici.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init", help="Şablonu hedef klasöre kopyalar (varsayılan: bulunulan dizin).")
    init.add_argument("target", nargs="?", default=".", help="Hedef klasör (varsayılan: .)")
    init.add_argument(
        "--force",
        action="store_true",
        help="Var olan dosyaların üzerine yaz (varsayılan: uyar ve atla).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "init":
        return init_project(Path(args.target), force=args.force)
    return 1


if __name__ == "__main__":
    sys.exit(main())
