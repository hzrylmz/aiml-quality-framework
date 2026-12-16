"""YAML konfigürasyon okuma yardımcıları."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def project_root() -> Path:
    """Şablonun kök dizini (shared/ klasörünün bir üstü)."""
    return Path(__file__).resolve().parent.parent


def load_yaml(path: str | Path) -> dict[str, Any]:
    """YAML dosyasını okur; göreli yollar proje köküne göre çözülür."""
    path = Path(path)
    if not path.is_absolute():
        path = project_root() / path
    if not path.exists():
        raise FileNotFoundError(f"Konfigürasyon dosyası bulunamadı: {path}")
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}
