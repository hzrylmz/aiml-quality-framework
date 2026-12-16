"""Parquet veri okuma yardımcı sınıfı."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from shared.config_loader import project_root


class DataLoader:
    """Parquet dosyasını okuyup pandas DataFrame döndürür.

    Örnek:
        df = DataLoader("data/processed_data.parquet").load()
    """

    def __init__(self, path: str | Path, columns: list[str] | None = None):
        path = Path(path)
        self.path = path if path.is_absolute() else project_root() / path
        self.columns = columns
        self._cache: pd.DataFrame | None = None

    def exists(self) -> bool:
        return self.path.exists()

    def load(self, use_cache: bool = True) -> pd.DataFrame:
        if use_cache and self._cache is not None:
            return self._cache
        if not self.exists():
            raise FileNotFoundError(
                f"Veri dosyası bulunamadı: {self.path}\n"
                "Örnek veri için: python create_sample_data.py"
            )
        df = pd.read_parquet(self.path, columns=self.columns)
        if df.empty:
            raise ValueError(f"Veri dosyası boş: {self.path}")
        self._cache = df
        return df

    def summary(self) -> dict:
        df = self.load()
        return {
            "path": str(self.path),
            "rows": int(len(df)),
            "columns": int(df.shape[1]),
            "null_cells": int(df.isna().sum().sum()),
        }
