# -*- coding: utf-8 -*-
"""Téléchargement des sources ouvertes réelles (CHIRPS v3, HydroSHEDS)."""

from __future__ import annotations

import zipfile
from pathlib import Path

import requests

from src.config import BASE_DIR


def download_file(url: str, dest_path: Path, timeout: int = 120) -> bool:
    """Télécharge un fichier si absent. Retourne True si le fichier est disponible."""
    if dest_path.exists():
        print(f"  [EXISTANT] {dest_path.name}")
        return True
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"  [TÉLÉCHARGEMENT] {dest_path.name}…")
    try:
        with requests.get(url, stream=True, timeout=timeout) as r:
            r.raise_for_status()
            with open(dest_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"  [ERREUR] {exc}")
        if dest_path.exists():
            dest_path.unlink()
        return False


def download_open_data() -> None:
    """Télécharge les sources ouvertes réelles (CHIRPS v3 mensuel, HydroSHEDS Afrique)."""
    print("--- Téléchargement des sources ouvertes ---")
    chirps_dir = BASE_DIR / "chirps_v3"
    for year in (2023, 2024, 2025):
        for month in range(1, 13):
            name = f"chirps-v3.0.{year}.{month:02d}.tif"
            url = "https://data.chc.ucsb.edu/products/CHIRPS/v3.0/monthly/global/tifs/" + name
            download_file(url, chirps_dir / name)

    hydro_dir = BASE_DIR / "hydrosheds"
    urls = {
        "af_fdr_15s.zip": "https://data.hydrosheds.org/file/hydrosheds-v1-fdr/af_fdr_15s.zip",
        "af_acc_15s.zip": "https://data.hydrosheds.org/file/hydrosheds-v1-acc/af_acc_15s.zip",
    }
    for fname, url in urls.items():
        dest = hydro_dir / fname
        if download_file(url, dest):
            out = hydro_dir / dest.stem
            if not out.exists():
                print(f"  [EXTRACTION] {fname}")
                with zipfile.ZipFile(dest) as zf:
                    zf.extractall(out)
