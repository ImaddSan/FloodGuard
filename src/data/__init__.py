"""Acquisition des données : téléchargements ouverts et jeu synthétique."""

from src.data.download import download_file, download_open_data
from src.data.synthetic import assign_communes, generate_dataset

__all__ = ["assign_communes", "download_file", "download_open_data", "generate_dataset"]
