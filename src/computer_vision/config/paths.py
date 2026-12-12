"""Filesystem paths used across the project.

All paths are derived from the project root, so they work regardless of the
current working directory. The data root can be overridden with the
``COMPUTER_VISION_DATA_DIR`` environment variable (e.g. to keep data on another disk).
"""

import os
from pathlib import Path

# Project root: <root>/src/computer_vision/config/paths.py -> parents[3] == <root>
ROOT_DIR: Path = Path(__file__).resolve().parents[3]

# Root folder for every dataset handled by the project
DATA_DIR: Path = Path(os.environ.get("COMPUTER_VISION_DATA_DIR", ROOT_DIR / "data"))

# Original images and annotations, exactly as downloaded (never modified)
RAW_DIR: Path = DATA_DIR / "raw"

# Intermediate transformations (resized, cleaned or split data)
INTERIM_DIR: Path = DATA_DIR / "interim"

# Final datasets ready for training and evaluation
PROCESSED_DIR: Path = DATA_DIR / "processed"

# Trained models and their artifacts
MODELS_DIR: Path = DATA_DIR / "models"

# Metrics, training histories and predictions of every experiment, one folder per chapter
RESULTS_DIR: Path = DATA_DIR / "results"

# Oxford-IIIT Pet dataset (37 cat and dog breeds), used in chapter 1
PETS_DIR: Path = RAW_DIR / "oxford_pets"

# Generated HTML dashboards, one per chapter
DASHBOARDS_DIR: Path = ROOT_DIR / "dashboards"

# Chapter slugs: the name of the guide page, the dashboard and the results folder
CHAPTER_01: str = "01_clasificacion"


def results_dir(chapter: str) -> Path:
    """Return the results folder of a chapter (not created).

    Args:
        chapter: Chapter slug, e.g. ``CHAPTER_01``.

    Returns:
        Path of the folder holding the chapter's experiment results.
    """
    return RESULTS_DIR / chapter


def ensure_data_dirs() -> None:
    """Create the data folders if they do not exist yet."""
    for path in (RAW_DIR, INTERIM_DIR, PROCESSED_DIR, MODELS_DIR, RESULTS_DIR):
        path.mkdir(parents=True, exist_ok=True)
