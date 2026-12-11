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

# Generated HTML dashboards
DASHBOARDS_DIR: Path = ROOT_DIR / "dashboards"


def ensure_data_dirs() -> None:
    """Create the data folders if they do not exist yet."""
    for path in (RAW_DIR, INTERIM_DIR, PROCESSED_DIR, MODELS_DIR):
        path.mkdir(parents=True, exist_ok=True)
