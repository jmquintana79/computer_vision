"""Project configuration: filesystem paths and other static settings."""

from computer_vision.config import paths
from computer_vision.config.paths import (
    CHAPTER_01,
    DASHBOARDS_DIR,
    DATA_DIR,
    INTERIM_DIR,
    MODELS_DIR,
    PETS_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    RESULTS_DIR,
    ROOT_DIR,
    ensure_data_dirs,
    results_dir,
)

# The submodule is listed so the API docs (pdoc) include it
__all__ = [
    "CHAPTER_01",
    "DASHBOARDS_DIR",
    "DATA_DIR",
    "INTERIM_DIR",
    "MODELS_DIR",
    "PETS_DIR",
    "PROCESSED_DIR",
    "RAW_DIR",
    "RESULTS_DIR",
    "ROOT_DIR",
    "ensure_data_dirs",
    "paths",
    "results_dir",
]
