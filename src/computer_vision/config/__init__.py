"""Project configuration: filesystem paths and other static settings."""

from computer_vision.config import paths
from computer_vision.config.paths import (
    DASHBOARDS_DIR,
    DATA_DIR,
    INTERIM_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    ROOT_DIR,
    ensure_data_dirs,
)

# The submodule is listed so the API docs (pdoc) include it
__all__ = [
    "DASHBOARDS_DIR",
    "DATA_DIR",
    "INTERIM_DIR",
    "MODELS_DIR",
    "PROCESSED_DIR",
    "RAW_DIR",
    "ROOT_DIR",
    "ensure_data_dirs",
    "paths",
]
