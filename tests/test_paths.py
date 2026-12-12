from pathlib import Path

import pytest

from computer_vision.config import paths


def test_root_holds_pyproject() -> None:
    assert (paths.ROOT_DIR / "pyproject.toml").is_file()


def test_ensure_data_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("RAW_DIR", "INTERIM_DIR", "PROCESSED_DIR", "MODELS_DIR", "RESULTS_DIR"):
        monkeypatch.setattr(paths, name, tmp_path / name.lower())
    paths.ensure_data_dirs()
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "interim_dir",
        "models_dir",
        "processed_dir",
        "raw_dir",
        "results_dir",
    ]
