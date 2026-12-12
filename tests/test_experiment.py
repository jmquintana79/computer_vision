from pathlib import Path

import pytest

from computer_vision.experiments import classification
from computer_vision.experiments.classification import ExperimentConfig
from computer_vision.visualization import dashboards
from tests.conftest import FakeSplits

CONFIG = ExperimentConfig(
    models=("resnet18",),
    head_epochs=2,
    fine_tune_epochs=1,
    batch_size=2,
    pretrained=False,
)


@pytest.fixture(scope="module")
def results(tmp_path_factory: pytest.TempPathFactory) -> Path:
    output = tmp_path_factory.mktemp("results")
    runs = classification.run_experiment(FakeSplits(size=4), num_classes=2, config=CONFIG)
    classification.save_results(runs, CONFIG, ("cat", "dog"), output, dataset={"name": "fake"})
    return output


def test_both_strategies(results: Path) -> None:
    saved = classification.load_results(results)
    runs = {(run["model"], run["strategy"]): run for run in saved.metrics["runs"]}
    assert set(runs) == {("resnet18", "feature_extraction"), ("resnet18", "fine_tuning")}
    extraction = runs["resnet18", "feature_extraction"]
    tuning = runs["resnet18", "fine_tuning"]
    assert extraction["trainable_params"] == 512 * 2 + 2  # only the linear head
    assert extraction["trainable_params"] < tuning["trainable_params"] < tuning["total_params"]
    assert len(saved.history) == CONFIG.head_epochs + CONFIG.fine_tune_epochs
    assert len(saved.predictions) == 2 * 4


def test_dashboard(results: Path, tmp_path: Path) -> None:
    output = dashboards.build_classification_dashboard(results, tmp_path / "chapter.html")
    page = output.read_text()
    assert "ResNet-18" in page
    assert "Extracción de características" in page
    assert "data:image/png;base64" in page


def test_number_format() -> None:
    assert dashboards._number(1234567.891, 2) == "1.234.567,89"


@pytest.mark.slow
def test_real_sample(tmp_path: Path) -> None:
    """Both models on 10 real images per class, pretrained (downloads data and weights)."""
    config = ExperimentConfig(
        train_per_class=10, val_per_class=10, head_epochs=15, fine_tune_epochs=1, batch_size=4
    )
    runs = classification.run_pets(config, output_dir=tmp_path)
    assert len(runs) == 4
    # Pretrained features separate cats from dogs well above chance (50 %) even with 20 images
    assert all(run.evaluation.accuracy >= 0.75 for run in runs)
    assert (tmp_path / classification.PREDICTIONS_FILE).is_file()


def test_rate_format() -> None:
    assert dashboards._rate(1e-3) == "10<sup>-3</sup>"
    assert dashboards._rate(2.5e-5) == "2,5·10<sup>-5</sup>"
