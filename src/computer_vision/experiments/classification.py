"""Chapter 1 experiment: ResNet-18 vs ViT-B/16 with transfer learning on cats vs dogs.

Every backbone is trained with two strategies, one after the other:

1. **Feature extraction:** frozen backbone, linear head trained on the cached features.
2. **Fine-tuning:** starting from that trained head, the last block of the backbone is
   unfrozen and trained with the head on augmented images.

The results (metrics, training histories and validation predictions) are saved to the
chapter's results folder, from which the dashboard is built.
"""

import json
import logging
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from computer_vision.config import CHAPTER_01, PETS_DIR, results_dir
from computer_vision.data import pets
from computer_vision.models.backbones import (
    MODEL_NAMES,
    ModelName,
    Transform,
    build_model,
    count_parameters,
    eval_transform,
    freeze_backbone,
    get_head,
    train_transform,
    unfreeze_last_blocks,
)
from computer_vision.models.training import (
    EpochStats,
    Evaluation,
    evaluate,
    extract_features,
    fine_tune,
    inference_time,
    train_head,
)

logger = logging.getLogger(__name__)

Strategy = Literal["feature_extraction", "fine_tuning"]
STRATEGIES: tuple[Strategy, ...] = ("feature_extraction", "fine_tuning")

# Files of a results folder
METRICS_FILE = "metrics.json"
HISTORY_FILE = "history.parquet"
PREDICTIONS_FILE = "predictions.parquet"


def _default_lr_backbone() -> dict[str, float]:
    # The ViT is more sensitive than the ResNet to large updates of its pretrained weights
    return {"resnet18": 1e-4, "vit_b_16": 2e-5}


@dataclass(frozen=True)
class ExperimentConfig:
    """Settings of the experiment.

    Attributes:
        models: Backbones to compare.
        train_per_class: Training images per class (from the official ``trainval`` split).
        val_per_class: Validation images per class (from the official ``test`` split).
        head_epochs: Epochs of the head on the cached features (feature extraction).
        fine_tune_epochs: Epochs of fine-tuning on the images.
        batch_size: Images per batch.
        lr_head: Learning rate of the head during feature extraction.
        lr_fine_tune_head: Peak learning rate of the head during fine-tuning (it is already
            trained, so it only needs small corrections).
        lr_backbone: Peak learning rate of the unfrozen blocks, per backbone.
        weight_decay: Weight decay of AdamW.
        seed: Random seed of the sample, the head initialisation and the batch order.
        pretrained: Load the ImageNet weights (``False`` only in tests).
        device: Torch device, ``"cpu"`` or ``"cuda"``.
    """

    models: tuple[ModelName, ...] = MODEL_NAMES
    train_per_class: int = 100
    val_per_class: int = 50
    head_epochs: int = 15
    fine_tune_epochs: int = 3
    batch_size: int = 16
    lr_head: float = 1e-3
    lr_fine_tune_head: float = 3e-4
    lr_backbone: dict[str, float] = field(default_factory=_default_lr_backbone)
    weight_decay: float = 1e-2
    seed: int = 42
    pretrained: bool = True
    device: str = "cpu"


class DatasetFactory(Protocol):
    """Build the training or validation dataset with a given image transform."""

    def __call__(
        self, split: Literal["train", "val"], transform: Transform
    ) -> Dataset[tuple[torch.Tensor, int]]:
        """Return the dataset of a split, with its images passed through ``transform``."""
        ...


@dataclass(frozen=True)
class RunResult:
    """Result of one backbone trained with one strategy.

    Attributes:
        model: Backbone name.
        strategy: Training strategy.
        evaluation: Predictions on the validation set.
        history: Loss and accuracy of every epoch.
        total_params: Parameters of the whole model.
        trainable_params: Parameters updated by the strategy.
        train_seconds: Training time, feature extraction included.
        inference_seconds: Prediction time per image of the whole model.
    """

    model: ModelName
    strategy: Strategy
    evaluation: Evaluation
    history: list[EpochStats]
    total_params: int
    trainable_params: int
    train_seconds: float
    inference_seconds: float


def _loader(
    dataset: Dataset[tuple[torch.Tensor, int]], batch_size: int, shuffle: bool, seed: int
) -> DataLoader[tuple[torch.Tensor, int]]:
    # Single process: on macOS the worker processes cost more than they save on a small sample
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)


def run_backbone(
    name: ModelName, datasets: DatasetFactory, num_classes: int, config: ExperimentConfig
) -> list[RunResult]:
    """Train one backbone with both strategies and evaluate it.

    Args:
        name: Backbone name.
        datasets: Factory of the training and validation datasets.
        num_classes: Number of classes.
        config: Experiment settings.

    Returns:
        The feature extraction result and the fine-tuning one.
    """
    device = torch.device(config.device)
    torch.manual_seed(config.seed)
    model = build_model(name, num_classes, pretrained=config.pretrained).to(device)
    preprocess = eval_transform(name)
    train_eval = _loader(datasets("train", preprocess), config.batch_size, False, config.seed)
    val_eval = _loader(datasets("val", preprocess), config.batch_size, False, config.seed)

    # 1. Feature extraction: the frozen backbone runs once, then only the head is trained
    logger.info("%s: feature extraction", name)
    start = time.perf_counter()
    freeze_backbone(model)
    train_features, train_labels = extract_features(model, train_eval, device)
    val_features, val_labels = extract_features(model, val_eval, device)
    head = get_head(model).cpu()
    head_history = train_head(
        head,
        train_features,
        train_labels,
        val_features,
        val_labels,
        epochs=config.head_epochs,
        lr=config.lr_head,
        weight_decay=config.weight_decay,
        batch_size=config.batch_size,
        seed=config.seed,
    )
    head.to(device)
    extraction_seconds = time.perf_counter() - start
    total, trainable = count_parameters(model)
    extraction = RunResult(
        model=name,
        strategy="feature_extraction",
        evaluation=evaluate(model, val_eval, device),
        history=head_history,
        total_params=total,
        trainable_params=trainable,
        train_seconds=extraction_seconds,
        inference_seconds=inference_time(model, val_eval, device),
    )
    logger.info("%s: feature extraction accuracy %.3f", name, extraction.evaluation.accuracy)

    # 2. Fine-tuning: from the trained head, the last block is unfrozen and trained too
    logger.info("%s: fine-tuning", name)
    start = time.perf_counter()
    unfreeze_last_blocks(model)
    train_augmented = _loader(
        datasets("train", train_transform()), config.batch_size, True, config.seed
    )
    tune_history = fine_tune(
        model,
        train_augmented,
        val_eval,
        epochs=config.fine_tune_epochs,
        lr_head=config.lr_fine_tune_head,
        lr_backbone=config.lr_backbone[name],
        weight_decay=config.weight_decay,
        device=device,
    )
    tuning_seconds = time.perf_counter() - start
    total, trainable = count_parameters(model)
    tuning = RunResult(
        model=name,
        strategy="fine_tuning",
        evaluation=evaluate(model, val_eval, device),
        history=tune_history,
        total_params=total,
        trainable_params=trainable,
        # Fine-tuning starts from the feature extraction head, so it includes its cost
        train_seconds=extraction_seconds + tuning_seconds,
        inference_seconds=inference_time(model, val_eval, device),
    )
    logger.info("%s: fine-tuning accuracy %.3f", name, tuning.evaluation.accuracy)
    return [extraction, tuning]


def run_experiment(
    datasets: DatasetFactory, num_classes: int, config: ExperimentConfig
) -> list[RunResult]:
    """Train and evaluate every backbone of the configuration with both strategies."""
    results: list[RunResult] = []
    for name in config.models:
        results.extend(run_backbone(name, datasets, num_classes, config))
    return results


def save_results(
    results: Sequence[RunResult],
    config: ExperimentConfig,
    class_names: Sequence[str],
    output_dir: Path,
    image_paths: Sequence[str] | None = None,
    dataset: dict[str, Any] | None = None,
) -> None:
    """Save the metrics, the training histories and the validation predictions.

    Args:
        results: Results of the experiment.
        config: Experiment settings.
        class_names: Class names, in label order.
        output_dir: Folder to write to (created if needed).
        image_paths: File of every validation image, in dataset order (shown by the dashboard).
        dataset: Description of the dataset, stored as is in the metrics.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    runs = [
        {
            "model": result.model,
            "strategy": result.strategy,
            "accuracy": result.evaluation.accuracy,
            "loss": result.evaluation.loss,
            "total_params": result.total_params,
            "trainable_params": result.trainable_params,
            "train_seconds": result.train_seconds,
            "inference_ms": result.inference_seconds * 1000,
        }
        for result in results
    ]
    metrics = {
        "config": asdict(config),
        "class_names": list(class_names),
        "dataset": dataset or {},
        "runs": runs,
    }
    (output_dir / METRICS_FILE).write_text(json.dumps(metrics, indent=2, ensure_ascii=False))

    history = pd.DataFrame(
        [
            {"model": result.model, "strategy": result.strategy, **asdict(stats)}
            for result in results
            for stats in result.history
        ]
    )
    history.to_parquet(output_dir / HISTORY_FILE, index=False)

    frames = []
    for result in results:
        probs = result.evaluation.probs
        frame = pd.DataFrame(
            {
                "sample": np.arange(len(probs)),
                "model": result.model,
                "strategy": result.strategy,
                "label": result.evaluation.labels,
                "pred": probs.argmax(axis=1),
                "confidence": probs.max(axis=1),
            }
        )
        if image_paths is not None:
            frame["image_path"] = list(image_paths)
        frames.append(frame)
    pd.concat(frames, ignore_index=True).to_parquet(output_dir / PREDICTIONS_FILE, index=False)


@dataclass(frozen=True)
class SavedResults:
    """Results read back from a results folder."""

    metrics: dict[str, Any]
    history: pd.DataFrame
    predictions: pd.DataFrame


def load_results(output_dir: Path) -> SavedResults:
    """Read the results saved by ``save_results``."""
    return SavedResults(
        metrics=json.loads((output_dir / METRICS_FILE).read_text()),
        history=pd.read_parquet(output_dir / HISTORY_FILE),
        predictions=pd.read_parquet(output_dir / PREDICTIONS_FILE),
    )


def run_pets(
    config: ExperimentConfig,
    root: Path = PETS_DIR,
    output_dir: Path | None = None,
) -> list[RunResult]:
    """Run the experiment on a balanced sample of Oxford-IIIT Pet and save the results.

    Args:
        config: Experiment settings.
        root: Dataset folder (downloaded there if missing, about 800 MB).
        output_dir: Results folder; defaults to the chapter's.

    Returns:
        Results of the experiment.
    """
    pets.download(root)
    train_records = pets.balanced_sample(
        pets.read_split("trainval", root), config.train_per_class, config.seed
    )
    val_records = pets.balanced_sample(
        pets.read_split("test", root), config.val_per_class, config.seed
    )
    records = {"train": train_records, "val": val_records}

    def datasets(
        split: Literal["train", "val"], transform: Transform
    ) -> Dataset[tuple[torch.Tensor, int]]:
        return pets.PetsDataset(records[split], transform, root)

    results = run_experiment(datasets, len(pets.CLASS_NAMES), config)
    val_dataset = pets.PetsDataset(val_records, eval_transform(config.models[0]), root)
    save_results(
        results,
        config,
        pets.CLASS_NAMES,
        output_dir or results_dir(CHAPTER_01),
        image_paths=[str(val_dataset.image_path(i)) for i in range(len(val_dataset))],
        dataset={
            "name": "Oxford-IIIT Pet",
            "train_images": len(train_records),
            "val_images": len(val_records),
            "val_breeds": [record.breed for record in val_records],
        },
    )
    return results
