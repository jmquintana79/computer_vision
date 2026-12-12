"""Chapter 1 tasks for pyinvoke: transfer learning with ResNet-18 and ViT-B/16.

Examples::

    invoke classification.run                         # both models, default sample (~10 min on CPU)
    invoke classification.run --models resnet18       # only one model
    invoke classification.run --train-per-class 50 --fine-tune-epochs 2
"""

# %% IMPORTS

from invoke.context import Context
from invoke.tasks import task

# %% TASKS


@task(
    help={
        "models": "Backbones separated by commas: resnet18, vit_b_16 (default: both).",
        "train_per_class": "Training images per class (default: 100).",
        "val_per_class": "Validation images per class (default: 50).",
        "fine_tune_epochs": "Fine-tuning epochs (default: 3).",
        "device": "Torch device (default: cpu).",
    }
)
def run(
    ctx: Context,
    models: str = "resnet18,vit_b_16",
    train_per_class: int = 100,
    val_per_class: int = 50,
    fine_tune_epochs: int = 3,
    device: str = "cpu",
) -> None:
    """Download the data, train and evaluate both strategies, and build the dashboard."""
    ctx.run(
        "poetry run computer-vision classification"
        f" --models {models.replace(',', ' ')}"
        f" --train-per-class {train_per_class} --val-per-class {val_per_class}"
        f" --fine-tune-epochs {fine_tune_epochs} --device {device}"
    )
