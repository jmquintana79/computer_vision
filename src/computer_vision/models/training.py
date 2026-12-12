"""Training loops for transfer learning: feature extraction and fine-tuning.

- **Feature extraction:** the frozen backbone turns every image into a feature vector once;
  only a linear head is then trained on those vectors, which takes seconds even on a CPU.
- **Fine-tuning:** the head (already trained) and the last block of the backbone are trained
  together on the images, with data augmentation and a smaller learning rate for the backbone.
"""

import math
import time
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
import torch
from torch import nn
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, TensorDataset

from computer_vision.models.backbones import (
    freeze_batchnorm_stats,
    get_head,
    parameter_groups,
    set_head,
)

Batch = tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class EpochStats:
    """Loss and accuracy of one epoch, on the training and validation sets."""

    epoch: int
    train_loss: float
    train_acc: float
    val_loss: float
    val_acc: float


@dataclass(frozen=True)
class Evaluation:
    """Predictions of a model on a dataset.

    Attributes:
        loss: Mean cross-entropy.
        accuracy: Fraction of correct predictions.
        probs: Class probabilities, shape ``(n_samples, n_classes)``.
        labels: True labels, shape ``(n_samples,)``.
    """

    loss: float
    accuracy: float
    probs: NDArray[np.float32]
    labels: NDArray[np.int64]


# --8<-- [start:extract]
@torch.inference_mode()
def extract_features(
    model: nn.Module, loader: Iterable[Batch], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the frozen backbone once over a dataset and keep its feature vectors.

    The head is temporarily replaced by an identity, so the model returns the features it
    would feed to the head: 512 values per image for ResNet-18, 768 for ViT-B/16.

    Args:
        model: Backbone with its head.
        loader: Batches of images and labels, preprocessed as in the pretraining.
        device: Device to run on.

    Returns:
        Features, shape ``(n_samples, n_features)``, and labels, shape ``(n_samples,)``.
    """
    head = get_head(model)
    set_head(model, nn.Identity())
    model.eval()
    try:
        features, labels = [], []
        for images, targets in loader:
            features.append(model(images.to(device)).cpu())
            labels.append(targets)
    finally:
        set_head(model, head)
    return torch.cat(features), torch.cat(labels)


# --8<-- [end:extract]


@torch.inference_mode()
def evaluate(model: nn.Module, loader: Iterable[Batch], device: torch.device) -> Evaluation:
    """Predict a dataset and measure the loss and the accuracy.

    Args:
        model: Model mapping a batch of inputs to class scores (logits).
        loader: Batches of inputs and labels.
        device: Device to run on.

    Returns:
        The evaluation.
    """
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    total_loss, probs, labels = 0.0, [], []
    for inputs, targets in loader:
        logits = model(inputs.to(device)).cpu()
        total_loss += float(loss_fn(logits, targets))
        probs.append(logits.softmax(dim=1))
        labels.append(targets)
    all_probs = torch.cat(probs).numpy()
    all_labels = torch.cat(labels).numpy()
    accuracy = float((all_probs.argmax(axis=1) == all_labels).mean())
    return Evaluation(total_loss / len(all_labels), accuracy, all_probs, all_labels)


# --8<-- [start:train_epoch]
def train_epoch(
    model: nn.Module,
    loader: Iterable[Batch],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scheduler: LambdaLR | None = None,
) -> tuple[float, float]:
    """Train a model for one epoch: forward, loss, backward and update, batch after batch.

    Args:
        model: Model mapping a batch of inputs to class scores (logits).
        loader: Batches of inputs and labels.
        optimizer: Optimiser holding the trainable parameters.
        device: Device to run on.
        scheduler: Learning rate schedule, stepped after every batch.

    Returns:
        Mean loss and accuracy over the epoch.
    """
    model.train()
    freeze_batchnorm_stats(model)
    loss_fn = nn.CrossEntropyLoss()
    total_loss, correct, seen = 0.0, 0, 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()  # gradients add up in PyTorch: clear the previous batch's
        logits = model(inputs)  # forward pass: class scores
        loss = loss_fn(logits, targets)  # cross-entropy against the true labels
        loss.backward()  # backward pass: gradient of every trainable parameter
        optimizer.step()  # update the parameters a small step against their gradient
        if scheduler is not None:
            scheduler.step()
        total_loss += float(loss) * len(targets)
        correct += int((logits.argmax(dim=1) == targets).sum())
        seen += len(targets)
    return total_loss / seen, correct / seen


# --8<-- [end:train_epoch]


# --8<-- [start:train_head]
def train_head(
    head: nn.Module,
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    val_features: torch.Tensor,
    val_labels: torch.Tensor,
    epochs: int,
    lr: float,
    weight_decay: float,
    batch_size: int,
    seed: int,
) -> list[EpochStats]:
    """Train a head on precomputed features (feature extraction).

    The backbone is not involved any more: each epoch only multiplies the stored vectors by the
    head's weights, so many epochs take a few seconds.

    Args:
        head: Head to train, e.g. ``nn.Linear(512, 2)``.
        train_features: Features of the training images.
        train_labels: Labels of the training images.
        val_features: Features of the validation images.
        val_labels: Labels of the validation images.
        epochs: Passes over the training features.
        lr: Learning rate.
        weight_decay: Weight decay (L2 regularisation) of AdamW.
        batch_size: Features per batch.
        seed: Random seed of the batch order.

    Returns:
        Loss and accuracy of every epoch.
    """
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(train_features, train_labels),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    val_loader = DataLoader(TensorDataset(val_features, val_labels), batch_size=256)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    cpu = torch.device("cpu")
    history = []
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_epoch(head, train_loader, optimizer, cpu)
        val = evaluate(head, val_loader, cpu)
        history.append(EpochStats(epoch, train_loss, train_acc, val.loss, val.accuracy))
    return history


# --8<-- [end:train_head]


# --8<-- [start:schedule]
def warmup_cosine(
    optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int
) -> LambdaLR:
    """Learning rate schedule: linear warm-up, then cosine decay to zero.

    The warm-up avoids large updates in the first batches, while the optimiser's statistics are
    still poor; the cosine decay makes the last updates small and precise.

    Args:
        optimizer: Optimiser whose learning rates are scaled.
        total_steps: Number of batches of the whole training.
        warmup_steps: Batches of linear warm-up.

    Returns:
        The scheduler, to step after every batch.
    """

    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, factor)


# --8<-- [end:schedule]


# --8<-- [start:fine_tune]
def fine_tune(
    model: nn.Module,
    train_loader: DataLoader[tuple[torch.Tensor, int]],
    val_loader: DataLoader[tuple[torch.Tensor, int]],
    epochs: int,
    lr_head: float,
    lr_backbone: float,
    weight_decay: float,
    device: torch.device,
) -> list[EpochStats]:
    """Fine-tune the trainable parameters of a model on the images.

    The trainable parameters (head and unfrozen blocks) must be chosen beforehand, and the
    head should already be trained: a random head would send large, meaningless gradients into
    the pretrained blocks in the first batches.

    Args:
        model: Backbone with its trainable parameters chosen.
        train_loader: Training images, with data augmentation.
        val_loader: Validation images, preprocessed as in the pretraining.
        epochs: Passes over the training images.
        lr_head: Peak learning rate of the head.
        lr_backbone: Peak learning rate of the unfrozen backbone blocks.
        weight_decay: Weight decay of AdamW.
        device: Device to run on.

    Returns:
        Loss and accuracy of every epoch.
    """
    groups = parameter_groups(model, lr_head=lr_head, lr_backbone=lr_backbone)
    optimizer = torch.optim.AdamW(groups, weight_decay=weight_decay)
    total_steps = epochs * len(train_loader)
    scheduler = warmup_cosine(optimizer, total_steps, warmup_steps=max(1, total_steps // 10))
    history = []
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, device, scheduler)
        val = evaluate(model, val_loader, device)
        history.append(EpochStats(epoch, train_loss, train_acc, val.loss, val.accuracy))
    return history


# --8<-- [end:fine_tune]


@torch.inference_mode()
def inference_time(model: nn.Module, loader: Iterable[Batch], device: torch.device) -> float:
    """Measure the mean prediction time per image of the whole model, in seconds.

    The first batch is run once untimed: PyTorch allocates memory and picks its kernels on the
    first call, which would inflate the measure.
    """
    model.eval()
    batches = list(loader)
    model(batches[0][0].to(device))
    elapsed, seen = 0.0, 0
    for images, _ in batches:
        start = time.perf_counter()
        model(images.to(device))
        elapsed += time.perf_counter() - start
        seen += len(images)
    return elapsed / seen
