"""Pretrained backbones for transfer learning: ResNet-18 and ViT-B/16 from torchvision.

Both are trained on ImageNet-1k. This module builds them with a new classification head and
decides which parameters are trained: only the head (feature extraction) or the head plus the
last blocks (fine-tuning).
"""

from collections.abc import Callable
from typing import Any, Literal

import torch
from PIL import Image
from torch import nn
from torchvision import transforms
from torchvision.models import ResNet, ResNet18_Weights, ViT_B_16_Weights, resnet18, vit_b_16
from torchvision.models.vision_transformer import VisionTransformer

ModelName = Literal["resnet18", "vit_b_16"]

# Every backbone available, in display order
MODEL_NAMES: tuple[ModelName, ...] = ("resnet18", "vit_b_16")

# Names shown in the dashboards and the guide
DISPLAY_NAMES: dict[ModelName, str] = {"resnet18": "ResNet-18", "vit_b_16": "ViT-B/16"}

# Pretrained weights: they also define the preprocessing the backbone expects
WEIGHTS: dict[ModelName, ResNet18_Weights | ViT_B_16_Weights] = {
    "resnet18": ResNet18_Weights.IMAGENET1K_V1,
    "vit_b_16": ViT_B_16_Weights.IMAGENET1K_V1,
}

# Mean and standard deviation of the ImageNet channels (red, green, blue)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Input side of both backbones (the ViT only accepts this size: 14 x 14 patches of 16 pixels)
IMAGE_SIZE = 224

Transform = Callable[[Image.Image], torch.Tensor]


# --8<-- [start:build]
def build_model(name: ModelName, num_classes: int, pretrained: bool = True) -> nn.Module:
    """Build a backbone with a new, randomly initialised classification head.

    Args:
        name: Backbone, see ``MODEL_NAMES``.
        num_classes: Number of output classes of the new head.
        pretrained: Load the ImageNet weights (downloaded once, then cached by torch). Tests
            use ``False``, so they need no network.

    Returns:
        The model, with the original 1,000-class ImageNet head replaced.
    """
    weights = WEIGHTS[name] if pretrained else None
    model: nn.Module  # torchvision has no type hints: annotate the result
    if name == "resnet18":
        model = resnet18(weights=weights)
        # The last layer, ``fc``, maps the 512 pooled features to the 1,000 ImageNet classes
        model.fc = nn.Linear(512, num_classes)
    else:
        model = vit_b_16(weights=weights)
        # ``heads.head`` maps the 768 features of the [CLS] token to the 1,000 ImageNet classes
        model.heads.head = nn.Linear(768, num_classes)
    return model


# --8<-- [end:build]


def get_head(model: nn.Module) -> nn.Module:
    """Return the classification head of a backbone."""
    head: nn.Module
    if isinstance(model, ResNet):
        head = model.fc
        return head
    if isinstance(model, VisionTransformer):
        head = model.heads.head
        return head
    raise TypeError(f"unsupported model: {type(model).__name__}")


def set_head(model: nn.Module, head: nn.Module) -> None:
    """Replace the classification head of a backbone."""
    if isinstance(model, ResNet):
        model.fc = head
    elif isinstance(model, VisionTransformer):
        model.heads.head = head
    else:
        raise TypeError(f"unsupported model: {type(model).__name__}")


def eval_transform(name: ModelName) -> Transform:
    """Return the preprocessing used to pretrain the backbone (resize 256, crop 224, normalise).

    Evaluation and feature extraction must see the images exactly as in the pretraining.
    """
    transform: Transform = WEIGHTS[name].transforms()
    return transform


# --8<-- [start:augment]
def train_transform() -> Transform:
    """Return the preprocessing for fine-tuning, with data augmentation.

    Every epoch sees a slightly different version of each image (random crop and zoom,
    horizontal flip), which reduces overfitting on a small dataset. The normalisation is the
    same as in the pretraining.
    """
    transform: Transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return transform


# --8<-- [end:augment]


# --8<-- [start:freeze]
def freeze_backbone(model: nn.Module) -> None:
    """Freeze every parameter except the head's (feature extraction).

    A frozen parameter gets no gradient, so the optimiser never changes it.
    """
    for param in model.parameters():
        param.requires_grad = False
    for param in get_head(model).parameters():
        param.requires_grad = True


def unfreeze_last_blocks(model: nn.Module) -> None:
    """Unfreeze the last block of the backbone, on top of the head (fine-tuning).

    The last block holds the most task-specific features, so it is the first one worth
    adapting; the earlier ones (edges, textures) stay as learned on ImageNet.
    """
    if isinstance(model, ResNet):
        blocks: list[nn.Module] = [model.layer4]
    elif isinstance(model, VisionTransformer):
        # The last encoder block and the layer norm applied after it
        blocks = [model.encoder.layers[-1], model.encoder.ln]
    else:
        raise TypeError(f"unsupported model: {type(model).__name__}")
    for block in blocks:
        for param in block.parameters():
            param.requires_grad = True


# --8<-- [end:freeze]


# --8<-- [start:groups]
def parameter_groups(model: nn.Module, lr_head: float, lr_backbone: float) -> list[dict[str, Any]]:
    """Split the trainable parameters in two groups with their own learning rate.

    The new head starts from scratch and needs a larger rate; the pretrained layers only need
    small corrections, and a large rate would destroy what they learned on ImageNet.

    Args:
        model: Backbone with its trainable parameters already chosen.
        lr_head: Learning rate of the head.
        lr_backbone: Learning rate of the unfrozen backbone layers.

    Returns:
        The groups, ready for a ``torch.optim`` optimiser.
    """
    head_ids = {id(param) for param in get_head(model).parameters()}
    trainable = [param for param in model.parameters() if param.requires_grad]
    head = [param for param in trainable if id(param) in head_ids]
    backbone = [param for param in trainable if id(param) not in head_ids]
    groups = [{"params": head, "lr": lr_head}]
    if backbone:
        groups.append({"params": backbone, "lr": lr_backbone})
    return groups


# --8<-- [end:groups]


# --8<-- [start:batchnorm]
def freeze_batchnorm_stats(model: nn.Module) -> None:
    """Put the frozen batch-norm layers in evaluation mode.

    ``model.train()`` makes batch norm update its running mean and variance with every batch,
    even if its weights are frozen. With small batches those statistics are noisy and would
    overwrite the good ones learned on ImageNet, so frozen layers keep using the stored ones.
    Call it after every ``model.train()``.
    """
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d) and not any(
            param.requires_grad for param in module.parameters()
        ):
            module.eval()


# --8<-- [end:batchnorm]


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Count the parameters of a model.

    Returns:
        Total parameters and trainable ones.
    """
    total = sum(param.numel() for param in model.parameters())
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    return total, trainable
