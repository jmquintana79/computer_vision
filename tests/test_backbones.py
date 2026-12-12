import pytest
import torch
from torch import nn

from computer_vision.models import backbones
from computer_vision.models.backbones import ModelName

MODELS: tuple[ModelName, ...] = backbones.MODEL_NAMES


@pytest.fixture(scope="module", params=MODELS)
def model(request: pytest.FixtureRequest) -> nn.Module:
    # No pretrained weights: no download, same architecture
    return backbones.build_model(request.param, num_classes=3, pretrained=False)


def test_new_head(model: nn.Module) -> None:
    model.eval()
    with torch.inference_mode():
        logits = model(torch.randn(2, 3, 224, 224))
    assert logits.shape == (2, 3)
    assert isinstance(backbones.get_head(model), nn.Linear)


def test_freeze_backbone_leaves_only_the_head(model: nn.Module) -> None:
    backbones.freeze_backbone(model)
    head_params = sum(p.numel() for p in backbones.get_head(model).parameters())
    total, trainable = backbones.count_parameters(model)
    assert trainable == head_params
    assert total > 1_000_000


def test_unfreeze_last_blocks_adds_parameters(model: nn.Module) -> None:
    backbones.freeze_backbone(model)
    _, head_only = backbones.count_parameters(model)
    backbones.unfreeze_last_blocks(model)
    total, trainable = backbones.count_parameters(model)
    assert head_only < trainable < total


def test_parameter_groups(model: nn.Module) -> None:
    backbones.freeze_backbone(model)
    assert len(backbones.parameter_groups(model, lr_head=1e-3, lr_backbone=1e-5)) == 1
    backbones.unfreeze_last_blocks(model)
    head, backbone = backbones.parameter_groups(model, lr_head=1e-3, lr_backbone=1e-5)
    assert (head["lr"], backbone["lr"]) == (1e-3, 1e-5)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert sum(p.numel() for p in head["params"] + backbone["params"]) == trainable


def test_freeze_batchnorm_stats() -> None:
    model = backbones.build_model("resnet18", num_classes=2, pretrained=False)
    backbones.freeze_backbone(model)
    backbones.unfreeze_last_blocks(model)
    model.train()
    backbones.freeze_batchnorm_stats(model)
    assert not model.bn1.training  # frozen stem
    assert model.layer4[0].bn1.training  # unfrozen last block


def test_set_head_rejects_other_models() -> None:
    with pytest.raises(TypeError):
        backbones.set_head(nn.Linear(2, 2), nn.Identity())


def test_transforms() -> None:
    from PIL import Image

    image = Image.new("RGB", (300, 260))
    assert backbones.eval_transform("vit_b_16")(image).shape == (3, 224, 224)
    assert backbones.train_transform()(image).shape == (3, 224, 224)
