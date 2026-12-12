import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from computer_vision.models import backbones, training


def _separable(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    labels = torch.arange(n) % 2
    features = torch.randn(n, 8, generator=generator) + labels[:, None] * 3.0
    return features, labels


def test_train_head_learns() -> None:
    torch.manual_seed(0)
    train_x, train_y = _separable(64, seed=0)
    val_x, val_y = _separable(32, seed=1)
    head = nn.Linear(8, 2)
    history = training.train_head(
        head,
        train_x,
        train_y,
        val_x,
        val_y,
        epochs=20,
        lr=1e-2,
        weight_decay=0.0,
        batch_size=16,
        seed=0,
    )
    assert len(history) == 20
    assert history[-1].train_loss < history[0].train_loss
    assert history[-1].val_acc > 0.9


def test_evaluate() -> None:
    model = nn.Linear(8, 2)
    loader = DataLoader(TensorDataset(*_separable(10, seed=0)), batch_size=4)
    result = training.evaluate(model, loader, torch.device("cpu"))
    assert result.probs.shape == (10, 2)
    assert result.labels.shape == (10,)
    assert 0.0 <= result.accuracy <= 1.0


def test_extract_features_restores_the_head() -> None:
    model = backbones.build_model("resnet18", num_classes=2, pretrained=False)
    head = backbones.get_head(model)
    images = torch.randn(3, 3, 224, 224)
    loader = DataLoader(TensorDataset(images, torch.tensor([0, 1, 0])), batch_size=2)
    features, labels = training.extract_features(model, loader, torch.device("cpu"))
    assert features.shape == (3, 512)
    assert labels.tolist() == [0, 1, 0]
    assert backbones.get_head(model) is head


def test_warmup_cosine() -> None:
    optimizer = torch.optim.SGD(nn.Linear(2, 2).parameters(), lr=1.0)
    scheduler = training.warmup_cosine(optimizer, total_steps=10, warmup_steps=2)
    rates = []
    for _ in range(10):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert rates[0] == 0.5  # warm-up
    assert rates[1] == 1.0  # peak
    assert rates == rates[:2] + sorted(rates[2:], reverse=True)  # then decreasing
    assert rates[-1] < 0.1
