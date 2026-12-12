"""Shared fixtures: a tiny fake Oxford-IIIT Pet folder and synthetic datasets (no network)."""

from pathlib import Path
from typing import Literal

import pytest
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.datasets import FakeData

from computer_vision.models.backbones import Transform

# Breeds of the fake dataset: (name, species) with species 1 = cat, 2 = dog
BREEDS = (("Bengal", 1), ("Persian", 1), ("beagle", 2), ("pug", 2))


@pytest.fixture
def pets_root(tmp_path: Path) -> Path:
    """Fake dataset with the real layout: 3 images per breed in each official split."""
    base = tmp_path / "oxford-iiit-pet"
    (base / "images").mkdir(parents=True)
    (base / "annotations").mkdir()
    for split, offset in (("trainval", 0), ("test", 100)):
        lines = ["#Image CLASS-ID SPECIES BREED ID"]
        for breed_id, (breed, species) in enumerate(BREEDS, start=1):
            for number in range(offset, offset + 3):
                image_id = f"{breed}_{number}"
                # Grayscale on purpose: the dataset must convert it to RGB
                Image.new("L", (40, 30), color=number).save(base / "images" / f"{image_id}.jpg")
                lines.append(f"{image_id} {breed_id} {species} {breed_id}")
        (base / "annotations" / f"{split}.txt").write_text("\n".join(lines) + "\n")
    return tmp_path


class FakeSplits:
    """Dataset factory of random images, different for the training and validation splits."""

    def __init__(self, size: int = 4) -> None:
        self.size = size

    def __call__(
        self, split: Literal["train", "val"], transform: Transform
    ) -> Dataset[tuple[torch.Tensor, int]]:
        offset = 0 if split == "train" else 1000
        dataset: Dataset[tuple[torch.Tensor, int]] = FakeData(
            size=self.size,
            image_size=(3, 32, 32),
            num_classes=2,
            transform=transform,
            random_offset=offset,
        )
        return dataset


@pytest.fixture
def fake_splits() -> FakeSplits:
    """Factory of tiny random training and validation datasets."""
    return FakeSplits()
