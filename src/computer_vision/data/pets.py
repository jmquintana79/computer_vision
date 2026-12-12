"""Oxford-IIIT Pet dataset: photos of 37 cat and dog breeds (Visual Geometry Group, Oxford).

Chapter 1 uses it as a binary problem, cat vs dog. The archives are downloaded once with
torchvision; the images and the split files are then read directly, so every record keeps its
image path (the dashboards show the images the models got wrong).

Files after the download (``root/oxford-iiit-pet``)::

    images/Abyssinian_1.jpg ...
    annotations/trainval.txt      # "<image id> <breed id> <species> <breed index>" per line
    annotations/test.txt          # species: 1 = cat, 2 = dog
"""

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.datasets import OxfordIIITPet

from computer_vision.config import PETS_DIR

# Class names, in label order (the species column of the split files minus one)
CLASS_NAMES: tuple[str, ...] = ("cat", "dog")

Split = Literal["trainval", "test"]

# Image transform: a PIL image in, a normalised (3, H, W) tensor out
Transform = Callable[[Image.Image], torch.Tensor]


@dataclass(frozen=True)
class PetRecord:
    """One image of the dataset.

    Attributes:
        image_id: File name without extension, e.g. ``"Abyssinian_1"``.
        label: Index in ``CLASS_NAMES`` (0 cat, 1 dog).
        breed: Breed name, taken from the image id, e.g. ``"Abyssinian"``.
    """

    image_id: str
    label: int
    breed: str


def base_dir(root: Path = PETS_DIR) -> Path:
    """Return the folder that holds the extracted ``images/`` and ``annotations/``."""
    return root / "oxford-iiit-pet"


def download(root: Path = PETS_DIR) -> Path:
    """Download and extract the dataset if it is not there yet (about 800 MB).

    Args:
        root: Folder where the archives are extracted.

    Returns:
        The dataset folder, see ``base_dir``.
    """
    # torchvision checks the existing files and only downloads what is missing
    OxfordIIITPet(root=str(root), split="trainval", download=True)
    return base_dir(root)


def read_split(split: Split, root: Path = PETS_DIR) -> list[PetRecord]:
    """Read the records of an official split.

    Args:
        split: ``"trainval"`` (3,680 images) or ``"test"`` (3,669 images).
        root: Dataset root folder.

    Returns:
        The records in file order.
    """
    lines = (base_dir(root) / "annotations" / f"{split}.txt").read_text().splitlines()
    records = []
    for line in lines:
        if not line.strip() or line.startswith("#"):
            continue
        image_id, _, species, _ = line.split()
        breed = image_id.rsplit("_", 1)[0]
        records.append(PetRecord(image_id=image_id, label=int(species) - 1, breed=breed))
    return records


def balanced_sample(records: Sequence[PetRecord], per_class: int, seed: int) -> list[PetRecord]:
    """Pick the same number of random records of every class.

    A small balanced sample keeps the CPU training short and makes the accuracy easy to read
    (50 % is chance level).

    Args:
        records: Records to sample from.
        per_class: Records of each class.
        seed: Random seed, so the sample is reproducible.

    Returns:
        The sample, shuffled.

    Raises:
        ValueError: If a class has fewer than ``per_class`` records.
    """
    rng = random.Random(seed)
    sample: list[PetRecord] = []
    for label in range(len(CLASS_NAMES)):
        candidates = [record for record in records if record.label == label]
        if len(candidates) < per_class:
            raise ValueError(f"class {label} has {len(candidates)} records, {per_class} requested")
        sample.extend(rng.sample(candidates, per_class))
    rng.shuffle(sample)
    return sample


class PetsDataset(Dataset[tuple[torch.Tensor, int]]):
    """PyTorch dataset over a list of records.

    Args:
        records: Images of the dataset.
        transform: Transform applied to every image (resize, crop, normalise...).
        root: Dataset root folder.
    """

    def __init__(
        self, records: Sequence[PetRecord], transform: Transform, root: Path = PETS_DIR
    ) -> None:
        self.records = list(records)
        self.transform = transform
        self.images_dir = base_dir(root) / "images"

    def __len__(self) -> int:
        """Return the number of images."""
        return len(self.records)

    def image_path(self, index: int) -> Path:
        """Return the file of an image."""
        return self.images_dir / f"{self.records[index].image_id}.jpg"

    # --8<-- [start:getitem]
    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        """Load an image and return it transformed, with its label."""
        # A few images are grayscale or have an alpha channel: the models expect 3 channels
        image = Image.open(self.image_path(index)).convert("RGB")
        return self.transform(image), self.records[index].label

    # --8<-- [end:getitem]
