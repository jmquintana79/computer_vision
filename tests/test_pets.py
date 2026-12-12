from pathlib import Path

import pytest
import torch

from computer_vision.data import pets


def test_read_split(pets_root: Path) -> None:
    records = pets.read_split("trainval", pets_root)
    assert len(records) == 12
    assert records[0] == pets.PetRecord("Bengal_0", label=0, breed="Bengal")
    assert {record.label for record in records if record.breed == "pug"} == {1}


def test_breed_with_underscores(pets_root: Path) -> None:
    lines = (pets.base_dir(pets_root) / "annotations" / "test.txt").read_text()
    path = pets.base_dir(pets_root) / "annotations" / "test.txt"
    path.write_text(lines + "american_pit_bull_terrier_1 3 2 3\n")
    assert pets.read_split("test", pets_root)[-1].breed == "american_pit_bull_terrier"


def test_balanced_sample(pets_root: Path) -> None:
    records = pets.read_split("trainval", pets_root)
    sample = pets.balanced_sample(records, per_class=4, seed=0)
    assert [record.label for record in sample].count(0) == 4
    assert [record.label for record in sample].count(1) == 4
    assert sample == pets.balanced_sample(records, per_class=4, seed=0)


def test_balanced_sample_too_large(pets_root: Path) -> None:
    with pytest.raises(ValueError):
        pets.balanced_sample(pets.read_split("trainval", pets_root), per_class=7, seed=0)


def test_dataset_converts_to_rgb(pets_root: Path) -> None:
    records = pets.read_split("test", pets_root)[:2]
    dataset = pets.PetsDataset(
        records, lambda image: torch.tensor(image.size + (len(image.getbands()),)), pets_root
    )
    image, label = dataset[0]
    assert image.tolist() == [40, 30, 3]
    assert label == 0
    assert dataset.image_path(1).name == "Bengal_101.jpg"
