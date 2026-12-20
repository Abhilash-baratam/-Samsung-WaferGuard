from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from waferguard.models.dataset import (
    MemmapWaferDataset,
    augment_wafer,
    make_balanced_sampler,
)


@pytest.fixture
def dataset_files(
    tmp_path: Path,
) -> tuple[Path, Path]:
    maps = np.zeros(
        (6, 3, 64, 64),
        dtype=np.uint8,
    )

    maps[:, 0, 8:56, 8:56] = 1
    maps[:, 2, 8:56, 8:56] = 128

    maps[0, 0, 30:34, 30:34] = 0
    maps[0, 1, 30:34, 30:34] = 1

    map_path = tmp_path / "wafer_maps.npy"
    np.save(map_path, maps)

    index = pd.DataFrame(
        {
            "row": list(range(6)),
            "wafer_id": [f"W{i}" for i in range(6)],
            "failure_type": [
                "Center",
                "none",
                "none",
                "Donut",
                "Scratch",
                "Random",
            ],
            "split": [
                "train",
                "train",
                "train",
                "val",
                "test",
                "zero_day",
            ],
        }
    )

    index_path = tmp_path / "index.parquet"
    index.to_parquet(index_path)

    return map_path, index_path


def test_dataset_length(
    dataset_files: tuple[Path, Path],
) -> None:
    dataset = MemmapWaferDataset(*dataset_files, split="train")

    assert len(dataset) == 3


def test_dataset_sample(
    dataset_files: tuple[Path, Path],
) -> None:
    dataset = MemmapWaferDataset(*dataset_files, split="train")

    image, label, wafer_id = dataset[0]

    assert image.shape == (3, 64, 64)
    assert image.dtype == torch.float32
    assert label == 0
    assert wafer_id == "W0"
    assert float(image.max()) <= 1.0


def test_augmentation() -> None:
    image = torch.zeros((3, 64, 64))

    image[0, 8:56, 8:56] = 1
    image[2, 8:56, 8:56] = 0.5

    image[0, 30:34, 30:34] = 0
    image[1, 30:34, 30:34] = 1

    original = image.clone()

    for _ in range(10):
        result = augment_wafer(image)

        assert result.shape == image.shape

        assert torch.all((result[:2] == 0) | (result[:2] == 1))

        assert not torch.any((result[0] == 1) & (result[1] == 1))

    assert torch.equal(image, original)


def test_balanced_sampler(
    dataset_files: tuple[Path, Path],
) -> None:
    dataset = MemmapWaferDataset(*dataset_files, split="train")

    sampler = make_balanced_sampler(dataset)

    assert len(sampler) == len(dataset)

    weights = sampler.weights.numpy()

    assert np.allclose(
        weights,
        [1.0, 0.5, 0.5],
    )


def test_zero_day(
    dataset_files: tuple[Path, Path],
) -> None:
    dataset = MemmapWaferDataset(*dataset_files, split="zero_day")

    assert dataset[0][1] == -1

    with pytest.raises(ValueError):
        make_balanced_sampler(dataset)


def test_no_validation_augmentation(
    dataset_files: tuple[Path, Path],
) -> None:
    with pytest.raises(ValueError):
        MemmapWaferDataset(
            *dataset_files,
            split="val",
            augment=True,
        )


def test_invalid_split(
    dataset_files: tuple[Path, Path],
) -> None:
    with pytest.raises(ValueError):
        MemmapWaferDataset(
            *dataset_files,
            split="invalid",
        )


def test_memmap_worker_state(
    dataset_files: tuple[Path, Path],
) -> None:
    dataset = MemmapWaferDataset(*dataset_files, split="train")

    dataset[0]

    assert dataset.__getstate__()["_maps"] is None
