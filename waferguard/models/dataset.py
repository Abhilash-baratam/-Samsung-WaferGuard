from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

CLASSES = (
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Scratch",
    "none",
)

CLASS_TO_INDEX = {name: i for i, name in enumerate(CLASSES)}


def augment_wafer(image: torch.Tensor) -> torch.Tensor:
    image = image.clone()

    k = int(torch.randint(0, 4, (1,)).item())
    image = torch.rot90(image, k, dims=(1, 2))

    if torch.rand(1).item() < 0.5:
        image = torch.flip(image, dims=(2,))

    if torch.rand(1).item() < 0.5:
        image = torch.flip(image, dims=(1,))

    angle = float(torch.empty(1).uniform_(-15, 15).item())

    image = TF.rotate(
        image,
        angle=angle,
        interpolation=InterpolationMode.NEAREST,
        fill=0.0,
    )

    dropout = torch.rand_like(image[0]) < 0.01
    image[0] = torch.where(
        dropout,
        torch.zeros_like(image[0]),
        image[0],
    )

    return image.contiguous()


class MemmapWaferDataset(Dataset[tuple[torch.Tensor, int, str]]):
    def __init__(
        self,
        memmap_path: Path,
        index_path: Path,
        split: str = "train",
        augment: bool = False,
    ) -> None:
        if split not in {"train", "val", "test", "zero_day"}:
            raise ValueError(f"Invalid split: {split}")

        if augment and split != "train":
            raise ValueError("Augmentation is allowed only for training")

        self.memmap_path = memmap_path
        self.augment = augment

        index = pd.read_parquet(index_path)

        selected = index.loc[index["split"].astype(str) == split].reset_index(drop=True)

        self.rows = selected["row"].to_numpy(dtype=np.int64)

        self.wafer_ids = selected["wafer_id"].astype(str).tolist()

        names = selected["failure_type"].astype(str)

        if split == "zero_day":
            if not names.isin(["Near-full", "Random"]).all():
                raise ValueError("Invalid zero-day labels")

            self.labels = np.full(len(selected), -1, dtype=np.int64)
        else:
            mapped = names.map(CLASS_TO_INDEX)

            if mapped.isna().any():
                raise ValueError("Unknown class in known split")

            self.labels = mapped.to_numpy(dtype=np.int64)

        self._maps: np.ndarray[tuple[int, ...], np.dtype[np.uint8]] | None = None

        if len(self.rows) == 0:
            raise ValueError(f"Empty split: {split}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str]:
        if self._maps is None:
            self._maps = np.load(
                self.memmap_path,
                mmap_mode="r",
                allow_pickle=False,
            )

        array = np.array(
            self._maps[int(self.rows[index])],
            dtype=np.float32,
            copy=True,
        )

        array[2] /= 255.0

        image = torch.from_numpy(array)

        if self.augment:
            image = augment_wafer(image)

        return (
            image,
            int(self.labels[index]),
            self.wafer_ids[index],
        )

    def __getstate__(self) -> dict[str, object]:
        state = self.__dict__.copy()
        state["_maps"] = None
        return state


def make_balanced_sampler(
    dataset: MemmapWaferDataset,
    seed: int = 2026,
) -> WeightedRandomSampler:
    labels = dataset.labels

    if np.any(labels < 0):
        raise ValueError("Unknown classes cannot enter training sampler")

    counts = np.bincount(
        labels,
        minlength=len(CLASSES),
    )

    weights = 1.0 / counts[labels]

    generator = torch.Generator()
    generator.manual_seed(seed)

    return WeightedRandomSampler(
        weights=weights.tolist(),
        num_samples=len(dataset),
        replacement=True,
        generator=generator,
    )
