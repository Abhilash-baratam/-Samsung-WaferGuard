from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from waferguard.models.dataset import (
    CLASSES,
    MemmapWaferDataset,
    make_balanced_sampler,
)


def main() -> None:
    base = Path("data/processed")

    datasets = {}

    for split in ("train", "val", "test", "zero_day"):
        dataset = MemmapWaferDataset(
            memmap_path=base / "wafer_maps.npy",
            index_path=base / "wafer_maps_index.parquet",
            split=split,
            augment=split == "train",
        )

        datasets[split] = dataset

        image, label, wafer_id = dataset[0]

        assert tuple(image.shape) == (3, 64, 64)
        assert float(image.min()) >= 0.0
        assert float(image.max()) <= 1.0

        print(f"{split}: {len(dataset):,} wafers")
        print(f"  Shape={tuple(image.shape)}, label={label}, ID={wafer_id}")

    train = datasets["train"]

    sampler = make_balanced_sampler(train)

    loader = DataLoader(
        train,
        batch_size=64,
        sampler=sampler,
        num_workers=0,
    )

    images, labels, wafer_ids = next(iter(loader))

    assert tuple(images.shape) == (64, 3, 64, 64)
    assert len(labels) == 64
    assert len(wafer_ids) == 64

    sampled = np.fromiter(
        iter(sampler),
        dtype=np.int64,
        count=len(train),
    )

    counts = np.bincount(
        train.labels[sampled],
        minlength=len(CLASSES),
    )

    print("\nBalanced sampler distribution:")

    for name, count in zip(CLASSES, counts, strict=True):
        print(f"{name:12s}: {count:,}")

    print("\nBatch shape:", tuple(images.shape))
    print("Dataset verification PASSED")


if __name__ == "__main__":
    main()
