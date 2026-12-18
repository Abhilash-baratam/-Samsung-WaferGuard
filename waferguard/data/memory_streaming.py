import gc
from collections.abc import Iterator
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import psutil
from numpy.typing import NDArray

BASE = Path("data/processed")


def iter_wafer_batches(
    index_df: pd.DataFrame,
    batch_size: int = 256,
    memmap_path: Path = BASE / "wafer_maps.npy",
) -> Iterator[
    tuple[
        NDArray[np.float32],
        list[str],
        list[str],
    ]
]:
    if batch_size <= 0:
        raise ValueError("Batch size must be positive")

    for start in range(0, len(index_df), batch_size):
        batch = index_df.iloc[start : start + batch_size]

        rows = batch["row"].to_numpy(dtype=np.int64)

        maps = np.load(
            memmap_path,
            mmap_mode="r",
        )

        images = np.asarray(
            maps[rows],
            dtype=np.float32,
        )

        del maps

        images[:, 2] /= 255.0

        labels = [str(value) for value in batch["failure_type"]]

        wafer_ids = [str(value) for value in batch["wafer_id"]]

        yield images, labels, wafer_ids


def main() -> None:
    start = perf_counter()

    process = psutil.Process()

    index = pd.read_parquet(BASE / "wafer_maps_index.parquet").sort_values("row")

    gc.collect()

    initial_rss = process.memory_info().rss
    peak_rss = initial_rss

    total = 0
    checksum = 0.0

    for images, labels, wafer_ids in iter_wafer_batches(
        index,
        batch_size=256,
    ):
        assert images.shape[1:] == (3, 64, 64)
        assert len(images) == len(labels)
        assert len(images) == len(wafer_ids)

        checksum += float(images[:, 1].sum())

        total += len(images)

        peak_rss = max(
            peak_rss,
            process.memory_info().rss,
        )

    if hasattr(process.memory_info(), "peak_wset"):
        peak_rss = max(
            peak_rss,
            int(process.memory_info().peak_wset),
        )

    peak_mb = peak_rss / 1024**2

    assert total == len(index)

    print("=" * 60)
    print("MEMMAP STREAMING VALIDATION")
    print("=" * 60)
    print("Total wafers streamed:", total)
    print("Batch size: 256")
    print("Defect pixel checksum:", checksum)
    print(f"Initial RSS: {initial_rss / 1024**2:.2f} MB")
    print(f"Peak RSS: {peak_mb:.2f} MB")
    print(f"Elapsed: {perf_counter() - start:.2f} seconds")
    print("Memory gate passed:", peak_rss < 1_000_000_000)

    (BASE / "streaming_rss.txt").write_text(
        str(peak_rss),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
