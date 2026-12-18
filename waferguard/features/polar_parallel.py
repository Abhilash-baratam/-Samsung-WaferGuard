import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from waferguard.features.polar import extract_polar_features

BASE = Path("data/processed")

FEATURE_COLUMNS = (
    [f"radial_{i:02d}" for i in range(10)]
    + [f"angular_{i:02d}" for i in range(16)]
    + ["line_ness"]
)


def extract_span(
    task: tuple[Path, int, int],
) -> NDArray[np.float32]:
    path, start, end = task

    maps = np.load(path, mmap_mode="r")

    result = np.zeros(
        (end - start, 27),
        dtype=np.float32,
    )

    for position, row in enumerate(range(start, end)):
        channels = maps[row]

        wafer = np.asarray(
            channels[0] + 2 * channels[1],
            dtype=np.uint8,
        )

        features = extract_polar_features(wafer)

        result[position, :10] = features["radial"]
        result[position, 10:26] = features["angular"]
        result[position, 26] = features["line_ness"]

    del maps

    return result


def extract_polar_parallel(
    memmap_path: Path,
    n: int,
    chunk: int = 4096,
    workers: int | None = None,
) -> pd.DataFrame:
    if n <= 0 or chunk <= 0:
        raise ValueError("Invalid extraction size")

    maps = np.load(memmap_path, mmap_mode="r")

    if maps.shape[1:] != (3, 64, 64):
        raise ValueError("Invalid wafer map shape")

    if n > len(maps):
        raise ValueError("Requested rows exceed dataset size")

    del maps

    tasks = [
        (memmap_path, start, min(start + chunk, n)) for start in range(0, n, chunk)
    ]

    worker_count = workers or min(os.cpu_count() or 1, 8)

    parts = []

    with ProcessPoolExecutor(max_workers=worker_count) as pool:
        for i, part in enumerate(
            pool.map(extract_span, tasks),
            start=1,
        ):
            parts.append(part)

            print(
                f"Completed chunk {i}/{len(tasks)}",
                flush=True,
            )

    values = np.concatenate(parts, axis=0)

    return pd.DataFrame(
        values,
        columns=FEATURE_COLUMNS,
    )


def main() -> None:
    start = perf_counter()

    index = (
        pd.read_parquet(BASE / "wafer_maps_index.parquet")
        .sort_values("row")
        .reset_index(drop=True)
    )

    n = len(index)

    assert n == 172950

    assert np.array_equal(
        index["row"].to_numpy(),
        np.arange(n),
    )

    assert index["wafer_id"].is_unique

    features = extract_polar_parallel(
        BASE / "wafer_maps.npy",
        n,
    )

    elapsed = perf_counter() - start

    assert features.shape == (n, 27)

    assert np.isfinite(features.to_numpy()).all()

    features.insert(0, "wafer_id", index["wafer_id"])

    features.to_parquet(
        BASE / "polar_features.parquet",
        index=False,
    )

    print("\n" + "=" * 60)
    print("POLAR EXTRACTION COMPLETED")
    print("=" * 60)
    print("Total wafers:", len(features))
    print("Polar features:", 27)
    print("Total columns:", len(features.columns))
    print(f"Execution time: {elapsed:.2f} seconds")
    print("Performance gate passed:", elapsed < 120)

    (BASE / "polar_runtime.txt").write_text(
        str(elapsed),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
