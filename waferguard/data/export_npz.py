from pathlib import Path

import numpy as np
import pandas as pd


def export_npz() -> None:

    folder = Path("data/processed")

    print("Opening Memmap...")

    X = np.load(folder / "wafer_maps.npy", mmap_mode="r")

    index = pd.read_parquet(folder / "wafer_maps_index.parquet")

    index = index.sort_values("row")

    y = index["failure_type"].to_numpy(dtype=str)

    wafer_id = index["wafer_id"].to_numpy(dtype=str)

    assert len(X) == len(y) == len(wafer_id)

    assert np.array_equal(index["row"].to_numpy(), np.arange(len(X)))

    output = folder / "wafer_maps.npz"

    print("Compressing dataset...")

    np.savez_compressed(output, X=X, y=y, wafer_id=wafer_id)

    original_size = X.nbytes / (1024**2)
    compressed_size = output.stat().st_size / (1024**2)

    print("\nEXPORT RESULTS")

    print("Total wafers:", len(X))
    print("Image shape:", X.shape)
    print("Labels:", len(y))
    print("Wafer IDs:", len(wafer_id))
    print(f"Original images: {original_size:.2f} MiB")
    print(f"Compressed file: {compressed_size:.2f} MiB")
    print("NPZ export completed successfully.")


if __name__ == "__main__":
    export_npz()
