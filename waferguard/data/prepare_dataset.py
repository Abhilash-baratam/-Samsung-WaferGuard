from pathlib import Path

import numpy as np
import pandas as pd

from waferguard.data.wafer_maps import (
    build_wafer_index,
    create_zero_day_split,
    extract_failure_type,
    write_memmap,
)


def main() -> None:

    raw_path = Path("data/raw/LSWMD.pkl")
    output_dir = Path("data/processed")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Load original dataset
    print("Loading original dataset...")

    df = pd.read_pickle(raw_path)

    print("Original wafers:", len(df))

    # Step 2: Extract defect labels
    df["failure_type"] = df["failureType"].map(extract_failure_type)

    # Step 3: Select labelled wafers
    df = df.loc[df["failure_type"] != "unlabelled"].reset_index(drop=True)

    print("Labelled wafers:", len(df))

    # Step 4: Build wafer index
    print("Building wafer index...")

    index = build_wafer_index(df)

    index["failure_type"] = df["failure_type"].astype("category")

    # Step 5: Check duplicate wafer IDs
    duplicates = index["wafer_id"].duplicated().sum()

    print("Duplicate wafer IDs:", duplicates)

    if duplicates > 0:
        raise ValueError("Duplicate wafer IDs found. Investigate before processing.")

    # Step 6: Perform dataset splitting
    print("Splitting wafer lots...")

    index = create_zero_day_split(index)

    print("\nWafer counts per split:")
    print(index["split"].value_counts())

    print("\nDefect counts per split:")
    print(pd.crosstab(index["failure_type"], index["split"]))

    # Step 7: Verify lot separation
    groups = index["split"].astype(str).replace({"zero_day": "test"})

    maximum = (
        index.assign(evaluation_group=groups)
        .groupby("lot_id")["evaluation_group"]
        .nunique()
        .max()
    )

    assert maximum == 1, "Lot leakage detected"

    unknown = index["failure_type"].isin(["Near-full", "Random"])

    assert (index.loc[unknown, "split"] == "zero_day").all()

    assert (index["split"].eq("zero_day") == unknown).all()

    assert np.array_equal(index["row"].to_numpy(), np.arange(len(df)))

    print("\nDataset split checks passed.")

    # Step 8: Create complete Memmap
    print("\nProcessing all labelled wafers...")

    write_memmap(df["waferMap"], output_dir / "wafer_maps.npy")

    # Step 9: Save index as Parquet
    index["wafer_id"] = index["wafer_id"].astype("string")

    index.to_parquet(output_dir / "wafer_maps_index.parquet", index=False)

    # Step 10: Verify generated files
    maps = np.load(output_dir / "wafer_maps.npy", mmap_mode="r")

    assert maps.shape == (len(index), 3, 64, 64)
    assert maps.dtype == np.uint8

    print("\nFINAL RESULTS")
    print("Memmap shape:", maps.shape)
    print("Data type:", maps.dtype)
    print("Index rows:", len(index))
    print("Preprocessing completed successfully.")


if __name__ == "__main__":
    main()
