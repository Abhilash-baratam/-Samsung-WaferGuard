from collections.abc import Iterable, Sized
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd
from numpy.typing import NDArray


class WaferCollection(Sized, Iterable[NDArray[Any]], Protocol):
    pass


def resize_wafer(
    wafer_map: NDArray[Any],
    size: int = 64,
) -> NDArray[np.uint8]:

    height, width = wafer_map.shape

    row_indices = (np.arange(size) * height / size).astype(int)

    col_indices = (np.arange(size) * width / size).astype(int)

    resized = wafer_map[np.ix_(row_indices, col_indices)]

    return np.asarray(resized, dtype=np.uint8)


def create_channels(
    wafer_map: NDArray[Any],
) -> NDArray[np.uint8]:

    resized = resize_wafer(wafer_map)

    pass_channel = (resized == 1).astype(np.uint8)

    fail_channel = (resized == 2).astype(np.uint8)

    wafer_mask = resized > 0

    y, x = np.indices(resized.shape)

    cy = (resized.shape[0] - 1) / 2
    cx = (resized.shape[1] - 1) / 2

    radius = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)

    radial_channel = np.zeros(
        resized.shape,
        dtype=np.uint8,
    )

    if wafer_mask.any():
        max_radius = radius[wafer_mask].max()

        if max_radius > 0:
            radial_channel[wafer_mask] = (radius[wafer_mask] / max_radius * 255).astype(
                np.uint8
            )

    return np.asarray(
        np.stack(
            [
                pass_channel,
                fail_channel,
                radial_channel,
            ]
        ),
        dtype=np.uint8,
    )


def write_memmap(
    wafer_maps: WaferCollection,
    output_path: str | Path,
) -> None:

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    total = len(wafer_maps)

    mmap = np.lib.format.open_memmap(  # type: ignore[no-untyped-call]
        output_path,
        mode="w+",
        dtype=np.uint8,
        shape=(total, 3, 64, 64),
    )

    for i, wafer in enumerate(wafer_maps):
        mmap[i] = create_channels(wafer)

        if (i + 1) % 10000 == 0:
            print(f"Processed {i + 1}/{total}")

    mmap.flush()

    del mmap

    print(f"Saved {total} wafer maps")
    print(f"File: {output_path}")


def build_wafer_index(
    df: pd.DataFrame,
) -> pd.DataFrame:

    df = df.reset_index(drop=True)

    maps = df["waferMap"].to_numpy()

    die_counts = np.array([np.count_nonzero(m > 0) for m in maps])

    fail_counts = np.array([np.count_nonzero(m == 2) for m in maps])

    fail_ratios = np.divide(
        fail_counts,
        die_counts,
        out=np.zeros(len(df), dtype=np.float32),
        where=die_counts > 0,
    )

    heights = [m.shape[0] for m in maps]

    widths = [m.shape[1] for m in maps]

    wafer_ids = (
        df["lotName"].astype(str)
        + "-W"
        + df["waferIndex"].astype(int).astype(str).str.zfill(2)
    )

    index = pd.DataFrame(
        {
            "wafer_id": wafer_ids,
            "row": np.arange(len(df), dtype=np.int32),
            "lot_id": df["lotName"].astype(str),
            "die_count": die_counts.astype(np.int32),
            "fail_ratio": fail_ratios.astype(np.float32),
            "orig_h": np.array(heights, dtype=np.int16),
            "orig_w": np.array(widths, dtype=np.int16),
        }
    )

    return index


def split_by_lot(
    index: pd.DataFrame,
    seed: int = 2026,
) -> pd.DataFrame:

    lots = index["lot_id"].unique().copy()

    rng = np.random.default_rng(seed)

    rng.shuffle(lots)

    total = len(lots)

    train_end = int(total * 0.70)
    val_end = int(total * 0.85)

    train_lots = lots[:train_end]
    val_lots = lots[train_end:val_end]
    test_lots = lots[val_end:]

    index = index.copy()

    index["split"] = np.select(
        [
            index["lot_id"].isin(train_lots),
            index["lot_id"].isin(val_lots),
            index["lot_id"].isin(test_lots),
        ],
        ["train", "val", "test"],
        default="unassigned",
    )

    index["split"] = index["split"].astype("category")

    return index


def extract_failure_type(value: Any) -> str:

    values = np.asarray(value).ravel()

    if values.size == 0:
        return "unlabelled"

    label = values[0]

    if pd.isna(label):
        return "unlabelled"

    label = str(label).strip()

    if label == "":
        return "unlabelled"

    return label


def create_zero_day_split(
    index: pd.DataFrame,
    seed: int = 2026,
) -> pd.DataFrame:

    index = index.copy()

    unknown_classes = ["Near-full", "Random"]

    unknown_mask = index["failure_type"].isin(unknown_classes)

    unknown_lots = index.loc[unknown_mask, "lot_id"].unique()

    reserved_mask = index["lot_id"].isin(unknown_lots)

    regular = split_by_lot(
        index.loc[~reserved_mask],
        seed=seed,
    )

    reserved = index.loc[reserved_mask].copy()

    reserved["split"] = np.where(
        reserved["failure_type"].isin(unknown_classes),
        "zero_day",
        "test",
    )

    result = pd.concat(
        [
            regular,
            reserved,
        ]
    ).sort_values("row")

    result["split"] = result["split"].astype("category")

    return result
