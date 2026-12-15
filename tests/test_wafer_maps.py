import numpy as np
import pandas as pd

from waferguard.data.wafer_maps import (
    build_wafer_index,
    create_channels,
    create_zero_day_split,
    extract_failure_type,
    resize_wafer,
    split_by_lot,
    write_memmap,
)


def test_resize_shape():
    wafer = np.array([[0, 1], [2, 1]], dtype=np.uint8)

    result = resize_wafer(wafer)

    assert result.shape == (64, 64)


def test_resize_values():
    wafer = np.array([[0, 1], [2, 1]], dtype=np.uint8)

    result = resize_wafer(wafer)

    assert set(np.unique(result)) == {0, 1, 2}


def test_channel_shape():
    wafer = np.ones((10, 10), dtype=np.uint8)

    result = create_channels(wafer)

    assert result.shape == (3, 64, 64)
    assert result.dtype == np.uint8


def test_pass_fail_channels():
    wafer = np.array([[0, 1], [2, 1]], dtype=np.uint8)

    channels = create_channels(wafer)

    assert not np.any(channels[0] & channels[1])


def test_memmap_storage(tmp_path):
    wafer = np.ones((5, 5), dtype=np.uint8)

    output = tmp_path / "test_maps.npy"

    write_memmap([wafer], output)

    result = np.load(output, mmap_mode="r")

    assert result.shape == (1, 3, 64, 64)
    assert np.array_equal(result[0], create_channels(wafer))


def test_wafer_index():
    wafer = np.array([[0, 1], [2, 1]], dtype=np.uint8)

    df = pd.DataFrame(
        {
            "waferMap": [wafer],
            "lotName": ["lot1"],
            "waferIndex": [1],
        }
    )

    index = build_wafer_index(df)

    assert index.iloc[0]["wafer_id"] == "lot1-W01"
    assert index.iloc[0]["die_count"] == 3
    assert np.isclose(index.iloc[0]["fail_ratio"], 1 / 3)


def test_lot_disjoint_split():
    index = pd.DataFrame({"lot_id": np.repeat([f"lot{i}" for i in range(20)], 2)})

    result = split_by_lot(index)

    assert result.groupby("lot_id")["split"].nunique().max() == 1
    assert set(result["split"]) == {"train", "val", "test"}


def test_zero_day_split():
    index = pd.DataFrame(
        {
            "row": [0, 1, 2, 3, 4],
            "lot_id": ["A", "A", "B", "C", "D"],
            "failure_type": ["Random", "Center", "none", "Scratch", "Near-full"],
        }
    )

    result = create_zero_day_split(index)

    unknown = result[result["failure_type"].isin(["Random", "Near-full"])]

    assert (unknown["split"] == "zero_day").all()

    companion = result.loc[result["row"] == 1, "split"]

    assert companion.iloc[0] == "test"


def test_label_extraction():
    assert extract_failure_type([["Center"]]) == "Center"
    assert extract_failure_type([["none"]]) == "none"
    assert extract_failure_type([]) == "unlabelled"
    assert extract_failure_type(np.nan) == "unlabelled"
