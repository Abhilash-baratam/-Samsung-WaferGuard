import numpy as np
import pandas as pd

from waferguard.data.prepare_dataset import main


def test_prepare_dataset(tmp_path, monkeypatch):

    monkeypatch.chdir(tmp_path)

    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)

    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)

    wafer = np.array(
        [[0, 1, 0], [1, 2, 1], [0, 1, 0]],
        dtype=np.uint8,
    )

    labels = ["none"] * 20 + ["Center", "Scratch", "Random", "Near-full"] + [None]

    df = pd.DataFrame(
        {
            "waferMap": [wafer.copy() for _ in labels],
            "dieSize": [5] * len(labels),
            "lotName": [f"lot{i}" for i in range(len(labels))],
            "waferIndex": [1] * len(labels),
            "trianTestLabel": [[["Training"]] for _ in labels],
            "failureType": [[[label]] if label is not None else [] for label in labels],
        }
    )

    df.to_pickle(raw / "LSWMD.pkl")

    main()

    maps_path = processed / "wafer_maps.npy"
    index_path = processed / "wafer_maps_index.parquet"

    assert maps_path.exists()
    assert index_path.exists()

    maps = np.load(maps_path, mmap_mode="r")
    index = pd.read_parquet(index_path)

    assert maps.shape == (24, 3, 64, 64)
    assert maps.dtype == np.uint8

    assert len(index) == 24
    assert index["wafer_id"].is_unique

    assert "unlabelled" not in index["failure_type"].values

    unknown = index[index["failure_type"].isin(["Random", "Near-full"])]

    assert len(unknown) == 2
    assert (unknown["split"] == "zero_day").all()

    assert np.array_equal(
        index["row"].to_numpy(),
        np.arange(24),
    )
