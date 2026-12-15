import numpy as np
import pandas as pd

from waferguard.data.export_npz import export_npz


def test_export_npz(tmp_path, monkeypatch):

    monkeypatch.chdir(tmp_path)

    folder = tmp_path / "data" / "processed"

    folder.mkdir(parents=True)

    X = np.zeros((2, 3, 64, 64), dtype=np.uint8)

    X[0, 0, 10, 10] = 1
    X[1, 1, 20, 20] = 1

    np.save(folder / "wafer_maps.npy", X)

    index = pd.DataFrame(
        {
            "row": [0, 1],
            "failure_type": ["none", "Scratch"],
            "wafer_id": ["lot1-W01", "lot2-W01"],
        }
    )

    index.to_parquet(
        folder / "wafer_maps_index.parquet",
        index=False,
    )

    export_npz()

    output = folder / "wafer_maps.npz"

    assert output.exists()

    with np.load(output) as result:
        assert set(result.files) == {"X", "y", "wafer_id"}

        assert np.array_equal(result["X"], X)

        assert result["y"].tolist() == ["none", "Scratch"]

        assert result["wafer_id"].tolist() == ["lot1-W01", "lot2-W01"]
