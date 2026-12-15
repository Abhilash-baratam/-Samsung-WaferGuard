import numpy as np
import pandas as pd

from waferguard.data.profile_datasets import (
    extract_label,
    profile_secom_dataset,
    profile_wafer_dataset,
)


def test_extract_label():

    assert extract_label([["Center"]]) == "Center"
    assert extract_label([["Scratch"]]) == "Scratch"
    assert extract_label([["none"]]) == "none"

    assert extract_label([]).lower() == "unlabelled"
    assert extract_label(np.nan).lower() == "unlabelled"


def test_profile_wafer_dataset(tmp_path, monkeypatch):

    monkeypatch.chdir(tmp_path)

    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)

    wafer = np.array(
        [[0, 1], [2, 1]],
        dtype=np.uint8,
    )

    df = pd.DataFrame(
        {
            "waferMap": [wafer.copy() for _ in range(4)],
            "dieSize": [3, 3, 3, 3],
            "lotName": ["A", "A", "B", "C"],
            "waferIndex": [1, 2, 1, 1],
            "trianTestLabel": [[["Training"]] for _ in range(4)],
            "failureType": [
                [["Center"]],
                [["none"]],
                [["Scratch"]],
                [],
            ],
        }
    )

    df.to_pickle(raw / "LSWMD.pkl")

    profile_wafer_dataset()


def test_profile_secom_dataset(tmp_path, monkeypatch):

    monkeypatch.chdir(tmp_path)

    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)

    (raw / "secom.data").write_text(
        "1.0 2.0 5.0\n2.0 NaN 5.0\n3.0 4.0 5.0\n4.0 5.0 5.0\n"
    )

    (raw / "secom_labels.data").write_text(
        '-1 "19/07/2008 11:55:00"\n'
        '1 "19/07/2008 12:00:00"\n'
        '-1 "19/07/2008 12:05:00"\n'
        '-1 "19/07/2008 12:10:00"\n'
    )

    profile_secom_dataset()
