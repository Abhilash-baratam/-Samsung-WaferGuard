from pathlib import Path

import numpy as np
import pandas as pd

from waferguard.features.build_sensor_summary import (
    SENSOR_COLUMNS,
)


def main() -> None:

    base = Path("data/processed")

    summary = pd.read_parquet(base / "wafer_sensor_summary.parquet")

    index = pd.read_parquet(base / "wafer_maps_index.parquet")

    investigation = pd.read_parquet(base / "route_investigation_features.parquet")

    features = [
        f"{sensor}_{stat}"
        for sensor in SENSOR_COLUMNS
        for stat in ["mean", "std", "max"]
    ]

    assert len(summary) == 172950

    assert summary["wafer_id"].is_unique

    assert len(features) == 48

    assert set(summary.columns) == set(["wafer_id", "lot_id"] + features)

    assert set(summary["wafer_id"]) == set(index["wafer_id"])

    assert len(investigation) == 150668

    assert not investigation.duplicated(["lot_id", "step_seq"]).any()

    values = summary[features].to_numpy()

    assert not np.isinf(values).any()

    std_columns = [f"{sensor}_std" for sensor in SENSOR_COLUMNS]

    std_values = summary[std_columns].to_numpy()

    assert not (std_values < 0).any()

    missing = int(summary[features].isna().sum().sum())

    unmatched = int((~investigation["sensor_matched"]).sum())

    print("=" * 60)
    print("DAY 4 - DATASET VALIDATION")
    print("=" * 60)

    print("Total wafers:", len(summary))
    print("Sensor features:", len(features))
    print("Duplicate wafer IDs: 0")
    print("Investigation records:", len(investigation))
    print("Missing feature values:", missing)
    print("Unmatched sensor records:", unmatched)
    print("Infinite values: 0")
    print("Negative standard deviations: 0")
    print("Dataset structure validation PASSED")


if __name__ == "__main__":
    main()
