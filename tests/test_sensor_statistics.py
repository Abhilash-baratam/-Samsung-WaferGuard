import numpy as np
import pandas as pd

from waferguard.features.sensor_statistics import (
    SENSOR_COLUMNS,
    summarize_visits,
)


def make_telemetry() -> pd.DataFrame:

    data = pd.DataFrame(
        {
            "ts": pd.date_range(
                "2026-01-01",
                periods=5,
                freq="10s",
            )
        }
    )

    for sensor in SENSOR_COLUMNS:
        data[sensor] = [10.0, 20.0, 30.0, 40.0, 50.0]

    return data


def test_sensor_window_statistics() -> None:

    telemetry = make_telemetry()

    routes = pd.DataFrame(
        {
            "lot_id": ["LOT-1"],
            "track_in_ts": [pd.Timestamp("2026-01-01 00:00:10")],
            "track_out_ts": [pd.Timestamp("2026-01-01 00:00:30")],
        }
    )

    result = summarize_visits(telemetry, routes)

    sensor = SENSOR_COLUMNS[0]

    assert result[f"{sensor}_count"].iloc[0] == 3

    assert result[f"{sensor}_sum"].iloc[0] == 90

    assert result[f"{sensor}_square_sum"].iloc[0] == 2900

    assert result[f"{sensor}_max"].iloc[0] == 40


def test_missing_sensor_values() -> None:

    telemetry = make_telemetry()

    sensor = SENSOR_COLUMNS[0]

    telemetry.loc[2, sensor] = np.nan

    routes = pd.DataFrame(
        {
            "lot_id": ["LOT-1"],
            "track_in_ts": [telemetry["ts"].iloc[0]],
            "track_out_ts": [telemetry["ts"].iloc[-1]],
        }
    )

    result = summarize_visits(telemetry, routes)

    assert result[f"{sensor}_count"].iloc[0] == 4

    assert result[f"{sensor}_sum"].iloc[0] == 120

    assert result[f"{sensor}_max"].iloc[0] == 50


def test_empty_sensor_window() -> None:

    telemetry = make_telemetry()

    routes = pd.DataFrame(
        {
            "lot_id": ["LOT-1"],
            "track_in_ts": [pd.Timestamp("2026-01-02")],
            "track_out_ts": [pd.Timestamp("2026-01-02 01:00:00")],
        }
    )

    result = summarize_visits(telemetry, routes)

    sensor = SENSOR_COLUMNS[0]

    assert result[f"{sensor}_count"].iloc[0] == 0

    assert np.isnan(result[f"{sensor}_max"].iloc[0])


def test_overlapping_visits() -> None:

    telemetry = make_telemetry()

    routes = pd.DataFrame(
        {
            "lot_id": ["LOT-1", "LOT-2"],
            "track_in_ts": [
                telemetry["ts"].iloc[0],
                telemetry["ts"].iloc[2],
            ],
            "track_out_ts": [
                telemetry["ts"].iloc[2],
                telemetry["ts"].iloc[4],
            ],
        }
    )

    result = summarize_visits(telemetry, routes)

    sensor = SENSOR_COLUMNS[0]

    assert result[f"{sensor}_sum"].tolist() == [60, 120]

    assert result[f"{sensor}_max"].tolist() == [30, 50]
