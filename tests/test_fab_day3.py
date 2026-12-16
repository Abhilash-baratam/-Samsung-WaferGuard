import numpy as np
import pandas as pd

from waferguard.data.fab_maintenance import (
    build_maintenance_schedule,
)
from waferguard.data.fab_telemetry import (
    add_rf_hours,
    apply_fault_pattern,
    build_chamber_timeline,
)
from waferguard.data.finalize_fab_context import (
    correct_route_clocks,
)


def test_maintenance_schedule() -> None:
    logs = build_maintenance_schedule(
        "ETCH-01A",
        pd.Timestamp("2026-01-01"),
        pd.Timestamp("2026-02-01"),
    )

    assert not logs.empty
    assert logs["pm_id"].is_unique

    assert (logs["end_ts"] > logs["start_ts"]).all()

    previous_end = logs["end_ts"].shift()

    assert not (logs["start_ts"] < previous_end).any()


def test_maintenance_reproducibility() -> None:
    start = pd.Timestamp("2026-01-01")
    end = pd.Timestamp("2026-02-01")

    first = build_maintenance_schedule("ETCH-01A", start, end, seed=2026)

    second = build_maintenance_schedule("ETCH-01A", start, end, seed=2026)

    pd.testing.assert_frame_equal(first, second)


def test_chamber_timeline() -> None:
    baseline = pd.DataFrame(
        {
            "RF_FWD_PWR_W": [500.0, 501.0, 499.0],
            "RF_REFL_PWR_W": [5.0, 5.1, 4.9],
        }
    )

    start = pd.Timestamp("2026-01-01")
    end = start + pd.Timedelta(minutes=10)

    frame = build_chamber_timeline(baseline, start, end)

    assert len(frame) == 60
    assert frame["ts"].is_unique

    assert frame["ts"].diff().dropna().eq(pd.Timedelta(seconds=10)).all()


def test_edge_ring_fault() -> None:
    readings = pd.DataFrame(
        {
            "RF_FWD_PWR_W": np.full(100, 500.0),
            "RF_REFL_PWR_W": np.full(100, 5.0),
        }
    )

    mask = np.zeros(100, dtype=bool)
    mask[20:80] = True

    changed = apply_fault_pattern(readings, mask, "Edge-Ring")

    pd.testing.assert_frame_equal(
        changed.loc[~mask],
        readings.loc[~mask],
    )

    assert changed.loc[mask, "RF_FWD_PWR_W"].std() > 0

    assert changed.loc[mask, "RF_REFL_PWR_W"].max() > 5.0


def test_normal_pattern() -> None:
    readings = pd.DataFrame(
        {
            "RF_FWD_PWR_W": np.full(100, 500.0),
            "RF_REFL_PWR_W": np.full(100, 5.0),
        }
    )

    mask = np.ones(100, dtype=bool)

    result = apply_fault_pattern(readings, mask, "none")

    pd.testing.assert_frame_equal(result, readings)


def test_donut_temperature_difference() -> None:
    readings = pd.DataFrame(
        {
            "HOTPLATE_Z1_C": np.full(100, 110.0),
            "HOTPLATE_Z2_C": np.full(100, 110.0),
            "HOTPLATE_Z3_C": np.full(100, 110.0),
        }
    )

    mask = np.ones(100, dtype=bool)

    result = apply_fault_pattern(readings, mask, "Donut")

    assert (result["HOTPLATE_Z2_C"] - result["HOTPLATE_Z1_C"]).gt(0.6).all()

    assert (result["HOTPLATE_Z2_C"] - result["HOTPLATE_Z3_C"]).gt(0.6).all()


def test_rf_hours_reset() -> None:
    times = pd.date_range(
        "2026-01-01",
        periods=100,
        freq="10s",
    )

    readings = pd.DataFrame({"ts": times})

    maintenance = pd.DataFrame(
        {
            "pm_type": ["WET_CLEAN"],
            "start_ts": [times[30]],
            "end_ts": [times[50]],
        }
    )

    result = add_rf_hours(readings, maintenance)

    assert result["RF_HOURS"].ge(0).all()

    assert result["RF_HOURS"].iloc[30:50].diff().dropna().eq(0).all()

    assert result["RF_HOURS"].iloc[50] == 0

    assert result["RF_HOURS"].iloc[51] > 0


def test_route_clock_offsets() -> None:
    routes = pd.DataFrame(
        {
            "chamber_id": ["ETCH-01A", "CVD-01A"],
            "track_in_ts": pd.to_datetime(
                [
                    "2026-01-01 10:00:00",
                    "2026-01-01 12:00:00",
                ]
            ),
            "track_out_ts": pd.to_datetime(
                [
                    "2026-01-01 12:00:00",
                    "2026-01-01 14:00:00",
                ]
            ),
        }
    )

    offsets = pd.DataFrame(
        {
            "chamber_id": ["ETCH-01A", "CVD-01A"],
            "true_offset_seconds": [60, -30],
        }
    )

    corrected = correct_route_clocks(routes, offsets)

    differences = (corrected["track_in_ts"] - routes["track_in_ts"]).dt.total_seconds()

    assert differences.tolist() == [60.0, -30.0]

    original_duration = routes["track_out_ts"] - routes["track_in_ts"]

    corrected_duration = corrected["track_out_ts"] - corrected["track_in_ts"]

    assert original_duration.equals(corrected_duration)
