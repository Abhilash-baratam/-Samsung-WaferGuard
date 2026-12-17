import pandas as pd

from waferguard.features.telemetry import (
    correct_route_timestamps,
    correct_telemetry_timestamps,
)


def test_positive_clock_offset() -> None:
    telemetry = pd.DataFrame(
        {
            "ts": ["2026-01-01 10:01:00"],
            "CHMBR_PRESS_mTorr": [50.0],
        }
    )

    result = correct_telemetry_timestamps(
        telemetry,
        offset_seconds=60,
    )

    assert result["ts"].iloc[0] == pd.Timestamp("2026-01-01 10:00:00")

    assert result["CHMBR_PRESS_mTorr"].iloc[0] == 50.0


def test_negative_clock_offset() -> None:
    telemetry = pd.DataFrame(
        {
            "ts": ["2026-01-01 09:59:30"],
        }
    )

    result = correct_telemetry_timestamps(
        telemetry,
        offset_seconds=-30,
    )

    assert result["ts"].iloc[0] == pd.Timestamp("2026-01-01 10:00:00")


def test_zero_clock_offset() -> None:
    telemetry = pd.DataFrame(
        {
            "ts": ["2026-01-01 10:00:00"],
        }
    )

    result = correct_telemetry_timestamps(
        telemetry,
        offset_seconds=0,
    )

    assert result["ts"].iloc[0] == pd.Timestamp("2026-01-01 10:00:00")


def test_route_timestamp_correction() -> None:
    routes = pd.DataFrame(
        {
            "chamber_id": ["ETCH-01", "CVD-02"],
            "track_in_ts": [
                "2026-01-01 10:01:00",
                "2026-01-01 09:59:30",
            ],
            "track_out_ts": [
                "2026-01-01 12:01:00",
                "2026-01-01 11:59:30",
            ],
        }
    )

    offsets = {
        "ETCH-01": 60,
        "CVD-02": -30,
    }

    result = correct_route_timestamps(
        routes,
        offsets,
    )

    assert (result["track_in_ts"] == pd.Timestamp("2026-01-01 10:00:00")).all()

    assert (result["track_out_ts"] == pd.Timestamp("2026-01-01 12:00:00")).all()


def test_sensor_alignment() -> None:
    from waferguard.features.telemetry import (
        align_sensor_readings,
    )

    routes = pd.DataFrame(
        {
            "lot_id": ["LOT-01", "LOT-02", "LOT-03"],
            "chamber_id": ["ETCH-03", "ETCH-03", "ETCH-03"],
            "track_in_ts": [
                "2026-01-01 10:00:03",
                "2026-01-01 10:00:18",
                "2026-01-01 11:00:00",
            ],
        }
    )

    telemetry = pd.DataFrame(
        {
            "chamber_id": ["ETCH-03", "ETCH-03", "ETCH-03"],
            "ts": [
                "2026-01-01 10:00:00",
                "2026-01-01 10:00:10",
                "2026-01-01 10:00:20",
            ],
            "CHMBR_PRESS_mTorr": [50.0, 55.0, 75.0],
        }
    )

    result = align_sensor_readings(routes, telemetry)

    assert result["CHMBR_PRESS_mTorr"].iloc[0] == 50.0
    assert result["CHMBR_PRESS_mTorr"].iloc[1] == 75.0
    assert pd.isna(result["CHMBR_PRESS_mTorr"].iloc[2])
    assert result["sensor_matched"].sum() == 2


def test_no_cross_chamber_matching() -> None:
    from waferguard.features.telemetry import (
        align_sensor_readings,
    )

    routes = pd.DataFrame(
        {
            "chamber_id": ["ETCH-03"],
            "track_in_ts": ["2026-01-01 10:00:00"],
        }
    )

    telemetry = pd.DataFrame(
        {
            "chamber_id": ["CVD-02"],
            "ts": ["2026-01-01 10:00:00"],
            "CHMBR_PRESS_mTorr": [80.0],
        }
    )

    result = align_sensor_readings(routes, telemetry)

    assert not result["sensor_matched"].iloc[0]
    assert pd.isna(result["CHMBR_PRESS_mTorr"].iloc[0])


def test_missing_sensor_forward_fill() -> None:
    from waferguard.features.telemetry import (
        handle_missing_sensor_values,
    )

    telemetry = pd.DataFrame(
        {
            "chamber_id": ["ETCH-01"] * 7,
            "ts": pd.date_range(
                "2026-01-01 10:00:00",
                periods=7,
                freq="10s",
            ),
            "CHMBR_PRESS_mTorr": [
                50.0,
                None,
                None,
                None,
                None,
                None,
                55.0,
            ],
        }
    )

    result = handle_missing_sensor_values(
        telemetry,
        ["CHMBR_PRESS_mTorr"],
    )

    pressure = result["CHMBR_PRESS_mTorr"]

    assert pressure.iloc[0] == 50.0
    assert pressure.iloc[1] == 50.0
    assert pressure.iloc[2] == 50.0
    assert pressure.iloc[3] == 50.0

    assert pd.isna(pressure.iloc[4])
    assert pd.isna(pressure.iloc[5])

    assert pressure.iloc[6] == 55.0

    assert result["CHMBR_PRESS_mTorr_was_missing"].sum() == 5

    assert result["CHMBR_PRESS_mTorr_missing"].sum() == 2


def test_no_cross_chamber_forward_fill() -> None:
    from waferguard.features.telemetry import (
        handle_missing_sensor_values,
    )

    telemetry = pd.DataFrame(
        {
            "chamber_id": ["ETCH-01", "ETCH-02"],
            "ts": [
                "2026-01-01 10:00:00",
                "2026-01-01 10:00:10",
            ],
            "CHMBR_PRESS_mTorr": [50.0, None],
        }
    )

    result = handle_missing_sensor_values(
        telemetry,
        ["CHMBR_PRESS_mTorr"],
    )

    assert pd.isna(result["CHMBR_PRESS_mTorr"].iloc[1])


def test_irregular_sensor_timestamps() -> None:
    from waferguard.features.telemetry import (
        handle_missing_sensor_values,
    )

    telemetry = pd.DataFrame(
        {
            "chamber_id": ["ETCH-01"] * 3,
            "ts": [
                "2026-01-01 10:00:00",
                "2026-01-01 10:00:20",
                "2026-01-01 10:01:00",
            ],
            "CHMBR_PRESS_mTorr": [50.0, None, None],
        }
    )

    result = handle_missing_sensor_values(
        telemetry,
        ["CHMBR_PRESS_mTorr"],
    )

    assert result["CHMBR_PRESS_mTorr"].iloc[1] == 50.0

    assert pd.isna(result["CHMBR_PRESS_mTorr"].iloc[2])


def test_stable_rf_power() -> None:
    from waferguard.features.telemetry import (
        calculate_rf_stability,
    )

    telemetry = pd.DataFrame(
        {
            "chamber_id": ["ETCH-01"] * 100,
            "ts": pd.date_range(
                "2026-01-01 10:00:00",
                periods=100,
                freq="10s",
            ),
            "RF_FWD_PWR_W": [500.0] * 100,
        }
    )

    result = calculate_rf_stability(telemetry)

    assert result["rf_mean_15min"].iloc[-1] == 500.0
    assert result["rf_std_15min"].iloc[-1] == 0.0
    assert result["rf_stability_15min"].iloc[-1] == 0.0


def test_unstable_rf_power() -> None:
    from waferguard.features.telemetry import (
        calculate_rf_stability,
    )

    telemetry = pd.DataFrame(
        {
            "chamber_id": ["ETCH-01"] * 100,
            "ts": pd.date_range(
                "2026-01-01 10:00:00",
                periods=100,
                freq="10s",
            ),
            "RF_FWD_PWR_W": [400.0, 600.0] * 50,
        }
    )

    result = calculate_rf_stability(telemetry)

    assert result["rf_mean_15min"].iloc[-1] == 500.0
    assert result["rf_std_15min"].iloc[-1] > 90.0
    assert result["rf_stability_15min"].iloc[-1] > 0.18


def test_rf_chamber_separation() -> None:
    from waferguard.features.telemetry import (
        calculate_rf_stability,
    )

    timestamps = pd.date_range(
        "2026-01-01 10:00:00",
        periods=100,
        freq="10s",
    )

    telemetry = pd.DataFrame(
        {
            "chamber_id": (["ETCH-01"] * 100 + ["ETCH-02"] * 100),
            "ts": list(timestamps) * 2,
            "RF_FWD_PWR_W": ([500.0] * 100 + [400.0, 600.0] * 50),
        }
    )

    result = calculate_rf_stability(telemetry)

    stable = result.loc[
        result["chamber_id"] == "ETCH-01",
        "rf_stability_15min",
    ]

    unstable = result.loc[
        result["chamber_id"] == "ETCH-02",
        "rf_stability_15min",
    ]

    assert stable.iloc[-1] == 0.0
    assert unstable.iloc[-1] > 0.18


def test_normal_pressure() -> None:
    from waferguard.features.telemetry import (
        calculate_pressure_spikes,
    )

    telemetry = pd.DataFrame(
        {
            "chamber_id": ["ETCH-01"] * 100,
            "ts": pd.date_range(
                "2026-01-01 10:00:00",
                periods=100,
                freq="10s",
            ),
            "CHMBR_PRESS_mTorr": [49.0, 51.0] * 50,
        }
    )

    result = calculate_pressure_spikes(telemetry)

    assert not result["pressure_spike"].any()

    assert result["pressure_spike_valid"].iloc[-1]


def test_abnormal_pressure_spike() -> None:
    from waferguard.features.telemetry import (
        calculate_pressure_spikes,
    )

    telemetry = pd.DataFrame(
        {
            "chamber_id": ["ETCH-01"] * 101,
            "ts": pd.date_range(
                "2026-01-01 10:00:00",
                periods=101,
                freq="10s",
            ),
            "CHMBR_PRESS_mTorr": ([49.0, 51.0] * 50 + [75.0]),
        }
    )

    result = calculate_pressure_spikes(telemetry)

    assert result["pressure_zscore"].iloc[-1] > 3.0

    assert result["pressure_spike"].iloc[-1]


def test_pressure_chamber_separation() -> None:
    from waferguard.features.telemetry import (
        calculate_pressure_spikes,
    )

    timestamps = pd.date_range(
        "2026-01-01 10:00:00",
        periods=101,
        freq="10s",
    )

    telemetry = pd.DataFrame(
        {
            "chamber_id": (["ETCH-01"] * 101 + ["ETCH-02"] * 101),
            "ts": list(timestamps) * 2,
            "CHMBR_PRESS_mTorr": (
                [49.0, 51.0] * 50 + [75.0] + [99.0, 101.0] * 50 + [100.0]
            ),
        }
    )

    result = calculate_pressure_spikes(telemetry)

    chamber_one = result.loc[result["chamber_id"] == "ETCH-01"]

    chamber_two = result.loc[result["chamber_id"] == "ETCH-02"]

    assert chamber_one["pressure_spike"].iloc[-1]

    assert not chamber_two["pressure_spike"].any()


def test_hours_since_cleaning() -> None:
    from waferguard.features.telemetry import (
        calculate_hours_since_cleaning,
    )

    routes = pd.DataFrame(
        {
            "chamber_id": ["ETCH-01", "ETCH-01"],
            "track_in_ts": [
                "2026-01-01 11:00:00",
                "2026-01-01 16:00:00",
            ],
        }
    )

    maintenance = pd.DataFrame(
        {
            "chamber_id": ["ETCH-01", "ETCH-01"],
            "end_ts": [
                "2026-01-01 08:00:00",
                "2026-01-01 14:00:00",
            ],
            "pm_type": ["WET_CLEAN", "DRY_CLEAN"],
        }
    )

    result = calculate_hours_since_cleaning(routes, maintenance)

    assert result["hours_since_cleaning"].iloc[0] == 3.0
    assert result["hours_since_cleaning"].iloc[1] == 2.0


def test_no_future_or_cross_chamber_pm() -> None:
    from waferguard.features.telemetry import (
        calculate_hours_since_cleaning,
    )

    routes = pd.DataFrame(
        {
            "chamber_id": ["ETCH-01"],
            "track_in_ts": ["2026-01-01 10:00:00"],
        }
    )

    maintenance = pd.DataFrame(
        {
            "chamber_id": ["ETCH-01", "ETCH-02"],
            "end_ts": [
                "2026-01-01 11:00:00",
                "2026-01-01 09:00:00",
            ],
            "pm_type": ["WET_CLEAN", "DRY_CLEAN"],
        }
    )

    result = calculate_hours_since_cleaning(routes, maintenance)

    assert pd.isna(result["hours_since_cleaning"].iloc[0])

    assert result["cleaning_history_missing"].iloc[0]
    assert result["pm_history_missing"].iloc[0]


def test_cleaning_and_pm_are_different() -> None:
    from waferguard.features.telemetry import (
        calculate_hours_since_cleaning,
    )

    routes = pd.DataFrame(
        {
            "chamber_id": ["ETCH-01"],
            "track_in_ts": ["2026-01-01 15:00:00"],
        }
    )

    maintenance = pd.DataFrame(
        {
            "chamber_id": ["ETCH-01", "ETCH-01"],
            "end_ts": [
                "2026-01-01 08:00:00",
                "2026-01-01 13:00:00",
            ],
            "pm_type": ["WET_CLEAN", "SEASONING"],
        }
    )

    result = calculate_hours_since_cleaning(routes, maintenance)

    assert result["hours_since_cleaning"].iloc[0] == 7.0
    assert result["hours_since_pm"].iloc[0] == 2.0
    assert result["within_6h_of_pm"].iloc[0]
    assert result["last_pm_type"].iloc[0] == "SEASONING"


def test_cross_chamber_yield() -> None:
    from waferguard.features.telemetry import (
        calculate_cross_chamber_yield,
    )

    routes = pd.DataFrame(
        {
            "lot_id": ["L1", "L2", "L3", "L4"],
            "step_name": ["ETCH_POLY"] * 4,
            "chamber_id": [
                "ETCH-01",
                "ETCH-01",
                "ETCH-02",
                "ETCH-02",
            ],
        }
    )

    lots = pd.DataFrame(
        {
            "lot_id": ["L1", "L2", "L3", "L4"],
            "product_type": ["DRAM-A"] * 4,
            "lot_yield": [0.96, 0.94, 0.70, 0.74],
        }
    )

    result, pivot = calculate_cross_chamber_yield(routes, lots)

    assert abs(result["chamber_mean_yield"].iloc[0] - 0.95) < 1e-6

    assert abs(result["chamber_mean_yield"].iloc[2] - 0.72) < 1e-6

    assert abs(result["yield_gap"].iloc[2] - (-0.23)) < 1e-6

    assert pivot.shape == (1, 2)


def test_yield_product_separation() -> None:
    from waferguard.features.telemetry import (
        calculate_cross_chamber_yield,
    )

    routes = pd.DataFrame(
        {
            "lot_id": ["L1", "L2", "L3", "L4"],
            "step_name": ["ETCH_POLY"] * 4,
            "chamber_id": [
                "ETCH-01",
                "ETCH-02",
                "ETCH-01",
                "ETCH-02",
            ],
        }
    )

    lots = pd.DataFrame(
        {
            "lot_id": ["L1", "L2", "L3", "L4"],
            "product_type": [
                "DRAM-A",
                "DRAM-A",
                "DRAM-B",
                "DRAM-B",
            ],
            "lot_yield": [0.95, 0.70, 0.60, 0.90],
        }
    )

    result, pivot = calculate_cross_chamber_yield(routes, lots)

    assert abs(result["chamber_mean_yield"].iloc[0] - 0.95) < 1e-6

    assert abs(result["chamber_mean_yield"].iloc[2] - 0.60) < 1e-6

    assert pivot.shape == (2, 2)


def test_yield_without_peer_chamber() -> None:
    from waferguard.features.telemetry import (
        calculate_cross_chamber_yield,
    )

    routes = pd.DataFrame(
        {
            "lot_id": ["L1"],
            "step_name": ["ETCH_POLY"],
            "chamber_id": ["ETCH-01"],
        }
    )

    lots = pd.DataFrame(
        {
            "lot_id": ["L1"],
            "product_type": ["DRAM-A"],
            "lot_yield": [0.95],
        }
    )

    result, _ = calculate_cross_chamber_yield(routes, lots)

    assert pd.isna(result["peer_mean_yield"].iloc[0])
    assert pd.isna(result["yield_gap"].iloc[0])
    assert result["yield_comparison_missing"].iloc[0]
