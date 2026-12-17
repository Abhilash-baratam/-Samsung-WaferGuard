from __future__ import annotations

import numpy as np
import pandas as pd


def estimate_clock_offset(
    telemetry: pd.DataFrame,
    maintenance: pd.DataFrame,
    max_offset_seconds: int = 120,
    interval_seconds: int = 10,
) -> int:
    """Estimate clock skew using robust pressure changes."""

    if telemetry.empty or maintenance.empty:
        raise ValueError("Missing telemetry or maintenance")

    if max_offset_seconds <= 0 or interval_seconds <= 0:
        raise ValueError("Invalid clock search settings")

    sensor = telemetry.copy()

    sensor["ts"] = pd.to_datetime(sensor["ts"])

    sensor = sensor.sort_values("ts")

    pressure = pd.Series(
        sensor["CHMBR_PRESS_mTorr"].to_numpy(dtype=np.float64),
        index=pd.DatetimeIndex(sensor["ts"]),
    )

    if not pressure.index.is_unique:
        raise ValueError("Duplicate sensor timestamps")

    pm_times = pd.DatetimeIndex(pd.to_datetime(maintenance["end_ts"]))

    offsets = np.arange(
        -max_offset_seconds,
        max_offset_seconds + 1,
        interval_seconds,
    )

    tolerance = pd.Timedelta(seconds=interval_seconds / 2)

    scores: list[float] = []

    for offset in offsets:
        event_times = pm_times + pd.Timedelta(seconds=int(offset))

        before = np.column_stack(
            [
                pressure.reindex(
                    event_times - pd.Timedelta(seconds=s),
                    method="nearest",
                    tolerance=tolerance,  # type: ignore[arg-type]
                ).to_numpy()
                for s in [10, 20, 30]
            ]
        )

        after = np.column_stack(
            [
                pressure.reindex(
                    event_times + pd.Timedelta(seconds=s),
                    method="nearest",
                    tolerance=tolerance,  # type: ignore[arg-type]
                ).to_numpy()
                for s in [0, 10, 20]
            ]
        )

        valid = np.isfinite(before).all(axis=1) & np.isfinite(after).all(axis=1)

        if not valid.any():
            scores.append(float("-inf"))
            continue

        changes = np.median(after[valid], axis=1) - np.median(before[valid], axis=1)

        score = float(np.median(changes))

        scores.append(score)

    score_array = np.asarray(scores)

    best_index = int(np.argmax(score_array))

    best_score = float(score_array[best_index])

    if not np.isfinite(best_score) or best_score <= 0:
        raise ValueError("No reliable pressure signal")

    if np.isclose(score_array, best_score).sum() > 1:
        raise ValueError("Ambiguous clock offset")

    return int(offsets[best_index])


def correct_telemetry_timestamps(
    telemetry: pd.DataFrame,
    offset_seconds: int,
) -> pd.DataFrame:
    """Correct sensor timestamps for one chamber."""

    corrected = telemetry.copy()

    corrected["ts"] = pd.to_datetime(corrected["ts"]) - pd.Timedelta(
        seconds=offset_seconds
    )

    return corrected.sort_values("ts").reset_index(drop=True)


def correct_route_timestamps(
    routes: pd.DataFrame,
    offsets: dict[str, int],
) -> pd.DataFrame:
    """Correct manufacturing route timestamps."""

    corrected = routes.copy()

    clock_offsets = corrected["chamber_id"].astype(str).map(offsets)

    if clock_offsets.isna().any():
        raise ValueError("Clock offset missing for one or more chambers")

    time_correction = pd.to_timedelta(
        clock_offsets.astype("int64"),
        unit="s",
    )

    corrected["track_in_ts"] = (
        pd.to_datetime(corrected["track_in_ts"]) - time_correction
    )

    corrected["track_out_ts"] = (
        pd.to_datetime(corrected["track_out_ts"]) - time_correction
    )

    return corrected


def align_sensor_readings(
    routes: pd.DataFrame,
    telemetry: pd.DataFrame,
    tolerance_seconds: int = 30,
) -> pd.DataFrame:
    """Match route entry times with nearby sensor readings."""

    if tolerance_seconds < 0:
        raise ValueError("Tolerance cannot be negative")

    left = routes.copy()
    right = telemetry.copy()

    left["track_in_ts"] = pd.to_datetime(left["track_in_ts"])

    right["ts"] = pd.to_datetime(right["ts"])

    left["chamber_id"] = left["chamber_id"].astype(str)
    right["chamber_id"] = right["chamber_id"].astype(str)

    left = left.sort_values("track_in_ts")
    right = right.sort_values("ts")

    result = pd.merge_asof(
        left,
        right,
        left_on="track_in_ts",
        right_on="ts",
        by="chamber_id",
        direction="nearest",
        tolerance=pd.Timedelta(seconds=tolerance_seconds),
    )

    result["sensor_matched"] = result["ts"].notna()

    unmatched = int((~result["sensor_matched"]).sum())

    print(f"Total route records: {len(result)}")
    print(f"Unmatched records: {unmatched}")

    return result


def handle_missing_sensor_values(
    telemetry: pd.DataFrame,
    sensor_columns: list[str],
    max_fill_seconds: int = 30,
) -> pd.DataFrame:
    """Forward-fill recent readings and flag missing values."""

    if max_fill_seconds < 0:
        raise ValueError("Fill duration cannot be negative")

    result = telemetry.copy()

    result["ts"] = pd.to_datetime(result["ts"])

    result = result.sort_values(["chamber_id", "ts"]).reset_index(drop=True)

    for column in sensor_columns:
        result[f"{column}_was_missing"] = result[column].isna()

        last_valid_time = result["ts"].where(result[column].notna())

        last_valid_time = last_valid_time.groupby(
            result["chamber_id"],
            observed=True,
        ).ffill()

        elapsed = (result["ts"] - last_valid_time).dt.total_seconds()

        filled_values = result.groupby(
            "chamber_id",
            observed=True,
        )[column].ffill()

        result[column] = filled_values.where(elapsed <= max_fill_seconds)

        result[f"{column}_missing"] = result[column].isna()

    return result


def calculate_rf_stability(
    telemetry: pd.DataFrame,
    window: str = "15min",
    min_periods: int = 2,
) -> pd.DataFrame:
    """Calculate rolling RF power instability per chamber."""

    result = telemetry.copy()

    result["ts"] = pd.to_datetime(result["ts"])

    result = result.sort_values(["chamber_id", "ts"]).reset_index(drop=True)

    rolling_power = result.groupby(
        "chamber_id",
        observed=True,
    ).rolling(
        window,
        on="ts",
        min_periods=min_periods,
    )["RF_FWD_PWR_W"]

    rolling_mean = rolling_power.mean()
    rolling_std = rolling_power.std()

    rf_stability = rolling_std / rolling_mean.where(rolling_mean > 0)

    result["rf_mean_15min"] = rolling_mean.to_numpy()

    result["rf_std_15min"] = rolling_std.to_numpy()

    result["rf_stability_15min"] = rf_stability.to_numpy()

    return result


def calculate_pressure_spikes(
    telemetry: pd.DataFrame,
    window: str = "15min",
    threshold: float = 3.0,
    min_periods: int = 10,
) -> pd.DataFrame:
    """Detect unusual positive chamber pressure readings."""

    if threshold <= 0 or min_periods < 2:
        raise ValueError("Invalid pressure spike settings")

    result = telemetry.copy()

    result["ts"] = pd.to_datetime(result["ts"])

    result = result.sort_values(["chamber_id", "ts"]).reset_index(drop=True)

    rolling_pressure = result.groupby(
        "chamber_id",
        observed=True,
    ).rolling(
        window,
        on="ts",
        closed="left",
        min_periods=min_periods,
    )["CHMBR_PRESS_mTorr"]

    pressure_mean = rolling_pressure.mean()
    pressure_std = rolling_pressure.std()

    result["pressure_mean_15min"] = pressure_mean.to_numpy()

    result["pressure_std_15min"] = pressure_std.to_numpy()

    difference = result["CHMBR_PRESS_mTorr"] - result["pressure_mean_15min"]

    valid_std = result["pressure_std_15min"].where(result["pressure_std_15min"] > 1e-8)

    result["pressure_zscore"] = difference / valid_std

    result["pressure_spike_valid"] = result["pressure_zscore"].notna()

    result["pressure_spike"] = result["pressure_zscore"] >= threshold

    return result


def calculate_hours_since_cleaning(
    routes: pd.DataFrame,
    maintenance: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate hours since cleaning and maintenance."""

    left = routes.copy()
    right = maintenance.copy()

    left["track_in_ts"] = pd.to_datetime(left["track_in_ts"])

    right["end_ts"] = pd.to_datetime(right["end_ts"])

    left["chamber_id"] = left["chamber_id"].astype(str)
    right["chamber_id"] = right["chamber_id"].astype(str)

    left = left.sort_values("track_in_ts")

    cleaning = right.loc[
        right["pm_type"].isin(["WET_CLEAN", "DRY_CLEAN"]),
        ["chamber_id", "end_ts"],
    ].copy()

    cleaning = cleaning.rename(columns={"end_ts": "last_clean_end_ts"})

    cleaning = cleaning.sort_values("last_clean_end_ts")

    result = pd.merge_asof(
        left,
        cleaning,
        left_on="track_in_ts",
        right_on="last_clean_end_ts",
        by="chamber_id",
        direction="backward",
    )

    result["hours_since_cleaning"] = (
        result["track_in_ts"] - result["last_clean_end_ts"]
    ).dt.total_seconds() / 3600

    pm = right[["chamber_id", "end_ts", "pm_type"]].rename(
        columns={
            "end_ts": "last_pm_end_ts",
            "pm_type": "last_pm_type",
        }
    )

    pm = pm.sort_values("last_pm_end_ts")

    result = pd.merge_asof(
        result,
        pm,
        left_on="track_in_ts",
        right_on="last_pm_end_ts",
        by="chamber_id",
        direction="backward",
    )

    result["hours_since_pm"] = (
        result["track_in_ts"] - result["last_pm_end_ts"]
    ).dt.total_seconds() / 3600

    result["cleaning_history_missing"] = result["last_clean_end_ts"].isna()

    result["pm_history_missing"] = result["last_pm_end_ts"].isna()

    result["within_6h_of_pm"] = result["hours_since_pm"].between(0, 6)

    return result


def calculate_cross_chamber_yield(
    routes: pd.DataFrame,
    lots: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare lot yields across comparable chambers."""

    result = routes.copy()

    lot_data = lots.rename(columns={"product": "product_type"})[
        ["lot_id", "product_type", "lot_yield"]
    ].copy()

    result["lot_id"] = result["lot_id"].astype(str)
    lot_data["lot_id"] = lot_data["lot_id"].astype(str)

    result = result.merge(
        lot_data,
        on="lot_id",
        how="left",
        validate="many_to_one",
    )

    group_columns = [
        "product_type",
        "step_name",
        "chamber_id",
    ]

    chamber_groups = result.groupby(
        group_columns,
        observed=True,
    )["lot_yield"]

    result["chamber_mean_yield"] = chamber_groups.transform("mean")

    result["chamber_lot_count"] = chamber_groups.transform("count")

    peer_groups = result.groupby(
        ["product_type", "step_name"],
        observed=True,
    )["lot_yield"]

    total_yield = peer_groups.transform("sum")
    total_count = peer_groups.transform("count")

    chamber_sum = chamber_groups.transform("sum")

    peer_count = total_count - result["chamber_lot_count"]

    peer_sum = total_yield - chamber_sum

    result["peer_mean_yield"] = peer_sum / peer_count.where(peer_count > 0)

    result["peer_lot_count"] = peer_count

    result["yield_gap"] = result["chamber_mean_yield"] - result["peer_mean_yield"]

    result["yield_comparison_missing"] = result["yield_gap"].isna()

    yield_pivot = result.pivot_table(
        index=["product_type", "step_name"],
        columns="chamber_id",
        values="lot_yield",
        aggfunc="mean",
        observed=True,
    )

    return result, yield_pivot


def main() -> None:
    print("=" * 60)
    print("WAFERGUARD - DAY 4 CLASS 2")
    print("=" * 60)

    actual_times = pd.date_range(
        "2026-01-01 10:00:00",
        periods=180,
        freq="10s",
    )

    true_offset = 60

    pressure = np.full(180, 50.0)

    event_positions = [30, 90, 150]

    for position in event_positions:
        pressure[position : position + 15] += 5.0

    telemetry = pd.DataFrame(
        {
            "ts": actual_times + pd.Timedelta(seconds=true_offset),
            "CHMBR_PRESS_mTorr": pressure,
        }
    )

    maintenance = pd.DataFrame(
        {
            "end_ts": actual_times[event_positions],
        }
    )

    estimated_offset = estimate_clock_offset(
        telemetry,
        maintenance,
    )

    error = abs(true_offset - estimated_offset)

    print("Actual offset:", true_offset, "seconds")
    print("Estimated offset:", estimated_offset, "seconds")
    print("Estimation error:", error, "seconds")

    assert error <= 10

    print("\nClock offset estimation passed.")


if __name__ == "__main__":
    main()
