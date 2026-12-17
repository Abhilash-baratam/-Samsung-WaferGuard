from __future__ import annotations

import pathlib
from time import perf_counter

import numpy as np
import pandas as pd

from waferguard.features.build_sensor_summary import (
    SENSOR_COLUMNS,
    prepare_chamber_telemetry,
)

BASE = pathlib.Path("data/processed")


def summarize_visits(
    telemetry: pd.DataFrame,
    routes: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize sensor readings during manufacturing visits."""

    times = (
        pd.DatetimeIndex(telemetry["ts"])
        .as_unit("ns")
        .to_numpy(dtype="datetime64[ns]")
        .astype(np.int64)
    )
    starts = (
        pd.DatetimeIndex(routes["track_in_ts"])
        .as_unit("ns")
        .to_numpy(dtype="datetime64[ns]")
        .astype(np.int64)
    )
    ends = (
        pd.DatetimeIndex(routes["track_out_ts"])
        .as_unit("ns")
        .to_numpy(dtype="datetime64[ns]")
        .astype(np.int64)
    )

    left = np.searchsorted(times, starts, side="left")
    right = np.searchsorted(times, ends, side="right")

    result = routes[["lot_id"]].copy()

    for sensor in SENSOR_COLUMNS:
        values = telemetry[sensor].to_numpy(dtype=np.float64)

        valid = np.isfinite(values)

        safe = np.where(valid, values, 0.0)

        count_prefix = np.concatenate(([0], np.cumsum(valid)))

        sum_prefix = np.concatenate(([0.0], np.cumsum(safe)))

        square_prefix = np.concatenate(([0.0], np.cumsum(safe**2)))

        result[f"{sensor}_count"] = count_prefix[right] - count_prefix[left]

        result[f"{sensor}_sum"] = sum_prefix[right] - sum_prefix[left]

        result[f"{sensor}_square_sum"] = square_prefix[right] - square_prefix[left]

        max_values = np.where(valid, values, -np.inf)

        # Efficient range maximum queries.
        maxima = np.full(len(routes), -np.inf)

        l = left.copy()
        r = right.copy()

        size = 1 << (max(len(values), 1) - 1).bit_length()

        tree = np.full(2 * size, -np.inf)

        tree[size : size + len(values)] = max_values

        level = size // 2

        while level > 0:
            tree[level : 2 * level] = np.maximum(
                tree[2 * level : 4 * level : 2],
                tree[2 * level + 1 : 4 * level : 2],
            )

            level //= 2

        l += size
        r += size

        while np.any(l < r):
            active = l < r

            take_left = active & (l % 2 == 1)

            maxima[take_left] = np.maximum(
                maxima[take_left],
                tree[l[take_left]],
            )

            l[take_left] += 1

            take_right = (l < r) & (r % 2 == 1)

            r[take_right] -= 1

            maxima[take_right] = np.maximum(
                maxima[take_right],
                tree[r[take_right]],
            )

            l //= 2
            r //= 2

        maxima[~np.isfinite(maxima)] = np.nan

        result[f"{sensor}_max"] = maxima

    return result


def build_wafer_sensor_summary() -> None:
    """Generate 48 sensor features for every wafer."""

    started = perf_counter()

    routes = pd.read_parquet(BASE / "corrected_routing_steps.parquet")

    index = pd.read_parquet(BASE / "wafer_maps_index.parquet")

    offset_table = pd.read_parquet(BASE / "estimated_clock_offsets.parquet")

    offsets: dict[str, int] = dict(
        zip(
            offset_table["chamber_id"].astype(str),
            offset_table["estimated_offset_seconds"].astype(int),
        )
    )

    routes = routes.loc[
        routes["module"].astype(str).isin(["ETCH", "CVD", "LITHO", "CMP"])
    ].copy()

    partitions = sorted((BASE / "chamber_telemetry").rglob("*.parquet"))

    summaries: list[pd.DataFrame] = []

    for path in partitions:
        chamber = path.parent.name.split("=", 1)[1]

        chamber_routes = routes.loc[routes["chamber_id"].astype(str) == chamber].copy()

        if chamber_routes.empty:
            continue

        telemetry = prepare_chamber_telemetry(path, offsets)

        summary = summarize_visits(
            telemetry,
            chamber_routes,
        )

        summaries.append(summary)

        print(f"{chamber}: {len(summary)} visits summarized")

        del telemetry

    visits = pd.concat(summaries, ignore_index=True)

    if len(visits) != len(routes):
        raise ValueError("Missing manufacturing visits")

    aggregation: dict[str, str] = {}

    for sensor in SENSOR_COLUMNS:
        aggregation[f"{sensor}_count"] = "sum"
        aggregation[f"{sensor}_sum"] = "sum"
        aggregation[f"{sensor}_square_sum"] = "sum"
        aggregation[f"{sensor}_max"] = "max"

    pooled = visits.groupby(
        "lot_id",
        observed=True,
    ).agg(aggregation)

    features: dict[str, pd.Series[float]] = {}
    for sensor in SENSOR_COLUMNS:
        count = pooled[f"{sensor}_count"]

        count = count.where(count > 0)

        mean = pooled[f"{sensor}_sum"] / count

        variance = (pooled[f"{sensor}_square_sum"] / count - mean**2).clip(lower=0)

        features[f"{sensor}_mean"] = mean

        features[f"{sensor}_std"] = np.sqrt(variance)

        features[f"{sensor}_max"] = pooled[f"{sensor}_max"]

    lot_features = pd.DataFrame(features).astype("float32").reset_index()

    feature_columns = list(features.keys())

    index["lot_id"] = index["lot_id"].astype(str)

    lot_features["lot_id"] = lot_features["lot_id"].astype(str)

    result = index[["wafer_id", "lot_id"]].merge(
        lot_features,
        on="lot_id",
        how="left",
        validate="many_to_one",
    )

    if len(result) != len(index):
        raise ValueError("Wafer records lost")

    if not result["wafer_id"].is_unique:
        raise ValueError("Duplicate wafer IDs")

    if len(feature_columns) != 48:
        raise ValueError("Expected 48 features")

    missing = int(result[feature_columns].isna().sum().sum())

    output = BASE / "wafer_sensor_summary.parquet"

    result.to_parquet(output, index=False)

    print("\nWAFER SENSOR SUMMARY")
    print("Manufacturing visits:", len(visits))
    print("Lots:", len(lot_features))
    print("Wafers:", len(result))
    print("Sensor features:", len(feature_columns))
    print("Total columns:", len(result.columns))
    print("Missing feature values:", missing)
    print("Saved:", output)

    print(f"Execution time: {perf_counter() - started:.2f} seconds")


if __name__ == "__main__":
    build_wafer_sensor_summary()
