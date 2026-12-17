from pathlib import Path
from time import perf_counter

import pandas as pd

from waferguard.features.telemetry import (
    align_sensor_readings,
    calculate_cross_chamber_yield,
    calculate_hours_since_cleaning,
    calculate_pressure_spikes,
    calculate_rf_stability,
    correct_route_timestamps,
    correct_telemetry_timestamps,
    estimate_clock_offset,
    handle_missing_sensor_values,
)

BASE = Path("data/processed")

SENSOR_COLUMNS = [
    "RF_FWD_PWR_W",
    "RF_REFL_PWR_W",
    "CHMBR_PRESS_mTorr",
    "THROTTLE_VALVE_POS_pct",
    "ESC_TEMP_C",
    "HE_BACKSIDE_PRESS_Torr",
    "GAS_CF4_sccm",
    "GAS_O2_sccm",
    "SHOWERHEAD_TEMP_C",
    "HOTPLATE_Z1_C",
    "HOTPLATE_Z2_C",
    "HOTPLATE_Z3_C",
    "CMP_DOWNFORCE_psi",
    "CMP_PAD_TEMP_C",
    "ROBOT_ARM_VIB_g",
    "RF_HOURS",
]


def estimate_all_offsets(
    maintenance: pd.DataFrame,
) -> dict[str, int]:
    """Estimate clock offsets for all chambers."""

    offsets: dict[str, int] = {}
    failures: list[str] = []

    partitions = sorted((BASE / "chamber_telemetry").rglob("*.parquet"))

    if len(partitions) != 20:
        raise ValueError(f"Expected 20 partitions, got {len(partitions)}")

    for path in partitions:
        chamber = path.parent.name.split("=", 1)[1]

        telemetry = pd.read_parquet(
            path,
            columns=["ts", "CHMBR_PRESS_mTorr"],
        )

        chamber_pm = maintenance.loc[
            maintenance["chamber_id"].astype(str) == chamber
        ].copy()

        try:
            offset = estimate_clock_offset(
                telemetry,
                chamber_pm,
            )
        except ValueError as exc:
            failures.append(chamber)

            print(f"{chamber}: estimation failed: {exc}")
            continue

        offsets[chamber] = offset

        print(f"{chamber}: {offset:+d} seconds | PM records: {len(chamber_pm)}")

    print("\nSuccessful estimates:", len(offsets))
    print("Failed estimates:", len(failures))

    if failures:
        raise RuntimeError(f"Unresolved clock offsets: {failures}")

    return offsets


def prepare_corrected_routes(
    offsets: dict[str, int],
) -> pd.DataFrame:
    """Correct manufacturing route timestamps."""

    routes = pd.read_parquet(BASE / "tool_routing_steps.parquet")

    corrected = correct_route_timestamps(
        routes,
        offsets,
    )

    if len(corrected) != len(routes):
        raise ValueError("Route records were lost")

    original_duration = pd.to_datetime(routes["track_out_ts"]) - pd.to_datetime(
        routes["track_in_ts"]
    )

    corrected_duration = corrected["track_out_ts"] - corrected["track_in_ts"]

    if not (original_duration.to_numpy() == corrected_duration.to_numpy()).all():
        raise ValueError("Route durations changed")

    if not (corrected["track_out_ts"] > corrected["track_in_ts"]).all():
        raise ValueError("Invalid route timestamps")

    output = BASE / "corrected_routing_steps.parquet"

    corrected.to_parquet(
        output,
        index=False,
    )

    print("\nROUTE TIMESTAMP CORRECTION")
    print("Original routes:", len(routes))
    print("Corrected routes:", len(corrected))
    print("Lost routes:", len(routes) - len(corrected))
    print("Route durations preserved: YES")
    print("Saved:", output)

    return corrected


def prepare_chamber_telemetry(
    path: Path,
    offsets: dict[str, int],
) -> pd.DataFrame:
    """Correct timestamps and handle missing sensor values."""

    chamber = path.parent.name.split("=", 1)[1]

    telemetry = pd.read_parquet(path)

    telemetry["chamber_id"] = chamber

    original_rows = len(telemetry)

    missing_before = int(telemetry[SENSOR_COLUMNS].isna().sum().sum())

    corrected = correct_telemetry_timestamps(
        telemetry,
        offsets[chamber],
    )

    del telemetry

    cleaned = handle_missing_sensor_values(
        corrected,
        SENSOR_COLUMNS,
        max_fill_seconds=30,
    )

    del corrected

    missing_after = int(cleaned[SENSOR_COLUMNS].isna().sum().sum())

    if len(cleaned) != original_rows:
        raise ValueError(f"Rows lost in chamber {chamber}")

    if missing_after > missing_before:
        raise ValueError(f"Missing values increased in {chamber}")

    if not cleaned["ts"].is_monotonic_increasing:
        raise ValueError(f"Unsorted timestamps in {chamber}")

    print(
        f"{chamber} | "
        f"Rows: {len(cleaned)} | "
        f"Missing before: {missing_before} | "
        f"Missing after: {missing_after}"
    )

    return cleaned


def check_all_chambers(
    offsets: dict[str, int],
) -> None:
    """Validate telemetry preparation for all chambers."""

    partitions = sorted((BASE / "chamber_telemetry").rglob("*.parquet"))

    total_rows = 0

    print("\nTELEMETRY PREPARATION")

    for path in partitions:
        cleaned = prepare_chamber_telemetry(
            path,
            offsets,
        )

        total_rows += len(cleaned)

        del cleaned

    print("\nTotal chambers processed:", len(partitions))
    print("Total telemetry rows:", total_rows)

    if total_rows != 10852200:
        raise ValueError("Unexpected total telemetry row count")

    print("Telemetry preparation completed.")


def build_investigation_features(
    offsets: dict[str, int],
) -> None:
    """Combine telemetry and investigation features."""

    routes = pd.read_parquet(BASE / "corrected_routing_steps.parquet")

    maintenance = pd.read_parquet(BASE / "pm_maintenance_logs.parquet")

    lots = pd.read_parquet(BASE / "wafer_lots.parquet")

    partitions = sorted((BASE / "chamber_telemetry").rglob("*.parquet"))

    results: list[pd.DataFrame] = []

    print("\nBUILDING INVESTIGATION FEATURES")

    for path in partitions:
        chamber = path.parent.name.split("=", 1)[1]

        telemetry = prepare_chamber_telemetry(
            path,
            offsets,
        )

        telemetry = calculate_rf_stability(telemetry)

        telemetry = calculate_pressure_spikes(telemetry)

        chamber_routes = routes.loc[routes["chamber_id"].astype(str) == chamber].copy()

        selected_columns = [
            "chamber_id",
            "ts",
            "RF_HOURS",
            "rf_stability_15min",
            "pressure_zscore",
            "pressure_spike",
        ]

        aligned = align_sensor_readings(
            chamber_routes,
            telemetry[selected_columns],
            tolerance_seconds=30,
        )

        results.append(aligned)

        print(f"{chamber}: {len(aligned)} visits processed")

        del telemetry

    combined = pd.concat(
        results,
        ignore_index=True,
    )

    combined = calculate_hours_since_cleaning(
        combined,
        maintenance,
    )

    yield_features, yield_pivot = calculate_cross_chamber_yield(
        routes,
        lots,
    )

    yield_columns = [
        "lot_id",
        "step_seq",
        "chamber_id",
        "peer_mean_yield",
        "peer_lot_count",
        "yield_gap",
    ]

    for column in ["lot_id", "chamber_id"]:
        combined[column] = combined[column].astype(str)

        yield_features[column] = yield_features[column].astype(str)

    combined = combined.merge(
        yield_features[yield_columns],
        on=[
            "lot_id",
            "step_seq",
            "chamber_id",
        ],
        how="left",
        validate="one_to_one",
    )

    if len(combined) != len(routes):
        raise ValueError("Investigation route count mismatch")

    matched = int(combined["sensor_matched"].sum())

    unmatched = len(combined) - matched

    output = BASE / "route_investigation_features.parquet"

    combined.to_parquet(
        output,
        index=False,
    )

    yield_pivot.to_parquet(BASE / "cross_chamber_yield.parquet")

    print("\nINVESTIGATION FEATURE SUMMARY")

    print("Chambers processed:", len(partitions))
    print("Total route records:", len(combined))
    print("Matched sensor records:", matched)
    print("Unmatched sensor records:", unmatched)
    print("Total columns:", len(combined.columns))
    print("Saved:", output)

    print("Investigation features completed.")


def main() -> None:
    started = perf_counter()

    maintenance = pd.read_parquet(BASE / "pm_maintenance_logs.parquet")

    print("=" * 60)
    print("WAFERGUARD - CLOCK OFFSET ESTIMATION")
    print("=" * 60)

    offsets = estimate_all_offsets(maintenance)

    offset_table = pd.DataFrame(
        {
            "chamber_id": list(offsets.keys()),
            "estimated_offset_seconds": list(offsets.values()),
        }
    )

    output = BASE / "estimated_clock_offsets.parquet"

    offset_table.to_parquet(
        output,
        index=False,
    )

    print("\nSaved:", output)
    print("Total chambers:", len(offsets))
    prepare_corrected_routes(offsets)
    build_investigation_features(offsets)

    elapsed = perf_counter() - started

    print(f"Execution time: {elapsed:.2f} seconds")


if __name__ == "__main__":
    main()
