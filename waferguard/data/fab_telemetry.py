from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from numpy.typing import NDArray


def build_sensor_baseline(config_path: Path) -> pd.DataFrame:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    source = config["source"]

    raw = pd.read_csv(
        source["path"],
        sep=r"\s+",
        header=None,
        usecols=source["selected_columns"],
        engine="python",
    )

    scaled = (raw - raw.mean()) / raw.std(ddof=0)

    rng = np.random.default_rng(config["seed"])
    readings = pd.DataFrame(index=raw.index)

    for name, sensor in config["sensors"].items():
        if sensor.get("derived"):
            signal = rng.standard_normal(len(raw))
        else:
            signal = scaled[sensor["source_column"]]

        readings[name] = float(sensor["setpoint"]) + float(sensor["scale"]) * signal

    return readings.astype("float64")


def add_edge_ring_fault(
    readings: pd.DataFrame, during_fault: NDArray[np.bool_]
) -> pd.DataFrame:
    updated = readings.astype("float64").copy()
    count = int(during_fault.sum())

    # Make the forward power rise and fall repeatedly.
    wave = np.sin(np.arange(count) / 5.0)
    updated.loc[during_fault, "RF_FWD_PWR_W"] += 20.0 * wave

    # Make the reflected power rise slowly.
    updated.loc[during_fault, "RF_REFL_PWR_W"] += np.linspace(0.0, 4.0, count)

    return updated


def apply_fault_pattern(
    readings: pd.DataFrame,
    during_fault: NDArray[np.bool_],
    pattern: str,
) -> pd.DataFrame:

    updated = readings.astype("float64").copy()
    count = int(during_fault.sum())

    if count == 0:
        return updated

    ramp = np.linspace(0.0, 1.0, count)
    wave = np.sin(np.arange(count) / 5.0)

    if pattern in ("Edge-Ring", "Edge-Loc"):
        return add_edge_ring_fault(updated, during_fault)

    elif pattern == "Center":
        updated.loc[during_fault, "SHOWERHEAD_TEMP_C"] += 5.0 * ramp

        updated.loc[during_fault, "CHMBR_PRESS_mTorr"] += 4.0

    elif pattern == "Donut":
        outer_zones = updated.loc[during_fault, ["HOTPLATE_Z1_C", "HOTPLATE_Z3_C"]].max(
            axis=1
        )
        updated.loc[during_fault, "HOTPLATE_Z2_C"] = outer_zones.to_numpy() + 0.8

    elif pattern == "Scratch":
        updated.loc[during_fault, "CMP_DOWNFORCE_psi"] += 2.0 * np.maximum(wave, 0.0)

        updated.loc[during_fault, "ROBOT_ARM_VIB_g"] += 0.03 * np.maximum(wave, 0.0)

    elif pattern == "Loc":
        spikes = np.where(wave > 0.9, 8.0, 0.0)

        updated.loc[during_fault, "CHMBR_PRESS_mTorr"] += spikes

    elif pattern == "none":
        pass

    else:
        raise ValueError(f"Unsupported pattern: {pattern}")

    return updated


def build_chamber_timeline(
    baseline: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    seed: int = 2026,
    interval_seconds: int = 10,
) -> pd.DataFrame:

    if interval_seconds <= 0:
        raise ValueError("Telemetry interval must be positive")

    rng = np.random.default_rng(seed)

    times = pd.date_range(
        start,
        end,
        freq=pd.Timedelta(seconds=interval_seconds),
        inclusive="left",
    )

    start_row = int(rng.integers(0, len(baseline)))

    indices = (np.arange(len(times)) + start_row) % len(baseline)

    readings = baseline.iloc[indices].reset_index(drop=True)

    readings = readings.astype("float64")

    readings.insert(0, "ts", times)

    return readings


def inject_chamber_faults(
    readings: pd.DataFrame,
    causes: pd.DataFrame,
    chamber_id: str,
    seed: int = 2026,
    maintenance: pd.DataFrame | None = None,
) -> pd.DataFrame:

    rng = np.random.default_rng(seed)

    updated = readings.copy()
    sensor_columns = readings.columns.drop("ts")
    baseline_sensors = readings[sensor_columns].astype("float64")

    chamber_causes = causes.loc[causes["root_cause_chamber"] == chamber_id].sort_values(
        "event_ts"
    )

    times = pd.DatetimeIndex(updated["ts"])

    durations = rng.integers(2, 9, size=len(chamber_causes))

    events = pd.DatetimeIndex(chamber_causes["event_ts"])
    maintenance_ends = pd.DatetimeIndex([])
    if maintenance is not None and not maintenance.empty:
        maintenance_ends = pd.DatetimeIndex(maintenance["end_ts"].sort_values())

    for event, pattern, hours in zip(
        events,
        chamber_causes["dominant_pattern"],
        durations,
    ):
        half_window = pd.Timedelta(hours=float(hours) / 2)
        start = event - half_window
        end = event + half_window

        if pattern == "Loc":
            prior_pm = maintenance_ends[maintenance_ends <= event]
            if len(prior_pm) == 0 or event - prior_pm[-1] > pd.Timedelta(hours=6):
                continue
            start = max(start, prior_pm[-1])

        left = times.searchsorted(start)
        right = times.searchsorted(end)

        if left >= right:
            continue

        segment = baseline_sensors.iloc[left:right].copy()

        mask = np.ones(len(segment), dtype=bool)

        changed = apply_fault_pattern(
            segment,
            mask,
            str(pattern),
        )

        updated.loc[segment.index, sensor_columns] = changed

    return updated


def add_rf_hours(
    readings: pd.DataFrame,
    maintenance: pd.DataFrame,
) -> pd.DataFrame:

    if not isinstance(maintenance, pd.DataFrame):
        raise TypeError("maintenance must be a pandas DataFrame")
    required = {"start_ts", "end_ts", "pm_type"}
    missing = required.difference(maintenance.columns)
    if missing:
        raise ValueError(f"Maintenance data missing columns: {sorted(missing)}")

    updated = readings.copy()

    times = pd.DatetimeIndex(updated["ts"])

    running = np.ones(len(times), dtype=bool)

    for start, end in zip(
        maintenance["start_ts"],
        maintenance["end_ts"],
    ):
        left = times.searchsorted(start)
        right = times.searchsorted(end)

        running[left:right] = False

    cumulative = np.cumsum(running.astype("float64")) * (10.0 / 3600.0)

    resets = np.zeros(len(times), dtype="float64")

    wet_ends = maintenance.loc[
        maintenance["pm_type"] == "WET_CLEAN",
        "end_ts",
    ]

    for end in wet_ends:
        position = times.searchsorted(end)

        if position < len(times):
            resets[position] = cumulative[position]

    rf_hours = cumulative - np.maximum.accumulate(resets)

    updated["RF_HOURS"] = rf_hours.astype("float32")
    sensor_columns = updated.select_dtypes(include="number").columns
    updated[sensor_columns] = updated[sensor_columns].astype("float32")

    return updated


def inject_post_pm_faults(
    readings: pd.DataFrame,
    maintenance: pd.DataFrame,
    chamber_id: str,
) -> pd.DataFrame:

    if not isinstance(maintenance, pd.DataFrame):
        raise TypeError("maintenance must be a pandas DataFrame")

    updated = readings.copy()
    times = pd.DatetimeIndex(updated["ts"])

    updated["pm_end_event"] = False
    pressure = updated["CHMBR_PRESS_mTorr"].to_numpy(dtype="float64", copy=True)
    pm_ends = maintenance["end_ts"].sort_values().to_numpy()
    for end in pm_ends:
        event_position = int(times.searchsorted(end))
        if event_position >= len(times):
            continue
        updated.loc[event_position, "pm_end_event"] = True
        right = int(times.searchsorted(end + pd.Timedelta(hours=6)))
        pressure[event_position:right] += 2.5

    updated["CHMBR_PRESS_mTorr"] = pressure

    return updated


def validate_factory_timelines() -> None:
    from waferguard.data.fab_context import run

    run(
        Path("data/processed/wafer_maps_index.parquet"),
        Path("configs/sensor_map.yaml"),
        Path("data/processed"),
        Path("data/evaluation"),
    )
    print("\nFactory timeline validation passed.")


def main() -> None:
    normal = build_sensor_baseline(Path("configs/sensor_map.yaml"))

    times = pd.date_range("2026-01-01", periods=len(normal), freq="10s")

    start = pd.Timestamp("2026-01-01 01:00")
    end = pd.Timestamp("2026-01-01 03:00")

    during_fault = (times >= start) & (times < end)

    # Class 11: Test all defect patterns
    patterns = [
        "Edge-Ring",
        "Edge-Loc",
        "Center",
        "Donut",
        "Scratch",
        "Loc",
        "none",
    ]

    print("\nTesting all fault patterns:")

    for pattern in patterns:
        result = apply_fault_pattern(normal, during_fault, pattern)

        changed = (result - normal).abs()

        sensors = changed.columns[changed.max() > 0].tolist()

        print(f"{pattern}: {sensors}")

        assert result.loc[~during_fault].equals(normal.loc[~during_fault])

        if pattern == "none":
            assert not sensors
        else:
            assert sensors

    print("\nAll fault pattern checks passed.")

    # Class 10: Clock difference and missing readings
    simulated = add_edge_ring_fault(normal, during_fault)

    rng = np.random.default_rng(2026)
    offset_seconds = int(rng.integers(-90, 91))

    missing = rng.random(simulated.shape) < 0.005
    recorded = simulated.mask(missing)

    machine_times = times + pd.Timedelta(seconds=offset_seconds)

    recorded.insert(0, "ts", machine_times)

    print(f"\nClock difference: {offset_seconds:+d} seconds")
    print(f"Sensor readings made blank: {missing.mean():.2%}")
    print(f"First real time: {times[0]}")
    print(f"First recorded time: {recorded['ts'].iloc[0]}")

    power = "RF_FWD_PWR_W"

    print(f"Rows affected: {during_fault.sum()}")
    print(f"Normal power variation: {normal.loc[during_fault, power].std():.2f} W")
    print(
        f"Power variation with fault: {simulated.loc[during_fault, power].std():.2f} W"
    )


if __name__ == "__main__":
    main()
    validate_factory_timelines()
