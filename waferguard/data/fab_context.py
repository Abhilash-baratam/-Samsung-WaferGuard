from pathlib import Path

import numpy as np
import pandas as pd
import yaml

SEED = 2026
PROCESSED_DIR = Path("data/processed")
START_WINDOW_DAYS = 60

BASE_ROUTE = [
    ("CVD_OX", "CVD"),
    ("LITHO_M1", "LITHO"),
    ("ETCH_POLY", "ETCH"),
    ("INSP_PARTICLE", "INSP"),
    ("CVD_NITRIDE", "CVD"),
    ("LITHO_M2", "LITHO"),
    ("ETCH_OXIDE", "ETCH"),
    ("CMP_W", "CMP"),
    ("INSP_SURFACE", "INSP"),
    ("CVD_METAL", "CVD"),
    ("LITHO_M3", "LITHO"),
    ("ETCH_METAL", "ETCH"),
    ("CMP_FINAL", "CMP"),
    ("TEST_ELECTRICAL", "TEST"),
]

PRODUCT_ROUTES = {
    "DRAM-A": BASE_ROUTE.copy(),
    "DRAM-B": BASE_ROUTE.copy(),
    "LOGIC-C": BASE_ROUTE.copy(),
}

PRODUCT_ROUTES["DRAM-B"][4] = ("CVD_DIELECTRIC", "CVD")

PRODUCT_ROUTES["LOGIC-C"][2] = ("ETCH_GATE", "ETCH")

CHAMBER_POOLS = {
    "ETCH": [
        "ETCH-01A",
        "ETCH-01B",
        "ETCH-02A",
        "ETCH-02B",
        "ETCH-03A",
        "ETCH-03B",
    ],
    "CVD": [
        "CVD-01A",
        "CVD-01B",
        "CVD-02A",
        "CVD-02B",
    ],
    "LITHO": [
        "LITHO-01A",
        "LITHO-02A",
        "LITHO-03A",
    ],
    "CMP": [
        "CMP-01A",
        "CMP-01B",
        "CMP-02A",
    ],
    "INSP": [
        "INSP-01A",
        "INSP-02A",
    ],
    "TEST": [
        "TEST-01A",
        "TEST-02A",
    ],
}
FAULT_SIGNATURES = {
    "Edge-Ring": ("ETCH",),
    "Edge-Loc": ("ETCH",),
    "Center": ("CVD",),
    "Donut": ("LITHO",),
    "Scratch": ("CMP",),
    "Loc": ("CVD", "ETCH"),
}
FAULT_STEP_NAMES = {
    "Edge-Ring": ("ETCH_POLY", "ETCH_OXIDE", "ETCH_GATE"),
    "Edge-Loc": ("ETCH_POLY", "ETCH_OXIDE", "ETCH_GATE"),
}


def build_wafer_lots(
    index: pd.DataFrame,
) -> pd.DataFrame:

    index = index.copy()

    index["pass_ratio"] = 1.0 - index["fail_ratio"]

    lots = index.groupby("lot_id", observed=True).agg(
        n_wafers=("wafer_id", "count"),
        lot_yield=("pass_ratio", "mean"),
        mean_die_count=("die_count", "mean"),
    )

    lots = lots.reset_index()

    pattern_counts = (
        index.groupby(
            ["lot_id", "failure_type"],
            observed=True,
        )
        .size()
        .reset_index(name="count")
    )

    dominant = (
        pattern_counts.sort_values(
            ["lot_id", "count", "failure_type"],
            ascending=[True, False, True],
        )
        .drop_duplicates("lot_id")[["lot_id", "failure_type"]]
        .rename(columns={"failure_type": "dominant_pattern"})
    )

    lots = lots.merge(
        dominant,
        on="lot_id",
        validate="one_to_one",
    )

    lots["product"] = np.select(
        [
            lots["mean_die_count"] < 500,
            lots["mean_die_count"] < 1500,
        ],
        ["DRAM-A", "DRAM-B"],
        default="LOGIC-C",
    )

    if not lots["n_wafers"].between(1, 25).all():
        raise ValueError("Unexpected wafer count per lot")

    lots["n_wafers"] = lots["n_wafers"].astype("int8")

    lots["lot_yield"] = lots["lot_yield"].astype("float32")

    for column in [
        "lot_id",
        "product",
        "dominant_pattern",
    ]:
        lots[column] = lots[column].astype("category")

    lots = lots.drop(columns=["mean_die_count"])

    return lots.sort_values("lot_id").reset_index(drop=True)


def build_routes(
    lots: pd.DataFrame,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    rng = np.random.default_rng(seed)

    lots = lots.sort_values("lot_id").reset_index(drop=True).copy()

    total = len(lots)

    start_date = pd.Timestamp(
        "2026-01-01",
        tz="Asia/Seoul",
    )

    start_offsets = np.linspace(
        0,
        START_WINDOW_DAYS * 24 * 3600,
        total,
        endpoint=False,
    ).astype(np.int64)

    lots["start_ts"] = start_date + pd.to_timedelta(start_offsets, unit="s")

    current_times = pd.DatetimeIndex(lots["start_ts"])

    route_frames: list[pd.DataFrame] = []

    products = lots["product"].astype(str).to_numpy()

    for step in range(14):
        step_names = np.array([PRODUCT_ROUTES[p][step][0] for p in products])

        modules = np.array([PRODUCT_ROUTES[p][step][1] for p in products])

        chambers = np.empty(total, dtype="U20")

        for module, pool in CHAMBER_POOLS.items():
            mask = modules == module

            chambers[mask] = rng.choice(
                pool,
                size=int(mask.sum()),
            )

        duration_minutes = rng.integers(
            120,
            361,
            size=total,
        )

        end_times = current_times + pd.to_timedelta(
            duration_minutes,
            unit="m",
        )

        frame = pd.DataFrame(
            {
                "lot_id": lots["lot_id"].to_numpy(),
                "step_seq": np.full(
                    total,
                    step + 1,
                    dtype=np.int16,
                ),
                "step_name": step_names,
                "module": modules,
                "chamber_id": chambers,
                "track_in_ts": current_times.tz_localize(None),
                "track_out_ts": end_times.tz_localize(None),
            }
        )

        route_frames.append(frame)

        current_times = end_times

    lots["test_ts"] = current_times

    routes = pd.concat(
        route_frames,
        ignore_index=True,
    )

    for column in [
        "lot_id",
        "step_name",
        "module",
        "chamber_id",
    ]:
        routes[column] = routes[column].astype("category")

    routes = routes.sort_values(["lot_id", "step_seq"]).reset_index(drop=True)

    return lots, routes


def assign_root_causes(
    lots: pd.DataFrame,
    routes: pd.DataFrame,
    seed: int = SEED,
) -> pd.DataFrame:

    rng = np.random.default_rng(seed)

    defective_lots = lots.loc[
        lots["dominant_pattern"].isin(FAULT_SIGNATURES),
        ["lot_id", "dominant_pattern"],
    ].copy()

    candidates = routes.merge(
        defective_lots,
        on="lot_id",
        how="inner",
        validate="many_to_one",
    )

    valid = np.zeros(
        len(candidates),
        dtype=bool,
    )

    for pattern, modules in FAULT_SIGNATURES.items():
        mask = (candidates["dominant_pattern"] == pattern) & candidates["module"].isin(
            modules
        )
        if pattern in FAULT_STEP_NAMES:
            mask &= candidates["step_name"].isin(FAULT_STEP_NAMES[pattern])

        valid |= mask.to_numpy(dtype=bool)

    candidates = candidates.loc[valid].copy()

    candidates["random_score"] = rng.random(len(candidates))

    causes = (
        candidates.sort_values(["lot_id", "random_score"])
        .drop_duplicates("lot_id")
        .copy()
    )

    causes["event_ts"] = (
        causes["track_in_ts"] + (causes["track_out_ts"] - causes["track_in_ts"]) / 2
    )

    causes = causes[
        [
            "lot_id",
            "dominant_pattern",
            "step_seq",
            "step_name",
            "module",
            "chamber_id",
            "event_ts",
        ]
    ].rename(
        columns={
            "chamber_id": "root_cause_chamber",
            "module": "root_cause_module",
        }
    )

    causes = causes.reset_index(drop=True)

    assert causes["lot_id"].is_unique

    assert len(causes) == len(defective_lots)

    assert not causes["root_cause_module"].isin(["INSP", "TEST"]).any()

    return causes


def build_cohort_effects(
    lots: pd.DataFrame,
    routes: pd.DataFrame,
    causes: pd.DataFrame,
) -> pd.DataFrame:

    visits = routes.copy()

    visits["visit_ts"] = (
        visits["track_in_ts"] + (visits["track_out_ts"] - visits["track_in_ts"]) / 2
    )

    chamber_column = (
        "root_cause_chamber" if "root_cause_chamber" in causes else "chamber_id"
    )
    event_columns = [chamber_column, "event_ts"]
    if "lot_id" in causes:
        event_columns.append("lot_id")

    events = causes[event_columns].rename(
        columns={
            chamber_column: "chamber_id",
            "lot_id": "cause_lot_id",
        }
    )

    visits["chamber_id"] = visits["chamber_id"].astype(str)

    events["chamber_id"] = events["chamber_id"].astype(str)

    visits = visits.sort_values("visit_ts")
    events = events.sort_values("event_ts")

    matched = pd.merge_asof(
        visits,
        events,
        left_on="visit_ts",
        right_on="event_ts",
        by="chamber_id",
        direction="nearest",
        tolerance=pd.Timedelta(hours=4),
    )

    matched["fault_exposed"] = matched["event_ts"].notna()
    if "cause_lot_id" in matched:
        matched["fault_exposed"] &= matched["lot_id"].astype(str) != matched[
            "cause_lot_id"
        ].astype(str)

    matched = matched.merge(
        lots[["lot_id", "lot_yield"]],
        on="lot_id",
        how="left",
        validate="many_to_one",
    )

    matched["original_defect_rate"] = 1.0 - matched["lot_yield"]
    matched["simulated_defect_rate"] = np.clip(
        matched["original_defect_rate"] + np.where(matched["fault_exposed"], 0.06, 0.0),
        0.0,
        1.0,
    )
    matched["simulated_visit_yield"] = 1.0 - matched["simulated_defect_rate"]
    matched = matched.drop(columns=["cause_lot_id"], errors="ignore")

    return matched.sort_values(["lot_id", "step_seq"]).reset_index(drop=True)


def run(
    index_path: Path,
    sensor_map_path: Path,
    processed_dir: Path,
    evaluation_dir: Path,
) -> None:
    from waferguard.data.fab_maintenance import (
        align_loc_causes_with_maintenance,
        build_maintenance_schedule,
    )
    from waferguard.data.fab_telemetry import (
        add_rf_hours,
        build_chamber_timeline,
        build_sensor_baseline,
        inject_chamber_faults,
        inject_post_pm_faults,
    )

    index_path = Path(index_path)
    sensor_map_path = Path(sensor_map_path)
    processed_dir = Path(processed_dir)
    evaluation_dir = Path(evaluation_dir)

    output_files = [
        processed_dir / "wafer_lots.parquet",
        processed_dir / "tool_routing_steps.parquet",
        processed_dir / "lot_cohort_effects.parquet",
        evaluation_dir / "investigations.jsonl",
    ]
    existing = [path for path in output_files if path.exists()]
    if existing:
        raise FileExistsError(
            "Factory context outputs already exist: "
            + ", ".join(str(path) for path in existing)
        )

    index = pd.read_parquet(index_path)
    lots = build_wafer_lots(index)
    lots, routes = build_routes(lots)

    start = routes["track_in_ts"].min()
    end = routes["track_out_ts"].max()
    chambers = sorted(routes["chamber_id"].astype(str).unique())
    sensor_config = yaml.safe_load(sensor_map_path.read_text(encoding="utf-8"))
    simulation_config = sensor_config["simulation"]
    interval_seconds = int(simulation_config["sampling_interval_seconds"])
    if interval_seconds != 10:
        raise ValueError("Factory telemetry must use ten-second intervals")
    dropout_probability = float(simulation_config["dropout_probability"])
    if not 0 <= dropout_probability <= 1:
        raise ValueError("Dropout probability must be between zero and one")
    max_clock_offset = int(simulation_config["max_clock_offset_seconds"])
    baseline = build_sensor_baseline(sensor_map_path)
    if not routes.groupby("lot_id", observed=True)["step_seq"].count().eq(14).all():
        raise ValueError("Every lot must contain exactly 14 route steps")
    durations = (
        routes["track_out_ts"] - routes["track_in_ts"]
    ).dt.total_seconds() / 3600
    if not durations.between(2, 6).all():
        raise ValueError("Route steps must last between two and six hours")

    print(f"Total labelled wafers: {len(index):,}")
    print(f"Total lots: {len(lots):,}")
    print(f"Total routing steps: {len(routes):,}")
    print(f"Total chambers: {len(chambers)}")

    processed_dir.mkdir(parents=True, exist_ok=True)
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    telemetry_dir = processed_dir / "chamber_telemetry"
    maintenance_dir = processed_dir / "maintenance"
    private_dir = processed_dir / "fab_eval"
    telemetry_dir.mkdir(exist_ok=True)
    maintenance_dir.mkdir(exist_ok=True)
    private_dir.mkdir(exist_ok=True)

    lots.to_parquet(processed_dir / "wafer_lots.parquet", index=False)
    routes.to_parquet(processed_dir / "tool_routing_steps.parquet", index=False)
    maintenance_by_chamber: dict[str, pd.DataFrame] = {}
    offsets: dict[str, int] = {}
    for i, chamber in enumerate(chambers):
        maintenance = build_maintenance_schedule(chamber, start, end, seed=SEED + i)
        maintenance_by_chamber[chamber] = maintenance

    causes = assign_root_causes(lots, routes)
    causes, maintenance_by_chamber = align_loc_causes_with_maintenance(
        routes, causes, maintenance_by_chamber
    )
    cohort = build_cohort_effects(lots, routes, causes)
    for chamber, maintenance in maintenance_by_chamber.items():
        maintenance.to_parquet(maintenance_dir / f"{chamber}.parquet", index=False)
    cohort.to_parquet(processed_dir / "lot_cohort_effects.parquet", index=False)
    causes.to_parquet(private_dir / "root_causes.parquet", index=False)
    if cohort.duplicated(["lot_id", "step_seq"]).any():
        raise ValueError("Cohort table must be unique by lot and route step")
    print("\nRoot causes by signature:")
    print(causes["dominant_pattern"].value_counts().to_string())

    total_telemetry_rows = 0
    total_sensor_cells = 0
    total_dropout_cells = 0
    total_maintenance_records = 0
    total_maintenance_overlaps = 0
    for chamber in chambers:
        maintenance = maintenance_by_chamber[chamber]
        chamber_seed = SEED + chambers.index(chamber)
        readings = build_chamber_timeline(
            baseline,
            start,
            end,
            seed=chamber_seed,
            interval_seconds=interval_seconds,
        )
        original_readings = readings
        simulated = inject_chamber_faults(
            readings,
            causes,
            chamber,
            seed=chamber_seed,
            maintenance=maintenance,
        )
        sensor_columns = list(baseline.columns)
        changed_rows = simulated[sensor_columns].ne(
            original_readings[sensor_columns]
        ) & ~(
            simulated[sensor_columns].isna() & original_readings[sensor_columns].isna()
        )
        affected_rows = int(changed_rows.any(axis=1).sum())
        print(f"{chamber}: {affected_rows:,} fault-affected rows")

        simulated = add_rf_hours(simulated, maintenance)
        simulated = inject_post_pm_faults(simulated, maintenance, chamber)
        if not simulated["RF_HOURS"].ge(0).all():
            raise ValueError(f"Negative RF_HOURS for {chamber}")
        if (
            not simulated["ts"].is_unique
            or not simulated["ts"].diff().dropna().eq(pd.Timedelta(seconds=10)).all()
        ):
            raise ValueError(f"Invalid ten-second timeline for {chamber}")
        for pm in maintenance.to_dict("records"):
            left = simulated["ts"].searchsorted(pm["start_ts"])
            right = simulated["ts"].searchsorted(pm["end_ts"])
            running_hours = simulated["RF_HOURS"].iloc[left:right]
            if running_hours.diff().dropna().ne(0).any():
                raise ValueError(f"RF_HOURS increased during maintenance for {chamber}")
            if (
                pm["pm_type"] == "WET_CLEAN"
                and right < len(simulated)
                and simulated["RF_HOURS"].iloc[right] != 0
            ):
                raise ValueError(
                    f"RF_HOURS did not reset after wet cleaning for {chamber}"
                )

        previous_ends = maintenance["end_ts"].shift()
        overlaps = int((maintenance["start_ts"] < previous_ends).sum())
        if overlaps:
            raise ValueError(f"Maintenance windows overlap for {chamber}")
        if not maintenance["pm_id"].is_unique:
            raise ValueError(f"Maintenance IDs are not unique for {chamber}")
        if not (maintenance["end_ts"] > maintenance["start_ts"]).all():
            raise ValueError(f"Invalid maintenance interval for {chamber}")
        total_maintenance_records += len(maintenance)
        total_maintenance_overlaps += overlaps

        offset_rng = np.random.default_rng(chamber_seed + 1)
        offset = int(offset_rng.integers(-max_clock_offset, max_clock_offset + 1))
        offsets[chamber] = offset
        simulated.insert(
            1,
            "tool_ts",
            simulated["ts"] + pd.Timedelta(seconds=offset),
        )

        sensor_columns.append("RF_HOURS")
        dropout_rng = np.random.default_rng(chamber_seed)
        drop_mask = (
            dropout_rng.random((len(simulated), len(sensor_columns)))
            < dropout_probability
        )
        simulated.loc[:, sensor_columns] = simulated.loc[:, sensor_columns].mask(
            drop_mask
        )
        total_dropout_cells += int(drop_mask.sum())
        total_sensor_cells += int(drop_mask.size)
        simulated.insert(0, "chamber_id", chamber)
        numeric_columns = simulated.select_dtypes(include="number").columns
        simulated[numeric_columns] = simulated[numeric_columns].astype("float32")
        simulated.to_parquet(telemetry_dir / f"{chamber}.parquet", index=False)
        expected_pm_ends = int((maintenance["end_ts"] <= simulated["ts"].max()).sum())
        if int(simulated["pm_end_event"].sum()) != expected_pm_ends:
            raise ValueError(f"Missing PM-end pressure markers for {chamber}")
        total_telemetry_rows += len(simulated)
        print(f"Maintenance overlaps: {overlaps}")
        print(f"Maintenance records: {len(maintenance)}")
        print(f"Maximum RF hours: {simulated['RF_HOURS'].max():.2f}")
        print(f"{chamber}: {len(simulated):,} telemetry rows")
        del original_readings, readings, simulated

    loc_events = causes.loc[causes["dominant_pattern"] == "Loc"]
    loc_consistent = 0
    for event in loc_events.to_dict("records"):
        maintenance = maintenance_by_chamber[str(event["root_cause_chamber"])]
        prior_pm = maintenance.loc[maintenance["end_ts"] <= event["event_ts"], "end_ts"]
        if not prior_pm.empty and event["event_ts"] - prior_pm.max() <= pd.Timedelta(
            hours=6
        ):
            loc_consistent += 1
    if loc_consistent != len(loc_events):
        raise ValueError(
            "Every Loc root-cause event must follow maintenance within six hours"
        )

    split_by_lot = index.groupby("lot_id", observed=True)["split"].agg(
        lambda values: "zero_day" if (values == "zero_day").any() else "test"
    )
    test_lots = set(split_by_lot.loc[split_by_lot == "test"].index.astype(str))
    eligible = causes.loc[causes["lot_id"].astype(str).isin(test_lots)].copy()

    non_conflicting = np.ones(len(eligible), dtype=bool)
    for position, event in enumerate(eligible.to_dict("records")):
        maintenance = maintenance_by_chamber[str(event["root_cause_chamber"])]
        visit = routes.loc[
            (routes["lot_id"].astype(str) == str(event["lot_id"]))
            & (routes["step_seq"] == event["step_seq"])
        ].iloc[0]
        conflict = (
            (maintenance["start_ts"] < visit["track_out_ts"])
            & (maintenance["end_ts"] > visit["track_in_ts"])
        ).any()
        non_conflicting[position] = not conflict
    eligible = eligible.loc[non_conflicting]

    case_rows: list[dict[str, object]] = []
    answer_rows: list[dict[str, object]] = []
    for pattern in FAULT_SIGNATURES:
        selected = (
            eligible.loc[eligible["dominant_pattern"] == pattern]
            .sort_values("lot_id")
            .head(10)
        )
        if len(selected) != 10:
            raise ValueError(
                f"Only {len(selected)} non-conflicting test cases for {pattern}"
            )
        for event in selected.to_dict("records"):
            case_id = f"CASE-{pattern}-{event['lot_id']!s}"
            lot_wafers = (
                index.loc[
                    index["lot_id"].astype(str) == str(event["lot_id"]),
                    "wafer_id",
                ]
                .astype(str)
                .tolist()
            )
            case_rows.append(
                {
                    "case_id": case_id,
                    "lot_id": str(event["lot_id"]),
                    "detected_at_tool": str(event["root_cause_chamber"]),
                    "detected_ts": pd.Timestamp(str(event["event_ts"]))
                    + pd.Timedelta(seconds=offsets[str(event["root_cause_chamber"])]),
                    "wafer_ids": lot_wafers,
                }
            )
            answer_rows.append(
                {
                    "case_id": case_id,
                    "lot_id": str(event["lot_id"]),
                    "dominant_pattern": pattern,
                }
            )

    cases = pd.DataFrame(
        case_rows,
        columns=[
            "case_id",
            "lot_id",
            "detected_at_tool",
            "detected_ts",
            "wafer_ids",
        ],
    )
    cases.to_json(
        evaluation_dir / "investigations.jsonl",
        orient="records",
        lines=True,
    )
    pd.DataFrame(answer_rows).to_parquet(private_dir / "answers.parquet", index=False)
    pd.DataFrame(
        [
            {"chamber_id": chamber, "true_offset_seconds": offset}
            for chamber, offset in offsets.items()
        ]
    ).to_parquet(private_dir / "clock_offsets.parquet", index=False)
    if cases["case_id"].duplicated().any():
        raise ValueError("Investigation case IDs must be unique")

    print(f"\nTotal telemetry rows: {total_telemetry_rows:,}")
    print(f"Total maintenance records: {total_maintenance_records:,}")
    print(f"Total maintenance overlaps: {total_maintenance_overlaps}")
    print(f"Loc post-maintenance consistency: {loc_consistent:,}/{len(loc_events):,}")
    print(
        f"Clock-offset range: {min(offsets.values()):+d} to "
        f"{max(offsets.values()):+d} seconds"
    )
    print(f"Sensor dropout percentage: {total_dropout_cells / total_sensor_cells:.3%}")
    print("\nCohort effect counts:")
    print(cohort["fault_exposed"].value_counts().to_string())


def main() -> None:

    index = pd.read_parquet(PROCESSED_DIR / "wafer_maps_index.parquet")

    lots = build_wafer_lots(index)

    lots, routes = build_routes(lots)
    causes = assign_root_causes(lots, routes)
    cohort = build_cohort_effects(lots, routes, causes)

    print("\nTotal cohort records:", len(cohort))

    print("\nFault exposure counts:")
    print(cohort["fault_exposed"].value_counts())

    print("\nAffected route examples:")

    print(
        cohort.loc[
            cohort["fault_exposed"],
            [
                "lot_id",
                "chamber_id",
                "visit_ts",
                "event_ts",
                "original_defect_rate",
                "simulated_defect_rate",
            ],
        ]
        .head()
        .to_string(index=False)
    )

    assert len(cohort) == len(routes)

    assert not cohort.duplicated(["lot_id", "step_seq"]).any()

    assert cohort["simulated_defect_rate"].between(0, 1).all()

    print("\nCohort validation passed.")

    assert lots["lot_id"].is_unique

    assert lots["n_wafers"].sum() == len(index)

    assert lots["lot_yield"].between(0, 1).all()

    assert len(routes) == len(lots) * 14

    step_counts = routes.groupby("lot_id", observed=True).size()

    assert (step_counts == 14).all()

    durations = (
        routes["track_out_ts"] - routes["track_in_ts"]
    ).dt.total_seconds() / 3600

    assert durations.between(2, 6).all()

    previous_end = routes.groupby("lot_id", observed=True)["track_out_ts"].shift()

    valid = previous_end.notna()

    assert (routes.loc[valid, "track_in_ts"] == previous_end[valid]).all()

    assert (lots["test_ts"] > lots["start_ts"]).all()

    print("Total labelled wafers:", len(index))

    print("Total lots:", len(lots))

    print("Total route records:", len(routes))

    print("\nFirst lot manufacturing route:")

    first_lot = lots["lot_id"].iloc[0]

    print(routes[routes["lot_id"] == first_lot].to_string(index=False))

    print("\nModule distribution:")

    print(routes["module"].value_counts())

    print("\nUnique chambers:", routes["chamber_id"].nunique())

    print("\nMinimum step hours:", durations.min())

    print("Maximum step hours:", durations.max())

    print("\nRoute validation passed.")
    print("\nTotal assigned root causes:", len(causes))

    print("\nFirst five root causes:")
    print(causes.head().to_string(index=False))

    print("\nRoot causes by defect:")
    print(causes["dominant_pattern"].value_counts())

    print("\nRoot causes by module:")
    print(causes["root_cause_module"].value_counts())

    print("\nRoot-cause validation passed.")


if __name__ == "__main__":
    main()
