import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SEED = 2026

PROCESSED = Path("data/processed")
EVALUATION = Path("data/evaluation")
PRIVATE = PROCESSED / "fab_eval"
BACKUP = Path("data/fab_context_backup")

PATTERNS = [
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Scratch",
]

SENSORS = [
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

PM_COLUMNS = [
    "pm_id",
    "chamber_id",
    "pm_type",
    "start_ts",
    "end_ts",
    "parts_replaced",
    "technician_note",
]


def load_data() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    index = pd.read_parquet(PROCESSED / "wafer_maps_index.parquet")

    lots = pd.read_parquet(PROCESSED / "wafer_lots.parquet")

    route_path = BACKUP / "tool_routing_steps.parquet"

    if not route_path.exists():
        route_path = PROCESSED / "tool_routing_steps.parquet"

    routes = pd.read_parquet(route_path)

    causes = pd.read_parquet(PRIVATE / "root_causes.parquet")

    offsets = pd.read_parquet(PRIVATE / "clock_offsets.parquet")

    return index, lots, routes, causes, offsets


def consolidate_maintenance() -> pd.DataFrame:

    files = sorted((PROCESSED / "maintenance").glob("*.parquet"))

    if not files:
        raise FileNotFoundError("No existing maintenance files found.")

    maintenance = pd.concat(
        [pd.read_parquet(file) for file in files],
        ignore_index=True,
    )

    maintenance["pm_type"] = (
        maintenance["pm_type"].astype(str).replace({"SEASONING_CHECK": "SEASONING"})
    )

    maintenance = maintenance.sort_values(["chamber_id", "start_ts"]).reset_index(
        drop=True
    )

    assert maintenance["pm_id"].is_unique

    assert (maintenance["end_ts"] > maintenance["start_ts"]).all()

    previous_end = maintenance.groupby("chamber_id", observed=True)["end_ts"].shift()

    overlaps = int((maintenance["start_ts"] < previous_end).sum())

    assert overlaps == 0

    allowed = {
        "DRY_CLEAN",
        "WET_CLEAN",
        "PART_SWAP",
        "SEASONING",
        "CALIBRATION",
    }

    assert maintenance["pm_type"].isin(allowed).all()

    print("\nMaintenance records:", len(maintenance))
    print("Maintenance overlaps:", overlaps)

    print("\nMaintenance types:")
    print(maintenance["pm_type"].value_counts())

    return maintenance


def save_maintenance(
    maintenance: pd.DataFrame,
) -> None:

    maintenance.to_parquet(
        PRIVATE / "maintenance_details.parquet",
        index=False,
    )

    output = maintenance[PM_COLUMNS].copy()

    for column in ["chamber_id", "pm_type"]:
        output[column] = output[column].astype("category")

    for column in [
        "pm_id",
        "parts_replaced",
        "technician_note",
    ]:
        output[column] = output[column].astype("string")

    output.to_parquet(
        PROCESSED / "pm_maintenance_logs.parquet",
        index=False,
        compression="snappy",
    )

    print("\nCombined maintenance file saved.")


def correct_route_clocks(
    routes: pd.DataFrame,
    offsets: pd.DataFrame,
) -> pd.DataFrame:

    output = routes.copy()

    offset_map = offsets.set_index("chamber_id")["true_offset_seconds"]

    seconds = output["chamber_id"].astype(str).map(offset_map)

    assert seconds.notna().all()

    delta = pd.to_timedelta(
        seconds.astype("int64"),
        unit="s",
    )

    for column in ["track_in_ts", "track_out_ts"]:
        output[column] = output[column] + delta

    return output


def prepare_telemetry(
    offsets: pd.DataFrame,
    chambers: set[str],
) -> tuple[Path, int]:

    original = PROCESSED / "chamber_telemetry"
    backup = BACKUP / "chamber_telemetry"

    source = backup if backup.exists() else original

    staging = PROCESSED / "chamber_telemetry_staging"

    if staging.exists():
        raise FileExistsError(
            "A previous staging directory exists. Inspect it before rerunning."
        )

    files = sorted(source.rglob("*.parquet"))

    if not files:
        raise FileNotFoundError("No existing telemetry files found.")

    staging.mkdir(parents=True)

    offset_map = offsets.set_index("chamber_id")["true_offset_seconds"]

    total_rows = 0
    total_missing = 0
    total_cells = 0
    seen: set[str] = set()

    print("\nPreparing chamber telemetry:")

    for file in files:
        frame = pd.read_parquet(file)

        if "chamber_id" in frame.columns:
            chamber_values = frame["chamber_id"].astype(str).unique()

            assert len(chamber_values) == 1
            chamber = str(chamber_values[0])

        elif file.parent.name.startswith("chamber_id="):
            chamber = file.parent.name.split("=", 1)[1]

        else:
            chamber = file.stem

        assert chamber in chambers
        assert chamber not in seen

        seen.add(chamber)

        if "tool_ts" in frame.columns:
            frame["ts"] = frame["tool_ts"]

        elif source == backup:
            frame["ts"] = frame["ts"] + pd.Timedelta(
                seconds=int(offset_map.loc[chamber])
            )

        else:
            raise ValueError(f"Cannot verify timestamp convention for {chamber}")

        frame = frame[["ts", *SENSORS]].copy()

        frame = frame.sort_values("ts").reset_index(drop=True)

        frame[SENSORS] = frame[SENSORS].astype("float32")

        assert frame["ts"].is_unique

        assert frame["ts"].diff().dropna().eq(pd.Timedelta(seconds=10)).all()

        assert frame["RF_HOURS"].dropna().ge(0).all()

        total_missing += int(frame[SENSORS].isna().sum().sum())

        total_cells += len(frame) * len(SENSORS)

        partition = staging / f"chamber_id={chamber}"
        partition.mkdir()

        output = partition / "part-000.parquet"

        frame.to_parquet(
            output,
            index=False,
            compression="snappy",
        )

        rows = pq.ParquetFile(output).metadata.num_rows

        assert rows == len(frame)

        total_rows += rows

        print(f"{chamber}: {rows:,} rows")

        del frame

    assert seen == chambers

    print("\nTotal telemetry rows:", f"{total_rows:,}")
    print("Total chamber partitions:", len(seen))

    print(
        "Missing sensor readings:",
        f"{total_missing / total_cells:.3%}",
    )

    return staging, total_rows


def generate_cases(
    index: pd.DataFrame,
    lots: pd.DataFrame,
    routes: pd.DataFrame,
    causes: pd.DataFrame,
    maintenance: pd.DataFrame,
    offsets: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    rng = np.random.default_rng(SEED)

    # Only lots containing exclusively test wafers.
    # Only lots containing exclusively test wafers.
    is_test = index["split"].astype(str).eq("test")

    all_test = is_test.groupby(
        index["lot_id"],
        observed=True,
    ).all()

    test_lots = set(all_test[all_test].index.astype(str))

    print("Eligible test lots:", len(test_lots))

    eligible = causes.loc[causes["lot_id"].astype(str).isin(test_lots)].copy()

    visits = routes[
        [
            "lot_id",
            "step_seq",
            "chamber_id",
            "track_in_ts",
            "track_out_ts",
        ]
    ].copy()

    visits["lot_id"] = visits["lot_id"].astype(str)

    eligible["lot_id"] = eligible["lot_id"].astype(str)

    eligible = eligible.merge(
        visits,
        on=["lot_id", "step_seq"],
        validate="one_to_one",
    )

    assert (
        eligible["root_cause_chamber"].astype(str) == eligible["chamber_id"].astype(str)
    ).all()

    maintenance_groups = {
        str(chamber): group
        for chamber, group in maintenance.groupby("chamber_id", observed=True)
    }

    valid = np.ones(len(eligible), dtype=bool)

    # Check maintenance conflicts by chamber.
    for chamber, group in eligible.groupby("root_cause_chamber", observed=True):
        pm = maintenance_groups[str(chamber)]

        starts = group["track_in_ts"].to_numpy()[:, None]

        ends = group["track_out_ts"].to_numpy()[:, None]

        pm_starts = pm["start_ts"].to_numpy()[None, :]
        pm_ends = pm["end_ts"].to_numpy()[None, :]

        conflicts = ((starts < pm_ends) & (ends > pm_starts)).any(axis=1)

        valid[group.index.to_numpy()] = ~conflicts

    eligible = eligible.loc[valid].copy()

    # A detection tool is a downstream inspection
    # or electrical testing chamber.
    detections = routes.loc[routes["module"].isin(["INSP", "TEST"])].copy()

    detections["lot_id"] = detections["lot_id"].astype(str)

    detections = detections.sort_values(["lot_id", "step_seq"]).drop_duplicates(
        "lot_id", keep="last"
    )

    detection_map = detections.set_index("lot_id")

    offset_map = offsets.set_index("chamber_id")["true_offset_seconds"]

    test_index = index.loc[index["split"] == "test"].copy()

    wafer_groups = {
        (str(lot_id), str(pattern)): group["wafer_id"].astype(str).tolist()
        for (lot_id, pattern), group in test_index.groupby(
            ["lot_id", "failure_type"],
            observed=True,
        )
    }

    cases: list[dict[str, object]] = []
    answers: list[dict[str, object]] = []

    print("\nSelecting investigation cases:")

    for pattern in PATTERNS:
        candidates = eligible.loc[eligible["dominant_pattern"] == pattern].sort_values(
            "lot_id"
        )

        order = rng.permutation(len(candidates))

        selected_count = 0

        for position in order:
            event = candidates.iloc[int(position)]

            lot_id = str(event["lot_id"])

            wafer_ids = wafer_groups.get((lot_id, pattern), [])

            if not wafer_ids:
                continue

            detection = detection_map.loc[lot_id]

            if int(detection["step_seq"]) <= int(event["step_seq"]):
                continue

            detected_tool = str(detection["chamber_id"])

            detected_ts = detection["track_out_ts"] + pd.Timedelta(
                seconds=int(offset_map.loc[detected_tool])
            )

            case_id = f"CASE-{len(cases) + 1:03d}"

            cases.append(
                {
                    "case_id": case_id,
                    "lot_id": lot_id,
                    "detected_at_tool": detected_tool,
                    "detected_ts": detected_ts,
                    "wafer_ids": wafer_ids,
                }
            )

            answers.append(
                {
                    "case_id": case_id,
                    "lot_id": lot_id,
                    "dominant_pattern": pattern,
                    "root_cause_chamber": str(event["root_cause_chamber"]),
                    "root_cause_module": str(event["root_cause_module"]),
                    "root_cause_step": int(event["step_seq"]),
                    "event_ts": event["event_ts"],
                }
            )

            selected_count += 1

            if selected_count == 10:
                break

        if selected_count != 10:
            raise ValueError(
                f"Insufficient valid test cases for {pattern}: {selected_count}/10"
            )

        print(f"{pattern}: {selected_count}")

    cases_df = pd.DataFrame(cases)
    answers_df = pd.DataFrame(answers)

    assert len(cases_df) == 60
    assert cases_df["case_id"].is_unique
    assert cases_df["lot_id"].is_unique

    assert answers_df["dominant_pattern"].value_counts().eq(10).all()

    assert not answers_df["root_cause_module"].isin(["INSP", "TEST"]).any()

    assert set(cases_df["lot_id"]).issubset(test_lots)

    assert set(cases_df["lot_id"]).issubset(set(lots["lot_id"].astype(str)))

    print("\nTotal investigation cases:", len(cases_df))

    return cases_df, answers_df


def save_cohort_data() -> None:

    backup = BACKUP / "lot_cohort_effects.parquet"

    current = PROCESSED / "lot_cohort_effects.parquet"

    source = backup if backup.exists() else current

    cohort = pd.read_parquet(source)

    assert not cohort.duplicated(["lot_id", "step_seq"]).any()

    assert cohort["simulated_defect_rate"].between(0, 1).all()

    cohort.to_parquet(
        PRIVATE / "cohort_ground_truth.parquet",
        index=False,
    )

    # Do not expose exact fault events or
    # hidden exposure labels to the agent.
    public = cohort[
        [
            "lot_id",
            "step_seq",
            "chamber_id",
            "original_defect_rate",
            "simulated_defect_rate",
            "simulated_visit_yield",
        ]
    ].copy()

    public.to_parquet(
        current,
        index=False,
    )

    print("\nCohort records:", len(public))


def backup_existing_files() -> None:

    BACKUP.mkdir(parents=True, exist_ok=True)

    files = [
        PROCESSED / "tool_routing_steps.parquet",
        PROCESSED / "lot_cohort_effects.parquet",
        EVALUATION / "investigations.jsonl",
        PRIVATE / "answers.parquet",
    ]

    for file in files:
        target = BACKUP / file.name

        if file.exists() and not target.exists():
            shutil.copy2(file, target)


def main() -> None:

    print("=" * 60)
    print("WAFERGUARD - CLASS 14")
    print("=" * 60)

    index, lots, routes, causes, offsets = load_data()

    chambers = set(routes["chamber_id"].astype(str))

    assert lots["lot_id"].is_unique
    assert index["wafer_id"].is_unique

    assert len(routes) == len(lots) * 14

    assert routes.groupby("lot_id", observed=True).size().eq(14).all()

    assert not routes.duplicated(["lot_id", "step_seq"]).any()

    assert offsets["chamber_id"].is_unique

    assert offsets["true_offset_seconds"].between(-90, 90).all()

    assert set(offsets["chamber_id"].astype(str)) == chambers

    print("\nLabelled wafers:", len(index))
    print("Wafer lots:", len(lots))
    print("Routing steps:", len(routes))
    print("Unique chambers:", len(chambers))

    maintenance = consolidate_maintenance()

    # Validate evaluation selection before
    # rewriting millions of telemetry rows.
    cases, answers = generate_cases(
        index,
        lots,
        routes,
        causes,
        maintenance,
        offsets,
    )

    backup_existing_files()

    staging, total_rows = prepare_telemetry(
        offsets,
        chambers,
    )

    corrected_routes = correct_route_clocks(
        routes,
        offsets,
    )

    corrected_routes.to_parquet(
        PROCESSED / "tool_routing_steps.parquet",
        index=False,
    )

    save_maintenance(maintenance)

    save_cohort_data()

    EVALUATION.mkdir(parents=True, exist_ok=True)

    cases.to_json(
        EVALUATION / "investigations.jsonl",
        orient="records",
        lines=True,
        date_format="iso",
    )

    answers.to_parquet(
        PRIVATE / "answers.parquet",
        index=False,
    )

    original = PROCESSED / "chamber_telemetry"
    backup = BACKUP / "chamber_telemetry"

    if backup.exists():
        raise FileExistsError(
            "Telemetry backup already exists. Inspect before replacing telemetry."
        )

    original.rename(backup)

    try:
        staging.rename(original)
    except OSError:
        backup.rename(original)
        raise

    print("\n" + "=" * 60)
    print("CLASS 14 - GENERATION SUMMARY")
    print("=" * 60)

    print("Labelled wafers:", len(index))
    print("Wafer lots:", len(lots))
    print("Routing steps:", len(routes))
    print("Chambers:", len(chambers))
    print("Telemetry rows:", f"{total_rows:,}")
    print("Maintenance records:", len(maintenance))
    print("Investigation cases:", len(cases))

    print("\nInvestigation case distribution:")

    print(answers["dominant_pattern"].value_counts().to_string())

    print("\nRequired datasets:")

    required = [
        PROCESSED / "wafer_lots.parquet",
        PROCESSED / "tool_routing_steps.parquet",
        PROCESSED / "chamber_telemetry",
        PROCESSED / "pm_maintenance_logs.parquet",
        EVALUATION / "investigations.jsonl",
        PRIVATE / "answers.parquet",
    ]

    for path in required:
        assert path.exists()
        print(f"[PASS] {path}")

    print("\nOriginal files preserved in:", BACKUP)

    print("\nClass 14 dataset finalization passed.")


if __name__ == "__main__":
    main()
