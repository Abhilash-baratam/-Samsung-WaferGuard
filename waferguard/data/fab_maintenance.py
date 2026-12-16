from pathlib import Path

import numpy as np
import pandas as pd
import yaml

SEED = 2026
PROJECT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "project.yaml"


def build_maintenance_schedule(
    chamber_id: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    seed: int = 2026,
    config_path: Path = PROJECT_CONFIG,
) -> pd.DataFrame:

    if end <= start:
        raise ValueError("Maintenance schedule end must be after start")

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    policy = config["maintenance"]
    rng = np.random.default_rng(seed)

    current = start

    rf_hours = 0.0
    dry_hours = 0.0

    wet_range = policy["wet_clean_rf_hours"]
    dry_range = policy["dry_clean_rf_hours"]
    wet_limit = float(rng.integers(wet_range["min"], wet_range["max"] + 1))
    dry_limit = float(rng.integers(dry_range["min"], dry_range["max"] + 1))

    records: list[dict[str, object]] = []

    parts = {
        "ETCH": "focus_ring",
        "CVD": "showerhead",
        "CMP": "CMP_pad",
    }

    module = chamber_id.split("-")[0]

    while current < end:
        until_wet = wet_limit - rf_hours
        until_dry = dry_limit - dry_hours

        operating = min(until_wet, until_dry)

        current += pd.Timedelta(hours=operating)

        rf_hours += operating
        dry_hours += operating

        if current >= end:
            break

        wet_clean = until_wet <= until_dry

        pm_type = "WET_CLEAN" if wet_clean else "DRY_CLEAN"

        duration = (
            policy["wet_clean_duration_minutes"]
            if wet_clean
            else policy["dry_clean_duration_minutes"]
        )

        finish = current + pd.Timedelta(minutes=duration)

        records.append(
            {
                "chamber_id": chamber_id,
                "pm_type": pm_type,
                "start_ts": current,
                "end_ts": finish,
                "parts_replaced": None,
                "rf_hours_before": rf_hours,
                "technician_note": "Scheduled cleaning.",
            }
        )

        current = finish

        if wet_clean:
            if rf_hours > policy["component_rf_limit_hours"] and module in parts:
                swap_end = current + pd.Timedelta(
                    hours=policy["part_swap_duration_hours"]
                )

                records.append(
                    {
                        "chamber_id": chamber_id,
                        "pm_type": "PART_SWAP",
                        "start_ts": current,
                        "end_ts": swap_end,
                        "parts_replaced": parts[module],
                        "rf_hours_before": rf_hours,
                        "technician_note": "Worn component replaced.",
                    }
                )

                current = swap_end

            rf_hours = 0.0

            wet_limit = float(rng.integers(wet_range["min"], wet_range["max"] + 1))

        dry_hours = 0.0

        dry_limit = float(rng.integers(dry_range["min"], dry_range["max"] + 1))

    columns = [
        "chamber_id",
        "pm_type",
        "start_ts",
        "end_ts",
        "parts_replaced",
        "rf_hours_before",
        "technician_note",
    ]

    logs = pd.DataFrame(records, columns=columns)

    logs.insert(
        0,
        "pm_id",
        [f"PM-{chamber_id}-{i:04d}" for i in range(1, len(logs) + 1)],
    )

    logs = logs[
        [
            "pm_id",
            "chamber_id",
            "pm_type",
            "start_ts",
            "end_ts",
            "parts_replaced",
            "rf_hours_before",
            "technician_note",
        ]
    ]
    logs = logs.sort_values("start_ts").reset_index(drop=True)
    if logs["pm_id"].duplicated().any():
        raise ValueError("Maintenance IDs must be unique")
    if not (logs["end_ts"] > logs["start_ts"]).all():
        raise ValueError("Every maintenance window must have positive duration")
    previous_ends = logs["end_ts"].shift()
    if (logs["start_ts"] < previous_ends).any():
        raise ValueError("Maintenance windows must not overlap")

    return logs


def align_loc_causes_with_maintenance(
    routes: pd.DataFrame,
    causes: pd.DataFrame,
    maintenance_by_chamber: dict[str, pd.DataFrame],
    config_path: Path = PROJECT_CONFIG,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    from waferguard.data.fab_context import FAULT_SIGNATURES

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seasoning_minutes = config["maintenance"]["loc_seasoning_duration_minutes"]
    updated = causes.copy()
    for column in ("root_cause_chamber", "root_cause_module", "step_name"):
        updated[column] = updated[column].astype(str)
    routes_by_lot = {
        str(lot_id): group for lot_id, group in routes.groupby("lot_id", observed=True)
    }

    loc_indices = updated.index[updated["dominant_pattern"] == "Loc"]
    for cause_index in loc_indices:
        cause = updated.loc[cause_index]
        candidates = routes_by_lot[str(cause["lot_id"])]

        candidates = candidates.loc[
            candidates["module"].astype(str).isin(FAULT_SIGNATURES["Loc"])
        ].sort_values(["track_in_ts", "step_seq"])

        chosen = None
        chosen_pm = None
        for route in candidates.to_dict("records"):
            chamber = str(route["chamber_id"])
            maintenance = maintenance_by_chamber[chamber]
            visit_conflicts = (
                (maintenance["start_ts"] < route["track_out_ts"])
                & (maintenance["end_ts"] > route["track_in_ts"])
            ).any()
            if visit_conflicts:
                continue

            track_in = pd.Timestamp(str(route["track_in_ts"]))
            track_out = pd.Timestamp(str(route["track_out_ts"]))
            event_ts = track_in + (track_out - track_in) / 2
            prior_ends = maintenance.loc[
                maintenance["end_ts"] <= event_ts,
                "end_ts",
            ]
            has_recent_pm = (
                not prior_ends.empty
                and event_ts - prior_ends.max() <= pd.Timedelta(hours=6)
            )
            if has_recent_pm:
                chosen = (route, event_ts, chamber)
                break

            pm_start = track_in - pd.Timedelta(minutes=seasoning_minutes)
            pm_end = track_in
            if (
                (maintenance["start_ts"] < pm_end) & (maintenance["end_ts"] > pm_start)
            ).any():
                continue
            chosen = (route, event_ts, chamber)
            chosen_pm = {
                "chamber_id": chamber,
                "pm_type": "SEASONING",
                "start_ts": pm_start,
                "end_ts": pm_end,
                "parts_replaced": None,
                "rf_hours_before": np.nan,
                "technician_note": "Seasoning check before wafer start.",
            }
            break

        if chosen is None:
            raise ValueError(
                f"Could not align Loc root cause for lot {cause['lot_id']}"
            )

        route, event_ts, chamber = chosen
        updated.loc[cause_index, "root_cause_chamber"] = chamber
        updated.loc[cause_index, "root_cause_module"] = str(route["module"])
        updated.loc[cause_index, "step_seq"] = route["step_seq"]
        updated.loc[cause_index, "step_name"] = str(route["step_name"])
        updated.loc[cause_index, "event_ts"] = event_ts

        if chosen_pm is not None:
            maintenance = maintenance_by_chamber[chamber].copy()
            pm_id = f"PM-{chamber}-S{len(maintenance) + 1:04d}"
            row = {"pm_id": pm_id, **chosen_pm}
            maintenance = (
                pd.concat(
                    [maintenance, pd.DataFrame([row])],
                    ignore_index=True,
                )
                .sort_values("start_ts")
                .reset_index(drop=True)
            )
            if maintenance["pm_id"].duplicated().any():
                raise ValueError(f"Duplicate maintenance ID for {chamber}")
            if (maintenance["start_ts"] < maintenance["end_ts"].shift()).any():
                raise ValueError(f"Targeted Loc maintenance overlaps on {chamber}")
            maintenance_by_chamber[chamber] = maintenance

    return updated, maintenance_by_chamber


def main() -> None:
    logs = build_maintenance_schedule(
        "ETCH-01A",
        pd.Timestamp("2026-01-01"),
        pd.Timestamp("2026-03-02"),
    )

    print("\nComponent replacement records:")

    print(logs.loc[logs["pm_type"] == "PART_SWAP"].to_string(index=False))

    print("Total maintenance records:", len(logs))

    print("\nMaintenance types:")
    print(logs["pm_type"].value_counts())

    print("\nFirst five records:")
    print(logs.head().to_string(index=False))

    assert logs["pm_id"].is_unique
    assert (logs["end_ts"] > logs["start_ts"]).all()

    print("\nMaintenance validation passed.")


if __name__ == "__main__":
    main()
