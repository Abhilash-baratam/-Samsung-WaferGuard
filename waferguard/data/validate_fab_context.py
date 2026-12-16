from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

PROCESSED = Path("data/processed")
EVALUATION = Path("data/evaluation")
PRIVATE = PROCESSED / "fab_eval"

EXPECTED_PATTERNS = {
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Scratch",
}


def validate_datasets() -> dict[str, int]:
    index = pd.read_parquet(PROCESSED / "wafer_maps_index.parquet")

    lots = pd.read_parquet(PROCESSED / "wafer_lots.parquet")

    routes = pd.read_parquet(PROCESSED / "tool_routing_steps.parquet")

    maintenance = pd.read_parquet(PROCESSED / "pm_maintenance_logs.parquet")

    cases = pd.read_json(
        EVALUATION / "investigations.jsonl",
        lines=True,
    )

    answers = pd.read_parquet(PRIVATE / "answers.parquet")

    offsets = pd.read_parquet(PRIVATE / "clock_offsets.parquet")

    cohort = pd.read_parquet(PROCESSED / "lot_cohort_effects.parquet")

    print("\n1. Validating wafer lots")

    assert index["wafer_id"].is_unique
    assert lots["lot_id"].is_unique
    assert lots["n_wafers"].sum() == len(index)
    assert lots["lot_yield"].between(0, 1).all()

    print("[PASS] Wafer lots")

    print("\n2. Validating manufacturing routes")

    assert len(routes) == len(lots) * 14

    assert routes.groupby("lot_id", observed=True).size().eq(14).all()

    assert not routes.duplicated(["lot_id", "step_seq"]).any()

    durations = (
        routes["track_out_ts"] - routes["track_in_ts"]
    ).dt.total_seconds() / 3600

    assert durations.between(2, 6).all()

    chambers = set(routes["chamber_id"].astype(str))

    assert len(chambers) == 20

    print("[PASS] Manufacturing routes")

    print("\n3. Validating maintenance")

    assert maintenance["pm_id"].is_unique

    assert (maintenance["end_ts"] > maintenance["start_ts"]).all()

    ordered = maintenance.sort_values(["chamber_id", "start_ts"])

    previous_end = ordered.groupby("chamber_id", observed=True)["end_ts"].shift()

    overlaps = int((ordered["start_ts"] < previous_end).sum())

    assert overlaps == 0

    print("[PASS] Maintenance")
    print("Maintenance overlaps:", overlaps)

    print("\n4. Validating clock offsets")

    assert offsets["chamber_id"].is_unique

    assert offsets["true_offset_seconds"].between(-90, 90).all()

    assert set(offsets["chamber_id"].astype(str)) == chambers

    print("[PASS] Clock offsets")

    print("\n5. Validating telemetry")

    files = sorted((PROCESSED / "chamber_telemetry").rglob("*.parquet"))

    assert len(files) == 20

    total_rows = 0
    seen: set[str] = set()

    for file in files:
        chamber = file.parent.name.split("=", 1)[-1]

        assert chamber in chambers
        assert chamber not in seen

        seen.add(chamber)

        metadata = pq.ParquetFile(file).metadata

        frame = pd.read_parquet(
            file,
            columns=["ts", "RF_HOURS"],
        )

        assert len(frame) == metadata.num_rows
        assert frame["ts"].is_unique

        assert frame["ts"].diff().dropna().eq(pd.Timedelta(seconds=10)).all()

        assert frame["RF_HOURS"].dropna().ge(0).all()

        total_rows += len(frame)

        print(f"[PASS] {chamber}: {len(frame):,} rows")

        del frame

    assert seen == chambers

    print("Total telemetry rows:", f"{total_rows:,}")

    print("\n6. Validating cohort effects")

    assert len(cohort) == len(routes)

    assert not cohort.duplicated(["lot_id", "step_seq"]).any()

    assert cohort["simulated_defect_rate"].between(0, 1).all()

    assert (cohort["simulated_defect_rate"] >= cohort["original_defect_rate"]).all()

    assert "fault_exposed" not in cohort.columns
    assert "event_ts" not in cohort.columns

    print("[PASS] Cohort effects")

    print("\n7. Validating investigation cases")

    assert len(cases) == 60
    assert len(answers) == 60
    assert cases["case_id"].is_unique
    assert answers["case_id"].is_unique
    assert cases["lot_id"].is_unique

    assert set(cases["case_id"]) == set(answers["case_id"])

    counts = answers["dominant_pattern"].value_counts()

    assert set(counts.index) == EXPECTED_PATTERNS
    assert counts.eq(10).all()

    assert "root_cause_chamber" not in cases.columns
    assert "dominant_pattern" not in cases.columns

    assert not answers["root_cause_module"].isin(["INSP", "TEST"]).any()

    merged = cases.merge(
        answers,
        on=["case_id", "lot_id"],
        validate="one_to_one",
    )

    assert (merged["detected_at_tool"] != merged["root_cause_chamber"]).all()

    print("[PASS] Investigation cases")

    print("\n8. Validating train/test isolation")

    is_test = index["split"].astype(str).eq("test")

    all_test = is_test.groupby(
        index["lot_id"],
        observed=True,
    ).all()

    test_lots = set(all_test[all_test].index.astype(str))

    assert set(cases["lot_id"].astype(str)).issubset(test_lots)

    wafer_lookup = index.set_index("wafer_id")

    for case in merged.to_dict("records"):
        wafer_ids = case["wafer_ids"]

        assert len(wafer_ids) > 0

        wafers = wafer_lookup.loc[wafer_ids]

        assert wafers["split"].eq("test").all()

        assert wafers["lot_id"].astype(str).eq(str(case["lot_id"])).all()

        assert (
            wafers["failure_type"].astype(str).eq(str(case["dominant_pattern"])).all()
        )

    print("[PASS] Train/test isolation")

    print("\n9. Validating Loc maintenance evidence")

    causes = pd.read_parquet(PRIVATE / "root_causes.parquet")

    loc = causes.loc[
        causes["dominant_pattern"] == "Loc",
        ["root_cause_chamber", "event_ts"],
    ].copy()

    loc = loc.rename(columns={"root_cause_chamber": "chamber_id"})

    pm = maintenance[["chamber_id", "end_ts"]].copy()

    loc["chamber_id"] = loc["chamber_id"].astype(str)
    pm["chamber_id"] = pm["chamber_id"].astype(str)

    matched = pd.merge_asof(
        loc.sort_values("event_ts"),
        pm.sort_values("end_ts"),
        left_on="event_ts",
        right_on="end_ts",
        by="chamber_id",
        direction="backward",
        tolerance=pd.Timedelta(hours=6),
    )

    assert matched["end_ts"].notna().all()

    print(
        "[PASS] Loc post-maintenance timing:",
        len(matched),
    )

    return {
        "labelled_wafers": len(index),
        "wafer_lots": len(lots),
        "routing_steps": len(routes),
        "chambers": len(chambers),
        "telemetry_rows": total_rows,
        "maintenance_records": len(maintenance),
        "maintenance_overlaps": overlaps,
        "investigation_cases": len(cases),
        "loc_events_validated": len(matched),
    }


def update_report(results: dict[str, int]) -> None:
    report = Path("reports/week1.md")

    report.parent.mkdir(parents=True, exist_ok=True)

    start_marker = "<!-- DAY3_START -->"
    end_marker = "<!-- DAY3_END -->"

    existing = (
        report.read_text(encoding="utf-8") if report.exists() else "# Week 1 Report\n"
    )

    if start_marker in existing:
        before, remainder = existing.split(start_marker, 1)

        if end_marker not in remainder:
            raise ValueError("Incomplete Day 3 report markers")

        _, after = remainder.split(end_marker, 1)

        existing = before + after

    lines = [
        "",
        start_marker,
        "## Day 3 - Fab Context Generation",
        "",
        "### Implementation",
        "",
        "- Generated synthetic manufacturing routes.",
        "- Created SECOM-based chamber telemetry.",
        "- Simulated equipment faults and maintenance.",
        "- Added tool clock offsets and sensor dropouts.",
        "- Saved chamber-partitioned Parquet datasets.",
        "- Selected held-out investigation cases.",
        "- Separated evaluation answers from case inputs.",
        "",
        "### Validation results",
        "",
        "| Metric | Result |",
        "| --- | ---: |",
    ]

    for key, value in results.items():
        label = key.replace("_", " ").capitalize()

        lines.append(f"| {label} | {value:,} |")

    lines.extend(
        [
            "",
            "### Limitations",
            "",
            "- Factory context is simulated, not real fab data.",
            "- SECOM sensor names and physical scales are synthetic.",
            "- Manufacturing routes are not capacity constrained.",
            "- Mentor-provided SOP corpus is still pending.",
            "- Fault waveform and RF-hour consistency require further checks.",
            "- Clock estimation and alignment are Day 4 tasks.",
            "- Automated quality gates must be recorded separately.",
            "",
            end_marker,
            "",
        ]
    )

    report.write_text(
        existing.rstrip() + "\n\n" + "\n".join(lines),
        encoding="utf-8",
    )

    print("\nWeek 1 report updated.")


def main() -> None:
    print("=" * 60)
    print("WAFERGUARD - CLASS 15")
    print("=" * 60)

    results = validate_datasets()

    update_report(results)

    print("\n" + "=" * 60)
    print("DAY 3 VALIDATION SUMMARY")
    print("=" * 60)

    for key, value in results.items():
        print(f"{key}: {value:,}")

    print("\nClass 15 dataset checks passed.")


if __name__ == "__main__":
    main()
