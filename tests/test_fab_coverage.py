import pandas as pd
import pytest

from waferguard.data import finalize_fab_context as final
from waferguard.data import validate_fab_context as validator
from waferguard.data.select_sensors import select_sensors


def test_complete_fab_pipeline(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    processed = tmp_path / "data/processed"
    private = processed / "fab_eval"
    maintenance_dir = processed / "maintenance"
    telemetry = processed / "chamber_telemetry"

    for folder in [private, maintenance_dir, telemetry]:
        folder.mkdir(parents=True, exist_ok=True)

    start = pd.Timestamp("2026-01-01 08:00:00")

    chambers = [f"ETCH-{i:02d}" for i in range(19)]
    chambers.append("TEST-01")

    index_rows = []
    lot_rows = []
    route_rows = []
    cause_rows = []
    cohort_rows = []

    for number in range(60):
        lot_id = f"LOT-{number:03d}"
        pattern = final.PATTERNS[number // 10]
        root = chambers[number % 19]

        index_rows.append(
            {
                "wafer_id": f"{lot_id}-W01",
                "lot_id": lot_id,
                "split": "test",
                "failure_type": pattern,
            }
        )

        lot_rows.append(
            {
                "lot_id": lot_id,
                "n_wafers": 1,
                "lot_yield": 0.90,
            }
        )

        cause_rows.append(
            {
                "lot_id": lot_id,
                "dominant_pattern": pattern,
                "root_cause_chamber": root,
                "root_cause_module": "ETCH",
                "step_seq": 1,
                "event_ts": start + pd.Timedelta(hours=1),
            }
        )

        for step in range(1, 15):
            chamber = "TEST-01" if step == 14 else root

            track_in = start + pd.Timedelta(hours=(step - 1) * 3)

            route_rows.append(
                {
                    "lot_id": lot_id,
                    "step_seq": step,
                    "chamber_id": chamber,
                    "module": ("TEST" if step == 14 else "ETCH"),
                    "track_in_ts": track_in,
                    "track_out_ts": (track_in + pd.Timedelta(hours=3)),
                }
            )

            cohort_rows.append(
                {
                    "lot_id": lot_id,
                    "step_seq": step,
                    "chamber_id": chamber,
                    "original_defect_rate": 0.10,
                    "simulated_defect_rate": 0.16,
                    "simulated_visit_yield": 0.84,
                    "fault_exposed": True,
                    "event_ts": start,
                }
            )

    pd.DataFrame(index_rows).to_parquet(processed / "wafer_maps_index.parquet")

    pd.DataFrame(lot_rows).to_parquet(processed / "wafer_lots.parquet")

    pd.DataFrame(route_rows).to_parquet(processed / "tool_routing_steps.parquet")

    pd.DataFrame(cause_rows).to_parquet(private / "root_causes.parquet")

    pd.DataFrame(cohort_rows).to_parquet(processed / "lot_cohort_effects.parquet")

    offsets = pd.DataFrame(
        {
            "chamber_id": chambers,
            "true_offset_seconds": [30] * 20,
        }
    )

    offsets.to_parquet(private / "clock_offsets.parquet")

    for number, chamber in enumerate(chambers):
        pm = pd.DataFrame(
            [
                {
                    "pm_id": f"PM-{number}",
                    "chamber_id": chamber,
                    "pm_type": "SEASONING_CHECK",
                    "start_ts": start - pd.Timedelta(hours=2),
                    "end_ts": start - pd.Timedelta(hours=1),
                    "parts_replaced": None,
                    "technician_note": "Test maintenance",
                }
            ]
        )

        pm.to_parquet(maintenance_dir / f"{chamber}.parquet")

        timestamps = pd.date_range(
            start,
            periods=6,
            freq="10s",
        )

        frame = pd.DataFrame(
            {
                "chamber_id": [chamber] * 6,
                "ts": timestamps,
                "tool_ts": (timestamps + pd.Timedelta(seconds=30)),
            }
        )

        for sensor in final.SENSORS:
            frame[sensor] = 1.0

        frame.to_parquet(telemetry / f"{chamber}.parquet")

    # Execute the real Class 14 pipeline.
    final.main()

    # Execute the real Class 15 validation.
    results = validator.validate_datasets()

    assert results["labelled_wafers"] == 60
    assert results["wafer_lots"] == 60
    assert results["routing_steps"] == 840
    assert results["chambers"] == 20
    assert results["telemetry_rows"] == 120
    assert results["maintenance_records"] == 20
    assert results["maintenance_overlaps"] == 0
    assert results["investigation_cases"] == 60
    assert results["loc_events_validated"] == 10

    # Verify public and private data separation.
    public = pd.read_parquet(processed / "lot_cohort_effects.parquet")

    assert "fault_exposed" not in public.columns
    assert "event_ts" not in public.columns

    private_cohort = pd.read_parquet(private / "cohort_ground_truth.parquet")

    assert "fault_exposed" in private_cohort.columns

    # Verify timestamp correction.
    routes = pd.read_parquet(processed / "tool_routing_steps.parquet")

    assert routes["track_in_ts"].min() == (start + pd.Timedelta(seconds=30))

    # Verify maintenance type normalization.
    maintenance = pd.read_parquet(processed / "pm_maintenance_logs.parquet")

    assert maintenance["pm_type"].eq("SEASONING").all()

    # Verify original files were preserved.
    backup = tmp_path / "data/fab_context_backup"

    assert (backup / "chamber_telemetry").exists()
    assert (backup / "tool_routing_steps.parquet").exists()

    # Test report creation and replacement.
    validator.update_report(results)
    validator.update_report(results)

    report = (tmp_path / "reports/week1.md").read_text(encoding="utf-8")

    assert report.count("<!-- DAY3_START -->") == 1
    assert report.count("<!-- DAY3_END -->") == 1

    # Test the complete validation entry point.
    validator.main()

    # Test loading original routes from backup.
    _, _, original_routes, _, _ = final.load_data()

    assert original_routes["track_in_ts"].min() == start


def test_missing_maintenance(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    with pytest.raises(FileNotFoundError):
        final.consolidate_maintenance()


def test_missing_telemetry(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    with pytest.raises(FileNotFoundError):
        final.prepare_telemetry(
            pd.DataFrame(),
            set(),
        )


def test_existing_staging(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    staging = tmp_path / "data/processed/chamber_telemetry_staging"

    staging.mkdir(parents=True)

    with pytest.raises(FileExistsError):
        final.prepare_telemetry(
            pd.DataFrame(),
            set(),
        )


def test_incomplete_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    reports = tmp_path / "reports"
    reports.mkdir()

    report = reports / "week1.md"

    report.write_text(
        "<!-- DAY3_START -->",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Incomplete Day 3 report markers",
    ):
        validator.update_report({"wafer_lots": 60})


def test_sensor_selection(
    tmp_path,
    monkeypatch,
    capsys,
):
    monkeypatch.chdir(tmp_path)

    raw = tmp_path / "data/raw"
    raw.mkdir(parents=True)

    frame = pd.DataFrame({i: [float(row + i) for row in range(30)] for i in range(16)})

    # Constant sensor must be rejected.
    frame[16] = 1.0

    # Completely missing sensor must be rejected.
    frame[17] = float("nan")

    frame.to_csv(
        raw / "secom.data",
        sep=" ",
        header=False,
        index=False,
        na_rep="NaN",
    )

    select_sensors()

    output = capsys.readouterr().out

    assert "Suitable columns: 16" in output
    assert "Selected column IDs:" in output
    assert "[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]" in output
