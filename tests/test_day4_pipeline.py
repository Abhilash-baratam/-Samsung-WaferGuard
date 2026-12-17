import numpy as np
import pandas as pd
import pytest

from waferguard.features import build_sensor_summary as builder
from waferguard.features import (
    inspect_telemetry,
    sensor_statistics,
    validate_clock_offsets,
)
from waferguard.features.telemetry import estimate_clock_offset


@pytest.fixture
def small_factory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    base = tmp_path / "data" / "processed"
    base.mkdir(parents=True)

    chambers = [f"ETCH-{i:02d}A" for i in range(1, 21)]

    times = pd.date_range(
        "2026-01-01 10:00:00",
        periods=180,
        freq="10s",
    )

    routes = []
    maintenance = []
    lots = []
    wafers = []

    for i, chamber in enumerate(chambers):
        lot = f"LOT-{i:03d}"
        pressure = np.full(180, 50.0)

        for position in [30, 90, 150]:
            pressure[position - 3 : position + 3] = [50, 40, 40, 60, 60, 50]
            pressure[position + 3 : position + 15] = 50

            maintenance.append(
                {
                    "chamber_id": chamber,
                    "pm_type": "DRY_CLEAN",
                    "end_ts": times[position],
                }
            )

        telemetry = pd.DataFrame({"ts": times + pd.Timedelta(seconds=30)})

        for sensor in builder.SENSOR_COLUMNS:
            telemetry[sensor] = 100.0 + np.arange(180) % 5

        telemetry["CHMBR_PRESS_mTorr"] = pressure
        telemetry.loc[10, "RF_FWD_PWR_W"] = np.nan

        folder = base / "chamber_telemetry" / f"chamber_id={chamber}"

        folder.mkdir(parents=True)

        telemetry.to_parquet(
            folder / "part-000.parquet",
            index=False,
        )

        routes.append(
            {
                "lot_id": lot,
                "step_seq": 1,
                "step_name": "oxide_etch",
                "module": "ETCH",
                "chamber_id": chamber,
                "track_in_ts": times[40] + pd.Timedelta(seconds=30),
                "track_out_ts": times[70] + pd.Timedelta(seconds=30),
            }
        )

        lots.append(
            {
                "lot_id": lot,
                "product": "PRODUCT-A",
                "lot_yield": 0.80 + i * 0.005,
            }
        )

        for j in range(2):
            wafers.append(
                {
                    "wafer_id": f"{lot}-W{j}",
                    "lot_id": lot,
                }
            )

    tables = {
        "tool_routing_steps": routes,
        "pm_maintenance_logs": maintenance,
        "wafer_lots": lots,
        "wafer_maps_index": wafers,
        "lot_cohort_effects": routes,
    }

    for name, records in tables.items():
        pd.DataFrame(records).to_parquet(
            base / f"{name}.parquet",
            index=False,
        )

    reference = base / "fab_eval"
    reference.mkdir()

    pd.DataFrame(
        {
            "chamber_id": chambers,
            "true_offset_seconds": [30] * 20,
        }
    ).to_parquet(
        reference / "clock_offsets.parquet",
        index=False,
    )

    return base


def test_complete_day4_pipeline(small_factory):
    base = small_factory

    builder.main()

    offsets = pd.read_parquet(base / "estimated_clock_offsets.parquet")

    assert len(offsets) == 20

    errors = (offsets["estimated_offset_seconds"] - 30).abs()

    assert (errors <= 10).all()

    corrected = pd.read_parquet(base / "corrected_routing_steps.parquet")

    assert len(corrected) == 20

    durations = (
        corrected["track_out_ts"] - corrected["track_in_ts"]
    ).dt.total_seconds()

    assert (durations == 300).all()

    investigation = pd.read_parquet(base / "route_investigation_features.parquet")

    assert len(investigation) == 20
    assert investigation["sensor_matched"].all()
    assert investigation["yield_gap"].notna().all()
    assert investigation["hours_since_pm"].notna().all()

    assert (base / "cross_chamber_yield.parquet").exists()

    sensor_statistics.build_wafer_sensor_summary()

    summary = pd.read_parquet(base / "wafer_sensor_summary.parquet")

    assert summary.shape == (40, 50)
    assert summary["wafer_id"].is_unique
    assert summary.iloc[:, 2:].notna().all().all()

    for sensor in builder.SENSOR_COLUMNS:
        assert (summary[f"{sensor}_std"] >= 0).all()

        assert (summary[f"{sensor}_max"] >= summary[f"{sensor}_mean"]).all()

    validate_clock_offsets.main()
    inspect_telemetry.main()


def test_missing_chamber_partitions(small_factory):
    base = small_factory

    path = next((base / "chamber_telemetry").rglob("*.parquet"))

    path.unlink()

    maintenance = pd.read_parquet(base / "pm_maintenance_logs.parquet")

    with pytest.raises(
        ValueError,
        match="Expected 20 partitions",
    ):
        builder.estimate_all_offsets(maintenance)


def test_empty_clock_data():
    with pytest.raises(
        ValueError,
        match="Missing telemetry",
    ):
        estimate_clock_offset(
            pd.DataFrame(),
            pd.DataFrame(),
        )


def test_constant_pressure():
    times = pd.date_range(
        "2026-01-01",
        periods=100,
        freq="10s",
    )

    telemetry = pd.DataFrame(
        {
            "ts": times,
            "CHMBR_PRESS_mTorr": 50.0,
        }
    )

    maintenance = pd.DataFrame(
        {
            "end_ts": [times[50]],
        }
    )

    with pytest.raises(
        ValueError,
        match="No reliable pressure signal",
    ):
        estimate_clock_offset(
            telemetry,
            maintenance,
        )


def test_invalid_clock_settings():
    telemetry = pd.DataFrame(
        {
            "ts": [pd.Timestamp("2026-01-01")],
            "CHMBR_PRESS_mTorr": [50.0],
        }
    )

    maintenance = pd.DataFrame(
        {
            "end_ts": [pd.Timestamp("2026-01-01")],
        }
    )

    with pytest.raises(
        ValueError,
        match="Invalid clock search settings",
    ):
        estimate_clock_offset(
            telemetry,
            maintenance,
            max_offset_seconds=0,
        )
