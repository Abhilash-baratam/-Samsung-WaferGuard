from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from waferguard.data import fab_context
from waferguard.data.fab_context import FAULT_SIGNATURES, build_cohort_effects


def test_cohort_effect_stays_with_the_nearby_visit():
    start = pd.Timestamp("2026-01-05 08:00")
    routes = pd.DataFrame(
        {
            "lot_id": ["source", "nearby", "nearby", "far"],
            "step_seq": [1, 1, 2, 1],
            "chamber_id": ["ETCH-01A", "ETCH-01A", "CVD-01A", "ETCH-01A"],
            "track_in_ts": [start, start, start, start + pd.Timedelta(8, unit="h")],
        }
    )
    routes["track_out_ts"] = routes["track_in_ts"] + pd.Timedelta(2, unit="h")
    lots = pd.DataFrame({"lot_id": ["source", "nearby", "far"], "lot_yield": [1.0] * 3})
    causes = pd.DataFrame(
        {
            "lot_id": ["source"],
            "chamber_id": ["ETCH-01A"],
            "event_ts": [start + pd.Timedelta(1, unit="h")],
        }
    )

    result = build_cohort_effects(lots, routes, causes).set_index(
        ["lot_id", "step_seq"]
    )

    assert result.loc[("nearby", 1), "simulated_visit_yield"] == pytest.approx(0.94)
    assert result.loc[("nearby", 2), "simulated_visit_yield"] == 1
    assert result.loc[("source", 1), "simulated_visit_yield"] == 1
    assert result.loc[("far", 1), "simulated_visit_yield"] == 1


def test_build_fab_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fab_context, "START_WINDOW_DAYS", 1)
    source = Path("configs/sensor_map.yaml")
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    sensor_file = tmp_path / "secom.data"
    np.savetxt(sensor_file, np.random.default_rng(4).normal(size=(40, 590)))
    config["source"]["path"] = str(sensor_file)
    sensor_map = tmp_path / "sensor_map.yaml"
    sensor_map.write_text(yaml.safe_dump(config), encoding="utf-8")
    labels = np.repeat(list(FAULT_SIGNATURES), 18)
    index = pd.DataFrame(
        {
            "lot_id": [f"lot{i:03d}" for i in range(len(labels))],
            "wafer_id": [f"lot{i:03d}-W01" for i in range(len(labels))],
            "failure_type": labels,
            "die_count": np.full(len(labels), 700),
            "fail_ratio": np.full(len(labels), 0.1),
            "split": "test",
        }
    )
    mixed_lot = index.iloc[[0]].assign(wafer_id="lot000-W02", split="zero_day")
    index = pd.concat([index, mixed_lot], ignore_index=True)
    index_path = tmp_path / "index.parquet"
    index.to_parquet(index_path, index=False)
    processed = tmp_path / "processed"
    evaluation = tmp_path / "eval_sets"

    fab_context.run(index_path, sensor_map, processed, evaluation)

    routes = pd.read_parquet(processed / "tool_routing_steps.parquet")
    assert routes.groupby("lot_id", observed=True).size().eq(14).all()
    assert (
        (routes["track_out_ts"] - routes["track_in_ts"])
        .dt.total_seconds()
        .between(7200, 21600)
        .all()
    )
    cohort = pd.read_parquet(processed / "lot_cohort_effects.parquet")
    assert len(cohort) == len(routes)
    assert not cohort.duplicated(["lot_id", "step_seq"]).any()
    reads = pd.read_parquet(
        processed / "chamber_telemetry", columns=["chamber_id", "ts"]
    )
    periods = reads.groupby("chamber_id", observed=True)["ts"].diff().dropna()
    assert periods.dt.total_seconds().eq(10).all()
    cases = pd.read_json(evaluation / "investigations.jsonl", lines=True)
    answers = pd.read_parquet(processed / "fab_eval" / "answers.parquet")
    assert len(cases) == 60
    assert cases["case_id"].is_unique
    assert "lot000" not in set(cases["lot_id"])
    assert set(cases.columns) == {
        "case_id",
        "lot_id",
        "detected_at_tool",
        "detected_ts",
        "wafer_ids",
    }
    assert set(cases["case_id"]) == set(answers["case_id"])
    assert sorted(answers["dominant_pattern"].astype(str).value_counts()) == [10] * 6
    with pytest.raises(FileExistsError, match="already exist"):
        fab_context.run(index_path, sensor_map, processed, evaluation)
