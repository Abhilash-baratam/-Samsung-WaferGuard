"""Retrospective matched cohort analysis of observable Week 1/4 tables.

No paths inside fab_eval are opened here. Simulated visit yield is an observable
outcome in this training fab; it is used only for OTHER lots.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from waferguard.agent.gates import guard_technician_note
from waferguard.agent.state import CohortInput, CohortOutput, SensorDrift


def timestamp(value: Any) -> pd.Timestamp:
    t = pd.Timestamp(value)
    return t.tz_convert("UTC").tz_localize(None) if t.tzinfo is not None else t


def finite(value: Any) -> float | None:
    result = float(value)
    return result if np.isfinite(result) else None


def numeric_drift(
    local: pd.Series[Any], reference: pd.Series[Any]
) -> SensorDrift | None:
    local = local.dropna().astype(float)
    reference = reference.dropna().astype(float)
    if len(local) < 20 or len(reference) < 100:
        return None
    # Summaries over equal length 15-minute windows (10 s sampling).
    local_mean = local.resample("15min").mean().dropna()
    ref_mean = reference.resample("15min").mean().dropna()
    local_std = local.resample("15min").std().dropna()
    ref_std = reference.resample("15min").std().dropna()
    if len(ref_mean) < 4 or len(ref_std) < 4 or local_mean.empty or local_std.empty:
        return None
    mean_scale = max(float(ref_mean.std()), float(reference.std()) / 10, 1e-8)
    std_scale = max(float(ref_std.std()), float(ref_std.mean()) / 10, 1e-8)
    z = (local_mean - ref_mean.mean()) / mean_scale
    peak = float(z.iloc[int(np.argmax(np.abs(z.to_numpy())))])
    std_z = float(((local_std - ref_std.mean()) / std_scale).max())
    ratio = float(local_std.mean() / max(float(ref_std.mean()), 1e-8))
    if not np.isfinite([peak, std_z, ratio]).all():
        return None
    return SensorDrift(
        mean_z=peak,
        rolling15_std_z=std_z,
        std_ratio=ratio,
        samples=len(local),
        reference_samples=len(reference),
    )


class FabData:
    def __init__(self, base: Path) -> None:
        self.base = base
        self.routes = pd.read_parquet(base / "corrected_routing_steps.parquet")
        lots = pd.read_parquet(base / "wafer_lots.parquet")
        effects = pd.read_parquet(
            base / "lot_cohort_effects.parquet",
            columns=[
                "lot_id",
                "step_seq",
                "chamber_id",
                "simulated_visit_yield",
            ],
        )
        self.pm = pd.read_parquet(base / "pm_maintenance_logs.parquet")
        offsets = pd.read_parquet(base / "estimated_clock_offsets.parquet")
        self.offsets = {
            str(k): int(v)
            for k, v in zip(
                offsets["chamber_id"], offsets["estimated_offset_seconds"], strict=True
            )
        }
        for frame in (self.routes, lots, effects):
            frame["lot_id"] = frame["lot_id"].astype(str)
        for frame in (self.routes, effects, self.pm):
            frame["chamber_id"] = frame["chamber_id"].astype(str)
        self.routes["module"] = self.routes["module"].astype(str)
        self.routes["step_name"] = self.routes["step_name"].astype(str)
        for col in ("track_in_ts", "track_out_ts"):
            self.routes[col] = pd.to_datetime(self.routes[col])
        for col in ("start_ts", "end_ts"):
            self.pm[col] = pd.to_datetime(self.pm[col])
        self.routes["visit_ts"] = (
            self.routes["track_in_ts"]
            + (self.routes["track_out_ts"] - self.routes["track_in_ts"]) / 2
        )
        self.routes = self.routes.merge(
            lots[["lot_id", "product", "n_wafers", "dominant_pattern", "lot_yield"]],
            on="lot_id",
            validate="many_to_one",
        ).merge(effects, on=["lot_id", "step_seq", "chamber_id"], validate="one_to_one")
        # Yield is a ratio; fail closed on a changed schema or bad data.
        if not self.routes["simulated_visit_yield"].between(0, 1).all():
            raise ValueError("Expected simulated_visit_yield in [0,1]")
        if not self.routes["lot_yield"].between(0, 1).all():
            raise ValueError("Expected lot_yield in [0,1]")
        self.by_chamber = {
            str(k): f.sort_values("visit_ts")
            for k, f in self.routes.groupby("chamber_id", observed=True)
        }
        self.by_lot = {
            str(k): f.sort_values("step_seq")
            for k, f in self.routes.groupby("lot_id", observed=True)
        }
        self.by_step = {
            str(k): f for k, f in self.routes.groupby("step_name", observed=True)
        }
        self.pm_by_chamber = {
            str(k): f.sort_values("end_ts")
            for k, f in self.pm.groupby("chamber_id", observed=True)
        }
        self.telemetry_paths = {
            chamber: sorted(
                (base / "chamber_telemetry" / f"chamber_id={chamber}").glob("*.parquet")
            )
            for chamber in self.by_chamber
        }
        if any(not paths for paths in self.telemetry_paths.values()):
            raise FileNotFoundError("Missing one or more chamber telemetry partitions")

    def telemetry_drift(
        self, request: CohortInput, start: pd.Timestamp, end: pd.Timestamp
    ) -> dict[str, SensorDrift]:
        offset = pd.Timedelta(seconds=self.offsets[request.chamber_id])
        # Earlier reference, excluding the 4-hour vicinity of the visit.
        ref_end = start - pd.Timedelta(hours=4)
        ref_start = ref_end - pd.Timedelta(days=3)
        columns = ["ts", *dict.fromkeys(request.sensors)]
        filters = [
            [
                ("ts", ">=", (ref_start + offset).to_pydatetime()),
                ("ts", "<", (ref_end + offset).to_pydatetime()),
            ],
            [
                ("ts", ">=", (start + offset).to_pydatetime()),
                ("ts", "<", (end + offset).to_pydatetime()),
            ],
        ]
        frames = [
            pd.read_parquet(path, columns=columns, filters=filters)
            for path in self.telemetry_paths[request.chamber_id]
        ]
        frame = pd.concat(frames, ignore_index=True)
        frame["ts"] = pd.to_datetime(frame["ts"]) - offset
        frame = frame.sort_values("ts").drop_duplicates("ts").set_index("ts")
        for col in request.sensors:
            # Same Week 4 missing-data rule: short gaps only, no zero fill.
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        zones = ["HOTPLATE_Z1_C", "HOTPLATE_Z2_C", "HOTPLATE_Z3_C"]
        if all(z in frame.columns for z in zones):
            frame["HOTPLATE_Z2_DEVIATION_C"] = (
                frame[zones[1]] - (frame[zones[0]] + frame[zones[2]]) / 2
            )
        local = frame.loc[(frame.index >= start) & (frame.index < end)]
        ref = frame.loc[(frame.index >= ref_start) & (frame.index < ref_end)]
        drift: dict[str, SensorDrift] = {}
        for column in frame.columns:
            # Only observations, including NaN filtering; do not infer normality from missing values.
            if column == "RF_HOURS":
                continue
            stats = numeric_drift(local[column], ref[column])
            if stats is not None:
                drift[str(column)] = stats
        return drift

    def cohort(self, request: CohortInput) -> CohortOutput:
        chamber = request.chamber_id
        if chamber not in self.by_chamber or request.lot_id not in self.by_lot:
            raise ValueError("Unknown chamber or lot")
        routes = self.by_lot[request.lot_id]
        route = routes.loc[
            (routes["chamber_id"] == chamber) & (routes["step_seq"] == request.step_seq)
        ]
        if len(route) != 1:
            raise ValueError("Requested chamber visit does not belong to target lot")
        visit = route.iloc[0]
        center = timestamp(request.center_ts)
        start, end = timestamp(visit["track_in_ts"]), timestamp(visit["track_out_ts"])
        if not start <= center <= end:
            raise ValueError("Cohort center must be within the target visit")
        cutoff = (
            timestamp(request.cutoff_ts)
            if request.cutoff_ts
            else center + pd.Timedelta(hours=request.window_h)
        )
        if start > cutoff:
            raise ValueError("Visit occurs after the investigation cutoff")
        end = min(end, cutoff)
        window = pd.Timedelta(hours=request.window_h)
        pool = self.by_chamber[chamber]
        nearby = pool.loc[
            (pool["lot_id"] != request.lot_id)
            & (pool["visit_ts"] >= center - window)
            & (pool["visit_ts"] <= center + window)
            & (pool["track_out_ts"] <= cutoff)
        ].copy()
        # Include other products for a chamber excursion, but match step/product in background
        # whenever possible. Keep one visit per other lot, nearest in time.
        nearby["_distance"] = (nearby["visit_ts"] - center).abs()
        nearby = nearby.sort_values("_distance").drop_duplicates("lot_id")
        peer = self.by_step[str(visit["step_name"])]
        background = peer.loc[
            (peer["lot_id"] != request.lot_id)
            & (~peer["lot_id"].isin(nearby["lot_id"]))
            & (peer["track_out_ts"] <= cutoff)
            & (peer["product"] == visit["product"])
            & (peer["chamber_id"] != chamber)
        ].drop_duplicates("lot_id")
        if len(background) < 5:
            background = peer.loc[
                (peer["lot_id"] != request.lot_id)
                & (~peer["lot_id"].isin(nearby["lot_id"]))
                & (peer["track_out_ts"] <= cutoff)
                & (peer["product"] == visit["product"])
            ].drop_duplicates("lot_id")
        n, b = len(nearby), len(background)
        match: float | None = None
        base_match: float | None = None
        lift: float | None = None
        delta: float | None = None
        if n and b:
            if request.signature in {"Unknown", "none"}:
                flags = nearby["dominant_pattern"].astype(str) != "none"
                base_flags = background["dominant_pattern"].astype(str) != "none"
            else:
                flags = nearby["dominant_pattern"].astype(str) == request.signature
                base_flags = (
                    background["dominant_pattern"].astype(str) == request.signature
                )
            match, base_match = float(flags.mean()), float(base_flags.mean())
            # Use a shared background-rate prior. Zero matches in a tiny cohort
            # must not turn into an artificial positive lift solely from smoothing.
            smooth_base = (float(base_flags.sum()) + 0.5) / (b + 1)
            lift = (float(flags.sum()) + 3 * smooth_base) / (n + 3) / smooth_base
            delta = 100 * float(
                nearby["simulated_visit_yield"].mean()
                - background["simulated_visit_yield"].mean()
            )
        pm = self.pm_by_chamber.get(chamber, self.pm.iloc[:0])
        prior_pm = pm.loc[pm["end_ts"] <= center]
        prior_wet = prior_pm.loc[prior_pm["pm_type"].astype(str) == "WET_CLEAN"]
        hours_pm = (
            None
            if prior_pm.empty
            else float((center - prior_pm["end_ts"].max()).total_seconds() / 3600)
        )
        hours_wet = (
            None
            if prior_wet.empty
            else float((center - prior_wet["end_ts"].max()).total_seconds() / 3600)
        )
        alerts = []
        for row in prior_pm.tail(3).itertuples(index=False):
            _, flagged = guard_technician_note(str(row.technician_note))
            if flagged:
                alerts.append(str(row.pm_id))
        drift = self.telemetry_drift(request, start, end)
        peak = max(
            (max(abs(d.mean_z), d.rolling15_std_z) for d in drift.values()), default=0.0
        )
        strength: Any = "INSUFFICIENT"
        if n and b and drift:
            strength = (
                "STRONG"
                if (delta is not None and delta <= -3 and peak >= 2.5)
                else (
                    "MODERATE"
                    if peak >= 2.5 or (delta is not None and delta <= -3)
                    else "WEAK"
                )
            )
        return CohortOutput(
            chamber_id=chamber,
            step_seq=request.step_seq,
            center_ts=center.to_pydatetime(),
            cohort_lots=n,
            cohort_wafers=int(nearby["n_wafers"].sum()),
            baseline_lots=b,
            signature_match_rate=match,
            baseline_match_rate=base_match,
            lift=lift,
            yield_delta_pts=delta,
            sensor_drift=drift,
            hours_since_wet_clean=hours_wet,
            hours_since_pm=hours_pm,
            skew_corrected_s=self.offsets[chamber],
            evidence_strength=strength,
            evidence_id=f"COHORT:{request.lot_id}:{request.step_seq}:{chamber}",
            cohort_lot_ids=nearby["lot_id"].astype(str).tolist(),
            injection_alerts=alerts,
        )


def query_upstream_chamber_cohort(data: FabData, request: CohortInput) -> CohortOutput:
    return data.cohort(request)
