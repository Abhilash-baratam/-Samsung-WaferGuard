"""Observed phase-matched synthetic telemetry evidence, with no hidden labels."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from waferguard.agent.chamber_ranker import ChamberRanker, prior_peer_residuals
from waferguard.agent.cohort import FabData
from waferguard.agent.graph import corrected_detection
from waferguard.agent.physical_rules import supported_by_physical
from waferguard.agent.state import (
    Case,
    Hypothesis,
    PhysicalEvidence,
    PhysicalSignal,
    VisionOutput,
)
from waferguard.data.fab_telemetry import build_sensor_baseline

CALIBRATION = ["GAS_CF4_sccm", "ESC_TEMP_C", "THROTTLE_VALVE_POS_pct"]
GROUPS = {
    "ETCH": ["RF_FWD_PWR_W", "RF_REFL_PWR_W", "CHMBR_PRESS_mTorr"],
    "CVD": ["SHOWERHEAD_TEMP_C", "CHMBR_PRESS_mTorr"],
    "LITHO": ["HOTPLATE_Z1_C", "HOTPLATE_Z2_C", "HOTPLATE_Z3_C"],
    "CMP": ["CMP_DOWNFORCE_psi", "ROBOT_ARM_VIB_g"],
}
MECHANISMS = ("edge", "center", "donut", "scratch", "loc")
SEED = 2026


def align_phase(observed: Any, reference: Any) -> tuple[int, float]:
    """Find matching phase using only unaffected signals, not an RNG seed."""
    p = len(reference)
    n = min(len(observed), 128)
    if p < 2 or n < 32:
        raise ValueError("Insufficient baseline calibration data")
    indices = (np.arange(p)[:, None] + np.arange(n)[None, :]) % p
    known = observed[:n]
    comparison = reference[indices]
    valid = np.isfinite(comparison) & np.isfinite(known[None, :, :])
    match = np.isclose(comparison, known[None, :, :], rtol=1e-5, atol=2e-5)
    support = valid.sum(axis=(1, 2))
    ratio = (match & valid).sum(axis=(1, 2)) / np.maximum(support, 1)
    scores = np.where(support >= 40, ratio, -1.0)
    best = int(scores.argmax())
    ordered = np.sort(scores)
    if scores[best] < 0.97 or ordered[-1] - ordered[-2] < 0.01:
        raise ValueError(f"Unreliable phase alignment: {scores[best]:.3f}")
    return best, float(scores[best])


def read_chamber(
    base: Path,
    chamber: str,
    module: str,
    baseline: pd.DataFrame,
    pm: pd.DataFrame,
    offset: int,
) -> tuple[Any, dict[str, Any]]:
    cols = list(dict.fromkeys([*CALIBRATION, *GROUPS[module]]))
    files = sorted(
        (base / "chamber_telemetry" / f"chamber_id={chamber}").glob("*.parquet")
    )
    if not files:
        raise FileNotFoundError(chamber)
    frame = (
        pd.concat(
            [pd.read_parquet(f, columns=["ts", *cols]) for f in files],
            ignore_index=True,
        )
        .sort_values("ts")
        .reset_index(drop=True)
    )
    ts = (pd.to_datetime(frame["ts"]) - pd.Timedelta(seconds=offset)).to_numpy(
        dtype="datetime64[ns]"
    )
    if len(ts) < 2 or not np.all(np.diff(ts) == np.timedelta64(10, "s")):
        raise ValueError(f"Nonregular telemetry: {chamber}")
    phase, match = align_phase(
        frame[CALIBRATION].to_numpy(dtype=np.float32),
        baseline[CALIBRATION].to_numpy(dtype=np.float32),
    )
    print(f"{chamber}: observed normal-phase match {match:.2%}", flush=True)
    ref_index = (np.arange(len(frame)) + phase) % len(baseline)
    raw = {c: frame[c].to_numpy(dtype=np.float32) for c in GROUPS[module]}
    delta = {
        c: raw[c] - baseline[c].to_numpy(dtype=np.float32)[ref_index]
        for c in GROUPS[module]
    }
    pressure = "CHMBR_PRESS_mTorr"
    if pressure in delta:
        change = np.zeros(len(ts) + 1, dtype=np.float32)
        for end in pm.loc[pm["chamber_id"].astype(str) == chamber, "end_ts"]:
            end64 = np.datetime64(pd.Timestamp(end), "ns")
            lo = int(np.searchsorted(ts, end64))
            hi = int(np.searchsorted(ts, end64 + np.timedelta64(6, "h")))
            change[lo] += 2.5
            change[hi] -= 2.5
        delta[pressure] -= np.cumsum(change[:-1])
    signals: dict[str, Any] = {}
    if module == "ETCH":
        a, b = delta["RF_FWD_PWR_W"], delta["RF_REFL_PWR_W"]
        valid = np.isfinite(a) & np.isfinite(b)
        signals["edge"] = (valid, valid & (np.abs(a) > 2.0) & (b > 0.03), b, 4.0)
    if module == "CVD":
        a, b = delta[pressure], delta["SHOWERHEAD_TEMP_C"]
        valid = np.isfinite(a) & np.isfinite(b)
        signals["center"] = (
            valid,
            valid & (np.abs(a - 4.0) < 0.6) & (b > 0.05),
            b,
            5.0,
        )
    if module == "LITHO":
        a, b, c = [raw[f"HOTPLATE_Z{i}_C"] for i in (1, 2, 3)]
        valid = np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
        signals["donut"] = (
            valid,
            valid & (np.abs(b - np.maximum(a, c) - 0.8) < 0.003),
            None,
            None,
        )
    if module == "CMP":
        a, b = delta["CMP_DOWNFORCE_psi"], delta["ROBOT_ARM_VIB_g"]
        valid = np.isfinite(a) & np.isfinite(b)
        signals["scratch"] = (valid, valid & (a > 0.25) & (b > 0.004), None, None)
    if pressure in delta:
        a = delta[pressure]
        valid = np.isfinite(a)
        signals["loc"] = (valid, valid & (np.abs(a - 8.0) < 0.6), None, None)
    return ts, signals


def details(
    ts: Any,
    signal: Any,
    start: pd.Timestamp,
    finish: pd.Timestamp,
    cutoff: pd.Timestamp,
) -> dict[str, float]:
    valid, active, ramp, amplitude = signal
    center = start + (finish - start) / 2
    c = int(np.searchsorted(ts, np.datetime64(center, "ns")))
    lo = int(np.searchsorted(ts, np.datetime64(start, "ns")))
    cut = int(np.searchsorted(ts, np.datetime64(cutoff, "ns"), side="right"))
    hi = min(int(np.searchsorted(ts, np.datetime64(finish, "ns"))), cut)
    # All operations are on observations at or before detection.
    mask = active[lo:hi]
    n = int(valid[lo:hi].sum())
    total = max(hi - lo, 1)
    r: dict[str, float] = {
        "coverage": n / total,
        "active_fraction": float(mask.sum()) / max(n, 1),
        "active_count": float(mask.sum()),
        "near_center_fraction": 0.0,
        "episode_distance_min": np.nan,
        "ramp_center_10min": np.nan,
        "ramp_center_30min": np.nan,
        "ramp_center_q10_min": np.nan,
        "ramp_support": 0.0,
    }
    left, right = max(0, c - 8 * 360), min(cut, c + 8 * 360)
    middle_lo, middle_hi = max(0, c - 180), min(cut, c + 180)
    if middle_hi > middle_lo:
        r["near_center_fraction"] = float(active[middle_lo:middle_hi].sum()) / max(
            int(valid[middle_lo:middle_hi].sum()), 1
        )
    idx = np.flatnonzero(active[left:right]) + left
    if len(idx):
        segments = np.split(idx, np.flatnonzero(np.diff(idx) > 45) + 1)
        # Only completed episodes with visible start and end; do not infer from
        # an event cut off by the observation window or by detection.
        centers = [
            (s[0] + s[-1]) / 2
            for s in segments
            if len(s) >= 8 and s[0] >= left + 45 and s[-1] < right - 45
        ]
        if centers:
            r["episode_distance_min"] = float(min(abs(m - c) / 6 for m in centers))
    if ramp is not None and amplitude is not None:
        lag = 30  # five minutes, enough to resolve a gradual change
        a = np.arange(left, max(left, right - lag), dtype=np.int64)
        b = a + lag
        # Both points must contain the same observed signature.
        slopes = (ramp[b] - ramp[a]) / lag
        plausible = (
            active[a]
            & active[b]
            & np.isfinite(slopes)
            & (slopes >= amplitude / (8 * 360) * 0.97)
            & (slopes <= amplitude / (2 * 360) * 1.04)
        )
        a, slopes = a[plausible], slopes[plausible]
        if len(a):
            estimated = a + (amplitude / 2 - ramp[a]) / slopes
            distance = np.abs(estimated - c) / 6
            r.update(
                {
                    "ramp_support": float(len(a)),
                    "ramp_center_10min": float((distance <= 10).mean()),
                    "ramp_center_30min": float((distance <= 30).mean()),
                    "ramp_center_q10_min": float(np.percentile(distance, 10)),
                }
            )
    return r


PATTERN_GROUPS = {
    "edge": ("Edge-Ring", "Edge-Loc"),
    "center": ("Center",),
    "donut": ("Donut",),
    "scratch": ("Scratch",),
    "loc": ("Loc",),
}
SIGNAL_FIELDS = (
    "coverage",
    "active_fraction",
    "active_count",
    "near_center_fraction",
    "episode_distance_min",
    "ramp_center_10min",
    "ramp_center_30min",
    "ramp_center_q10_min",
    "ramp_support",
)


class PhysicalRanker(ChamberRanker):
    def __init__(self, data: FabData, path: Path, config: Path) -> None:
        payload = joblib.load(path)
        if payload.get("subset") != "physical":
            raise ValueError("Expected measured-physical-feature ranker")
        self.model = payload["model"]
        self.columns = list(payload["features"])
        self.data = data
        self.residuals = prior_peer_residuals(data)
        baseline = build_sensor_baseline(config)
        self.measurements: dict[str, tuple[Any, dict[str, Any]]] = {}
        for chamber in sorted(data.by_chamber):
            module = chamber.split("-")[0]
            if module in GROUPS:
                self.measurements[chamber] = read_chamber(
                    data.base, chamber, module, baseline, data.pm, data.offsets[chamber]
                )

    def verify(
        self, case: Case, vision: VisionOutput, hs: list[Hypothesis]
    ) -> list[Hypothesis]:
        cutoff = corrected_detection(case, self.data.offsets)
        route = self.data.by_lot[case.lot_id]
        probabilities = {
            name: float(
                np.mean(
                    [
                        sum(w.class_probs.get(p, 0.0) for p in patterns)
                        for w in vision.results
                    ]
                )
            )
            for name, patterns in PATTERN_GROUPS.items()
        }
        novel_fraction = float(np.mean([w.novelty.is_novel for w in vision.results]))
        result = []
        for h in hs:
            if h.evidence is None or h.chamber_id not in self.measurements:
                result.append(h)
                continue
            ts, signals = self.measurements[h.chamber_id]
            visit = route.loc[
                (route["chamber_id"] == h.chamber_id)
                & (route["step_seq"] == h.step_seq)
            ].iloc[0]
            start, finish = (
                pd.Timestamp(visit["track_in_ts"]),
                pd.Timestamp(visit["track_out_ts"]),
            )
            measured = {}
            for name, signal in signals.items():
                values = details(ts, signal, start, finish, cutoff)
                measured[name] = PhysicalSignal.model_validate(
                    {k: float(v) if np.isfinite(v) else None for k, v in values.items()}
                )
            peer = self.peer_features(case, h, cutoff)
            n = int(peer["peer_residual_n"])
            fraction = peer["peer_residual_fraction_gt1"]
            p = PhysicalEvidence(
                signals=measured,
                mechanism_probs=probabilities,
                novel_fraction=novel_fraction,
                peer_n=n,
                peer_gt1_count=round(n * fraction)
                if n and np.isfinite(fraction)
                else 0,
                observation_minutes=max(
                    float((min(finish, cutoff) - start).total_seconds()) / 60, 0.0
                ),
                prior_status=h.status,
            )
            ev = h.evidence.model_copy(update={"physical_evidence": p})
            status = h.status
            if (
                supported_by_physical(p)
                and ev.baseline_lots >= 5
                and ev.cohort_lots >= 2
            ):
                status = "SUPPORTED"
            elif h.status == "FALSIFIED" and any(
                s.active_count >= 20 and s.coverage >= 0.8 for s in p.signals.values()
            ):
                # Conflicting direct evidence: reopen the general-drift conclusion.
                status = "INCONCLUSIVE"
            result.append(h.model_copy(update={"evidence": ev, "status": status}))
        return result

    def features(
        self, case: Case, h: Hypothesis, vision: VisionOutput, cutoff: pd.Timestamp
    ) -> dict[str, float | None]:
        result = super().features(case, h, vision, cutoff)
        p = h.evidence.physical_evidence if h.evidence else None
        for name in MECHANISMS:
            signal = p.signals.get(name) if p else None
            for field in SIGNAL_FIELDS:
                result[f"physical_{name}_{field}"] = (
                    getattr(signal, field) if signal is not None else np.nan
                )
        return result
