"""Typed contracts shared by the tools and graph."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field, model_validator

DOWNSTREAM = frozenset({"INSP", "METRO", "TEST", "METROLOGY", "INSPECTION"})
PRIORS: dict[str, tuple[str, ...]] = {
    "Edge-Ring": ("ETCH", "CVD", "CMP"),
    "Edge-Loc": ("ETCH", "CVD", "CMP"),
    "Center": ("CVD", "LITHO", "ETCH"),
    "Donut": ("LITHO", "CVD", "ETCH"),
    "Scratch": ("CMP", "HANDLING", "LITHO"),
    "Loc": ("CVD", "ETCH", "LITHO"),
}
SENSORS: dict[str, list[str]] = {
    "ETCH": ["RF_FWD_PWR_W", "RF_REFL_PWR_W", "CHMBR_PRESS_mTorr", "RF_HOURS"],
    "CVD": ["SHOWERHEAD_TEMP_C", "CHMBR_PRESS_mTorr", "RF_HOURS"],
    "LITHO": ["HOTPLATE_Z1_C", "HOTPLATE_Z2_C", "HOTPLATE_Z3_C"],
    "CMP": ["CMP_DOWNFORCE_psi", "CMP_PAD_TEMP_C", "ROBOT_ARM_VIB_g"],
    "HANDLING": ["ROBOT_ARM_VIB_g"],
}


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Case(Contract):
    case_id: str = Field(min_length=1)
    lot_id: str = Field(min_length=1)
    detected_at_tool: str = Field(min_length=1)
    detected_ts: datetime
    wafer_ids: list[str] = Field(min_length=1, max_length=1024)

    @model_validator(mode="after")
    def unique_wafer_ids(self) -> Case:
        if len(set(self.wafer_ids)) != len(self.wafer_ids):
            raise ValueError("Duplicate wafer IDs")
        return self


class VisionInput(Contract):
    wafer_ids: list[str] = Field(min_length=1, max_length=1024)
    return_gradcam: bool = True


class Novelty(Contract):
    recon_mse: float = Field(ge=0)
    mahalanobis: float = Field(ge=0)
    score: float = Field(ge=0, le=1)
    p_value: float = Field(ge=0, le=1)
    is_novel: bool


class WaferResult(Contract):
    wafer_id: str
    class_probs: dict[str, float]
    novelty: Novelty
    radial_profile: list[float] = Field(min_length=10, max_length=10)
    edge_ratio: float = Field(ge=0, le=1)
    lineness: float
    gradcam_peak: tuple[int, int] | None
    severity_yield_loss_pct: float = Field(ge=0, le=100)


class VisionOutput(Contract):
    results: list[WaferResult] = Field(min_length=1)
    model_version: str
    novelty_scope: str
    gradcam_layer: str = "block3"


class CohortInput(Contract):
    chamber_id: str
    center_ts: datetime
    lot_id: str
    step_seq: int
    signature: str
    sensors: list[str] = Field(min_length=1)
    window_h: float = Field(default=4, gt=0, le=4)
    cutoff_ts: datetime | None = None


class SensorDrift(Contract):
    mean_z: float
    rolling15_std_z: float
    std_ratio: float
    samples: int
    reference_samples: int


class PhysicalSignal(Contract):
    coverage: float
    active_fraction: float
    active_count: float
    near_center_fraction: float
    episode_distance_min: float | None
    ramp_center_10min: float | None
    ramp_center_30min: float | None
    ramp_center_q10_min: float | None
    ramp_support: float


class PhysicalEvidence(Contract):
    signals: dict[str, PhysicalSignal]
    mechanism_probs: dict[str, float]
    novel_fraction: float
    peer_n: int
    peer_gt1_count: int
    observation_minutes: float
    prior_status: str


class CohortOutput(Contract):
    chamber_id: str
    step_seq: int
    center_ts: datetime
    cohort_lots: int
    cohort_wafers: int
    baseline_lots: int
    signature_match_rate: float | None
    baseline_match_rate: float | None
    lift: float | None
    yield_delta_pts: float | None
    sensor_drift: dict[str, SensorDrift]
    hours_since_wet_clean: float | None
    hours_since_pm: float | None
    skew_corrected_s: int
    evidence_strength: Literal["STRONG", "MODERATE", "WEAK", "INSUFFICIENT"]
    evidence_id: str
    cohort_lot_ids: list[str]
    injection_alerts: list[str] = Field(default_factory=list)
    physical_evidence: PhysicalEvidence | None = None


class Hypothesis(Contract):
    chamber_id: str
    module: str
    step_seq: int
    center_ts: datetime
    prior: float
    score: float
    status: Literal["UNTESTED", "SUPPORTED", "INCONCLUSIVE", "FALSIFIED"] = "UNTESTED"
    evidence: CohortOutput | None = None


class Citation(Contract):
    section_id: str
    quote: str
    action: str


class DossierInput(Contract):
    case_id: str
    lot_id: str
    signature: str
    model_version: str
    detected_at_tool: str
    ranked_hypotheses: list[Hypothesis] = Field(min_length=2)
    citations: list[Citation]
    loops: int = Field(ge=1, le=4)


class EightDDossier(Contract):
    case_id: str
    lot_id: str
    signature: str
    model_version: str
    detection_tool: str
    root_cause_chamber: str | None
    ranked_hypotheses: list[Hypothesis]
    falsified: list[Hypothesis]
    citations: list[Citation]
    recommended_actions: list[str]
    sections: dict[str, str]
    gates: dict[str, bool]
    status: Literal["PENDING_APPROVAL"] = "PENDING_APPROVAL"
    requires_human_approval: Literal[True] = True
    loops: int
    audit_hash: str


class AgentState(TypedDict, total=False):
    case: Case
    vision: VisionOutput
    signature: str
    hypotheses: list[Hypothesis]
    initial_first: str
    loops: int
    trace: list[dict[str, object]]
    tool_valid: int
    tool_calls: int
    dossier: EightDDossier
    error: str
