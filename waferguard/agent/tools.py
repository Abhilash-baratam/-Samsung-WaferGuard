"""Public investigation tool interface and deterministic 8D construction."""

from __future__ import annotations

from waferguard.agent.cohort import (
    query_upstream_chamber_cohort,
)
from waferguard.agent.gates import (
    DownstreamBlameGate,
    FalsificationGate,
    audit_hash,
    validate_citations,
)
from waferguard.agent.state import DossierInput, EightDDossier, Hypothesis
from waferguard.agent.vision import (
    analyze_wafer_vision_signature,
)
from waferguard.rag.index import HybridIndex
from waferguard.rag.retriever import (
    retrieve_fab_sop_and_8d_rag,
)

__all__ = [
    "analyze_wafer_vision_signature",
    "draft_8d_containment_dossier",
    "evidence_description",
    "query_upstream_chamber_cohort",
    "retrieve_fab_sop_and_8d_rag",
]


def evidence_description(h: Hypothesis) -> str:
    e = h.evidence
    if e is None:
        return f"{h.chamber_id} step {h.step_seq}: untested"
    max_z = max(
        (max(abs(d.mean_z), d.rolling15_std_z) for d in e.sensor_drift.values()),
        default=0.0,
    )
    drift = f"{max_z:.2f}" if e.sensor_drift else "unavailable"
    delta = (
        "unavailable" if e.yield_delta_pts is None else f"{e.yield_delta_pts:+.2f} pp"
    )
    lift = "unavailable" if e.lift is None else f"{e.lift:.2f}x"
    physical = ""
    if e.physical_evidence is not None:
        p = e.physical_evidence
        measures = ", ".join(
            f"{name}: {s.active_count:.0f} signal rows, {s.coverage:.1%} coverage"
            for name, s in p.signals.items()
        )
        physical = (
            f"; physical observations ({measures}); {p.peer_gt1_count}/{p.peer_n} "
            f"other lots with >1 pp prior-visit yield drop; "
            f"previous status {p.prior_status}; absence does not exclude overwritten faults"
        )
    return (
        f"{h.chamber_id} step {h.step_seq}: {h.status}; {e.cohort_lots} other lots, "
        f"{e.baseline_lots} baseline lots; yield delta {delta}; "
        f"signature lift {lift}; max telemetry z {drift}; evidence {e.evidence_id}"
        + physical
    )


def draft_8d_containment_dossier(
    request: DossierInput, index: HybridIndex
) -> EightDDossier:
    ranked = request.ranked_hypotheses
    first = ranked[0]
    falsified = [h for h in ranked if h.status == "FALSIFIED"]
    downstream_ok = DownstreamBlameGate.check(ranked)
    root = first.chamber_id if downstream_ok and first.status == "SUPPORTED" else None
    citation_ok = validate_citations(
        request.citations, index, first.module, request.signature
    )
    gates = {
        "falsification": FalsificationGate.check(ranked),
        "downstream_blame": downstream_ok,
        "citations": citation_ok,
        "evidence_supported": root is not None,
    }
    # No executable proposals when the evidence/gates are incomplete.
    actions = (
        sorted({c.action for c in request.citations}) if all(gates.values()) else []
    )
    # 8D report uses facts/quotes directly, not fabricated completion of later steps.
    sections = {
        "D1_team": "Yield engineer and responsible equipment engineer (human assignment required).",
        "D2_problem": f"Lot {request.lot_id}; inferred signature {request.signature}; detected at {request.detected_at_tool}. Detection is not root cause.",
        "D3_containment": "Proposals pending approval: "
        + (", ".join(actions) if actions else "no action; gather evidence"),
        "D4_root_cause": (
            f"Provisional suspected chamber: {root or 'unresolved'}. "
            + " | ".join(evidence_description(h) for h in ranked)
        ),
        "D5_corrective_plan": "Review the cited synthetic clauses with a qualified engineer; no recipe or machine change authorized.",
        "D6_validate": "Pending human-supervised monitor-wafer comparison and sensor/yield review.",
        "D7_prevent": "Pending root-cause confirmation and maintenance/monitoring review.",
        "D8_close": "Open; human verification and approval required. Synthetic simulation only.",
    }
    payload = EightDDossier(
        case_id=request.case_id,
        lot_id=request.lot_id,
        signature=request.signature,
        model_version=request.model_version,
        detection_tool=request.detected_at_tool,
        root_cause_chamber=root,
        ranked_hypotheses=ranked,
        falsified=falsified,
        citations=request.citations,
        recommended_actions=actions,
        sections=sections,
        gates=gates,
        loops=request.loops,
        audit_hash="",
    )
    return payload.model_copy(
        update={
            "audit_hash": audit_hash(
                payload.model_dump(mode="json", exclude={"audit_hash"})
            ),
        }
    )
