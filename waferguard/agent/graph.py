"""Actual LangGraph state machine with deterministic, bounded hypothesis evaluation."""

from __future__ import annotations

import math
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Protocol

import numpy as np
import pandas as pd
from langgraph.graph import END, START, StateGraph

from waferguard.agent.cohort import timestamp
from waferguard.agent.gates import FalsificationGate
from waferguard.agent.state import (
    DOWNSTREAM,
    PRIORS,
    SENSORS,
    AgentState,
    Case,
    Citation,
    CohortInput,
    CohortOutput,
    DossierInput,
    Hypothesis,
    VisionInput,
    VisionOutput,
)
from waferguard.agent.tools import draft_8d_containment_dossier, evidence_description
from waferguard.rag.index import HybridIndex, RagInput
from waferguard.rag.retriever import retrieve_fab_sop_and_8d_rag


class VisionBackend(Protocol):
    def analyze(self, request: VisionInput) -> VisionOutput: ...


class CohortBackend(Protocol):
    by_lot: dict[str, pd.DataFrame]
    offsets: dict[str, int]

    def cohort(self, request: CohortInput) -> CohortOutput: ...


def infer_signature(vision: VisionOutput) -> str:
    if sum(w.novelty.is_novel for w in vision.results) >= len(vision.results) / 2:
        return "Unknown"
    classes = list(vision.results[0].class_probs)
    means = {
        name: float(np.mean([w.class_probs[name] for w in vision.results]))
        for name in classes
    }
    predicted = max(means, key=lambda name: means[name])
    # Do not use target failure_type or evaluation labels to repair the prediction.
    return predicted


def corrected_detection(case: Case, offsets: dict[str, int]) -> pd.Timestamp:
    if case.detected_at_tool not in offsets:
        raise ValueError("Missing clock estimate for detection tool")
    return timestamp(case.detected_ts) - pd.Timedelta(
        seconds=offsets[case.detected_at_tool]
    )


def candidate_hypotheses(
    case: Case, signature: str, data: CohortBackend
) -> list[Hypothesis]:
    route = data.by_lot[case.lot_id]
    cutoff = corrected_detection(case, data.offsets)
    candidates = route.loc[
        (route["track_in_ts"] <= cutoff)
        & (~route["module"].astype(str).str.upper().isin(DOWNSTREAM))
    ]
    prior_modules = PRIORS.get(signature, ())
    result = []
    for row in candidates.itertuples(index=False):
        module = str(row.module)
        if module not in SENSORS or str(row.chamber_id).split("-")[0] in DOWNSTREAM:
            continue
        prior = (
            (0.55, 0.25, 0.15)[prior_modules.index(module)]
            if module in prior_modules
            else (0.20 if not prior_modules else 0.08)
        )
        mid = (
            timestamp(row.track_in_ts)
            + (timestamp(row.track_out_ts) - timestamp(row.track_in_ts)) / 2
        )
        mid = min(mid, cutoff)
        result.append(
            Hypothesis(
                chamber_id=str(row.chamber_id),
                module=module,
                step_seq=int(str(row.step_seq)),
                center_ts=mid.to_pydatetime(),
                prior=prior,
                score=math.log(prior / (1 - prior)),
            )
        )
    result.sort(key=lambda h: (-h.prior, h.step_seq, h.chamber_id))
    if len({h.chamber_id for h in result}) < 2:
        raise ValueError("Fewer than two distinct upstream suspects")
    if len(result) > 24:
        raise ValueError("Route exceeds four rounds of six candidates")
    return result


def update_hypothesis(hypothesis: Hypothesis, evidence: CohortOutput) -> Hypothesis:
    # Log-odds update with bounded likelihood proxies. Not calibrated probabilities.
    n = evidence.cohort_lots
    shrink = n / (n + 3)
    delta = evidence.yield_delta_pts
    lift = evidence.lift
    sensor_peak = max(
        (max(abs(d.mean_z), d.rolling15_std_z) for d in evidence.sensor_drift.values()),
        default=0.0,
    )
    yield_term = (
        float(np.clip(-delta / 3, -2, 4)) * shrink if delta is not None else 0.0
    )
    lift_term = (
        float(np.clip(math.log(max(lift, 0.01)), -1.5, 2.0)) * shrink
        if lift is not None
        else 0.0
    )
    drift_term = (
        float(np.clip((sensor_peak - 1.5) / 2, -0.5, 3.0))
        if evidence.sensor_drift
        else 0.0
    )
    score = (
        math.log(hypothesis.prior / (1 - hypothesis.prior)) * 0.6
        + yield_term * 1.4
        + lift_term
        + drift_term
    )
    if (
        evidence.sensor_drift
        and evidence.hours_since_pm is not None
        and evidence.hours_since_pm <= 6
        and "CHMBR_PRESS_mTorr" in evidence.sensor_drift
    ):
        # Bounded weak support for a recent maintenance association (not a conclusion).
        score += 0.15
    status = "INCONCLUSIVE"
    candidate = hypothesis.model_copy(
        update={"evidence": evidence, "status": "FALSIFIED"}
    )
    if FalsificationGate.check([candidate]):
        status = "FALSIFIED"
        score -= 2
    elif (
        n >= 1
        and evidence.baseline_lots >= 5
        and evidence.sensor_drift
        and (
            (delta is not None and delta <= -2 and sensor_peak >= 2)
            or (lift is not None and lift >= 1.8 and sensor_peak >= 2.5)
            or (delta is not None and delta <= -5 and lift is not None and lift >= 1.5)
        )
    ):
        status = "SUPPORTED"
    return hypothesis.model_copy(
        update={"evidence": evidence, "status": status, "score": score}
    )


def ranked_visits(hypotheses: list[Hypothesis]) -> list[Hypothesis]:
    # Tested, supported first; then inconclusive, untested, and falsified.
    order = {"SUPPORTED": 0, "INCONCLUSIVE": 1, "UNTESTED": 2, "FALSIFIED": 3}
    return sorted(
        hypotheses, key=lambda h: (order[h.status], -h.score, h.step_seq, h.chamber_id)
    )


def unique_chambers(hypotheses: list[Hypothesis]) -> list[str]:
    return list(dict.fromkeys(h.chamber_id for h in ranked_visits(hypotheses)))


def build_graph(
    vision: VisionBackend,
    data: CohortBackend,
    index: HybridIndex,
    ranker: Callable[[Case, VisionOutput, list[Hypothesis]], list[Hypothesis]]
    | None = None,
    verifier: Callable[[Case, VisionOutput, list[Hypothesis]], list[Hypothesis]]
    | None = None,
) -> Any:
    def ordered(hypotheses: list[Hypothesis]) -> list[Hypothesis]:
        if ranker is None or any(h.status == "UNTESTED" for h in hypotheses):
            return ranked_visits(hypotheses)
        # Scores reorder only tested candidates. Falsified or unverified visits
        # cannot be promoted over viable candidates.
        return sorted(
            hypotheses,
            key=lambda h: (
                h.status == "FALSIFIED",
                h.evidence is None,
                -h.score,
                h.step_seq,
                h.chamber_id,
            ),
        )

    def observe(state: AgentState) -> AgentState:
        case = state["case"]
        result = vision.analyze(VisionInput(wafer_ids=case.wafer_ids))
        signature = infer_signature(result)
        return {
            "vision": result,
            "signature": signature,
            "loops": 0,
            "tool_valid": 1,
            "tool_calls": 1,
            "trace": [
                {
                    "stage": "OBSERVE",
                    "signature": signature,
                    "model": result.model_version,
                    "wafer_count": len(result.results),
                    "detected_at": case.detected_at_tool,
                }
            ],
        }

    def hypothesise(state: AgentState) -> AgentState:
        hs = candidate_hypotheses(state["case"], state["signature"], data)
        return {
            "hypotheses": hs,
            "initial_first": hs[0].chamber_id,
            "trace": [
                *state["trace"],
                {
                    "stage": "HYPOTHESISE",
                    "candidates": [
                        {"chamber": h.chamber_id, "step": h.step_seq, "prior": h.prior}
                        for h in hs
                    ],
                },
            ],
        }

    def verify(state: AgentState) -> AgentState:
        case = state["case"]
        hs = state["hypotheses"].copy()
        todo = [i for i, h in enumerate(hs) if h.status == "UNTESTED"][:6]

        def check(i: int) -> tuple[int, Hypothesis, str | None]:
            h = hs[i]
            try:
                request = CohortInput(
                    chamber_id=h.chamber_id,
                    center_ts=h.center_ts,
                    lot_id=case.lot_id,
                    step_seq=h.step_seq,
                    signature=state["signature"],
                    sensors=SENSORS[h.module],
                    cutoff_ts=corrected_detection(case, data.offsets).to_pydatetime(),
                )
                return i, update_hypothesis(h, data.cohort(request)), None
            except (ValueError, KeyError, OSError, RuntimeError) as error:
                return (
                    i,
                    h.model_copy(update={"status": "INCONCLUSIVE", "score": -100.0}),
                    str(error),
                )

        errors: list[str] = []
        with ThreadPoolExecutor(max_workers=4) as executor:
            for i, updated, error in executor.map(check, todo):
                hs[i] = updated
                if error:
                    errors.append(error)
        return {
            "hypotheses": hs,
            "loops": state["loops"] + 1,
            "tool_calls": state["tool_calls"] + len(todo),
            "tool_valid": state["tool_valid"] + len(todo) - len(errors),
            "trace": [
                *state["trace"],
                {
                    "stage": "VERIFY",
                    "round": state["loops"] + 1,
                    "evidence": [evidence_description(hs[i]) for i in todo],
                    "errors": errors,
                    "injection_alerts": [
                        alert
                        for i in todo
                        if (evidence := hs[i].evidence) is not None
                        for alert in evidence.injection_alerts
                    ],
                },
            ],
        }

    def reevaluate(state: AgentState) -> AgentState:
        hs = state["hypotheses"]
        if verifier is not None and not any(h.status == "UNTESTED" for h in hs):
            hs = verifier(state["case"], state["vision"], hs)
        if ranker is not None and not any(h.status == "UNTESTED" for h in hs):
            scored = ranker(state["case"], state["vision"], hs)
            scores = {(h.chamber_id, h.step_seq): h.score for h in scored}
            if (
                len(scored) != len(hs)
                or set(scores) != {(h.chamber_id, h.step_seq) for h in hs}
                or not all(math.isfinite(value) for value in scores.values())
            ):
                raise ValueError("Ranker returned invalid candidate scores")
            hs = [
                h.model_copy(update={"score": scores[(h.chamber_id, h.step_seq)]})
                for h in hs
            ]
        ranked = ordered(hs)
        return {
            "hypotheses": hs,
            "trace": [
                *state["trace"],
                {
                    "stage": "RE-EVALUATE",
                    "round": state["loops"],
                    "ranking": list(dict.fromkeys(h.chamber_id for h in ranked)),
                    "physical_verification": [
                        evidence_description(h)
                        for h in ranked
                        if h.evidence is not None
                        and h.evidence.physical_evidence is not None
                    ],
                    "refuted": [
                        h.chamber_id for h in ranked if h.status == "FALSIFIED"
                    ],
                },
            ],
        }

    def next_stage(state: AgentState) -> str:
        if state["loops"] < 4 and any(
            h.status == "UNTESTED" for h in state["hypotheses"]
        ):
            return "VERIFY"
        return "DRAFT"

    def draft(state: AgentState) -> AgentState:
        ranked = ordered(state["hypotheses"])
        first = ranked[0]
        # Query based on actually measured largest anomaly, known signature, and module.
        evidence = first.evidence
        signals = (
            []
            if evidence is None
            else sorted(
                evidence.sensor_drift,
                key=lambda k: (
                    -max(
                        abs(evidence.sensor_drift[k].mean_z),
                        evidence.sensor_drift[k].rolling15_std_z,
                    )
                ),
            )
        )
        rag = retrieve_fab_sop_and_8d_rag(
            index,
            RagInput(
                query=f"{state['signature']} {first.module} {' '.join(signals[:2])} chamber cohort yield and fault inspection containment",
                module=first.module,
                signature=state["signature"],
                k=20 if ranker is not None else 4,
            ),
        )
        hits = (
            [hit for hit in rag.hits if hit.actions][:4]
            if ranker is not None
            else rag.hits
        )
        citations = [
            Citation(section_id=hit.doc_id, quote=hit.text, action=action)
            for hit in hits
            for action in hit.actions
        ]
        if ranker is not None and not citations:
            clause = index.by_id.get(f"TRIAGE-{first.module}-REVIEW")
            if clause is not None:
                citations = [
                    Citation(
                        section_id=clause.section_id,
                        quote=clause.text,
                        action="REVIEW_DATA_QUALITY",
                    )
                ]
        dossier = draft_8d_containment_dossier(
            DossierInput(
                case_id=state["case"].case_id,
                lot_id=state["case"].lot_id,
                signature=state["signature"],
                model_version=state["vision"].model_version,
                detected_at_tool=state["case"].detected_at_tool,
                ranked_hypotheses=ranked,
                citations=citations,
                loops=state["loops"],
            ),
            index,
        )
        return {
            "dossier": dossier,
            "tool_calls": state["tool_calls"] + 2,
            "tool_valid": state["tool_valid"] + 2,
            "trace": [
                *state["trace"],
                {
                    "stage": "RETRIEVE",
                    "ids": list(dict.fromkeys(c.section_id for c in citations)),
                },
                {
                    "stage": "DRAFT",
                    "status": dossier.status,
                    "gates": dossier.gates,
                    "root": dossier.root_cause_chamber,
                },
            ],
        }

    graph = StateGraph(AgentState)
    graph.add_node("OBSERVE", observe)
    graph.add_node("HYPOTHESISE", hypothesise)
    graph.add_node("VERIFY", verify)
    graph.add_node("RE-EVALUATE", reevaluate)
    graph.add_node("DRAFT", draft)
    graph.add_edge(START, "OBSERVE")
    graph.add_edge("OBSERVE", "HYPOTHESISE")
    graph.add_edge("HYPOTHESISE", "VERIFY")
    graph.add_edge("VERIFY", "RE-EVALUATE")
    graph.add_conditional_edges(
        "RE-EVALUATE", next_stage, {"VERIFY": "VERIFY", "DRAFT": "DRAFT"}
    )
    graph.add_edge("DRAFT", END)
    return graph.compile()
