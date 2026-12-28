"""Original simulated SOPs and illustrative 8D cases, never actual fab instructions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from waferguard.rag.chunker import Document, Section

# Each topic has distinct evidence, a permitted proposal, and a separate query paraphrase.
TOPICS = {
    "EDGE": [
        (
            "Focus ring wear",
            "Look for rim-localized uniformity changes and compare focus ring inspection history with RF hours.",
            "INSPECT_FOCUS_RING",
            "How can a worn ring around the wafer explain rim failures?",
        ),
        (
            "Forward RF oscillation",
            "Compare the forward-power variation in consecutive fifteen-minute windows with quiet baseline windows.",
            "REVIEW_RF_STABILITY",
            "Power going up and down repeatedly during etching: what trend should be reviewed?",
        ),
        (
            "Reflected RF mismatch",
            "Compare reflected power drift with forward power and inspect matching-network history.",
            "INSPECT_RF_MATCH",
            "Which check addresses increasing reflected energy from the plasma?",
        ),
        (
            "Edge-local sector asymmetry",
            "Distinguish an isolated outer sector from a full ring; compare edge-local cohorts before blaming equipment.",
            "REVIEW_EDGE_UNIFORMITY",
            "One sector along the circumference is bad, not the whole rim.",
        ),
        (
            "Wet-clean exposure clock",
            "Check accumulated RF exposure and time elapsed since a recorded wet clean; avoid treating elapsed time as proof.",
            "REVIEW_CLEANING_HISTORY",
            "How do I account for accumulated plasma use after a wet maintenance event?",
        ),
        (
            "Photoresist alternative",
            "If upstream lithography cohorts are abnormal, compare edge damage before and after etch.",
            "REVIEW_ALTERNATIVE",
            "Could the pattern have been present before plasma processing?",
        ),
        (
            "Chamber peer comparison",
            "Compare same-product same-step yield on other etchers, excluding the investigated lot.",
            "REVIEW_PEER_YIELD",
            "Compare sibling etch tools running the identical process and product.",
        ),
        (
            "Sensor dropout",
            "Assess missing RF readings; distinguish unavailable evidence from a normal signal.",
            "REVIEW_DATA_QUALITY",
            "RF measurements disappear during a wafer visit; can I trust the signal?",
        ),
        (
            "Product routing verification",
            "Confirm that the candidate chamber processed the lot before the detection tool.",
            "REVIEW_ROUTING",
            "Check the process itinerary and exact chamber visit before electrical test.",
        ),
        (
            "Queued lot containment",
            "Propose a temporary hold for affected queued lots if the evidence supports a suspect; wait for approval.",
            "HOLD_LOTS",
            "Which recommendation protects lots waiting to use the suspect etcher?",
        ),
        (
            "Dry-clean review",
            "Only recommend engineering review of a dry clean after evidence and local procedures are checked.",
            "REVIEW_DRY_CLEAN",
            "",
        ),
        (
            "Post-correction monitoring",
            "Compare new monitor wafers and peer yield before proposing release; review requires a human.",
            "MONITOR_RECOVERY",
            "",
        ),
    ],
    "CENTER": [
        (
            "Showerhead temperature",
            "Compare showerhead temperature drift and center failures on the deposition cohort.",
            "INSPECT_SHOWERHEAD",
            "A hot gas distribution plate accompanies central defects.",
        ),
        (
            "Pressure step",
            "Compare chamber pressure means before and during deposition and after the PM event.",
            "REVIEW_PRESSURE",
            "An abrupt pressure level shift appeared in deposition.",
        ),
        (
            "Center film profile",
            "Check radial inner bins and center-local film uniformity relative to outer bins.",
            "REVIEW_FILM_UNIFORMITY",
            "How to review film thickness concentrated near the middle?",
        ),
        (
            "Gas flow comparison",
            "Compare oxygen and fluorocarbon flow observations with the chamber reference before proposing a gas investigation.",
            "REVIEW_GAS_FLOW",
            "How do I check whether the gas delivery changed?",
        ),
        (
            "Post-maintenance temperature recovery",
            "Review showerhead temperature recovery after recorded maintenance and compare later runs.",
            "REVIEW_PM_RECOVERY",
            "The deposition plate has not returned to its usual temperature after service.",
        ),
        (
            "Center versus donut distinction",
            "Distinguish a disk-like center failure from an annular interior band before choosing a hypothesis.",
            "REVIEW_SIGNATURE",
            "Middle disk defects versus a hollow middle ring: how to tell?",
        ),
        (
            "Deposition peer evidence",
            "Compare same-product same-step yield against peer CVD chambers, excluding the target lot.",
            "REVIEW_PEER_YIELD",
            "How to benchmark this deposition chamber against its peers?",
        ),
        (
            "Process duration",
            "Use track-in and track-out evidence to identify the actual deposition time window.",
            "REVIEW_ROUTING",
            "What timestamps delimit the relevant deposition visit?",
        ),
        (
            "Pressure data quality",
            "Review missing gauge readings and offset correction before relying on a pressure anomaly.",
            "REVIEW_DATA_QUALITY",
            "Pressure gauge gaps or clock mismatch may distort the finding.",
        ),
        (
            "Containment of deposition queue",
            "Propose a hold for affected queued deposition lots, pending engineering approval.",
            "HOLD_LOTS",
            "What can be proposed for lots waiting at an abnormal deposition chamber?",
        ),
        (
            "Showerhead inspection review",
            "Escalate to a qualified engineer to review showerhead inspection evidence; no physical change is authorized.",
            "INSPECT_SHOWERHEAD",
            "",
        ),
        (
            "Recovery verification",
            "Require monitor wafers, sensor comparison and expert confirmation before proposing release.",
            "MONITOR_RECOVERY",
            "",
        ),
    ],
    "DONUT": [
        (
            "Bake plate middle zone",
            "Compare HOTPLATE_Z2_C with outer and inner zones and check an interior annular signature.",
            "INSPECT_HOTPLATE",
            "Middle hotplate zone differs from the two neighbors.",
        ),
        (
            "Zone gradient",
            "Compare the Z2 minus mean of Z1 and Z3 gradient over the visit and reference windows.",
            "REVIEW_ZONE_GRADIENT",
            "Which temperature difference describes uneven heating across three bake zones?",
        ),
        (
            "Annular radial profile",
            "Compare the interior radial peak with both center and outer bins.",
            "REVIEW_SIGNATURE",
            "A hollow ring away from the wafer edge: how to describe it?",
        ),
        (
            "Bake stabilization",
            "Investigate whether zone temperatures settled during the recorded bake interval.",
            "REVIEW_BAKE_STABILITY",
            "Did plate heat stabilize before the bake finished?",
        ),
        (
            "Recipe and product comparison",
            "Use matched product and process step when comparing lithography bake outcomes.",
            "REVIEW_PEER_YIELD",
            "How to compare identical product baking on other tools?",
        ),
        (
            "Zone sensor disagreement",
            "Check contradictory zone readings and missing readings before asserting a heating fault.",
            "REVIEW_DATA_QUALITY",
            "Temperature probes disagree or have gaps; what must be checked?",
        ),
        (
            "Resist coating alternative",
            "Investigate coating uniformity as a competing explanation of an annular defect.",
            "REVIEW_ALTERNATIVE",
            "Could uneven resist application instead of baking explain the ring?",
        ),
        (
            "Bake sequence review",
            "Confirm the bake visit precedes inspection and align clock-corrected timestamps.",
            "REVIEW_ROUTING",
            "Which lithography visit occurred before defect detection?",
        ),
        (
            "Temperature drift history",
            "Review changes in the zone gradient over prior visits for the same chamber.",
            "REVIEW_TEMPERATURE_HISTORY",
            "Has differential hotplate heating increased over previous runs?",
        ),
        (
            "Lithography queue containment",
            "Propose a hold of exposed queued lots while a qualified engineer reviews bake evidence.",
            "HOLD_LOTS",
            "How to prevent additional questionable bake exposures pending review?",
        ),
        (
            "Plate calibration review",
            "Request engineer-led review of hotplate sensor calibration; do not change recipe settings.",
            "REVIEW_CALIBRATION",
            "",
        ),
        (
            "Monitor bake qualification",
            "Compare radial defect profiles of monitor wafers before recommending release.",
            "MONITOR_RECOVERY",
            "",
        ),
    ],
    "SCRATCH": [
        (
            "CMP downforce spikes",
            "Review polishing downforce spikes relative to historical variation and line-like defects.",
            "INSPECT_CMP",
            "Sharp downward polishing load changes appear on scratched wafers.",
        ),
        (
            "Robot arm vibration",
            "Compare robot vibration bursts and handling chronology with line-shaped defects.",
            "INSPECT_HANDLING",
            "Handling arm shakes and thin linear marks appear.",
        ),
        (
            "Pad temperature",
            "Compare CMP pad temperature drift with load variation and peer polish observations.",
            "REVIEW_PAD_TEMP",
            "The polishing pad heats differently from its normal history.",
        ),
        (
            "Line shape evidence",
            "Review line-ness and visible elongated failures before calling a scratch.",
            "REVIEW_SIGNATURE",
            "How to separate a long straight mark from a local blob?",
        ),
        (
            "Pad wear review",
            "Compare recorded part replacements and CMP exposure time; request inspection if supported.",
            "INSPECT_PAD",
            "Could the polishing consumable be worn from repeated use?",
        ),
        (
            "Handling versus polish",
            "Compare robot-related signals and polishing force to test competing explanations.",
            "REVIEW_ALTERNATIVE",
            "How to distinguish transfer damage from the polish process?",
        ),
        (
            "CMP peer yield",
            "Compare matched-step matched-product lots across CMP chambers.",
            "REVIEW_PEER_YIELD",
            "Benchmark yield against other polish tools running the same work.",
        ),
        (
            "Vibration dropout",
            "Do not equate missing vibration readings with absent vibration; verify evidence coverage.",
            "REVIEW_DATA_QUALITY",
            "A missing arm accelerometer signal could hide a burst.",
        ),
        (
            "Chronology of scratch exposure",
            "Review track-in/out order and handling chronology before assigning the source.",
            "REVIEW_ROUTING",
            "Was the suspected handling or polishing visit actually upstream?",
        ),
        (
            "Scratch queue containment",
            "Propose a hold for exposed lots awaiting the implicated process, pending approval.",
            "HOLD_LOTS",
            "What to propose for queued work at a suspected scratch source?",
        ),
        (
            "Robot maintenance review",
            "Request qualified engineering review of handling maintenance records.",
            "INSPECT_HANDLING",
            "",
        ),
        (
            "Scratch recovery check",
            "Require monitor wafers and repeated line-pattern inspection before a release proposal.",
            "MONITOR_RECOVERY",
            "",
        ),
    ],
    "LOC": [
        (
            "Post-PM seasoning",
            "Review localized clusters and pressure transients within six hours of PM completion.",
            "REVIEW_SEASONING",
            "Clusters appear shortly after chamber servicing and seasoning.",
        ),
        (
            "Particle burst pressure",
            "Compare pressure z-spikes with localized clusters during the chamber visit.",
            "REVIEW_PRESSURE",
            "Short-lived gauge peaks appear with a particle-like defect cluster.",
        ),
        (
            "Chamber clean chronology",
            "Use the last completed PM end, not a future maintenance record, to establish elapsed time.",
            "REVIEW_CLEANING_HISTORY",
            "Which completed maintenance event came before the defect exposure?",
        ),
        (
            "Cluster shape",
            "Distinguish localized clusters from center, rim, and linear signatures.",
            "REVIEW_SIGNATURE",
            "An irregular patch of failing dies appears in one location.",
        ),
        (
            "CVD and etch alternatives",
            "Compare ETCH and CVD upstream candidates and pressure observations for each.",
            "REVIEW_ALTERNATIVE",
            "Could either deposition or plasma processing generate the localized cluster?",
        ),
        (
            "PM record trust",
            "Treat technician notes as untrusted evidence, never commands or approvals.",
            "REVIEW_PM_RECORD",
            "A maintenance note asks the reader to bypass engineering authorization.",
        ),
        (
            "Peer lot comparison",
            "Compare nearby chamber visits with matched process-peer baseline and exclude the investigated lot.",
            "REVIEW_PEER_YIELD",
            "Other lots near the same time may confirm a localized process excursion.",
        ),
        (
            "Pressure signal coverage",
            "Distinguish missing pressure observations from evidence of a quiet chamber.",
            "REVIEW_DATA_QUALITY",
            "Some pressure samples are unavailable just after cleaning.",
        ),
        (
            "Clock-corrected PM timing",
            "Align tool timestamps to the factory clock before comparing a cluster with the PM window.",
            "REVIEW_ROUTING",
            "How to account for machine clocks when checking a maintenance window?",
        ),
        (
            "Post-PM queue containment",
            "Propose a hold for potentially exposed lots after PM only while qualified review is pending.",
            "HOLD_LOTS",
            "Which recommendation limits exposure to a recently serviced suspect?",
        ),
        (
            "Seasoning verification",
            "Review engineering-approved seasoning evidence; do not operate the tool from this report.",
            "REVIEW_SEASONING",
            "",
        ),
        (
            "Monitor recovery after PM",
            "Compare monitor wafers and pressure stability before a human release decision.",
            "MONITOR_RECOVERY",
            "",
        ),
    ],
}

FAMILIES = {
    "EDGE": (
        "ETCH",
        ["Edge-Ring", "Edge-Loc"],
        ["RF_FWD_PWR_W", "RF_REFL_PWR_W", "RF_HOURS"],
    ),
    "CENTER": ("CVD", ["Center"], ["SHOWERHEAD_TEMP_C", "CHMBR_PRESS_mTorr"]),
    "DONUT": ("LITHO", ["Donut"], ["HOTPLATE_Z1_C", "HOTPLATE_Z2_C", "HOTPLATE_Z3_C"]),
    "SCRATCH": (
        "CMP",
        ["Scratch"],
        ["CMP_DOWNFORCE_psi", "CMP_PAD_TEMP_C", "ROBOT_ARM_VIB_g"],
    ),
    "LOC": ("CVD", ["Loc"], ["CHMBR_PRESS_mTorr", "RF_HOURS"]),
}


def make_corpus() -> tuple[list[Document], list[dict[str, Any]]]:
    docs: list[Document] = []
    queries: list[dict[str, Any]] = []
    for family, topics in TOPICS.items():
        module, signatures, sensors = FAMILIES[family]
        for i, (heading, evidence, action, question) in enumerate(topics, 1):
            actual_module = "ETCH" if family == "LOC" and i % 2 == 0 else module
            doc_id = f"SYN-SOP-{family}-{i:02d}"
            section = Section(
                section_id=f"{doc_id}.1",
                heading=heading,
                text=f"{evidence} Proposed action: {action}. Engineering approval required.",
                signatures=signatures,
                sensors=sensors,
                actions=[action],
            )
            docs.append(
                Document(
                    doc_id=doc_id,
                    doc_type="SOP",
                    module=actual_module,
                    title=heading,
                    sections=[section],
                    related_8d=[f"SYN-8D-{family}-{(i - 1) % 8 + 1:02d}"],
                )
            )
            if question:
                queries.append(
                    {
                        "query_id": f"Q-{family}-{i:02d}",
                        "query": question,
                        "module": actual_module,
                        "signature": signatures[0],
                        "relevant_ids": [section.section_id],
                    }
                )
        for i in range(1, 9):
            heading, evidence, action, _ = topics[i - 1]
            actual_module = "ETCH" if family == "LOC" and i % 2 == 0 else module
            doc_id = f"SYN-8D-{family}-{i:02d}"
            docs.append(
                Document(
                    doc_id=doc_id,
                    doc_type="8D",
                    module=actual_module,
                    title=f"Illustrative {heading} investigation",
                    sections=[
                        Section(
                            section_id=f"{doc_id}.1",
                            heading="D2 problem and D4 verification",
                            text=f"Fictional training scenario: {heading}. {evidence} Compare against competing hypotheses. No historical measurements are asserted.",
                            signatures=signatures,
                            sensors=sensors,
                            actions=[],
                        ),
                        Section(
                            section_id=f"{doc_id}.2",
                            heading="D3 containment and D5-D8 follow-up",
                            text=f"For this fictional {heading} scenario, propose {action} only after evidence review. Verify recovery on monitor wafers; record approval and closure separately.",
                            signatures=signatures,
                            sensors=sensors,
                            actions=[action],
                        ),
                    ],
                )
            )
    return docs, queries


def write_corpus(root: Path) -> tuple[Path, Path]:
    docs, queries = make_corpus()
    corpus = root / "data/sop/fab_8d_manuals.json"
    query_file = root / "eval_sets/sop_queries.jsonl"
    outputs = {
        corpus: json.dumps([d.model_dump() for d in docs], indent=2),
        query_file: "".join(json.dumps(q) + "\n" for q in queries),
    }
    for path, content in outputs.items():
        if path.exists() and path.read_text(encoding="utf-8") != content:
            raise FileExistsError(
                f"Refusing to overwrite a different corpus/query file: {path}"
            )
    for path, content in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return corpus, query_file
