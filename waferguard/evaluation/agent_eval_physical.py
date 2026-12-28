"""Evaluate a frozen ranker with original numerical and approval gates."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from waferguard.agent.cohort import FabData
from waferguard.agent.graph import build_graph
from waferguard.agent.physical_ranker import PhysicalRanker
from waferguard.agent.state import PRIORS, SENSORS
from waferguard.agent.vision import VisionService
from waferguard.evaluation.agent_eval import (
    choose_traces,
    extra_traces,
    rag_evaluation,
    read_cases,
    run_one,
    score_predictions,
    write_json,
)
from waferguard.rag.chunker import Chunk, chunk_documents, read_corpus
from waferguard.rag.corpus import write_corpus
from waferguard.rag.index import HybridIndex, MiniLMEncoder


def add_triage_clauses(index: HybridIndex, out: Path) -> None:
    clauses = [
        Chunk(
            section_id=f"TRIAGE-{module}-REVIEW",
            heading="Non-causal evidence review",
            text=(
                f"Synthetic {module} training procedure. When no compatible "
                "mechanism-specific procedure supports a diagnosis, propose "
                "REVIEW_DATA_QUALITY only: inspect routing, clock alignment "
                "and sensor completeness with an engineer. This does not identify "
                "a cause and does not authorize any equipment change."
            ),
            signatures=[*PRIORS, "Unknown", "none"],
            sensors=SENSORS[module],
            actions=["REVIEW_DATA_QUALITY"],
            doc_id=f"TRIAGE-{module}",
            doc_type="SOP",
            module=module,
            title="Synthetic evidence review",
        )
        for module in SENSORS
    ]
    write_json(out / "triage_supplement.json", [c.model_dump() for c in clauses])
    # Explicit exact-ID lookup fallback only; the original 50-query index is unchanged.
    for clause in clauses:
        if clause.section_id in index.by_id:
            raise ValueError("Unexpected duplicate fallback clause")
        index.by_id[clause.section_id] = clause


def main() -> None:
    root = Path(".")
    base = root / "data/processed"
    out = root / "artifacts/week3_physical"
    out.mkdir(parents=True, exist_ok=True)
    model_path = root / "artifacts/week3_signal_diagnostic/candidate_ranker.joblib"
    cases = read_cases(root / "data/evaluation/investigations.jsonl")
    forbidden = {c.lot_id for c in cases}
    dev = root / "artifacts/week3_ranker_development"
    for split in ("train", "val"):
        lots = pd.read_parquet(
            root / "artifacts/week3_ranker_v3/train_features.parquet"
            if split == "train"
            else dev / "val_features.parquet",
            columns=["lot_id"],
        )
        if set(lots["lot_id"].astype(str)) & forbidden:
            raise ValueError("Ranking development overlaps evaluation lots")
    corpus, queries = write_corpus(root)
    index = HybridIndex(
        chunk_documents(read_corpus(corpus)), MiniLMEncoder(), out / "rag"
    )
    rag = rag_evaluation(index, queries)
    write_json(out / "rag_metrics.json", rag)
    add_triage_clauses(index, out)
    fab = FabData(base)
    ranker = PhysicalRanker(fab, model_path, root / "configs/sensor_map.yaml")
    vision = VisionService(base, root / "artifacts/models/v014")
    graph = build_graph(vision, fab, index, ranker=ranker, verifier=ranker.verify)
    rows = []
    target = out / "predictions.jsonl"
    with target.open("w", encoding="utf-8") as handle:
        for i, case in enumerate(cases, 1):
            row = run_one(graph, case)
            rows.append(row)
            handle.write(json.dumps(row, allow_nan=False) + "\n")
            handle.flush()
            dossier = row.get("dossier", {})
            print(
                f"{i}/60 {case.case_id}: "
                f"{dossier.get('root_cause_chamber') or 'unresolved'}",
                flush=True,
            )
    # Original evaluation answers only after predictions are persisted.
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    answers = pd.read_parquet(base / "fab_eval/answers.parquet")
    scored = score_predictions(rows, answers, out / "approval_probe.sqlite")
    scored["prediction_sha256"] = digest
    scored["ranker_sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
    truth = answers.set_index("case_id")
    first_hits = 0
    raw_top3 = 0
    unresolved = 0
    for row in rows:
        dossier = row.get("dossier", {})
        expected = str(truth.loc[row["case_id"], "root_cause_chamber"])
        raw = sorted(
            dossier.get("ranked_hypotheses", []),
            key=lambda h: (-h["score"], h["step_seq"], h["chamber_id"]),
        )
        raw_ids = list(dict.fromkeys(h["chamber_id"] for h in raw))
        first_hits += bool(raw_ids and raw_ids[0] == expected)
        raw_top3 += expected in raw_ids[:3]
        unresolved += not bool(dossier.get("root_cause_chamber"))
    scored["ranking_only"] = {
        "top1": first_hits / len(rows),
        "top3": raw_top3 / len(rows),
        "unresolved_dossiers": unresolved,
    }
    traces = extra_traces(root, graph, fab, cases, choose_traces(rows, scored))
    write_json(out / "metrics.json", scored)
    write_json(out / "traces.json", traces)
    lines = [
        "# Week 3 — Physical signal integration",
        "",
        "Physical HGB was selected by grouped development-training CV, without the 60 evaluation answers.",
        "The original model and prior reports are unchanged. This is a follow-up on previously evaluated cases, not a new independent test.",
        "Original numerical checks retained; a separate physical mechanism check requires adequate telemetry and corroborating other-lot outcomes. Absence cannot exclude an erased fault. A high rank is not a confirmed cause. Human approval remains mandatory.",
        "Supplemental synthetic review-only clauses are direct lookup fallbacks, not mechanism-specific evidence.",
        "",
        f"Original 50-query Recall@3: {rag['recall_at_3']:.2%}",
        "",
        "## Ranking only (before evidence restrictions)",
        "",
    ]
    lines.extend(f"- {key}: {value}" for key, value in scored["ranking_only"].items())
    lines.extend(["", "## Official agent metrics", ""])
    lines.extend(f"- {key}: {value}" for key, value in scored["metrics"].items())
    lines.extend(["", "## Official gates", ""])
    lines.extend(
        f"- {key}: {'PASS' if value else 'FAIL'}"
        for key, value in scored["gates"].items()
    )
    lines.extend(["", "## Failed cases", ""])
    lines.extend(
        f"- {row['case_id']}: {row['reason']}"
        for row in scored["cases"]
        if not row["top1"] or not row["falsified"] or not row["citations_ok"]
    )
    (root / "reports/agent_eval_physical.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\nWEEK 3 - PHYSICAL AGENT EVALUATION")
    print(
        json.dumps(
            {
                "ranking_only": scored["ranking_only"],
                "metrics": scored["metrics"],
                "gates": scored["gates"],
                "rag_recall_at_3": rag["recall_at_3"],
            },
            indent=2,
        )
    )
    print("All measured agent gates passed:", all(scored["gates"].values()))
    print("Report: reports/agent_eval_physical.md")


if __name__ == "__main__":
    main()
