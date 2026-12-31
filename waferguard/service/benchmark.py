"""Run the real service benchmark and retain measured results, never fake gates."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from time import perf_counter
from typing import Any

import httpx
import numpy as np
import psutil

from waferguard.agent.state import (
    Case,
    CohortInput,
    EightDDossier,
    VisionInput,
    VisionOutput,
)
from waferguard.service.api import Backend, create_app, real_backend
from waferguard.service.runtime import FabRuntime
from waferguard.service.safety import AuditLog, CircuitBreaker


def stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"p50": None, "p95": None, "max": None}
    return {
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "max": max(values),
    }


async def one(client: httpx.AsyncClient, case: Case) -> dict[str, Any]:
    began = perf_counter()
    response = await client.post("/excursion", json=case.model_dump(mode="json"))
    response.raise_for_status()
    payload: dict[str, Any] = response.json()
    job_id = payload["job_id"]
    while payload["status"] not in {"REVIEW", "ERROR", "TIMEOUT"}:
        if perf_counter() - began > 360:
            raise TimeoutError(f"API load test deadline exceeded for {case.case_id}")
        await asyncio.sleep(0.15)
        response = await client.get(f"/status/{job_id}")
        response.raise_for_status()
        payload = response.json()
    payload["client_seconds"] = perf_counter() - began
    return payload


async def concurrent(
    client: httpx.AsyncClient, cases: list[Case]
) -> list[dict[str, Any]]:
    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(one(client, case)) for case in cases]
    return [task.result() for task in tasks]


def failure_drill(
    runtime: FabRuntime, case: Case, result: dict[str, Any]
) -> dict[str, Any]:
    dossier = EightDDossier.model_validate(result["dossier"])
    vision = VisionOutput.model_validate(result["vision"])
    hypotheses = dossier.ranked_hypotheses
    now = [0.0]
    breaker = CircuitBreaker(clock=lambda: now[0])
    fail = [True]
    calls = [0]

    def dependency() -> Any:
        calls[0] += 1
        if fail[0]:
            raise RuntimeError("Injected ranker dependency outage")
        return runtime.rank_primary(case, vision, hypotheses)

    wrapped = breaker.protect(dependency, lambda: hypotheses)
    fallback_ok = True
    for _ in range(3):
        returned = wrapped()
        fallback_ok &= returned == hypotheses
    opened = breaker.snapshot()["state"] == "OPEN"
    fallback_ok &= wrapped() == hypotheses and calls[0] == 3
    fail[0] = False
    now[0] = 31.0
    recovered = wrapped()
    original_ids = {(h.chamber_id, h.step_seq) for h in hypotheses}
    valid = (
        len(recovered) == len(hypotheses)
        and {(h.chamber_id, h.step_seq) for h in recovered} == original_ids
        and all(math.isfinite(h.score) for h in recovered)
    )
    return {
        "opened_after_three_failures": opened,
        "fallback_valid": fallback_ok,
        "recovery": breaker.snapshot()["state"] == "CLOSED" and valid,
        "scope": "Injected ranking dependency failure; current graph has no external LLM.",
    }


def tamper_drill(path: Path) -> bool:
    audit = AuditLog(path, b"test-only-key".ljust(32, b"!"))
    audit.append("DEMO_TAMPER_FIXTURE", "fixture", {"value": 1})
    if not audit.verify_chain():
        return False
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DROP TRIGGER audit_no_update")
        db.execute("UPDATE audit SET payload='tampered' WHERE seq=1")
    return not audit.verify_chain()


async def evaluate(
    root: Path, all_cases: bool, factory: Callable[[Path, Path], Backend] = real_backend
) -> dict[str, Any]:
    import os

    import pandas as pd

    from waferguard.agent.cohort import timestamp
    from waferguard.agent.state import SENSORS

    cases = [
        Case.model_validate_json(line)
        for line in (root / "data/evaluation/investigations.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    if len(cases) != 60 or len({case.case_id for case in cases}) != 60:
        raise ValueError("Expected the original 60 distinct case inputs")
    stamp = str(int(perf_counter() * 1_000_000))
    out = root / "artifacts/week4" / f"benchmark-{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    previous = os.environ.get("WAFERGUARD_RUNTIME")
    os.environ["WAFERGUARD_RUNTIME"] = str(out)
    app = create_app(
        root, factory=factory, engineer_token="benchmark-local-only-no-user-action"
    )
    try:
        async with app.router.lifespan_context(app):
            runtime: FabRuntime = app.state.manager.backend
            process = psutil.Process()
            rss_initial = process.memory_info().rss
            peak_rss = rss_initial

            def memory() -> None:
                nonlocal peak_rss
                peak_rss = max(peak_rss, process.memory_info().rss)

            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                # A serial comparison on the SAME 20 cases. Not used for model selection.
                started = perf_counter()
                serial = []
                for case in cases[:20]:
                    serial.append(await one(client, case))
                    memory()
                serial_seconds = perf_counter() - started
                started = perf_counter()
                parallel = await concurrent(client, cases[:20])
                concurrent_seconds = perf_counter() - started
                memory()
                rows = list(parallel)
                if all_cases:
                    for offset in range(20, len(cases), 20):
                        rows.extend(
                            await concurrent(client, cases[offset : offset + 20])
                        )
                        memory()
                complete = [r for r in parallel if r["status"] == "REVIEW"]
                latency = stats([float(r["client_seconds"]) for r in parallel])
                perf = {
                    "requests": 20,
                    "completed": len(complete),
                    "serial_seconds": serial_seconds,
                    "concurrent_seconds": concurrent_seconds,
                    "speedup": serial_seconds / concurrent_seconds,
                    "client_latency_seconds": latency,
                    "scope": "Real ASGI requests in process without network transport",
                }
                if not complete:
                    raise RuntimeError("No successful dossier in load test")
                selected = complete[0]
                selected_case = Case.model_validate(selected["case"])
                selected_result = selected["result"]
                vision_times: list[float] = []
                vision_gradcam_times: list[float] = []
                cohort_times = []
                dossier = EightDDossier.model_validate(selected_result["dossier"])
                h = next(h for h in dossier.ranked_hypotheses if h.evidence is not None)
                request = CohortInput(
                    chamber_id=h.chamber_id,
                    center_ts=h.center_ts,
                    lot_id=selected_case.lot_id,
                    step_seq=h.step_seq,
                    signature=dossier.signature,
                    sensors=SENSORS[h.module],
                    cutoff_ts=(
                        timestamp(selected_case.detected_ts)
                        - pd.Timedelta(
                            seconds=runtime.fab.offsets[selected_case.detected_at_tool]
                        )
                    ).to_pydatetime(),
                )
                for _ in range(20):
                    for return_gradcam, measurements in (
                        (False, vision_times),
                        (True, vision_gradcam_times),
                    ):
                        start = perf_counter()
                        await asyncio.to_thread(
                            runtime.vision.analyze,
                            VisionInput(
                                wafer_ids=selected_case.wafer_ids,
                                return_gradcam=return_gradcam,
                            ),
                        )
                        measurements.append(
                            1000
                            * (perf_counter() - start)
                            / len(selected_case.wafer_ids)
                        )
                    start = perf_counter()
                    await asyncio.to_thread(runtime.fab.cohort, request)
                    cohort_times.append(1000 * (perf_counter() - start))
                    memory()
                preview = await client.get(
                    f"/wafer/{selected['job_id']}/{selected_case.wafer_ids[0]}"
                )
                preview.raise_for_status()
                image = preview.json()
                if len(image["pixels"]) != 64 or len(image["block2"]) != 64:
                    raise RuntimeError("Invalid preview dimensions")
                probe = await runtime.probe(request)
                deny = await client.post(
                    f"/approve/{selected['job_id']}",
                    json={"engineer": "unauthenticated", "action": "HOLD_LOTS"},
                )
                failure = failure_drill(runtime, selected_case, selected_result)
                tamper = tamper_drill(out / "tamper_fixture.sqlite")
                sample_ids = (
                    runtime.vision.vision.index.index[:256].astype(str).tolist()
                )
                rss_samples = []
                count = 0
                for batch_result in runtime.score_batches(sample_ids):
                    count += len(batch_result.results)
                    rss_samples.append(process.memory_info().rss)
                    memory()
                serialized = []
                for row in rows:
                    result = row.get("result")
                    serialized.append(
                        {
                            "case_id": row["case"]["case_id"],
                            "lot_id": row["case"]["lot_id"],
                            "seconds": row["client_seconds"],
                            **(
                                {
                                    "dossier": result["dossier"],
                                    "trace": result["trace"],
                                    "tool_calls": result["tool_calls"],
                                    "tool_valid": result["tool_valid"],
                                }
                                if result
                                else {
                                    "error": row.get("error"),
                                    "tool_calls": 1,
                                    "tool_valid": 0,
                                    "trace": [],
                                }
                            ),
                        }
                    )
                target = out / "predictions.jsonl"
                target.write_text(
                    "".join(json.dumps(r, allow_nan=False) + "\n" for r in serialized),
                    encoding="utf-8",
                )
                agent_eval = None
                if all_cases:
                    from waferguard.evaluation.agent_eval import score_predictions

                    answers = pd.read_parquet(
                        root / "data/processed/fab_eval/answers.parquet"
                    )
                    agent_eval = score_predictions(
                        serialized, answers, out / "eval_approval.sqlite"
                    )
                audit_ok = app.state.manager.audit.verify_chain()
                audit_records = app.state.manager.audit.records()
                (out / "audit.jsonl").write_text(
                    "".join(json.dumps(r) + "\n" for r in audit_records),
                    encoding="utf-8",
                )
                vstats, cstats = stats(vision_times), stats(cohort_times)
                cam_stats = stats(vision_gradcam_times)
                vp95, vcp95 = vstats["p95"], cam_stats["p95"]
                cp95, lp95 = cstats["p95"], latency["p95"]
                report: dict[str, Any] = {
                    "load": perf,
                    "vision_repeats_per_mode": len(vision_times),
                    "vision_ms_per_requested_wafer": vstats,
                    "vision_with_gradcam_ms_per_requested_wafer": cam_stats,
                    "cohort_ms": cstats,
                    "memory_mb": {
                        "initial": rss_initial / 2**20,
                        "max_observed": peak_rss / 2**20,
                        "streamed_wafers": count,
                        "stream_samples": [x / 2**20 for x in rss_samples],
                    },
                    "parallel_cohort_rag_probe": bool(
                        probe["cohort"] and "hits" in probe["rag"]
                    ),
                    "failure_drill": failure,
                    "unauthenticated_approval_http_status": deny.status_code,
                    "agent_evaluation": agent_eval,
                    "gates": {
                        "20_investigations_completed": len(complete) == 20,
                        "vision_p95_below_30_ms": vp95 is not None and vp95 < 30,
                        "vision_with_gradcam_p95_below_30_ms": vcp95 is not None
                        and vcp95 < 30,
                        "cohort_p95_below_400_ms": cp95 is not None and cp95 < 400,
                        "investigation_p95_below_180_s": lp95 is not None
                        and lp95 < 180,
                        "circuit_opens_fallback_recovers": all(
                            failure[k]
                            for k in (
                                "opened_after_three_failures",
                                "fallback_valid",
                                "recovery",
                            )
                        ),
                        "audit_valid_tamper_detected": audit_ok and tamper,
                        "unauthenticated_approval_blocked": deny.status_code == 401,
                    },
                    "scope": "Synthetic fab, v016, original evidence rules; reused case set, not independent validation.",
                }
                (out / "perf.json").write_text(
                    json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
                )
                # Report contains measurements even when gates fail.
                summary = [
                    "# Week 4 measured performance",
                    "",
                    f"Run artifacts: {out.relative_to(root)}",
                    "",
                    "## Performance",
                    "",
                    f"- 20 serial investigations: {serial_seconds:.2f} s",
                    f"- 20 concurrent investigations: {concurrent_seconds:.2f} s",
                    f"- Speedup: {perf['speedup']:.2f}x",
                    f"- Client latency P50/P95: {latency['p50']:.3f}/{latency['p95']:.3f} s",
                    f"- Vision P95 per requested wafer: {vp95:.3f} ms",
                    f"- Vision with Grad-CAM P95 per requested wafer: {vcp95:.3f} ms",
                    f"- Cohort P95: {cp95:.3f} ms",
                    f"- Parent process RSS initial/peak sampled: {rss_initial / 2**20:.2f}/{peak_rss / 2**20:.2f} MiB",
                    "",
                    "## Gates",
                    "",
                ]
                summary.extend(
                    f"- {k}: {'PASS' if v else 'FAIL'}"
                    for k, v in report["gates"].items()
                )
                summary.extend(
                    [
                        "",
                        "## Limitations",
                        "",
                        "- In-process ASGI load test; excludes external network latency.",
                        "- Native worker timeouts discard late results, but cannot forcibly stop threads.",
                        "- Sampled parent RSS excludes child-process peaks; no flat-RSS claim.",
                        "- Failure injection targets the real ranker adapter, not a deployed external LLM.",
                        "- Model and Week 3 evidence thresholds are unchanged.",
                    ]
                )
                (root / "reports").mkdir(exist_ok=True)
                (root / "reports/perf.md").write_text(
                    "\n".join(summary) + "\n", encoding="utf-8"
                )
                print(
                    json.dumps(
                        {k: v for k, v in report.items() if k != "agent_evaluation"},
                        indent=2,
                    )
                )
                if agent_eval:
                    print("AGENT GATES:", json.dumps(agent_eval["gates"], indent=2))
                print("WEEK4_REPORT:", out / "perf.json")
                return report
    finally:
        if previous is None:
            os.environ.pop("WAFERGUARD_RUNTIME", None)
        else:
            os.environ["WAFERGUARD_RUNTIME"] = previous


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--all", action="store_true", help="also repeat all 60 case regressions"
    )
    args = parser.parse_args()
    asyncio.run(evaluate(Path.cwd(), args.all))


if __name__ == "__main__":
    main()
