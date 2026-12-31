from __future__ import annotations

import argparse
import cProfile
import importlib.util
import json
import pstats
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from waferguard.agent.state import Case, VisionInput, VisionOutput
from waferguard.agent.vision import VisionService
from waferguard.models import gradcam as gradcam_module
from waferguard.models.gradcam import gradcam_autograd_reference
from waferguard.models.network import WaferNetHybrid


def baseline_analyze_from_git(
    revision: str,
) -> Callable[[VisionService, VisionInput], VisionOutput]:
    source = subprocess.check_output(
        ["git", "show", f"{revision}:waferguard/agent/vision.py"],
        text=True,
        encoding="utf-8",
    )
    module_name = f"waferguard.agent._matched_benchmark_{uuid.uuid4().hex}"
    with tempfile.TemporaryDirectory() as temporary_directory:
        source_path = Path(temporary_directory) / "vision_baseline.py"
        source_path.write_text(source, encoding="utf-8")
        spec = importlib.util.spec_from_file_location(module_name, source_path)
        if spec is None or spec.loader is None:
            raise RuntimeError("Could not load baseline vision implementation")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    baseline_class = module.VisionService
    return cast(
        "Callable[[VisionService, VisionInput], VisionOutput]",
        baseline_class.analyze,
    )


def autograd_gradcam(
    model: WaferNetHybrid, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return gradcam_autograd_reference(model, x)


def request_output(
    service: VisionService,
    baseline_call: Callable[[VisionService, VisionInput], VisionOutput],
    case: Case,
    wafer_id: str,
    mode: str,
) -> tuple[VisionOutput, float]:
    request = VisionInput(wafer_ids=[wafer_id], return_gradcam=True)
    started = time.perf_counter()
    if mode == "baseline":
        result = baseline_call(service, request)
    else:
        result = service.analyze(request)
    return result, (time.perf_counter() - started) * 1000


def compare_outputs(baseline: VisionOutput, candidate: VisionOutput) -> dict[str, Any]:
    baseline_by_id = {result.wafer_id: result for result in baseline.results}
    candidate_by_id = {result.wafer_id: result for result in candidate.results}
    if baseline_by_id.keys() != candidate_by_id.keys():
        raise ValueError("Baseline and candidate returned different wafer IDs")
    probability_delta = 0.0
    scalar_delta = 0.0
    class_changes = 0
    novelty_flag_changes = 0
    peak_changes = 0
    for wafer_id, old in baseline_by_id.items():
        new = candidate_by_id[wafer_id]
        old_probs = old.class_probs
        new_probs = new.class_probs
        probability_delta = max(
            probability_delta,
            max(abs(old_probs[name] - new_probs[name]) for name in old_probs),
        )
        class_changes += max(old_probs, key=old_probs.get) != max(
            new_probs, key=new_probs.get
        )
        scalar_delta = max(
            scalar_delta,
            abs(old.novelty.recon_mse - new.novelty.recon_mse),
            abs(old.novelty.mahalanobis - new.novelty.mahalanobis),
            abs(old.novelty.score - new.novelty.score),
            abs(old.novelty.p_value - new.novelty.p_value),
            abs(old.severity_yield_loss_pct - new.severity_yield_loss_pct),
        )
        novelty_flag_changes += old.novelty.is_novel != new.novelty.is_novel
        peak_changes += old.gradcam_peak != new.gradcam_peak
    return {
        "wafers_compared": len(baseline_by_id),
        "max_class_probability_abs_delta": probability_delta,
        "max_novelty_or_severity_abs_delta": scalar_delta,
        "predicted_class_changes": class_changes,
        "novelty_flag_changes": novelty_flag_changes,
        "gradcam_peak_changes": peak_changes,
    }


def latency_summary(values: list[float]) -> dict[str, float]:
    return {
        "count": len(values),
        "mean_ms": float(np.mean(values)),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "max_ms": float(max(values)),
    }


def profile_slowest(
    service: VisionService,
    baseline_call: Callable[[VisionService, VisionInput], VisionOutput],
    cases_by_id: dict[str, Case],
    slowest: list[dict[str, Any]],
) -> dict[str, str]:
    profiles: dict[str, str] = {}
    original_gradcam = gradcam_module.gradcam
    try:
        for item in slowest:
            mode = str(item["mode"])
            if mode == "baseline":
                gradcam_module.gradcam = autograd_gradcam
            else:
                gradcam_module.gradcam = original_gradcam
            profiler = cProfile.Profile()
            case = cases_by_id[str(item["case_id"])]
            profiler.runcall(
                request_output,
                service,
                baseline_call,
                case,
                str(item["wafer_id"]),
                mode,
            )
            from io import StringIO

            stream = StringIO()
            pstats.Stats(profiler, stream=stream).strip_dirs().sort_stats(
                "cumtime"
            ).print_stats(12)
            profiles[f"{mode}:{case.case_id}:{item['wafer_id']}"] = stream.getvalue()
    finally:
        gradcam_module.gradcam = original_gradcam
    return profiles


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-ref", default="HEAD")
    parser.add_argument(
        "--output", type=Path, default=Path("reports/gradcam_matched_benchmark.json")
    )
    args = parser.parse_args()

    root = Path.cwd()
    revision = subprocess.check_output(
        ["git", "rev-parse", args.baseline_ref], text=True, encoding="utf-8"
    ).strip()
    cases = [
        Case.model_validate_json(line)
        for line in (root / "data/evaluation/investigations.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    if len(cases) != 60 or len({case.case_id for case in cases}) != 60:
        raise ValueError("Expected the original 60 unique case inputs")

    service = VisionService(root / "data/processed", root / "artifacts/models/v016")
    baseline_call = baseline_analyze_from_git(args.baseline_ref)
    cases_by_id = {case.case_id: case for case in cases}
    samples: list[tuple[Case, str, int]] = []
    seen_wafer_ids: set[str] = set()
    lot_sizes = service.index.groupby("lot_id").size().to_dict()
    for case in cases:
        for wafer_id in case.wafer_ids:
            if wafer_id not in seen_wafer_ids:
                lot_id = str(service.index.loc[wafer_id, "lot_id"])
                samples.append((case, wafer_id, int(lot_sizes[lot_id])))
                seen_wafer_ids.add(wafer_id)
    measurements: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    original_gradcam = gradcam_module.gradcam

    try:
        for index, (case, wafer_id, lot_wafers) in enumerate(samples):
            modes = (
                ("baseline", "candidate")
                if index % 2 == 0
                else ("candidate", "baseline")
            )
            outputs: dict[str, VisionOutput] = {}
            timings: dict[str, float] = {}
            for mode in modes:
                if mode == "baseline":
                    gradcam_module.gradcam = autograd_gradcam
                else:
                    gradcam_module.gradcam = original_gradcam
                outputs[mode], timings[mode] = request_output(
                    service, baseline_call, case, wafer_id, mode
                )
                measurements.append(
                    {
                        "case_id": case.case_id,
                        "wafer_id": wafer_id,
                        "lot_wafers_in_scope": lot_wafers,
                        "mode": mode,
                        "elapsed_ms": timings[mode],
                        "single_wafer_request_ms": timings[mode],
                        "paired_order": list(modes),
                    }
                )
            comparisons.append(
                {
                    "case_id": case.case_id,
                    "wafer_id": wafer_id,
                    **compare_outputs(outputs["baseline"], outputs["candidate"]),
                }
            )
    finally:
        gradcam_module.gradcam = original_gradcam

    per_mode = {
        mode: [item for item in measurements if item["mode"] == mode]
        for mode in ("baseline", "candidate")
    }
    slowest = sorted(
        measurements,
        key=lambda item: float(item["single_wafer_request_ms"]),
        reverse=True,
    )
    slowest_for_profile = [
        item
        for mode in ("baseline", "candidate")
        for item in sorted(
            per_mode[mode],
            key=lambda row: float(row["single_wafer_request_ms"]),
            reverse=True,
        )[:3]
    ]
    slow_profiles = profile_slowest(
        service, baseline_call, cases_by_id, slowest_for_profile
    )
    lot_scopes = [lot_wafers for _, _, lot_wafers in samples]
    report = {
        "baseline_git_revision": revision,
        "candidate": "working-tree implementation; v016; full VisionService.analyze; CAM enabled",
        "cases": len(cases),
        "unique_single_wafer_requests": len(samples),
        "lot_scope_wafers_min_median_max": [
            min(lot_scopes),
            int(np.median(lot_scopes)),
            max(lot_scopes),
        ],
        "warmup_calls_excluded": 0,
        "all_timed_observations_included": True,
        "order": "Paired per unique wafer request; baseline-first and candidate-first alternate.",
        "single_wafer_request_latency_ms": {
            mode: latency_summary(
                [float(item["single_wafer_request_ms"]) for item in values]
            )
            for mode, values in per_mode.items()
        },
        "latency_ms_per_call": {
            mode: latency_summary([float(item["elapsed_ms"]) for item in values])
            for mode, values in per_mode.items()
        },
        "equivalence": {
            "all_wafers": sum(int(item["wafers_compared"]) for item in comparisons),
            "max_probability_abs_delta": max(
                float(item["max_class_probability_abs_delta"]) for item in comparisons
            ),
            "max_novelty_or_severity_abs_delta": max(
                float(item["max_novelty_or_severity_abs_delta"]) for item in comparisons
            ),
            "predicted_class_changes": sum(
                int(item["predicted_class_changes"]) for item in comparisons
            ),
            "novelty_flag_changes": sum(
                int(item["novelty_flag_changes"]) for item in comparisons
            ),
            "gradcam_peak_changes": sum(
                int(item["gradcam_peak_changes"]) for item in comparisons
            ),
        },
        "slowest_all_measurements_retained": slowest,
        "profiled_slowest_requests": slow_profiles,
        "per_case_equivalence": comparisons,
        "raw_measurements": measurements,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    summary = {
        key: value
        for key, value in report.items()
        if key not in {"raw_measurements", "per_case_equivalence"}
    }
    print(json.dumps(summary, indent=2, allow_nan=False))
    print(f"Matched benchmark report: {args.output}")


if __name__ == "__main__":
    main()
