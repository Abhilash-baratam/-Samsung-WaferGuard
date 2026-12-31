"""Real Week 3 adapter. No evaluation-answer table is loaded by the service."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any

import numpy as np

from waferguard.agent.state import (
    Case,
    CohortInput,
    Hypothesis,
    VisionInput,
    VisionOutput,
)
from waferguard.rag.index import HybridIndex, RagInput, RagOutput
from waferguard.service.safety import CircuitBreaker


class LockedIndex(HybridIndex):
    """Serialize access to the shared MiniLM encoder."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.search_lock = Lock()
        super().__init__(*args, **kwargs)

    def search(self, request: RagInput) -> RagOutput:
        with self.search_lock:
            return super().search(request)


class LockedVision:
    """Protect shared model and gradient computations."""

    def __init__(self, vision: Any) -> None:
        self.vision = vision
        self.lock = Lock()

    def analyze(self, request: VisionInput) -> VisionOutput:
        with self.lock:
            result: VisionOutput = self.vision.analyze(request)
            return result

    def preview(self, wafer_id: str) -> dict[str, Any]:
        import torch

        from waferguard.models.gradcam import gradcam, heatmap_from_maps

        with self.lock:
            v = self.vision
            row = int(v.index.loc[wafer_id, "row"])
            arr = np.array(v.maps[row], dtype=np.float32, copy=True)
            pixels = (arr[0] + 2 * arr[1]).astype(np.uint8)
            arr[2] /= 255.0
            x = torch.from_numpy(arr[None]).to(v.device)
            # Existing production graph uses original block3 Grad-CAM. Also show
            # the previously evaluated block2 method separately, explicitly labeled.
            with torch.enable_grad():
                cam, _ = gradcam(v.model, x)
                maps = v.model.block2(v.model.block1(v.model.stem(x)))
                logits = v.model.classify(v.model.block3(v.model.attention(maps)))
                pred = logits.argmax(dim=1)
                gradient = torch.autograd.grad(
                    logits.gather(1, pred[:, None]).sum(), maps
                )[0]
                cam2 = heatmap_from_maps(maps.detach(), gradient.detach())
            return {
                "pixels": pixels.tolist(),
                "block3": cam[0].cpu().numpy().tolist(),
                "block2": cam2[0].cpu().numpy().tolist(),
                "wafer_id": wafer_id,
            }


class FabRuntime:
    def __init__(self, root: Path, output: Path) -> None:
        from waferguard.agent.cohort import FabData
        from waferguard.agent.graph import build_graph
        from waferguard.agent.physical_ranker import PhysicalRanker
        from waferguard.agent.vision import VisionService
        from waferguard.evaluation.agent_eval_physical import add_triage_clauses
        from waferguard.rag.chunker import chunk_documents
        from waferguard.rag.corpus import make_corpus
        from waferguard.rag.index import MiniLMEncoder

        self.root = root
        self.output = output
        output.mkdir(parents=True, exist_ok=True)
        base = root / "data/processed"
        docs, _ = make_corpus()
        self.index = LockedIndex(chunk_documents(docs), MiniLMEncoder(), output / "rag")
        add_triage_clauses(self.index, output)
        self.fab = FabData(base)
        self.ranker = PhysicalRanker(
            self.fab,
            root / "artifacts/week3_signal_diagnostic/candidate_ranker.joblib",
            root / "configs/sensor_map.yaml",
        )
        self.vision = LockedVision(VisionService(base, root / "artifacts/models/v016"))
        self.breaker = CircuitBreaker()
        self.rank_lock = Lock()
        self.fallback_lock = Lock()
        self.fallbacks: list[str] = []
        self._rank = self.breaker.protect(self.rank_primary, self.rank_fallback)
        self.graph = build_graph(
            self.vision,
            self.fab,
            self.index,
            ranker=self._rank,
            verifier=self.ranker.verify,
        )
        self.pool = ProcessPoolExecutor(max_workers=2)

    def rank_primary(
        self, case: Case, vision: VisionOutput, hypotheses: list[Hypothesis]
    ) -> list[Hypothesis]:
        with self.rank_lock:
            return self.ranker(case, vision, hypotheses)

    def rank_fallback(
        self, case: Case, vision: VisionOutput, hypotheses: list[Hypothesis]
    ) -> list[Hypothesis]:
        # Do not manufacture support/refutation. Keep deterministic cohort scores.
        del vision
        with self.fallback_lock:
            self.fallbacks.append(case.case_id)
        return hypotheses

    def health(self) -> dict[str, Any]:
        return {
            "model": self.vision.vision.version,
            "ranker_breaker": self.breaker.snapshot(),
            "fallback_calls": len(self.fallbacks),
        }

    def validate(self, case: Case) -> None:
        v = self.vision.vision
        if case.lot_id not in self.fab.by_lot:
            raise ValueError("Unknown lot")
        if not set(case.wafer_ids).issubset(v.index.index):
            raise ValueError("Unknown wafer")
        if not v.index.loc[case.wafer_ids, "lot_id"].eq(case.lot_id).all():
            raise ValueError("Wafer does not belong to the stated lot")
        if case.detected_at_tool not in set(self.fab.by_lot[case.lot_id]["chamber_id"]):
            raise ValueError("Detection tool does not belong to the lot route")

    def investigate(
        self, case: Case, progress: Callable[[str], None]
    ) -> dict[str, Any]:
        start = perf_counter()
        final: dict[str, Any] = {}
        count = 0
        for state in self.graph.stream(
            {"case": case}, config={"recursion_limit": 40}, stream_mode="values"
        ):
            final = dict(state)
            trace = final.get("trace", [])
            for item in trace[count:]:
                progress(str(item["stage"]))
            count = len(trace)
        dossier = final["dossier"]
        result = {
            "dossier": dossier.model_dump(mode="json"),
            "vision": final["vision"].model_dump(mode="json"),
            "trace": final["trace"],
            "tool_calls": final["tool_calls"],
            "tool_valid": final["tool_valid"],
            "seconds": perf_counter() - start,
            "ranking_fallback_recorded_for_case": case.case_id in self.fallbacks,
        }
        return result

    async def preview(self, wafer_id: str) -> dict[str, Any]:
        from waferguard.features.polar_parallel import extract_span

        row = int(self.vision.vision.index.loc[wafer_id, "row"])
        loop = asyncio.get_running_loop()

        async def polar_features() -> Any:
            return await loop.run_in_executor(
                self.pool,
                extract_span,
                (self.root / "data/processed/wafer_maps.npy", row, row + 1),
            )

        async with asyncio.timeout(60), asyncio.TaskGroup() as group:
            image = group.create_task(asyncio.to_thread(self.vision.preview, wafer_id))
            polar = group.create_task(polar_features())
        result = image.result()
        result["polar"] = polar.result()[0].tolist()
        return result

    async def probe(self, request: CohortInput) -> dict[str, Any]:
        """Concurrent independent cohort and retrieval probe on actual data."""
        from waferguard.rag.index import RagInput

        module = request.chamber_id.split("-")[0]

        def rag() -> Any:
            return self.index.search(
                RagInput(
                    query=f"{request.signature} {module} containment sensor review",
                    module=module,
                    signature=request.signature,
                )
            )

        async with asyncio.timeout(60), asyncio.TaskGroup() as group:
            cohort_task = group.create_task(asyncio.to_thread(self.fab.cohort, request))
            rag_task = group.create_task(asyncio.to_thread(rag))
        return {
            "cohort": cohort_task.result().model_dump(mode="json"),
            "rag": rag_task.result().model_dump(mode="json"),
        }

    def score_batches(
        self, wafer_ids: Iterable[str], batch_size: int = 64
    ) -> Iterator[VisionOutput]:
        if not 1 <= batch_size <= 1024:
            raise ValueError("Invalid batch size")
        iterator = iter(wafer_ids)
        while batch := list(islice(iterator, batch_size)):
            yield self.vision.analyze(
                VisionInput(wafer_ids=batch, return_gradcam=False)
            )

    def close(self) -> None:
        self.pool.shutdown(wait=True, cancel_futures=True)
