"""Controlled fixtures only: this is not a substitute for real fab evaluation."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import time
import unittest
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from waferguard.agent.gates import FalsificationGate, audit_hash
from waferguard.agent.state import (
    Case,
    CohortOutput,
    EightDDossier,
    Hypothesis,
    SensorDrift,
)
from waferguard.service.api import create_app
from waferguard.service.safety import AuditLog, CircuitBreaker, CircuitOpen

SECRET = "fixture-engineer-token-not-in-production"
PAYLOAD = {
    "case_id": "FIXTURE-1",
    "lot_id": "L1",
    "detected_at_tool": "TEST-01A",
    "detected_ts": "2026-01-01T10:00:00",
    "wafer_ids": ["W1"],
}


def evidence(chamber: str) -> CohortOutput:
    return CohortOutput(
        chamber_id=chamber,
        step_seq=2,
        center_ts=Case.model_validate(PAYLOAD).detected_ts,
        cohort_lots=4,
        cohort_wafers=40,
        baseline_lots=20,
        signature_match_rate=0.1,
        baseline_match_rate=0.1,
        lift=1,
        yield_delta_pts=0,
        sensor_drift={
            "pressure": SensorDrift(
                mean_z=0.1,
                rolling15_std_z=0.2,
                std_ratio=1,
                samples=150,
                reference_samples=500,
            )
        },
        hours_since_wet_clean=None,
        hours_since_pm=None,
        skew_corrected_s=0,
        evidence_strength="MODERATE",
        evidence_id="fixture",
        cohort_lot_ids=["other"],
    )


def dossier_for(case: Case, allowed: bool) -> EightDDossier:
    h1 = Hypothesis(
        chamber_id="ETCH-01A",
        module="ETCH",
        step_seq=1,
        center_ts=case.detected_ts,
        prior=0.5,
        score=2,
        status="SUPPORTED",
    )
    h2 = Hypothesis(
        chamber_id="ETCH-02A",
        module="ETCH",
        step_seq=2,
        center_ts=case.detected_ts,
        prior=0.2,
        score=-1,
        status="FALSIFIED" if allowed else "INCONCLUSIVE",
        evidence=evidence("ETCH-02A"),
    )
    d = EightDDossier(
        case_id=case.case_id,
        lot_id=case.lot_id,
        signature="Center",
        model_version="fixture",
        detection_tool=case.detected_at_tool,
        root_cause_chamber=h1.chamber_id,
        ranked_hypotheses=[h1, h2],
        falsified=[h2] if allowed else [],
        citations=[],
        recommended_actions=["HOLD_LOTS"] if allowed else [],
        sections={"D1": "fixture"},
        gates={
            "falsification": FalsificationGate.check([h2]),
            "citations": True,
            "downstream_blame": True,
            "evidence_supported": True,
        },
        loops=1,
        audit_hash="",
    )
    return d.model_copy(
        update={
            "audit_hash": audit_hash(d.model_dump(mode="json", exclude={"audit_hash"}))
        }
    )


class FixtureBackend:
    def __init__(
        self, allowed: bool = True, sleep: float = 0.0, corrupt: bool = False
    ) -> None:
        self.allowed = allowed
        self.sleep = sleep
        self.corrupt = corrupt

    def validate(self, case: Case) -> None:
        if case.lot_id != "L1" or case.wafer_ids != ["W1"]:
            raise ValueError("Fixture ownership mismatch")

    def investigate(
        self, case: Case, progress: Callable[[str], None]
    ) -> dict[str, Any]:
        progress("OBSERVE")
        time.sleep(self.sleep)
        progress("DRAFT")
        d = dossier_for(case, self.allowed)
        if self.corrupt:
            d = d.model_copy(update={"audit_hash": "wrong"})
        return {
            "dossier": d.model_dump(mode="json"),
            "vision": {"results": []},
            "trace": [],
            "tool_calls": 1,
            "tool_valid": 1,
        }

    def health(self) -> dict[str, Any]:
        return {"model": "fixture", "ranker_breaker": {"state": "CLOSED"}}

    async def preview(self, wafer_id: str) -> dict[str, Any]:
        return {"wafer_id": wafer_id, "pixels": [[1]], "block2": [[0]], "block3": [[0]]}

    def close(self) -> None:
        pass


class TestSafety(unittest.TestCase):
    def test_breaker_transitions(self) -> None:
        now = [0.0]
        broken = [True]
        calls = [0]
        breaker = CircuitBreaker(clock=lambda: now[0])

        def dependency() -> str:
            calls[0] += 1
            if broken[0]:
                raise RuntimeError("fixture")
            return "primary"

        wrapped = breaker.protect(dependency, lambda: "fallback")
        for _ in range(3):
            self.assertEqual(wrapped(), "fallback")
        self.assertEqual(breaker.snapshot()["state"], "OPEN")
        self.assertEqual(wrapped(), "fallback")
        self.assertEqual(calls[0], 3)
        now[0] = 31
        self.assertEqual(wrapped(), "fallback")
        self.assertEqual(breaker.snapshot()["state"], "OPEN")
        now[0] = 62
        broken[0] = False
        self.assertEqual(wrapped(), "primary")
        self.assertEqual(breaker.snapshot()["state"], "CLOSED")

    def test_breaker_no_fallback(self) -> None:
        breaker = CircuitBreaker(threshold=1)

        def bad() -> str:
            raise RuntimeError("fixture")

        protected = breaker.protect(bad)
        with self.assertRaises(RuntimeError):
            protected()
        with self.assertRaises(CircuitOpen):
            protected()

    def test_audit_concurrency_and_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "audit.sqlite"
            audit = AuditLog(path, b"x" * 32)
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(
                    pool.map(
                        lambda i: audit.append("fixture", str(i), {"n": i}), range(20)
                    )
                )
            self.assertEqual(len(audit.records()), 20)
            self.assertTrue(audit.verify_chain())
            with closing(sqlite3.connect(path)) as db, db:
                with self.assertRaises(sqlite3.IntegrityError):
                    db.execute("DELETE FROM audit WHERE seq=20")
                db.execute("DROP TRIGGER audit_no_update")
                db.execute("UPDATE audit SET payload='bad' WHERE seq=2")
            self.assertFalse(audit.verify_chain())

    def test_falsification_remains_strict(self) -> None:
        case = Case.model_validate(PAYLOAD)
        good = dossier_for(case, True).falsified[0]
        self.assertTrue(FalsificationGate.check([good]))
        self.assertFalse(
            FalsificationGate.check([good.model_copy(update={"evidence": None})])
        )
        assert good.evidence is not None
        for update in (
            {"cohort_lots": 1},
            {"baseline_lots": 4},
            {"lift": 1.26},
            {"yield_delta_pts": -2.01},
            {"sensor_drift": {}},
        ):
            unsafe = good.model_copy(
                update={"evidence": good.evidence.model_copy(update=update)}
            )
            self.assertFalse(FalsificationGate.check([unsafe]))

    def test_slotted_state(self) -> None:
        from waferguard.service.api import Job
        from waferguard.service.safety import BreakerState

        self.assertFalse(hasattr(BreakerState(), "__dict__"))
        self.assertFalse(hasattr(Job("id", Case.model_validate(PAYLOAD)), "__dict__"))


class TestAPI(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.headers = {"Authorization": f"Bearer {SECRET}"}

    def tearDown(self) -> None:
        self.temp.cleanup()

    def client(
        self,
        allowed: bool = True,
        sleep: float = 0,
        corrupt: bool = False,
        timeout: float = 180,
    ) -> TestClient:
        return TestClient(
            create_app(
                self.root,
                lambda _a, _b: FixtureBackend(allowed, sleep, corrupt),
                engineer_token=SECRET,
                timeout=timeout,
            )
        )

    def submit(self, client: TestClient) -> tuple[str, dict[str, Any]]:
        response = client.post("/excursion", json=PAYLOAD)
        self.assertEqual(response.status_code, 202)
        job_id = response.json()["job_id"]
        began = time.monotonic()
        while time.monotonic() - began < 3:
            body = client.get(f"/status/{job_id}").json()
            if body["status"] in {"REVIEW", "ERROR", "TIMEOUT"}:
                return job_id, body
            time.sleep(0.01)
        self.fail("fixture timeout")

    def test_dashboard_health_cases_and_sse(self) -> None:
        with self.client() as client:
            dashboard = client.get("/").text
            self.assertIn("WaferGuard", dashboard)
            self.assertIn("Print / Save as PDF", dashboard)
            self.assertIn("@page{size:A4 portrait", dashboard)
            self.assertIn("All ranked hypotheses and numerical evidence", dashboard)
            self.assertIn("APPROVAL BLOCKED", dashboard)
            self.assertIn(
                "Explicit authenticated engineer approval is still required",
                dashboard,
            )
            self.assertTrue(client.get("/health").json()["audit_verified"])
            self.assertEqual(client.get("/cases").status_code, 404)
            path = self.root / "data/evaluation/investigations.jsonl"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(PAYLOAD) + "\n")
            self.assertEqual(len(client.get("/cases").json()), 1)
            job_id, body = self.submit(client)
            self.assertEqual(body["status"], "REVIEW")
            self.assertIn("DRAFT", client.get(f"/stream/{job_id}").text)
            self.assertEqual(client.get(f"/wafer/{job_id}/W1").status_code, 200)
            self.assertEqual(client.get(f"/wafer/{job_id}/foreign").status_code, 404)
            self.assertEqual(client.get("/status/missing").status_code, 404)

    def test_unauthorized_and_authenticated_approval(self) -> None:
        with self.client() as client:
            job_id, _ = self.submit(client)
            decision = {"engineer": "fixture engineer", "action": "HOLD_LOTS"}
            path = f"/approve/{job_id}"
            self.assertEqual(client.post(path, json=decision).status_code, 401)
            self.assertEqual(
                client.post(
                    path, json={**decision, "action": "other"}, headers=self.headers
                ).status_code,
                403,
            )
            response = client.post(path, json=decision, headers=self.headers)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["status"], "SIMULATED_ONLY")
            self.assertEqual(
                client.post(path, json=decision, headers=self.headers).status_code, 409
            )

    def test_gate_block_and_rejection(self) -> None:
        with self.client(allowed=False) as client:
            job_id, body = self.submit(client)
            self.assertFalse(body["result"]["dossier"]["gates"]["falsification"])
            self.assertEqual(
                client.post(
                    f"/approve/{job_id}",
                    headers=self.headers,
                    json={"engineer": "fixture", "action": "HOLD_LOTS"},
                ).status_code,
                403,
            )
            self.assertEqual(
                client.post(
                    f"/reject/{job_id}",
                    headers=self.headers,
                    json={"engineer": "fixture", "reason": "insufficient evidence"},
                ).status_code,
                200,
            )
            self.assertEqual(
                client.get(f"/status/{job_id}").json()["status"], "REJECTED"
            )

    def test_ownership_and_invalid_requests(self) -> None:
        with self.client() as client:
            self.assertEqual(
                client.post(
                    "/excursion", json={**PAYLOAD, "lot_id": "wrong"}
                ).status_code,
                422,
            )
            self.assertEqual(
                client.post(
                    "/excursion", json={**PAYLOAD, "wafer_ids": ["W1", "W1"]}
                ).status_code,
                422,
            )

    def test_tampered_dossier(self) -> None:
        with self.client(corrupt=True) as client:
            _, body = self.submit(client)
            self.assertEqual(body["status"], "ERROR")
            self.assertIn("integrity", body["error"])

    def test_timeout_discards_late_result(self) -> None:
        with self.client(sleep=0.15, timeout=0.03) as client:
            job_id, body = self.submit(client)
            self.assertEqual(body["status"], "TIMEOUT")
            time.sleep(0.2)
            self.assertIsNone(client.get(f"/status/{job_id}").json()["result"])

    def test_twenty_concurrent_fixture_requests(self) -> None:
        with self.client() as client:
            with ThreadPoolExecutor(max_workers=8) as pool:
                rows = list(pool.map(lambda _: self.submit(client), range(20)))
            self.assertEqual(len({j for j, _ in rows}), 20)
            self.assertTrue(all(body["status"] == "REVIEW" for _, body in rows))
            self.assertTrue(client.get("/health").json()["audit_verified"])


class TestRuntimeHelpers(unittest.TestCase):
    def test_ranker_fallback_and_ownership(self) -> None:
        from threading import Lock
        from types import SimpleNamespace

        import pandas as pd

        from waferguard.agent.state import Novelty, VisionOutput, WaferResult
        from waferguard.service.runtime import FabRuntime, LockedVision

        case = Case.model_validate(PAYLOAD)
        vision = VisionOutput(
            results=[
                WaferResult(
                    wafer_id="W1",
                    class_probs={"Center": 1.0},
                    novelty=Novelty(
                        recon_mse=0, mahalanobis=0, score=0, p_value=1, is_novel=False
                    ),
                    radial_profile=[0.0] * 10,
                    edge_ratio=0,
                    lineness=0,
                    gradcam_peak=None,
                    severity_yield_loss_pct=1,
                )
            ],
            model_version="fixture",
            novelty_scope="fixture",
        )
        raw = SimpleNamespace(
            index=pd.DataFrame({"lot_id": ["L1"]}, index=["W1"]),
            analyze=lambda _request: vision,
            version="fixture",
        )
        runtime = FabRuntime.__new__(FabRuntime)
        runtime.fab = SimpleNamespace(
            by_lot={"L1": pd.DataFrame({"chamber_id": ["TEST-01A"]})}
        )
        runtime.vision = LockedVision(raw)
        runtime.breaker = CircuitBreaker()
        runtime.rank_lock = Lock()
        runtime.fallback_lock = Lock()
        runtime.fallbacks = []
        runtime.ranker = lambda _c, _v, hs: hs
        runtime.validate(case)
        with self.assertRaises(ValueError):
            runtime.validate(case.model_copy(update={"wafer_ids": ["missing"]}))
        with self.assertRaises(ValueError):
            runtime.validate(case.model_copy(update={"detected_at_tool": "not-owned"}))
        hs = dossier_for(case, True).ranked_hypotheses
        self.assertEqual(runtime.rank_primary(case, vision, hs), hs)
        self.assertEqual(runtime.rank_fallback(case, vision, hs), hs)
        self.assertEqual(runtime.health()["fallback_calls"], 1)
        self.assertEqual(runtime.health()["model"], "fixture")
        self.assertEqual(len(list(runtime.score_batches(iter(["W1"])))), 1)
        with self.assertRaises(ValueError):
            list(runtime.score_batches(["W1"], 0))
        d = dossier_for(case, True)
        runtime.graph = SimpleNamespace(
            stream=lambda *_a, **_k: iter(
                [
                    {"trace": [{"stage": "OBSERVE"}]},
                    {
                        "trace": [{"stage": "OBSERVE"}, {"stage": "DRAFT"}],
                        "dossier": d,
                        "vision": vision,
                        "tool_calls": 1,
                        "tool_valid": 1,
                    },
                ]
            )
        )
        stages = []
        result = runtime.investigate(case, stages.append)
        self.assertEqual(stages, ["OBSERVE", "DRAFT"])
        self.assertEqual(result["dossier"]["case_id"], case.case_id)

    def test_benchmark_helpers(self) -> None:
        from waferguard.service.benchmark import stats, tamper_drill

        self.assertEqual(stats([])["p95"], None)
        self.assertEqual(stats([1, 2, 3])["p50"], 2)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(tamper_drill(Path(tmp) / "tamper.sqlite"))


class TestBenchmarkFixture(unittest.TestCase):
    def test_real_orchestration_with_controlled_backend(self) -> None:
        import asyncio
        from types import SimpleNamespace
        from unittest.mock import patch

        import pandas as pd

        from waferguard.agent.state import Novelty, VisionOutput, WaferResult
        from waferguard.service import benchmark

        vision = VisionOutput(
            results=[
                WaferResult(
                    wafer_id="W1",
                    class_probs={"Center": 1.0},
                    novelty=Novelty(
                        recon_mse=0, mahalanobis=0, score=0, p_value=1, is_novel=False
                    ),
                    radial_profile=[0.0] * 10,
                    edge_ratio=0,
                    lineness=0,
                    gradcam_peak=None,
                    severity_yield_loss_pct=1,
                )
            ],
            model_version="fixture",
            novelty_scope="fixture",
        )

        class BenchmarkBackend(FixtureBackend):
            def __init__(self) -> None:
                super().__init__()
                self.vision = SimpleNamespace(
                    analyze=lambda _req: vision,
                    vision=SimpleNamespace(index=pd.DataFrame(index=["W1"])),
                )
                self.fab = SimpleNamespace(
                    offsets={"TEST-01A": 0}, cohort=lambda _req: evidence("ETCH-02A")
                )

            def investigate(self, case, progress):
                result = super().investigate(case, progress)
                result["vision"] = vision.model_dump(mode="json")
                return result

            async def preview(self, wafer_id):
                return {"pixels": [[1] * 64] * 64, "block2": [[0] * 64] * 64}

            async def probe(self, request):
                return {"cohort": {"fixture": True}, "rag": {"hits": []}}

            def score_batches(self, ids):
                yield vision

            def rank_primary(self, case, output, hypotheses):
                return hypotheses

        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            path = root / "data/evaluation/investigations.jsonl"
            path.parent.mkdir(parents=True)
            path.write_text(
                "".join(
                    json.dumps({**PAYLOAD, "case_id": f"fixture-{i}"}) + "\n"
                    for i in range(60)
                )
            )
            with patch("builtins.print"):
                report = asyncio.run(
                    benchmark.evaluate(root, False, lambda _a, _b: BenchmarkBackend())
                )
            self.assertEqual(report["load"]["completed"], 20)
            self.assertTrue(report["gates"]["circuit_opens_fallback_recovers"])
            self.assertTrue(report["gates"]["audit_valid_tamper_detected"])
            self.assertTrue((root / "reports/perf.md").is_file())


if __name__ == "__main__":
    unittest.main()
