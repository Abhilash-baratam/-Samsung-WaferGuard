"""Local FastAPI service for synthetic-only wafer investigations."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import secrets
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from waferguard.agent.gates import ApprovalGate, verify_dossier
from waferguard.agent.state import Case, EightDDossier
from waferguard.service.safety import AuditLog

TERMINAL = {"REVIEW", "ERROR", "TIMEOUT", "APPROVED", "REJECTED"}


class Backend(Protocol):
    def validate(self, case: Case) -> None: ...
    def investigate(
        self, case: Case, progress: Callable[[str], None]
    ) -> dict[str, Any]: ...
    def health(self) -> dict[str, Any]: ...
    async def preview(self, wafer_id: str) -> dict[str, Any]: ...
    def close(self) -> None: ...


@dataclass(slots=True)
class Job:
    id: str
    case: Case
    status: str = "QUEUED"
    submitted: float = field(default_factory=time.monotonic)
    stages: list[str] = field(default_factory=list)
    result: dict[str, Any] | None = None
    error: str | None = None
    elapsed: float | None = None

    def public(self) -> dict[str, Any]:
        return {
            "job_id": self.id,
            "case": self.case.model_dump(mode="json"),
            "status": self.status,
            "stages": list(self.stages),
            "result": self.result,
            "error": self.error,
            "elapsed_seconds": self.elapsed,
        }


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    engineer: str = Field(min_length=1, max_length=128)
    action: str = Field(min_length=1, max_length=256)


class Rejection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    engineer: str = Field(min_length=1, max_length=128)
    reason: str = Field(min_length=1, max_length=1024)


def real_backend(root: Path, output: Path) -> Backend:
    from waferguard.service.runtime import FabRuntime

    return FabRuntime(root, output)


def persistent_key(path: Path) -> bytes:
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return path.read_bytes()
    value = secrets.token_bytes(32)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(value)
    return value


class JobManager:
    def __init__(
        self,
        backend: Backend,
        audit: AuditLog,
        approval: ApprovalGate,
        max_running: int = 4,
        timeout: float = 180.0,
    ) -> None:
        self.backend = backend
        self.audit = audit
        self.approval = approval
        self.jobs: dict[str, Job] = {}
        self.tasks: set[asyncio.Task[None]] = set()
        self.limit = asyncio.Semaphore(max_running)
        self.timeout = timeout

    def event(self, job: Job, state: str, **details: Any) -> None:
        self.audit.append(state, job.id, details)
        job.status = state

    def submit(self, case: Case) -> Job:
        if len(self.jobs) >= 1000:
            raise ValueError("Job capacity reached; restart after saving your reports")
        self.backend.validate(case)
        job = Job(secrets.token_hex(12), case)
        self.event(job, "QUEUED", case_id=case.case_id, lot_id=case.lot_id)
        self.jobs[job.id] = job
        task = asyncio.create_task(self.run(job))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return job

    async def run(self, job: Job) -> None:
        async with self.limit:
            self.event(job, "RUNNING")
            loop = asyncio.get_running_loop()

            def stage(name: str) -> None:
                if job.status == "RUNNING":
                    job.stages.append(name)
                    self.audit.append("STAGE", job.id, {"stage": name})

            def notify(name: str) -> None:
                loop.call_soon_threadsafe(stage, name)

            work = asyncio.create_task(
                asyncio.to_thread(
                    self.backend.investigate,
                    job.case,
                    notify,
                )
            )
            try:
                # Native work cannot be force-killed safely. On timeout, discard its
                # result and retain the concurrency slot until the thread exits.
                result = await asyncio.wait_for(asyncio.shield(work), self.timeout)
                dossier = EightDDossier.model_validate(result["dossier"])
                if (
                    dossier.case_id != job.case.case_id
                    or dossier.lot_id != job.case.lot_id
                ):
                    raise ValueError("Dossier identity mismatch")
                if not verify_dossier(dossier):
                    raise ValueError("Dossier integrity verification failed")
                self.event(
                    job, "REVIEW", dossier_hash=dossier.audit_hash, gates=dossier.gates
                )
                job.result = result
            except TimeoutError:
                job.error = (
                    "Investigation exceeded the service deadline; result discarded"
                )
                self.event(job, "TIMEOUT")
                try:
                    await work
                except Exception:
                    logging.getLogger(__name__).exception(
                        "Late investigation error for %s", job.id
                    )
            except Exception as exc:  # noqa: BLE001
                job.error = f"{type(exc).__name__}: {exc}"
                self.event(job, "ERROR", error=job.error)
            finally:
                job.elapsed = time.monotonic() - job.submitted

    async def close(self) -> None:
        if self.tasks:
            await asyncio.gather(*list(self.tasks), return_exceptions=True)


def create_app(
    root: Path | None = None,
    factory: Callable[[Path, Path], Backend] = real_backend,
    engineer_token: str | None = None,
    timeout: float = 180.0,
) -> FastAPI:
    base = root or Path.cwd()
    out = Path(os.environ.get("WAFERGUARD_RUNTIME", str(base / "artifacts/week4")))
    token = (
        engineer_token
        if engineer_token is not None
        else os.environ.get("WAFERGUARD_ENGINEER_TOKEN", "")
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        out.mkdir(parents=True, exist_ok=True)
        key = persistent_key(out / "audit.key")
        audit = AuditLog(out / "audit.sqlite", key)
        if not audit.verify_chain():
            raise RuntimeError("Existing audit chain failed verification")
        backend = await asyncio.to_thread(factory, base, out)
        app.state.manager = JobManager(
            backend, audit, ApprovalGate(key, out / "approvals.sqlite"), timeout=timeout
        )
        try:
            yield
        finally:
            await app.state.manager.close()
            await asyncio.to_thread(backend.close)

    app = FastAPI(title="WaferGuard — synthetic fab triage", lifespan=lifespan)

    def manager(request: Request) -> JobManager:
        result: JobManager = request.app.state.manager
        return result

    def get_job(request: Request, job_id: str) -> Job:
        job = manager(request).jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "Unknown investigation")
        return job

    def authenticate(request: Request, job: Job, authorization: str | None) -> None:
        m = manager(request)
        if len(token) < 24 or not hmac.compare_digest(
            authorization or "", f"Bearer {token}"
        ):
            m.audit.append("DENIED", job.id, {"reason": "engineer authentication"})
            raise HTTPException(401, "Engineer authorization required")
        if not m.audit.verify_chain():
            raise HTTPException(503, "Audit integrity failed")

    @app.get("/", response_class=HTMLResponse)
    async def dashboard() -> HTMLResponse:
        html = Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8")
        return HTMLResponse(html, headers={"Cache-Control": "no-store"})

    @app.get("/health")
    async def health(request: Request, response: Response) -> dict[str, Any]:
        m = manager(request)
        verified = m.audit.verify_chain()
        if not verified:
            response.status_code = 503
        return {
            "ready": verified,
            "audit_verified": verified,
            "simulated_only": True,
            "engineer_auth_configured": len(token) >= 24,
            **m.backend.health(),
        }

    @app.get("/cases")
    async def cases() -> list[dict[str, Any]]:
        path = base / "data/evaluation/investigations.jsonl"
        if not path.is_file():
            raise HTTPException(404, "Investigation case file missing")
        return [
            Case.model_validate_json(line).model_dump(mode="json")
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    @app.post("/excursion", status_code=202)
    async def excursion(case: Case, request: Request) -> dict[str, Any]:
        if (
            len(case.case_id) > 128
            or len(case.lot_id) > 128
            or len(case.wafer_ids) > 64
        ):
            raise HTTPException(
                422, "Use at most 64 wafer IDs and short case identifiers"
            )
        try:
            return manager(request).submit(case).public()
        except (ValueError, KeyError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/status/{job_id}")
    async def status(job_id: str, request: Request) -> dict[str, Any]:
        return get_job(request, job_id).public()

    @app.get("/stream/{job_id}")
    async def stream(job_id: str, request: Request) -> StreamingResponse:
        job = get_job(request, job_id)

        async def events() -> AsyncIterator[str]:
            previous = ""
            while not await request.is_disconnected():
                payload = json.dumps(job.public(), allow_nan=False)
                if payload != previous:
                    yield f"data: {payload}\n\n"
                    previous = payload
                if job.status in TERMINAL:
                    break
                await asyncio.sleep(0.25)

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/wafer/{job_id}/{wafer_id}")
    async def wafer(job_id: str, wafer_id: str, request: Request) -> dict[str, Any]:
        job = get_job(request, job_id)
        if wafer_id not in job.case.wafer_ids:
            raise HTTPException(404, "Wafer not owned by this investigation")
        if job.status not in {"REVIEW", "APPROVED", "REJECTED"}:
            raise HTTPException(409, "Wait for investigation completion")
        return await manager(request).backend.preview(wafer_id)

    @app.post("/approve/{job_id}")
    async def approve(
        job_id: str,
        decision: Decision,
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        job = get_job(request, job_id)
        authenticate(request, job, authorization)
        m = manager(request)
        if job.status != "REVIEW" or job.result is None:
            raise HTTPException(409, "Investigation is not awaiting review")
        dossier = EightDDossier.model_validate(job.result["dossier"])
        try:
            # Explicit authenticated human request signs a SINGLE dossier-bound action.
            signed = m.approval.issue(dossier, decision.action, decision.engineer)
            m.audit.append(
                "APPROVAL_REQUEST",
                job.id,
                {
                    "engineer": decision.engineer,
                    "action": decision.action,
                    "dossier_hash": dossier.audit_hash,
                },
            )
            result = m.approval.execute_simulated(dossier, decision.action, signed)
        except (PermissionError, ValueError) as exc:
            m.audit.append("DENIED", job.id, {"reason": str(exc)})
            raise HTTPException(403, str(exc)) from exc
        m.event(job, "APPROVED", **result)
        return result

    @app.post("/reject/{job_id}")
    async def reject(
        job_id: str,
        decision: Rejection,
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        job = get_job(request, job_id)
        authenticate(request, job, authorization)
        if job.status != "REVIEW":
            raise HTTPException(409, "Investigation is not awaiting review")
        manager(request).event(job, "REJECTED", **decision.model_dump())
        return {"status": "REJECTED"}

    return app


app = create_app()
