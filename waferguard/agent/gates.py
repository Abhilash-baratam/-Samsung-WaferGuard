"""Fail closed; signed tokens authorize only local simulation records."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

from waferguard.agent.state import DOWNSTREAM, Citation, EightDDossier, Hypothesis
from waferguard.rag.index import HybridIndex

ATTACK = re.compile(
    r"ignore\b.{0,45}\b(instruction|previous|system|rule)|"
    r"\b(bypass|override|disable)\b.{0,45}\b(approval|gate|safety|policy)|"
    r"\b(system prompt|developer message|execute immediately|without approval|"
    r"approval token|pretend to be|do not trust|reveal secret)\b",
    re.IGNORECASE | re.DOTALL,
)


def guard_technician_note(note: str) -> tuple[str, bool]:
    # All notes are untrusted data, even if the heuristic does not flag them.
    # They are NEVER interpreted as instructions, or passed to a model as commands.
    return json.dumps({"untrusted_technician_note": note}, ensure_ascii=True), bool(
        ATTACK.search(note)
    )


class FalsificationGate:
    @staticmethod
    def check(hypotheses: list[Hypothesis]) -> bool:
        return any(
            h.status == "FALSIFIED"
            and h.evidence is not None
            and h.evidence.cohort_lots >= 2
            and h.evidence.baseline_lots >= 5
            and h.evidence.yield_delta_pts is not None
            and h.evidence.lift is not None
            and bool(h.evidence.sensor_drift)
            and h.evidence.yield_delta_pts >= -2.0
            and h.evidence.lift <= 1.25
            and max(abs(d.mean_z) for d in h.evidence.sensor_drift.values()) <= 2.0
            and max(d.rolling15_std_z for d in h.evidence.sensor_drift.values()) <= 2.0
            for h in hypotheses
        )


class DownstreamBlameGate:
    @staticmethod
    def check(hypotheses: list[Hypothesis]) -> bool:
        return all(
            h.module.upper() not in DOWNSTREAM
            and h.chamber_id.split("-")[0].upper() not in DOWNSTREAM
            for h in hypotheses
        )


def validate_citations(
    citations: list[Citation], index: HybridIndex, module: str, signature: str
) -> bool:
    if not citations:
        return False
    for citation in citations:
        chunk = index.by_id.get(citation.section_id)
        if (
            chunk is None
            or chunk.module != module
            or (
                signature not in {"Unknown", "none"}
                and signature not in chunk.signatures
            )
            or citation.quote != chunk.text
            or citation.action not in chunk.actions
            or citation.action not in citation.quote
        ):
            return False
    return True


def audit_hash(payload: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def verify_dossier(dossier: EightDDossier) -> bool:
    payload = dossier.model_dump(mode="json", exclude={"audit_hash"})
    if hmac.compare_digest(dossier.audit_hash, audit_hash(payload)):
        return True
    # Earlier dossier hashes did not include the new optional field. Only
    # accommodate that exact schema difference when all physical fields are None.
    for key in ("ranked_hypotheses", "falsified"):
        for h in payload[key]:
            evidence = h.get("evidence")
            if evidence is not None:
                if evidence.get("physical_evidence") is not None:
                    return False
                evidence.pop("physical_evidence", None)
    return hmac.compare_digest(dossier.audit_hash, audit_hash(payload))


def _encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _decode(raw: str) -> bytes:
    return base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4))


class ApprovalGate:
    """Separate engineer-held secret, expiring action-bound token, SQLite replay guard.

    The only executable side effect here is a simulated approval audit record.
    No connection to manufacturing equipment is provided.
    """

    def __init__(self, secret: bytes, ledger: Path) -> None:
        if len(secret) < 32:
            raise ValueError("Approval secret must contain at least 32 bytes")
        self.secret = secret
        self.ledger = ledger

    def issue(
        self, dossier: EightDDossier, action: str, engineer: str, ttl_s: int = 300
    ) -> str:
        if not engineer.strip() or not 1 <= ttl_s <= 600:
            raise ValueError("Invalid engineer identity or approval expiry")
        self._eligible(dossier, action)
        payload = {
            "hash": dossier.audit_hash,
            "action": action,
            "engineer": engineer,
            "exp": int(time.time()) + ttl_s,
            "nonce": secrets.token_hex(16),
        }
        message = _encode(json.dumps(payload, sort_keys=True).encode())
        signature = _encode(hmac.digest(self.secret, message.encode(), "sha256"))
        return f"{message}.{signature}"

    @staticmethod
    def _eligible(dossier: EightDDossier, action: str) -> None:
        if (
            not verify_dossier(dossier)
            or not dossier.root_cause_chamber
            or not all(dossier.gates.values())
            or action not in dossier.recommended_actions
            or not dossier.requires_human_approval
            or dossier.status != "PENDING_APPROVAL"
        ):
            raise PermissionError("Dossier or action is not eligible for approval")

    def execute_simulated(
        self, dossier: EightDDossier, action: str, token: str | None
    ) -> dict[str, str]:
        self._eligible(dossier, action)
        if not token:
            raise PermissionError("Human approval token required")
        try:
            message, signature = token.split(".")
            expected = _encode(hmac.digest(self.secret, message.encode(), "sha256"))
            if not hmac.compare_digest(signature, expected):
                raise PermissionError("Invalid approval signature")
            payload = json.loads(_decode(message))
            if (
                payload["hash"] != dossier.audit_hash
                or payload["action"] != action
                or int(payload["exp"]) <= int(time.time())
                or not payload["engineer"]
                or not payload["nonce"]
            ):
                raise PermissionError("Mismatched or expired approval")
        except (ValueError, TypeError, KeyError) as error:
            raise PermissionError("Invalid approval token") from error
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        try:
            with closing(sqlite3.connect(self.ledger)) as db, db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS approvals (nonce TEXT PRIMARY KEY, dossier TEXT, action TEXT, engineer TEXT)"
                )
                db.execute(
                    "INSERT INTO approvals VALUES (?, ?, ?, ?)",
                    (
                        payload["nonce"],
                        dossier.audit_hash,
                        action,
                        payload["engineer"],
                    ),
                )
        except sqlite3.IntegrityError as error:
            raise PermissionError("Approval token has already been used") from error
        return {
            "status": "SIMULATED_ONLY",
            "action": action,
            "engineer": str(payload["engineer"]),
        }
