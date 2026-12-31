"""Thread-safe circuit breaker and an append-only, keyed audit chain."""

from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import wraps
from pathlib import Path
from threading import Lock
from typing import Any, ParamSpec, TypeVar

P = ParamSpec("P")
T = TypeVar("T")


class CircuitOpen(RuntimeError):
    """Calls are temporarily refused."""


@dataclass(slots=True)
class BreakerState:
    failures: int = 0
    state: str = "CLOSED"
    opened_at: float = 0.0
    generation: int = 0


class CircuitBreaker:
    """Three consecutive failures open a circuit; one recovery probe."""

    def __init__(
        self,
        threshold: int = 3,
        reset_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if threshold < 1 or reset_seconds <= 0:
            raise ValueError("Invalid circuit configuration")
        self.threshold = threshold
        self.reset_seconds = reset_seconds
        self.clock = clock
        self.data = BreakerState()
        self.lock = Lock()

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "state": self.data.state,
                "failures": self.data.failures,
                "threshold": self.threshold,
                "reset_seconds": self.reset_seconds,
            }

    def protect(
        self, function: Callable[P, T], fallback: Callable[P, T] | None = None
    ) -> Callable[P, T]:
        @wraps(function)
        def wrapped(*args: P.args, **kwargs: P.kwargs) -> T:
            with self.lock:
                d = self.data
                allowed = d.state == "CLOSED"
                if (
                    d.state == "OPEN"
                    and self.clock() - d.opened_at >= self.reset_seconds
                ):
                    d.state = "HALF_OPEN"
                    d.generation += 1
                    allowed = True
                generation = d.generation
            if not allowed:
                if fallback is None:
                    raise CircuitOpen("Circuit is open or recovery is in progress")
                return fallback(*args, **kwargs)
            try:
                result = function(*args, **kwargs)
            except Exception:
                with self.lock:
                    d = self.data
                    if generation == d.generation:
                        d.failures += 1
                        if d.state == "HALF_OPEN" or d.failures >= self.threshold:
                            d.state = "OPEN"
                            d.opened_at = self.clock()
                            d.generation += 1
                if fallback is not None:
                    return fallback(*args, **kwargs)
                raise
            with self.lock:
                d = self.data
                if generation == d.generation:
                    d.failures = 0
                    d.state = "CLOSED"
            return result

        return wrapped


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


class AuditLog:
    """SQLite transactions, update/delete guards and HMAC-linked records.

    A holder of the key and full database access can still replace the entire
    database with an older snapshot. External anchoring is a deployment task.
    """

    def __init__(self, path: Path, secret: bytes) -> None:
        if len(secret) < 32:
            raise ValueError("Audit key must have at least 32 bytes")
        self.path = path
        self.secret = secret
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path, timeout=30)) as db, db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS audit (
                    seq INTEGER PRIMARY KEY, payload TEXT NOT NULL,
                    previous TEXT NOT NULL, digest TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS chain_head (
                    id INTEGER PRIMARY KEY CHECK(id=1),
                    seq INTEGER NOT NULL, digest TEXT NOT NULL);
                INSERT OR IGNORE INTO chain_head VALUES(1,0,'GENESIS');
                CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit
                BEGIN SELECT RAISE(ABORT,'Append-only audit'); END;
                CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit
                BEGIN SELECT RAISE(ABORT,'Append-only audit'); END;
                """
            )

    def digest(self, seq: int, previous: str, payload: str) -> str:
        content = canonical([seq, previous, payload]).encode()
        return hmac.new(self.secret, content, hashlib.sha256).hexdigest()

    def append(self, event: str, job_id: str, details: dict[str, Any]) -> str:
        payload = canonical(
            {
                "timestamp": datetime.now(UTC).isoformat(),
                "event": event,
                "job_id": job_id,
                "details": details,
            }
        )
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            head = db.execute("SELECT seq,digest FROM chain_head WHERE id=1").fetchone()
            seq, previous = int(head[0]) + 1, str(head[1])
            digest = self.digest(seq, previous, payload)
            db.execute(
                "INSERT INTO audit VALUES(?,?,?,?)", (seq, payload, previous, digest)
            )
            db.execute("UPDATE chain_head SET seq=?,digest=? WHERE id=1", (seq, digest))
        return digest

    def verify_chain(self) -> bool:
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.execute("BEGIN")
            previous = "GENESIS"
            count = 0
            for seq, payload, prev, digest in db.execute(
                "SELECT seq,payload,previous,digest FROM audit ORDER BY seq"
            ):
                count += 1
                if seq != count or prev != previous:
                    return False
                if not hmac.compare_digest(digest, self.digest(seq, prev, payload)):
                    return False
                previous = digest
            head = db.execute("SELECT seq,digest FROM chain_head WHERE id=1").fetchone()
            return bool(head == (count, previous))

    def records(self) -> list[dict[str, Any]]:
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            return [
                {"seq": seq, **json.loads(payload), "previous": prev, "digest": digest}
                for seq, payload, prev, digest in db.execute(
                    "SELECT seq,payload,previous,digest FROM audit ORDER BY seq"
                )
            ]
