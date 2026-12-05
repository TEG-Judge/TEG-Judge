"""Fail-closed operational locks for metadata collection.

Runtime locks deliberately live outside the scientific metadata snapshot.  A
process lease (an OS advisory lock) supplies death evidence without trusting a
PID alone.  Recovery is explicit, fenced, and append-only audited.
"""
from __future__ import annotations

from contextlib import AbstractContextManager
import atexit
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import os
from pathlib import Path
import platform
import socket
import sqlite3
import subprocess
import time
import uuid
from typing import Callable, Mapping


OPERATIONAL_CONTROL_VERSION = "metadata_operational_control_v1"
_PROCESS_STARTED_NS = time.time_ns()
_PROCESS_START_IDENTITY = hashlib.sha256(
    f"{os.getpid()}\0{_PROCESS_STARTED_NS}\0{uuid.uuid4().hex}".encode()
).hexdigest()
_LEASE_FDS: dict[str, object] = {}


def _close_process_leases() -> None:
    for handle in list(_LEASE_FDS.values()):
        try:
            handle.close()
        except OSError:
            pass
    _LEASE_FDS.clear()


atexit.register(_close_process_leases)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _host_id() -> str:
    return _sha(socket.gethostname().strip().lower())


def _boot_id() -> str:
    linux = Path("/proc/sys/kernel/random/boot_id")
    if linux.is_file():
        value = linux.read_text(encoding="utf-8").strip()
        if value:
            return "known:" + _sha(value)
    if platform.system() == "Darwin":
        try:
            value = subprocess.check_output(
                ["/usr/sbin/sysctl", "-n", "kern.boottime"],
                text=True, stderr=subprocess.DEVNULL, timeout=2,
            ).strip()
            if value:
                return "known:" + _sha(value)
        except (OSError, subprocess.SubprocessError):
            pass
    # Fail closed when the OS does not expose a trustworthy boot identity.
    # The process lease can still establish owner death.  This stable sentinel
    # is never interpreted as proof of a reboot, and rate recovery uses UTC.
    return "unknown"


def _known_boot(value: object) -> bool:
    return str(value).startswith("known:")


@dataclass(frozen=True)
class RuntimeIdentity:
    host_id: str
    boot_id: str
    pid: int
    process_start_identity: str

    @classmethod
    def current(cls) -> "RuntimeIdentity":
        return cls(_host_id(), _boot_id(), os.getpid(), _PROCESS_START_IDENTITY)


@dataclass(frozen=True)
class LockHandle:
    manager: "OperationalLockManager"
    lock_name: str
    scope: str
    source_service: str | None
    identity: RuntimeIdentity
    owner_nonce: str
    fencing_token: int

    def assert_owned(self) -> None:
        self.manager.assert_owned(self)

    def heartbeat(self) -> None:
        self.manager.heartbeat(self)

    def release(self) -> None:
        self.manager.release(self)


class OperationalLockBusy(RuntimeError):
    pass


class LockOwnershipLost(RuntimeError):
    pass


class LockRecoveryRefused(RuntimeError):
    pass


DDL = """
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS operational_control_metadata(
 singleton INTEGER PRIMARY KEY CHECK(singleton=1),
 schema_version TEXT NOT NULL
);
INSERT OR IGNORE INTO operational_control_metadata VALUES(1,'metadata_operational_control_v1');
CREATE TABLE IF NOT EXISTS operational_locks(
 lock_name TEXT PRIMARY KEY,
 lock_scope TEXT NOT NULL CHECK(lock_scope IN ('orchestration','source')),
 source_service TEXT CHECK(source_service IS NULL OR source_service IN ('npm','pypi','github','gitlab')),
 host_id TEXT NOT NULL,
 boot_id TEXT NOT NULL,
 pid INTEGER NOT NULL,
 process_start_identity TEXT NOT NULL,
 owner_nonce TEXT NOT NULL,
 acquired_at_utc TEXT NOT NULL,
 heartbeat_at_utc TEXT NOT NULL,
 released_at_utc TEXT,
 fencing_token INTEGER NOT NULL CHECK(fencing_token>=1),
 lock_state TEXT NOT NULL CHECK(lock_state IN ('ACTIVE','RELEASED','RECOVERED'))
);
CREATE TABLE IF NOT EXISTS operational_lock_recovery_audit(
 recovery_id TEXT PRIMARY KEY,
 lock_name TEXT NOT NULL,
 source_service TEXT,
 previous_owner_json TEXT NOT NULL,
 previous_fencing_token INTEGER NOT NULL,
 new_fencing_token INTEGER NOT NULL,
 recovery_reason TEXT NOT NULL,
 evidence_json TEXT NOT NULL,
 operator_or_automatic TEXT NOT NULL,
 recovered_at_utc TEXT NOT NULL,
 outcome TEXT NOT NULL CHECK(outcome IN ('RECOVERED','REFUSED'))
);
CREATE TABLE IF NOT EXISTS operational_rate_state(
 source_service TEXT PRIMARY KEY CHECK(source_service IN ('npm','pypi','github','gitlab')),
 host_id TEXT NOT NULL,
 boot_id TEXT NOT NULL,
 last_dispatch_monotonic REAL NOT NULL,
 observed_at_utc TEXT NOT NULL,
 fencing_token INTEGER NOT NULL
);
CREATE TRIGGER IF NOT EXISTS operational_locks_no_delete
BEFORE DELETE ON operational_locks BEGIN SELECT RAISE(ABORT,'operational locks cannot be deleted'); END;
CREATE TRIGGER IF NOT EXISTS operational_recovery_audit_no_update
BEFORE UPDATE ON operational_lock_recovery_audit BEGIN SELECT RAISE(ABORT,'recovery audit is append-only'); END;
CREATE TRIGGER IF NOT EXISTS operational_recovery_audit_no_delete
BEFORE DELETE ON operational_lock_recovery_audit BEGIN SELECT RAISE(ABORT,'recovery audit is append-only'); END;
"""


class _LockContext(AbstractContextManager):
    def __init__(self, manager: "OperationalLockManager", name: str, scope: str, source: str | None):
        self.manager, self.name, self.scope, self.source = manager, name, scope, source
        self.handle: LockHandle | None = None

    def __enter__(self) -> LockHandle:
        self.handle = self.manager.acquire(self.name, scope=self.scope, source_service=self.source)
        return self.handle

    def __exit__(self, exc_type, exc, tb):
        if self.handle is not None:
            self.handle.release()
        return False


class OperationalLockManager:
    def __init__(
        self,
        database_path: Path,
        *,
        identity: RuntimeIdentity | None = None,
        lease_root: Path | None = None,
        owner_status_resolver: Callable[[Mapping[str, object]], str] | None = None,
        utc_clock: Callable[[], str] = utc_now,
    ):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.database_path, timeout=30)
        self.connection.execute("PRAGMA foreign_keys=ON")
        self.connection.executescript(DDL)
        self.connection.commit()
        self.identity = identity or RuntimeIdentity.current()
        self.lease_root = Path(lease_root or self.database_path.with_suffix(".leases"))
        self.owner_status_resolver = owner_status_resolver
        self.utc_clock = utc_clock
        self._ensure_process_lease()

    def close(self) -> None:
        self.connection.close()

    def _lease_path(self, identity: RuntimeIdentity) -> Path:
        return self.lease_root / identity.host_id / identity.boot_id / f"{identity.pid}_{identity.process_start_identity}.lease"

    def _ensure_process_lease(self) -> None:
        path = self._lease_path(self.identity)
        key = str(path.resolve())
        if key in _LEASE_FDS:
            return
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        handle = path.open("a+")
        handle.seek(0); handle.truncate(); handle.write(self.identity.process_start_identity + "\n"); handle.flush()
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        _LEASE_FDS[key] = handle

    def lock(self, lock_name: str, *, scope: str, source_service: str | None = None) -> _LockContext:
        return _LockContext(self, lock_name, scope, source_service)

    def _row(self, lock_name: str):
        columns = [r[1] for r in self.connection.execute("PRAGMA table_info(operational_locks)")]
        row = self.connection.execute("SELECT * FROM operational_locks WHERE lock_name=?", (lock_name,)).fetchone()
        return dict(zip(columns, row)) if row else None

    def acquire(self, lock_name: str, *, scope: str, source_service: str | None = None) -> LockHandle:
        if scope not in {"orchestration", "source"}:
            raise ValueError("invalid lock scope")
        if (scope == "source") != (source_service is not None):
            raise ValueError("source scope requires exactly one source service")
        nonce, now = uuid.uuid4().hex, self.utc_clock()
        self.connection.execute("BEGIN IMMEDIATE")
        try:
            prior = self._row(lock_name)
            if prior and prior["lock_state"] == "ACTIVE":
                raise OperationalLockBusy(f"active_or_uncertain_operational_lock:{lock_name}")
            fencing = int(prior["fencing_token"]) + 1 if prior else 1
            self.connection.execute(
                "INSERT INTO operational_locks VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(lock_name) DO UPDATE SET lock_scope=excluded.lock_scope,source_service=excluded.source_service,"
                "host_id=excluded.host_id,boot_id=excluded.boot_id,pid=excluded.pid,process_start_identity=excluded.process_start_identity,"
                "owner_nonce=excluded.owner_nonce,acquired_at_utc=excluded.acquired_at_utc,heartbeat_at_utc=excluded.heartbeat_at_utc,"
                "released_at_utc=NULL,fencing_token=excluded.fencing_token,lock_state='ACTIVE'",
                (lock_name, scope, source_service, self.identity.host_id, self.identity.boot_id,
                 self.identity.pid, self.identity.process_start_identity, nonce, now, now, None, fencing, "ACTIVE"),
            )
            self.connection.commit()
        except Exception:
            self.connection.rollback(); raise
        return LockHandle(self, lock_name, scope, source_service, self.identity, nonce, fencing)

    def assert_owned(self, handle: LockHandle) -> None:
        row = self._row(handle.lock_name)
        expected = (handle.identity.host_id, handle.identity.boot_id, handle.identity.pid,
                    handle.identity.process_start_identity, handle.owner_nonce, handle.fencing_token, "ACTIVE")
        actual = None if not row else (row["host_id"], row["boot_id"], row["pid"],
            row["process_start_identity"], row["owner_nonce"], row["fencing_token"], row["lock_state"])
        if actual != expected:
            raise LockOwnershipLost(f"operational lock ownership/fencing lost:{handle.lock_name}")

    def heartbeat(self, handle: LockHandle) -> None:
        self.assert_owned(handle)
        changed = self.connection.execute(
            "UPDATE operational_locks SET heartbeat_at_utc=? WHERE lock_name=? AND owner_nonce=? AND fencing_token=? AND lock_state='ACTIVE'",
            (self.utc_clock(), handle.lock_name, handle.owner_nonce, handle.fencing_token),
        ).rowcount
        self.connection.commit()
        if changed != 1:
            raise LockOwnershipLost(handle.lock_name)

    def release(self, handle: LockHandle) -> None:
        self.assert_owned(handle)
        self.connection.execute("BEGIN IMMEDIATE")
        try:
            changed = self.connection.execute(
                "UPDATE operational_locks SET lock_state='RELEASED',released_at_utc=?,heartbeat_at_utc=? "
                "WHERE lock_name=? AND owner_nonce=? AND fencing_token=? AND lock_state='ACTIVE'",
                (self.utc_clock(), self.utc_clock(), handle.lock_name, handle.owner_nonce, handle.fencing_token),
            ).rowcount
            if changed != 1:
                raise LockOwnershipLost(handle.lock_name)
            self.connection.commit()
        except Exception:
            self.connection.rollback(); raise

    def _owner_status(self, prior: Mapping[str, object]) -> str:
        if self.owner_status_resolver:
            value = self.owner_status_resolver(prior)
            if value not in {"ALIVE", "DEAD", "UNKNOWN"}:
                raise ValueError("owner status resolver returned an invalid state")
            return value
        if prior["host_id"] != self.identity.host_id:
            return "UNKNOWN"
        if prior["boot_id"] != self.identity.boot_id:
            if _known_boot(prior["boot_id"]) and _known_boot(self.identity.boot_id):
                return "DEAD"
            return "UNKNOWN"
        if (int(prior["pid"]) == self.identity.pid
                and prior["process_start_identity"] == self.identity.process_start_identity):
            return "ALIVE"
        previous = RuntimeIdentity(str(prior["host_id"]), str(prior["boot_id"]), int(prior["pid"]), str(prior["process_start_identity"]))
        path = self._lease_path(previous)
        if not path.is_file():
            return "UNKNOWN"
        handle = path.open("a+")
        try:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return "ALIVE"
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            return "DEAD"
        finally:
            handle.close()

    def _insert_recovery_audit(
        self, *, recovery_id: str, lock_name: str, source_service: str | None,
        previous_owner_json: str, previous_fencing_token: int,
        new_fencing_token: int, recovery_reason: str, evidence_json: str,
        operator: str, outcome: str,
    ) -> None:
        self.connection.execute(
            "INSERT INTO operational_lock_recovery_audit VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (recovery_id, lock_name, source_service, previous_owner_json,
             previous_fencing_token, new_fencing_token, recovery_reason,
             evidence_json, operator, self.utc_clock(), outcome),
        )

    def recover_stale_lock(
        self, lock_name: str, *, recovery_reason: str, evidence: Mapping[str, object],
        operator: str,
    ) -> dict[str, object]:
        if not recovery_reason.strip() or not operator.strip() or not evidence:
            raise ValueError("recovery reason, operator and evidence are required")
        recovery_id = uuid.uuid4().hex
        evidence_json = __import__("json").dumps(
            dict(evidence), sort_keys=True, separators=(",", ":")
        )
        self.connection.execute("BEGIN IMMEDIATE")
        try:
            prior = self._row(lock_name)
            if not prior or prior["lock_state"] != "ACTIVE":
                prior_json = __import__("json").dumps(
                    prior or {}, sort_keys=True, separators=(",", ":")
                )
                prior_fence = int(prior["fencing_token"]) if prior else 0
                self._insert_recovery_audit(
                    recovery_id=recovery_id, lock_name=lock_name,
                    source_service=prior.get("source_service") if prior else None,
                    previous_owner_json=prior_json,
                    previous_fencing_token=prior_fence,
                    new_fencing_token=prior_fence,
                    recovery_reason=recovery_reason,
                    evidence_json=evidence_json, operator=operator,
                    outcome="REFUSED",
                )
                self.connection.commit()
                raise LockRecoveryRefused("lock is not ACTIVE")
            try:
                status = self._owner_status(prior)
            except Exception as exc:
                previous_json = __import__("json").dumps(
                    prior, sort_keys=True, separators=(",", ":")
                )
                self._insert_recovery_audit(
                    recovery_id=recovery_id, lock_name=lock_name,
                    source_service=prior["source_service"],
                    previous_owner_json=previous_json,
                    previous_fencing_token=int(prior["fencing_token"]),
                    new_fencing_token=int(prior["fencing_token"]),
                    recovery_reason=recovery_reason,
                    evidence_json=evidence_json, operator=operator,
                    outcome="REFUSED",
                )
                self.connection.commit()
                raise LockRecoveryRefused(
                    f"owner status could not be established:{type(exc).__name__}"
                ) from exc
            new_fencing = int(prior["fencing_token"]) + int(status == "DEAD")
            previous_json = __import__("json").dumps(prior, sort_keys=True, separators=(",", ":"))
            outcome = "RECOVERED" if status == "DEAD" else "REFUSED"
            self._insert_recovery_audit(
                recovery_id=recovery_id, lock_name=lock_name,
                source_service=prior["source_service"],
                previous_owner_json=previous_json,
                previous_fencing_token=int(prior["fencing_token"]),
                new_fencing_token=new_fencing,
                recovery_reason=recovery_reason,
                evidence_json=evidence_json, operator=operator, outcome=outcome,
            )
            if status == "DEAD":
                self.connection.execute(
                    "UPDATE operational_locks SET host_id=?,boot_id=?,pid=?,process_start_identity=?,owner_nonce=?,"
                    "heartbeat_at_utc=?,released_at_utc=?,fencing_token=?,lock_state='RECOVERED' WHERE lock_name=? AND fencing_token=?",
                    (self.identity.host_id, self.identity.boot_id, self.identity.pid,
                     self.identity.process_start_identity, f"recovery-{recovery_id}", self.utc_clock(),
                     self.utc_clock(), new_fencing, lock_name, prior["fencing_token"]),
                )
            self.connection.commit()
        except LockRecoveryRefused:
            if self.connection.in_transaction:
                self.connection.rollback()
            raise
        except Exception:
            self.connection.rollback(); raise
        if outcome != "RECOVERED":
            raise LockRecoveryRefused(f"owner status is {status}; recovery refused")
        return {"recovery_id": recovery_id, "outcome": outcome, "new_fencing_token": new_fencing, "owner_status": status}

    def wait_and_record_dispatch(
        self, handle: LockHandle, source: str, minimum_interval_seconds: float, *,
        monotonic: Callable[[], float], sleeper: Callable[[float], None], utc_epoch: Callable[[], float],
    ) -> float:
        self.assert_owned(handle)
        row = self.connection.execute(
            "SELECT host_id,boot_id,last_dispatch_monotonic,observed_at_utc FROM operational_rate_state WHERE source_service=?",
            (source,),
        ).fetchone()
        now_mono = monotonic()
        remaining = 0.0
        if row:
            if (row[0] == self.identity.host_id and row[1] == self.identity.boot_id
                    and _known_boot(self.identity.boot_id)):
                elapsed = max(0.0, now_mono - float(row[2]))
            else:
                previous_utc = datetime.fromisoformat(str(row[3]).replace("Z", "+00:00")).timestamp()
                elapsed = max(0.0, utc_epoch() - previous_utc)
            remaining = max(0.0, float(minimum_interval_seconds) - elapsed)
            if remaining:
                sleeper(remaining); now_mono = monotonic()
        self.assert_owned(handle)
        observed = datetime.fromtimestamp(utc_epoch(), timezone.utc).isoformat().replace("+00:00", "Z")
        self.connection.execute(
            "INSERT INTO operational_rate_state VALUES (?,?,?,?,?,?) ON CONFLICT(source_service) DO UPDATE SET "
            "host_id=excluded.host_id,boot_id=excluded.boot_id,last_dispatch_monotonic=excluded.last_dispatch_monotonic,"
            "observed_at_utc=excluded.observed_at_utc,fencing_token=excluded.fencing_token",
            (source, self.identity.host_id, self.identity.boot_id, now_mono, observed, handle.fencing_token),
        )
        self.connection.commit()
        return remaining


__all__ = [
    "LockHandle", "LockOwnershipLost", "LockRecoveryRefused", "OperationalLockBusy",
    "OperationalLockManager", "RuntimeIdentity", "OPERATIONAL_CONTROL_VERSION",
]
