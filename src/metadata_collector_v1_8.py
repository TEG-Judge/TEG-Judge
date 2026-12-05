"""Durable HD-07/HD-08 metadata collection state machine v1.8."""

from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time
from typing import Any, Callable, Mapping

from src.metadata_transport_errors import classify_transport_exception
from src.metadata_schema_v1_3 import RequestSpec
from src.metadata_public_adapter import (
    COLLECTION_RETRY_POLICY,
    adapt_registry_document,
    adapt_repository_document,
)
from src.metadata_schema_v1_3 import canonical_json, parse_rfc3339, sha256_text


COLLECTOR_VERSION = "metadata_collector_v1_8"
PARSER_VERSION = "metadata_parser_v1_8"


def _retry_after_v2(headers: Mapping[str, str], *, now: datetime | None = None) -> float | None:
    value = next((v for k, v in headers.items() if str(k).lower() == "retry-after"), None)
    if value is None:
        return None
    text = str(value).strip()
    try:
        return max(0.0, float(text))
    except ValueError:
        try:
            parsed = parsedate_to_datetime(text)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            current = now or datetime.now(timezone.utc)
            return max(0.0, (parsed.astimezone(timezone.utc) - current.astimezone(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def snapshot_reference_time(connection: sqlite3.Connection, snapshot_id: str) -> str:
    row = connection.execute(
        "SELECT reference_at_utc FROM metadata_snapshots WHERE snapshot_id=?", (snapshot_id,)
    ).fetchone()
    if not row or not row[0]:
        raise ValueError("snapshot reference_at_utc has not been captured")
    return parse_rfc3339(str(row[0]))["utc"]


def _response_parts(response: Any) -> tuple[int, dict[str, str], bytes]:
    if isinstance(response, Mapping):
        status, headers, body = response.get("status"), response.get("headers", {}), response.get("body")
    else:
        status, headers, body = response.status, response.headers, response.body
    if not isinstance(status, int) or not isinstance(body, bytes):
        raise TypeError("transport response requires integer status and bytes body")
    return status, dict(headers), body


def create_collection_task(
    connection: sqlite3.Connection,
    *,
    snapshot_id: str,
    entity_id: str,
    request: RequestSpec,
    repository_id: str | None = None,
    created_at_utc: str | None = None,
) -> str:
    snapshot = connection.execute(
        "SELECT reference_at_utc,lifecycle_state FROM metadata_snapshots WHERE snapshot_id=?",
        (snapshot_id,),
    ).fetchone()
    if not snapshot or not snapshot[0] or snapshot[1] not in {"DRAFT", "COLLECTING", "INCOMPLETE"}:
        raise ValueError("collection task requires a valid snapshot with one persisted reference_at_utc")
    request_json = canonical_json(request.public_dict())
    request_hash = sha256_text(request_json)
    fetch_id = sha256_text(canonical_json({
        "snapshot_id": snapshot_id, "entity_id": entity_id,
        "repository_id": repository_id, "request_spec_sha256": request_hash,
    }))
    now = created_at_utc or utc_now()
    connection.execute(
        "INSERT INTO collection_tasks VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            fetch_id, snapshot_id, entity_id, repository_id, request.source_service,
            request.resource_kind, request_json, request_hash, 6, 0, "PENDING", 0, now, now,
        ),
    )
    connection.commit()
    return fetch_id


def _load_task(connection: sqlite3.Connection, fetch_id: str) -> dict[str, Any]:
    columns = [row[1] for row in connection.execute("PRAGMA table_info(collection_tasks)")]
    row = connection.execute("SELECT * FROM collection_tasks WHERE fetch_id=?", (fetch_id,)).fetchone()
    if row is None:
        raise ValueError(f"unknown collection task:{fetch_id}")
    return dict(zip(columns, row))


def _attempt_rows(connection: sqlite3.Connection, fetch_id: str) -> list[dict[str, Any]]:
    columns = [row[1] for row in connection.execute("PRAGMA table_info(collection_attempts)")]
    return [dict(zip(columns, row)) for row in connection.execute(
        "SELECT * FROM collection_attempts WHERE fetch_id=? ORDER BY attempt_number", (fetch_id,)
    )]


def _atomic_raw(path: Path, body: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.parent.chmod(0o700)
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("xb") as handle:
        handle.write(body)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.chmod(0o600)
    os.replace(temporary, path)


def _parse_response(service: str, resource_kind: str, body: bytes) -> dict[str, Any]:
    value = json.loads(body.decode("utf-8"))
    if not isinstance(value, Mapping):
        raise TypeError("response JSON must be an object")
    if resource_kind == "repository_document":
        return adapt_repository_document(service, value)
    return adapt_registry_document(service, value)


def _finish_stored_response(connection: sqlite3.Connection, task: Mapping[str, Any], attempt: Mapping[str, Any]) -> str:
    raw = connection.execute(
        "SELECT response_id,restricted_path,response_sha256 FROM raw_responses WHERE fetch_id=? AND attempt_number=?",
        (task["fetch_id"], attempt["attempt_number"]),
    ).fetchone()
    if not raw:
        raise RuntimeError("RESPONSE_STORED attempt lacks raw response record")
    response_id, path, expected_hash = raw
    body = Path(path).read_bytes()
    if hashlib.sha256(body).hexdigest() != expected_hash:
        raise RuntimeError("stored raw response hash mismatch")
    try:
        normalized = _parse_response(task["source_service"], task["resource_kind"], body)
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            "UPDATE collection_attempts SET attempt_state='FAILED',completed_at_utc=?,retryable=0,error_family='parse',error_type=?,error_message=? WHERE fetch_id=? AND attempt_number=?",
            (utc_now(), type(exc).__name__, str(exc), task["fetch_id"], attempt["attempt_number"]),
        )
        connection.execute(
            "UPDATE collection_tasks SET task_state='PARSE_FAILED',updated_at_utc=? WHERE fetch_id=?",
            (utc_now(), task["fetch_id"]),
        )
        connection.commit()
        return "PARSE_FAILED"
    text = canonical_json(normalized)
    connection.execute("BEGIN IMMEDIATE")
    connection.execute(
        "INSERT OR REPLACE INTO normalized_fetch_records VALUES (?,?,?,?,?)",
        (task["fetch_id"], text, sha256_text(text), PARSER_VERSION, response_id),
    )
    connection.execute(
        "UPDATE collection_attempts SET attempt_state='SUCCEEDED',completed_at_utc=?,retryable=0 WHERE fetch_id=? AND attempt_number=?",
        (utc_now(), task["fetch_id"], attempt["attempt_number"]),
    )
    connection.execute(
        "UPDATE collection_tasks SET task_state='PRESENT',updated_at_utc=? WHERE fetch_id=?",
        (utc_now(), task["fetch_id"]),
    )
    connection.commit()
    return "PRESENT"


def _reconcile_interrupted(connection: sqlite3.Connection, task: Mapping[str, Any]) -> str | None:
    attempts = _attempt_rows(connection, task["fetch_id"])
    if not attempts:
        return None
    latest = attempts[-1]
    if latest["attempt_state"] == "DISPATCHED":
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            "UPDATE collection_attempts SET attempt_state='UNKNOWN_DISPATCH_OUTCOME',completed_at_utc=?,retryable=0,error_family='interrupted_unknown_outcome',error_type='UnknownDispatchOutcome',error_message='dispatch persisted without durable response outcome; automatic resend prohibited' WHERE fetch_id=? AND attempt_number=?",
            (utc_now(), task["fetch_id"], latest["attempt_number"]),
        )
        connection.execute(
            "UPDATE collection_tasks SET task_state='UNKNOWN_DISPATCH_OUTCOME',updated_at_utc=? WHERE fetch_id=?",
            (utc_now(), task["fetch_id"]),
        )
        connection.commit()
        return "UNKNOWN_DISPATCH_OUTCOME"
    if latest["attempt_state"] == "RESPONSE_STORED":
        return _finish_stored_response(connection, task, latest)
    return None


def _auth_mode(transport: Any, source: str) -> str:
    configurations = getattr(transport, "configurations", {})
    config = configurations.get(source) if isinstance(configurations, Mapping) else None
    return str(getattr(config, "auth_mode", "anonymous"))


def _record_attempt_provenance(
    connection: sqlite3.Connection,
    task: Mapping[str, Any],
    attempt_number: int,
    *,
    observed_at_utc: str,
    http_status: int | None,
    raw_response_sha256: str | None,
    raw_response_path: str | None,
    auth_mode: str,
) -> None:
    request = json.loads(task["request_spec_json"])
    value = {
        "fetch_id": task["fetch_id"], "attempt_number": attempt_number,
        "endpoint": request["url"], "source_service": task["source_service"],
        "observed_at_utc": observed_at_utc, "http_status": http_status,
        "raw_response_sha256": raw_response_sha256, "raw_response_path": raw_response_path,
        "collector_version": COLLECTOR_VERSION, "parser_version": PARSER_VERSION,
        "json_path": "$", "auth_mode": auth_mode,
    }
    text = canonical_json(value)
    connection.execute(
        "INSERT INTO fetch_attempt_provenance VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            task["fetch_id"], attempt_number, request["url"], task["source_service"],
            observed_at_utc, http_status, raw_response_sha256, raw_response_path,
            COLLECTOR_VERSION, PARSER_VERSION, "$", auth_mode, text, sha256_text(text),
        ),
    )


def _run_attempt_range(
    connection: sqlite3.Connection,
    fetch_id: str,
    *,
    transport: Callable[[RequestSpec], Any],
    restricted_root: Path,
    first_attempt: int,
    final_attempt: int,
    initial_phase: str,
    retry_phase: str,
    retry_policy: Mapping[str, Any] = COLLECTION_RETRY_POLICY,
    sleeper: Callable[[float], None] = time.sleep,
    fault_hook: Callable[[str, Mapping[str, Any]], None] | None = None,
) -> dict[str, Any]:
    if int(retry_policy.get("max_total_attempts", 0)) != 3 or int(retry_policy.get("hidden_transport_retries", -1)) != 0:
        raise ValueError("each collection phase requires three visible attempts and zero hidden retries")
    task = _load_task(connection, fetch_id)
    recovered = _reconcile_interrupted(connection, task)
    if recovered:
        current = _load_task(connection, fetch_id)
        return {"fetch_id": fetch_id, "state": recovered, "attempts": current["actual_attempts"]}
    task = _load_task(connection, fetch_id)
    attempts = _attempt_rows(connection, fetch_id)
    numbers = [row["attempt_number"] for row in attempts]
    if numbers != list(range(1, len(numbers) + 1)) or len(numbers) != task["actual_attempts"]:
        raise RuntimeError("durable attempt budget mismatch")
    request = RequestSpec(**json.loads(task["request_spec_json"]))
    retryable_statuses = set(retry_policy["retryable_http_statuses"])
    backoffs = list(retry_policy["backoff_seconds"])

    def hook(state: str, payload: Mapping[str, Any]) -> None:
        if fault_hook:
            fault_hook(state, payload)

    next_number = len(attempts) + 1
    if next_number < first_attempt or next_number > final_attempt:
        raise RuntimeError("attempt range does not match durable ledger")
    for number in range(next_number, final_attempt + 1):
        phase = initial_phase if number == first_attempt else retry_phase
        dispatched = utc_now()
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            "INSERT INTO collection_attempts(fetch_id,attempt_number,attempt_state,dispatched_at_utc,request_spec_sha256,request_started,response_received,backoff_seconds) VALUES (?,?,?,?,?,1,0,0)",
            (fetch_id, number, "DISPATCHED", dispatched, task["request_spec_sha256"]),
        )
        connection.execute(
            "INSERT INTO collection_attempt_phases VALUES (?,?,?)", (fetch_id, number, phase)
        )
        connection.execute(
            "UPDATE collection_tasks SET task_state='IN_PROGRESS',actual_attempts=?,updated_at_utc=? WHERE fetch_id=?",
            (number, dispatched, fetch_id),
        )
        connection.commit()
        hook("AFTER_DURABLE_DISPATCH", {"fetch_id": fetch_id, "attempt_number": number})
        try:
            response = transport(request)
            status, headers, body = _response_parts(response)
        except Exception as exc:
            family = classify_transport_exception(exc)
            if family is None:
                raise
            retryable = family in set(retry_policy["retryable_error_families"])
            phase_index = number - first_attempt
            backoff = backoffs[phase_index] if retryable and number < final_attempt else 0.0
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "UPDATE collection_attempts SET attempt_state='FAILED',completed_at_utc=?,retryable=?,backoff_seconds=?,error_family=?,error_type=?,error_message=? WHERE fetch_id=? AND attempt_number=?",
                (utc_now(), int(retryable), backoff, family, type(exc).__name__, str(exc), fetch_id, number),
            )
            _record_attempt_provenance(
                connection, task, number, observed_at_utc=utc_now(), http_status=None,
                raw_response_sha256=None, raw_response_path=None,
                auth_mode=_auth_mode(transport, task["source_service"]),
            )
            terminal = not retryable or number == final_attempt
            connection.execute(
                "UPDATE collection_tasks SET task_state=?,updated_at_utc=? WHERE fetch_id=?",
                ("FETCH_FAILED" if terminal else "PENDING", utc_now(), fetch_id),
            )
            connection.commit()
            if terminal:
                return {"fetch_id": fetch_id, "state": "FETCH_FAILED", "attempts": number}
            sleeper(backoff)
            continue

        hook("AFTER_RESPONSE_BEFORE_DB", {"fetch_id": fetch_id, "attempt_number": number, "status": status})
        response_hash = hashlib.sha256(body).hexdigest()
        response_path = Path(restricted_root) / fetch_id / f"attempt_{number}.json"
        _atomic_raw(response_path, body)
        response_id = sha256_text(f"{fetch_id}\0{number}\0{response_hash}")
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            "UPDATE collection_attempts SET attempt_state='RESPONSE_STORED',response_received=1,http_status=?,response_sha256=? WHERE fetch_id=? AND attempt_number=?",
            (status, response_hash, fetch_id, number),
        )
        connection.execute(
            "INSERT INTO raw_responses VALUES (?,?,?,?,?,?,?,?)",
            (response_id, fetch_id, number, str(response_path), response_hash, len(body), headers.get("content-type", "application/json"), utc_now()),
        )
        _record_attempt_provenance(
            connection, task, number, observed_at_utc=utc_now(), http_status=status,
            raw_response_sha256=response_hash, raw_response_path=str(response_path),
            auth_mode=_auth_mode(transport, task["source_service"]),
        )
        connection.commit()
        hook("AFTER_RESPONSE_STORED", {"fetch_id": fetch_id, "attempt_number": number, "status": status})

        permission_ambiguous_404 = status == 404 and task["source_service"] in {"github", "gitlab"}
        if status == 404 and not permission_ambiguous_404:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "UPDATE collection_attempts SET attempt_state='SUCCEEDED',completed_at_utc=?,retryable=0 WHERE fetch_id=? AND attempt_number=?",
                (utc_now(), fetch_id, number),
            )
            connection.execute("UPDATE collection_tasks SET task_state='CONFIRMED_ABSENT',updated_at_utc=? WHERE fetch_id=?", (utc_now(), fetch_id))
            connection.commit()
            return {"fetch_id": fetch_id, "state": "CONFIRMED_ABSENT", "attempts": number}
        retryable = status in retryable_statuses
        if not 200 <= status < 300:
            retry_after = _retry_after_v2(headers)
            phase_index = number - first_attempt
            backoff = retry_after if retry_after is not None else (backoffs[phase_index] if retryable and number < final_attempt else 0.0)
            family = "ambiguous_not_found_or_permission" if permission_ambiguous_404 else (
                "http_rate_limit_or_server" if retryable else "http_auth_or_permanent"
            )
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "UPDATE collection_attempts SET attempt_state='FAILED',completed_at_utc=?,retryable=?,retry_after_seconds=?,backoff_seconds=?,error_family=?,error_type='HTTPError',error_message=? WHERE fetch_id=? AND attempt_number=?",
                (utc_now(), int(retryable), retry_after, backoff, family, f"HTTP {status}", fetch_id, number),
            )
            terminal = not retryable or number == final_attempt
            connection.execute(
                "UPDATE collection_tasks SET task_state=?,updated_at_utc=? WHERE fetch_id=?",
                ("FETCH_FAILED" if terminal else "PENDING", utc_now(), fetch_id),
            )
            connection.commit()
            if terminal:
                return {"fetch_id": fetch_id, "state": "FETCH_FAILED", "attempts": number, "category": family}
            sleeper(backoff)
            continue
        state = _finish_stored_response(connection, _load_task(connection, fetch_id), _attempt_rows(connection, fetch_id)[-1])
        hook("AFTER_TASK_FINALIZED", {"fetch_id": fetch_id, "attempt_number": number, "state": state})
        return {"fetch_id": fetch_id, "state": state, "attempts": number}
    raise RuntimeError("collection retry state machine exhausted unexpectedly")


def run_collection_task(
    connection: sqlite3.Connection,
    fetch_id: str,
    *,
    transport: Callable[[RequestSpec], Any],
    restricted_root: Path,
    retry_policy: Mapping[str, Any] = COLLECTION_RETRY_POLICY,
    sleeper: Callable[[float], None] = time.sleep,
    fault_hook: Callable[[str, Mapping[str, Any]], None] | None = None,
) -> dict[str, Any]:
    task = _load_task(connection, fetch_id)
    if task["task_state"] in {"PRESENT", "CONFIRMED_ABSENT", "FETCH_FAILED", "PARSE_FAILED", "UNKNOWN_DISPATCH_OUTCOME"}:
        return {"fetch_id": fetch_id, "state": task["task_state"], "attempts": task["actual_attempts"]}
    return _run_attempt_range(
        connection, fetch_id, transport=transport, restricted_root=restricted_root,
        first_attempt=1, final_attempt=3,
        initial_phase="INITIAL_COLLECTION", retry_phase="INITIAL_RETRY",
        retry_policy=retry_policy, sleeper=sleeper, fault_hook=fault_hook,
    )


def run_recollection_task(
    connection: sqlite3.Connection,
    recollection_task_id: str,
    *,
    transport: Callable[[RequestSpec], Any],
    restricted_root: Path,
    retry_policy: Mapping[str, Any] = COLLECTION_RETRY_POLICY,
    sleeper: Callable[[float], None] = time.sleep,
    fault_hook: Callable[[str, Mapping[str, Any]], None] | None = None,
) -> dict[str, Any]:
    row = connection.execute(
        "SELECT original_fetch_id,task_state,attempts_before_recollection,recollection_attempts "
        "FROM metadata_recollection_tasks WHERE recollection_task_id=?", (recollection_task_id,),
    ).fetchone()
    if not row:
        raise ValueError("unknown recollection task")
    fetch_id, recollection_state, before, recollection_attempts = row
    if recollection_state in {"PRESENT", "CONFIRMED_ABSENT", "FETCH_FAILED", "PARSE_FAILED", "UNKNOWN_DISPATCH_OUTCOME"}:
        return {"fetch_id": fetch_id, "state": recollection_state, "attempts": before + recollection_attempts}
    task = _load_task(connection, fetch_id)
    if int(before) != 3 or int(task["actual_attempts"]) < 3 or task["task_state"] not in {"FETCH_FAILED", "PARSE_FAILED", "IN_PROGRESS"}:
        raise RuntimeError("recollection requires one exhausted eligible initial collection")
    connection.execute("BEGIN IMMEDIATE")
    connection.execute(
        "UPDATE metadata_recollection_tasks SET task_state='RUNNING',updated_at_utc=? WHERE recollection_task_id=?",
        (utc_now(), recollection_task_id),
    )
    connection.execute(
        "UPDATE collection_tasks SET task_state='IN_PROGRESS',updated_at_utc=? WHERE fetch_id=?",
        (utc_now(), fetch_id),
    )
    connection.commit()
    result = _run_attempt_range(
        connection, fetch_id, transport=transport, restricted_root=restricted_root,
        first_attempt=4, final_attempt=6,
        initial_phase="TARGETED_RECOLLECTION", retry_phase="RECOLLECTION_RETRY",
        retry_policy=retry_policy, sleeper=sleeper, fault_hook=fault_hook,
    )
    final_task = _load_task(connection, fetch_id)
    final_state = str(result["state"])
    connection.execute("BEGIN IMMEDIATE")
    connection.execute(
        "UPDATE metadata_recollection_tasks SET task_state=?,recollection_attempts=?,updated_at_utc=? "
        "WHERE recollection_task_id=?",
        (final_state, int(final_task["actual_attempts"]) - int(before), utc_now(), recollection_task_id),
    )
    connection.commit()
    return result
