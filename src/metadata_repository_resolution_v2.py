"""Python-version-independent repository URL resolution successor.

The frozen v1.3 resolver removes a leading ``git+`` prefix and then delegates
to :func:`urllib.parse.urlparse`.  Python 3.12 strips leading C0 whitespace in
that delegated value while Python 3.9 does not.  Consequently a malformed
value such as ``git+  https://...`` could be upgraded from INVALID to VALID
when the frozen Snapshot was verified under a newer interpreter.

This successor makes the already-frozen interpretation explicit: after the
outer value is stripped, any remaining whitespace in a repository URL makes
the candidate INVALID.  All whitespace-free candidates continue through the
frozen v1.3 resolver unchanged.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Mapping

from src.metadata_schema_v1_3 import normalize_repository_url as _normalize_v1_3


RESOLVER_VERSION = "metadata_repository_resolution_v2_candidate"


def normalize_repository_url(value: str) -> dict[str, Any]:
    """Normalize a candidate without interpreter-dependent whitespace repair."""
    raw = str(value or "").strip()
    if not raw:
        return {"status": "ABSENT", "raw_url": raw, "canonical_url": None}
    if re.search(r"\s", raw):
        return {
            "status": "INVALID",
            "raw_url": raw,
            "canonical_url": None,
            "host": None,
        }
    return _normalize_v1_3(raw)


def select_primary_repository(
    candidates: Iterable[Mapping[str, Any]],
) -> dict[str, Any] | None:
    resolved: list[dict[str, Any]] = []
    for ordinal, source in enumerate(candidates):
        item = normalize_repository_url(str(source.get("raw_url") or ""))
        item.update({
            "source_path": source.get("source_path"),
            "priority": int(source.get("priority", 1000)),
            "ordinal": ordinal,
        })
        resolved.append(item)
    valid = [item for item in resolved if item["status"] == "VALID"]
    if not valid:
        return None
    valid.sort(key=lambda item: (item["priority"], item["ordinal"], item["canonical_url"]))
    selected = dict(valid[0])
    selected["selection_reason"] = "lowest_source_priority_then_original_ordinal"
    return selected


def classify_repository_candidates(
    candidates: list[Mapping[str, Any]],
    *,
    primary_link: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Reconstruct the frozen repository-resolution envelope."""
    resolved = []
    for ordinal, candidate in enumerate(candidates):
        item = normalize_repository_url(str(candidate.get("raw_url") or ""))
        resolved.append({
            "ordinal": ordinal,
            "raw_url": str(candidate.get("raw_url") or ""),
            "source_json_path": str(candidate.get("source_path") or "$.repository"),
            "resolution_status": str(item["status"]),
            "canonical_url": item.get("canonical_url"),
            "host": item.get("host"),
        })
    selected = select_primary_repository(candidates)
    if primary_link is not None:
        if selected is None:
            raise ValueError("stored primary repository link lacks a valid Registry candidate")
        if (
            str(primary_link["raw_url"]) != str(selected["raw_url"])
            or str(primary_link["source_json_path"]) != str(selected["source_path"])
            or str(primary_link["canonical_url"]) != str(selected["canonical_url"])
            or str(primary_link["resolution_status"]) != "VALID"
        ):
            raise ValueError("stored primary repository link differs from frozen resolution policy")
        state = "VALID_PRIMARY"
        selected_primary = True
        canonical = str(primary_link["canonical_url"])
        raw_url = str(primary_link["raw_url"])
        source_path = str(primary_link["source_json_path"])
        repository_id = str(primary_link["repository_id"])
    elif selected is not None:
        state = "VALID_PRIMARY_MISSING_FETCH_LINKAGE"
        selected_primary = True
        canonical = str(selected["canonical_url"])
        raw_url = str(selected["raw_url"])
        source_path = str(selected["source_path"])
        repository_id = None
    elif resolved:
        statuses = {str(item["resolution_status"]) for item in resolved}
        state = "INVALID_CANDIDATE" if statuses == {"INVALID"} else "UNSUPPORTED_OR_INVALID_CANDIDATE"
        selected_primary = False
        canonical = None
        raw_url = str(resolved[0]["raw_url"])
        source_path = str(resolved[0]["source_json_path"])
        repository_id = None
    else:
        state = "NO_REPOSITORY_CANDIDATE"
        selected_primary = False
        canonical = None
        raw_url = None
        source_path = None
        repository_id = None
    return {
        "resolution_state": state,
        "selected_as_primary": selected_primary,
        "raw_url": raw_url,
        "source_json_path": source_path,
        "canonical_url": canonical,
        "repository_id": repository_id,
        "candidates": resolved,
    }


__all__ = [
    "RESOLVER_VERSION",
    "classify_repository_candidates",
    "normalize_repository_url",
    "select_primary_repository",
]
