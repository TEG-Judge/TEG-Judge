"""Minimal Formal Test V1 metadata rules required by the Baseline judge.

This module is an exact dependency extraction from the Subset10-bound
``metadata_schema_v1_7.py``, ``metadata_schema_v1_4.py``,
``metadata_schema_v1_3.py``, and ``prospective_metadata_rules_v1.py`` paths.
It intentionally excludes the private snapshot database implementation.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
import re
from typing import Any, Mapping


REQUIRED_OFFICIAL_FIELDS = (
    "license",
    "maintainers",
    "repository_url",
    "webpage",
    "description",
    "readme",
    "pushed_at",
    "versions_count_proxy",
)


class ProvenanceState(str, Enum):
    PRESENT = "PRESENT"
    CONFIRMED_ABSENT = "CONFIRMED_ABSENT"
    FETCH_FAILED = "FETCH_FAILED"
    PARSE_FAILED = "PARSE_FAILED"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    UNKNOWN = "UNKNOWN"


def strict_state(value: Any) -> ProvenanceState:
    """Reject corrupt or unknown state strings instead of downgrading them."""
    try:
        return ProvenanceState(str(value))
    except ValueError as exc:
        raise ValueError(f"invalid provenance state:{value!r}") from exc


RFC3339_RE = re.compile(
    r"^(?P<date>\d{4}-\d{2}-\d{2})T(?P<time>\d{2}:\d{2}:\d{2})"
    r"(?P<fraction>\.\d{1,6})?(?P<zone>Z|[+-]\d{2}:\d{2})$"
)


def parse_rfc3339(value: str) -> dict[str, Any]:
    raw = str(value or "")
    match = RFC3339_RE.fullmatch(raw)
    if not match:
        raise ValueError("timestamp is not strict RFC3339 or exceeds supported microsecond precision")
    prepared = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    try:
        parsed = datetime.fromisoformat(prepared)
    except ValueError as exc:
        raise ValueError("invalid RFC3339 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValueError("RFC3339 timezone is required")
    utc = parsed.astimezone(timezone.utc)
    return {
        "raw": raw,
        "utc": utc.isoformat(timespec="microseconds").replace("+00:00", "Z"),
        "fraction_digits": len((match.group("fraction") or "")[1:]),
    }


def build_official_candidate_doc(metadata: Mapping[str, Any]) -> dict[str, Any]:
    states = metadata.get("field_states")
    if not isinstance(states, Mapping) or tuple(sorted(states)) != tuple(sorted(REQUIRED_OFFICIAL_FIELDS)):
        raise ValueError("exact official field-state mapping is required")
    for field in REQUIRED_OFFICIAL_FIELDS:
        state = strict_state(states[field])
        if state.value not in {
            ProvenanceState.PRESENT.value,
            ProvenanceState.CONFIRMED_ABSENT.value,
            ProvenanceState.NOT_APPLICABLE.value,
        }:
            raise ValueError(f"classification-ineligible required field:{field}:{state.value}")
    document: dict[str, Any] = {}
    mapping = {
        "license": "license",
        "repository_url": "repository_url",
        "webpage": "webpage",
        "description": "description",
        "readme": "readme",
        "pushed_at": "pushed_at",
        "versions_count_proxy": "versions_count_proxy",
    }
    for source, target in mapping.items():
        if strict_state(states[source]) is ProvenanceState.PRESENT:
            document[target] = metadata.get(source)
    if strict_state(states["maintainers"]) is ProvenanceState.PRESENT:
        if metadata.get("registry") == "npm":
            document["maintainers"] = list(metadata.get("maintainer_records") or metadata.get("maintainers") or [])
            authors = list(metadata.get("author_records") or [])
            if authors:
                document["authors"] = authors[0]
        else:
            document["maintainers"] = list(metadata.get("maintainer_names") or [])
    return document


def official_extract_maintainers(doc: Mapping[str, Any], registry: str) -> list[Any]:
    """Mirror the fixed ConfuGuard Part 5 maintainer extraction behaviour."""
    if registry == "npm":
        values = [m.get("name") for m in doc.get("maintainers", []) if m and isinstance(m, dict)]
        if doc.get("authors") and isinstance(doc.get("authors"), dict):
            values.append(doc.get("authors", {}).get("name"))
    elif registry in {"pypi", "pypi.org"}:
        values = doc.get("maintainers", [])
    else:
        raise ValueError(f"prospective scope supports npm/pypi only:{registry}")
    return [value for value in values if value]


def official_has_overlapped_maintainers(
    candidate_doc: Mapping[str, Any], legitimate_doc: Mapping[str, Any], registry: str,
) -> bool:
    candidate = official_extract_maintainers(candidate_doc, registry)
    legitimate = official_extract_maintainers(legitimate_doc, registry)
    if not candidate or not legitimate:
        return False
    overlapping = len(set(candidate) & set(legitimate))
    if len(legitimate) > 3:
        return overlapping >= 2 or (overlapping / len(legitimate)) > 0.5
    return overlapping >= 1


def official_has_comprehensive_metadata(doc: Mapping[str, Any]) -> bool:
    required = ("license", "maintainers", "repository_url", "webpage")
    present = sum(bool(doc.get(field)) for field in required)
    return not (present < 3 or "description" not in doc or "readme" not in doc)


def r4_active_development_proxy(metadata: Mapping[str, Any], *, reference_at_utc: str) -> bool | None:
    """HD-03/04 R4: days < 365 and versions_count_proxy > 5; unknown => None."""
    pushed = metadata.get("pushed_at")
    versions = metadata.get("versions_count_proxy")
    states = metadata.get("_field_states") or {}
    if pushed in (None, "") and states.get("pushed_at") == "NOT_APPLICABLE":
        return False
    if pushed in (None, "") or isinstance(versions, bool) or not isinstance(versions, int):
        return None
    try:
        pushed_dt = datetime.fromisoformat(parse_rfc3339(str(pushed))["utc"].replace("Z", "+00:00"))
        reference = datetime.fromisoformat(parse_rfc3339(reference_at_utc)["utc"].replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    days = (reference - pushed_dt).days
    return days < 365 and versions > 5
