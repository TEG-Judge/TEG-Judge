"""Offline metadata semantics for the controlled experiment schema v1.3.

The module deliberately has no network transport.  It builds public request
specifications, validates already-received documents, and evaluates metadata
with explicit provenance and tri-state rule results.  It is not an authority
to collect metadata or execute an LLM experiment.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import re
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import quote, urlparse, urlunparse


SCHEMA_VERSION = "1.3"
NORMALIZATION_VERSION = "registry_name_v1_3"
ADAPTER_VERSION = "metadata_adapter_v1_3"
REQUEST_BUILDER_VERSION = "metadata_request_v1_3"
PARSER_VERSION = "metadata_parser_v1_3"
MAX_RFC3339_FRACTION_DIGITS = 6

COLLECTION_RETRY_POLICY = {
    "max_total_attempts": 3,
    "max_retries": 2,
    "hidden_transport_retries": 0,
    "backoff_seconds": [2, 8],
    "jitter": False,
    "retryable_http_statuses": [408, 429, 500, 502, 503, 504],
    "retryable_error_families": [
        "dns", "connect_timeout", "read_timeout", "tls",
        "connection_reset", "remote_disconnected", "incomplete_read",
    ],
    "deterministic_parse_failure_retryable": False,
}


class ProvenanceState(str, Enum):
    PRESENT = "PRESENT"
    CONFIRMED_ABSENT = "CONFIRMED_ABSENT"
    FETCH_FAILED = "FETCH_FAILED"
    PARSE_FAILED = "PARSE_FAILED"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    UNKNOWN = "UNKNOWN"


class TriState(str, Enum):
    TRUE = "TRUE"
    FALSE = "FALSE"
    UNKNOWN = "UNKNOWN"


RESOLVED_STATES = {
    ProvenanceState.PRESENT,
    ProvenanceState.CONFIRMED_ABSENT,
    ProvenanceState.NOT_APPLICABLE,
}
UNRESOLVED_STATES = {
    ProvenanceState.FETCH_FAILED,
    ProvenanceState.PARSE_FAILED,
    ProvenanceState.UNKNOWN,
}


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalize_registry(value: str) -> str:
    registry = str(value or "").strip().lower()
    registry = {"npmjs": "npm", "npmjs.org": "npm", "pypi.org": "pypi"}.get(registry, registry)
    if registry not in {"npm", "pypi"}:
        raise ValueError(f"unsupported registry: {value!r}")
    return registry


def normalize_package_name(registry: str, package_name: str) -> str:
    registry = normalize_registry(registry)
    name = str(package_name or "").strip().lower()
    if not name:
        raise ValueError("package name must be non-empty")
    if registry == "pypi":
        name = re.sub(r"[-_.]+", "-", name)
    return name


def entity_id(registry: str, package_name: str) -> str:
    return sha256_text("\0".join((normalize_registry(registry), normalize_package_name(registry, package_name), NORMALIZATION_VERSION)))


@dataclass(frozen=True)
class RequestSpec:
    source_service: str
    resource_kind: str
    method: str
    url: str
    accept: str
    request_builder_version: str = REQUEST_BUILDER_VERSION

    def public_dict(self) -> dict[str, str]:
        return asdict(self)

    def sha256(self) -> str:
        return sha256_text(canonical_json(self.public_dict()))


def build_metadata_request(
    source_service: str,
    *,
    registry: str | None = None,
    package_name: str | None = None,
    repository_namespace: str | None = None,
    repository_name: str | None = None,
) -> RequestSpec:
    """Build a credential-free request specification without performing I/O."""
    service = str(source_service or "").strip().lower()
    if service in {"npm", "pypi"}:
        reg = normalize_registry(registry or service)
        if reg != service:
            raise ValueError("source service and registry disagree")
        name = normalize_package_name(reg, package_name or "")
        if reg == "npm":
            url = "https://registry.npmjs.org/" + quote(name, safe="@")
        else:
            url = "https://pypi.org/pypi/" + quote(name, safe="") + "/json"
        return RequestSpec(service, "registry_package_document", "GET", url, "application/json")
    namespace = str(repository_namespace or "").strip(" /")
    repo = re.sub(r"\.git$", "", str(repository_name or "").strip(" /"), flags=re.I)
    if not namespace or not repo:
        raise ValueError("repository namespace and name are required")
    if service == "github":
        if "/" in namespace or "/" in repo:
            raise ValueError("GitHub requires one owner segment and one repository segment")
        url = f"https://api.github.com/repos/{quote(namespace, safe='')}/{quote(repo, safe='')}"
        return RequestSpec(service, "repository_document", "GET", url, "application/vnd.github+json")
    if service == "gitlab":
        project_id = quote(f"{namespace}/{repo}", safe="")
        url = f"https://gitlab.com/api/v4/projects/{project_id}"
        return RequestSpec(service, "repository_document", "GET", url, "application/json")
    raise ValueError(f"unsupported source service: {source_service!r}")


def _scp_to_url(raw: str) -> str:
    match = re.fullmatch(r"git@([^:]+):(.+)", raw)
    return f"https://{match.group(1)}/{match.group(2)}" if match else raw


def normalize_repository_url(value: str) -> dict[str, Any]:
    raw = str(value or "").strip()
    if not raw:
        return {"status": "ABSENT", "raw_url": raw, "canonical_url": None}
    candidate = re.sub(r"^git\+", "", raw, flags=re.I)
    candidate = _scp_to_url(candidate)
    candidate = re.sub(r"^ssh://git@", "https://", candidate, flags=re.I)
    parsed = urlparse(candidate)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in {"http", "https", "git", "ssh"}:
        return {"status": "INVALID", "raw_url": raw, "canonical_url": None, "host": host or None}
    if host not in {"github.com", "gitlab.com"}:
        return {"status": "UNSUPPORTED_HOST", "raw_url": raw, "canonical_url": None, "host": host or None}
    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) < 2:
        return {"status": "INVALID", "raw_url": raw, "canonical_url": None, "host": host}
    if host == "github.com":
        namespace, repo = parts[0], parts[1]
        tail = parts[4:] if len(parts) >= 4 and parts[2] in {"tree", "blob"} else parts[2:]
    else:
        if "-" in parts:
            marker = parts.index("-")
            if marker < 2:
                return {"status": "INVALID", "raw_url": raw, "canonical_url": None, "host": host}
            namespace, repo = "/".join(parts[:marker - 1]), parts[marker - 1]
            tail = parts[marker + 3:] if len(parts) > marker + 2 and parts[marker + 1] in {"tree", "blob"} else parts[marker + 1:]
        else:
            namespace, repo, tail = "/".join(parts[:-1]), parts[-1], []
    repo = re.sub(r"\.git$", "", repo, flags=re.I)
    if not namespace or not repo:
        return {"status": "INVALID", "raw_url": raw, "canonical_url": None, "host": host}
    canonical = urlunparse(("https", host, f"/{namespace}/{repo}", "", "", ""))
    return {
        "status": "VALID", "raw_url": raw, "canonical_url": canonical,
        "host": host, "namespace": namespace, "repository_name": repo,
        "subdirectory_path": "/".join(tail) or None,
    }


def select_primary_repository(candidates: Iterable[Mapping[str, Any]]) -> dict[str, Any] | None:
    resolved = []
    for ordinal, source in enumerate(candidates):
        item = normalize_repository_url(str(source.get("raw_url") or ""))
        item.update({"source_path": source.get("source_path"), "priority": int(source.get("priority", 1000)), "ordinal": ordinal})
        resolved.append(item)
    valid = [item for item in resolved if item["status"] == "VALID"]
    if not valid:
        return None
    valid.sort(key=lambda item: (item["priority"], item["ordinal"], item["canonical_url"]))
    selected = dict(valid[0])
    selected["selection_reason"] = "lowest_source_priority_then_original_ordinal"
    return selected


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


def _state_for(mapping: Mapping[str, Any], key: str) -> ProvenanceState:
    try:
        return ProvenanceState(str(mapping.get(key, ProvenanceState.UNKNOWN.value)))
    except ValueError:
        return ProvenanceState.UNKNOWN


def _stable_maintainer(role: str, name: Any, email: Any, source_path: str) -> dict[str, Any] | None:
    clean_name = re.sub(r"\s+", " ", str(name or "").strip())
    clean_email = str(email or "").strip().lower()
    if not clean_name and not clean_email:
        return None
    namespace = "email" if clean_email else f"{role}_name"
    value = clean_email or clean_name.casefold()
    return {
        "role": role, "name": clean_name or None, "email": clean_email or None,
        "stable_identity": f"{namespace}:{value}", "source_path": source_path,
    }


def adapt_registry_document(registry: str, raw: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize an already-received npm/PyPI document with field provenance."""
    reg = normalize_registry(registry)
    if not isinstance(raw, Mapping):
        raise TypeError("registry response must be an object")
    repositories: list[dict[str, Any]] = []
    maintainers: list[dict[str, Any]] = []
    field_paths: dict[str, str | None] = {}
    if reg == "npm":
        versions = raw.get("versions")
        for index, entry in enumerate(raw.get("maintainers") if isinstance(raw.get("maintainers"), list) else []):
            if isinstance(entry, Mapping):
                identity = _stable_maintainer("maintainer", entry.get("name"), entry.get("email"), f"$.maintainers[{index}]")
                if identity:
                    maintainers.append(identity)
        repo = raw.get("repository")
        repo_url = repo.get("url") if isinstance(repo, Mapping) else repo
        if str(repo_url or "").strip():
            repositories.append({"source_path": "$.repository", "raw_url": str(repo_url).strip(), "priority": 10})
        homepage = raw.get("homepage")
        return {
            "registry": reg, "package_name_observed": raw.get("name"),
            "description": raw.get("description"), "readme": raw.get("readme"),
            "license": raw.get("license"), "maintainer_identities": maintainers,
            "author_identities": [], "repository_candidates": repositories,
            "webpage_value_json": json.dumps(homepage, ensure_ascii=False) if homepage is not None else None,
            "webpage_source_path": "$.homepage" if "homepage" in raw else None,
            "registry_modified_at_raw": (raw.get("time") or {}).get("modified") if isinstance(raw.get("time"), Mapping) else None,
            "distribution_upload_at_raw": None,
            "versions_count_proxy": len(versions) if isinstance(versions, Mapping) else None,
            "versions_count_proxy_source": "$.versions" if isinstance(versions, Mapping) else None,
            "official_versions_count_mapping": "UNVERIFIED",
            "adapter_version": ADAPTER_VERSION, "field_paths": field_paths,
        }
    info = raw.get("info") if isinstance(raw.get("info"), Mapping) else {}
    releases = raw.get("releases")
    maintainer = _stable_maintainer("maintainer", info.get("maintainer"), info.get("maintainer_email"), "$.info.maintainer")
    author = _stable_maintainer("author", info.get("author"), info.get("author_email"), "$.info.author")
    if maintainer:
        maintainers.append(maintainer)
    authors = [author] if author else []
    project_urls = info.get("project_urls") if isinstance(info.get("project_urls"), Mapping) else {}
    for index, (name, url) in enumerate(project_urls.items(), start=20):
        if str(url or "").strip():
            repositories.append({"source_path": f"$.info.project_urls.{name}", "raw_url": str(url).strip(), "priority": index})
    homepage = info.get("home_page")
    uploads = []
    if isinstance(releases, Mapping):
        for files in releases.values():
            if isinstance(files, Sequence) and not isinstance(files, (str, bytes)):
                uploads.extend(item.get("upload_time_iso_8601") for item in files if isinstance(item, Mapping) and item.get("upload_time_iso_8601"))
    return {
        "registry": reg, "package_name_observed": info.get("name"),
        "description": info.get("summary"), "readme": info.get("description"),
        "license": info.get("license"), "maintainer_identities": maintainers,
        "author_identities": authors, "repository_candidates": repositories,
        "webpage_value_json": json.dumps(homepage, ensure_ascii=False) if homepage is not None else None,
        "webpage_source_path": "$.info.home_page" if "home_page" in info else None,
        "registry_modified_at_raw": None,
        "distribution_upload_at_raw": max(uploads) if uploads else None,
        "versions_count_proxy": len(releases) if isinstance(releases, Mapping) else None,
        "versions_count_proxy_source": "$.releases" if isinstance(releases, Mapping) else None,
        "official_versions_count_mapping": "UNVERIFIED",
        "adapter_version": ADAPTER_VERSION, "field_paths": field_paths,
    }


def adapt_repository_document(service: str, raw: Mapping[str, Any]) -> dict[str, Any]:
    service = str(service or "").lower()
    if service == "github":
        return {
            "source_service": service, "full_name": raw.get("full_name"),
            "private": raw.get("private"), "archived": raw.get("archived"),
            "repository_pushed_at_raw": raw.get("pushed_at"),
            "repository_latest_commit_at_raw": None,
            "web_url": raw.get("html_url"), "adapter_version": ADAPTER_VERSION,
        }
    if service == "gitlab":
        return {
            "source_service": service, "full_name": raw.get("path_with_namespace"),
            "private": str(raw.get("visibility", "")).lower() == "private",
            "archived": raw.get("archived"),
            "repository_pushed_at_raw": raw.get("last_activity_at"),
            "repository_latest_commit_at_raw": None,
            "web_url": raw.get("web_url"), "adapter_version": ADAPTER_VERSION,
        }
    raise ValueError(f"unsupported repository service: {service}")


def snapshot_is_complete(entity_rows: Iterable[Mapping[str, Any]], required_fields: Sequence[str]) -> bool:
    rows = list(entity_rows)
    if not rows:
        return False
    for row in rows:
        states = row.get("field_states") if isinstance(row.get("field_states"), Mapping) else {}
        if any(_state_for(states, field) not in RESOLVED_STATES for field in required_fields):
            return False
    return True
