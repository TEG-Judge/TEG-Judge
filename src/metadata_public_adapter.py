"""Public npm, PyPI, and repository response normalization helpers.

This module isolates the project-authored registry/repository parsing portion
of the successful metadata adapter without bundling unrelated third-party
method code from the original mixed-source module.
"""

from __future__ import annotations

from typing import Any, Mapping

from src.metadata_schema_v1_3 import normalize_registry, parse_rfc3339


ADAPTER_VERSION = "metadata_adapter_v1_4_public_isolation"
COLLECTION_RETRY_POLICY = {
    "max_total_attempts": 3,
    "hidden_transport_retries": 0,
    "backoff_seconds": [2.0, 8.0],
    "retryable_http_statuses": [408, 429, 500, 502, 503, 504],
    "retryable_error_families": [
        "dns", "timeout", "tls", "connection_reset", "connection_error",
        "remote_disconnected", "incomplete_read",
    ],
    "deterministic_parse_failure_retryable": False,
}


def adapt_registry_document(registry: str, raw: Mapping[str, Any]) -> dict[str, Any]:
    reg = normalize_registry(registry)
    if not isinstance(raw, Mapping):
        raise TypeError("registry response must be an object")
    if reg == "npm":
        maintainers = [
            {"role": "maintainer", "name": item.get("name"), "email": item.get("email"), "source_path": f"$.maintainers[{index}]"}
            for index, item in enumerate(raw.get("maintainers") if isinstance(raw.get("maintainers"), list) else [])
            if isinstance(item, Mapping)
        ]
        authors = []
        if isinstance(raw.get("authors"), Mapping):
            authors.append({"role": "author", "name": raw["authors"].get("name"), "email": raw["authors"].get("email"), "source_path": "$.authors"})
        repository = raw.get("repository")
        repository_url = repository.get("url") if isinstance(repository, Mapping) else repository
        candidates = []
        if str(repository_url or "").strip():
            candidates.append({"source_path": "$.repository", "raw_url": str(repository_url).strip(), "priority": 10, "source_label": "repository"})
        versions = raw.get("versions")
        return {
            "registry": reg,
            "package_name_observed": raw.get("name"),
            "description": raw.get("description"),
            "readme": raw.get("readme"),
            "license": raw.get("license"),
            "maintainer_identities": maintainers,
            "author_identities": authors,
            "maintainer_records": maintainers,
            "author_records": authors,
            "maintainer_names": [item["name"] for item in maintainers if item.get("name")],
            "repository_candidates": candidates,
            "webpage": raw.get("homepage"),
            "webpage_source_path": "$.homepage" if "homepage" in raw else None,
            "registry_modified_at_raw": raw.get("time", {}).get("modified") if isinstance(raw.get("time"), Mapping) else None,
            "distribution_upload_at_raw": None,
            "versions_count_proxy": len(versions) if isinstance(versions, Mapping) else None,
            "versions_count_proxy_source": "$.versions" if isinstance(versions, Mapping) else None,
            "adapter_version": ADAPTER_VERSION,
        }
    info = raw.get("info") if isinstance(raw.get("info"), Mapping) else {}
    maintainers = [{"role": "maintainer", "name": info.get("maintainer"), "email": info.get("maintainer_email"), "source_path": "$.info.maintainer"}] if info.get("maintainer") or info.get("maintainer_email") else []
    authors = [{"role": "author", "name": info.get("author"), "email": info.get("author_email"), "source_path": "$.info.author"}] if info.get("author") or info.get("author_email") else []
    project_urls = info.get("project_urls") if isinstance(info.get("project_urls"), Mapping) else {}
    candidates = []
    for label, url in sorted(project_urls.items(), key=lambda item: str(item[0]).casefold()):
        if str(url or "").strip() and any(token in str(label).casefold() for token in ("source", "repository", "code", "github", "gitlab")):
            candidates.append({"source_path": f"$.info.project_urls.{label}", "raw_url": str(url).strip(), "priority": 10, "source_label": str(label)})
    releases = raw.get("releases")
    uploads = []
    if isinstance(releases, Mapping):
        for files in releases.values():
            if isinstance(files, list):
                uploads.extend(str(item["upload_time_iso_8601"]) for item in files if isinstance(item, Mapping) and item.get("upload_time_iso_8601"))
    valid_uploads = []
    for value in uploads:
        try:
            valid_uploads.append(parse_rfc3339(value)["utc"])
        except ValueError:
            continue
    return {
        "registry": reg,
        "package_name_observed": info.get("name"),
        "description": info.get("summary"),
        "readme": info.get("description"),
        "license": info.get("license"),
        "maintainer_identities": maintainers,
        "author_identities": authors,
        "maintainer_records": maintainers,
        "author_records": authors,
        "maintainer_names": [item["name"] for item in maintainers if item.get("name")],
        "repository_candidates": candidates,
        "webpage": info.get("home_page"),
        "webpage_source_path": "$.info.home_page" if "home_page" in info else None,
        "registry_modified_at_raw": None,
        "distribution_upload_at_raw": max(valid_uploads) if valid_uploads else None,
        "versions_count_proxy": len(releases) if isinstance(releases, Mapping) else None,
        "versions_count_proxy_source": "$.releases" if isinstance(releases, Mapping) else None,
        "adapter_version": ADAPTER_VERSION,
    }


def adapt_repository_document(service: str, raw: Mapping[str, Any]) -> dict[str, Any]:
    service = str(service or "").lower()
    if service == "github":
        return {
            "source_service": "github", "full_name": raw.get("full_name"),
            "private": raw.get("private"), "archived": raw.get("archived"),
            "repository_pushed_at_raw": raw.get("pushed_at"),
            "repository_pushed_at_mapping_status": "DIRECT_PUBLIC_FIELD",
            "repository_last_activity_at_raw": None, "repository_latest_commit_at_raw": None,
            "web_url": raw.get("html_url"), "adapter_version": ADAPTER_VERSION,
        }
    if service == "gitlab":
        return {
            "source_service": "gitlab", "full_name": raw.get("path_with_namespace"),
            "private": str(raw.get("visibility", "")).lower() == "private",
            "archived": raw.get("archived"), "repository_pushed_at_raw": None,
            "repository_pushed_at_mapping_status": "UNAVAILABLE_FROM_PROJECT_DOCUMENT",
            "repository_last_activity_at_raw": raw.get("last_activity_at"),
            "repository_latest_commit_at_raw": None, "web_url": raw.get("web_url"),
            "adapter_version": ADAPTER_VERSION,
        }
    raise ValueError(f"unsupported repository service:{service}")
