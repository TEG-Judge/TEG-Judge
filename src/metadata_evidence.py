"""Shared frozen-metadata evidence formatting used by TEG-Judge."""

from __future__ import annotations

import json


def _model_metadata_role(value):
    value = value if isinstance(value, dict) else {}
    return {
        "license": value.get("license"),
        "maintainers": value.get("maintainer_names") or [],
        "repository_url": value.get("repository_url"),
        "webpage": value.get("webpage"),
        "versions_count_proxy": value.get("versions_count_proxy"),
        "pushed_at": value.get("pushed_at"),
        "field_states": dict(value.get("field_states") or {}),
    }


def shared_metadata_evidence(row):
    return {
        "candidate": _model_metadata_role(row.get("candidate_metadata")),
        "legitimate": _model_metadata_role(row.get("legitimate_metadata")),
        "versions_count_semantics": "REGISTRY_DERIVED_PROXY_NOT_OFFICIAL_EQUIVALENT",
        "pushed_at_semantics": "DIRECT_GITHUB_REPOSITORY_FIELD_ONLY",
    }


def format_shared_metadata_evidence(row):
    return json.dumps(shared_metadata_evidence(row), ensure_ascii=False, sort_keys=True)
