"""Auditable standard-library HTTP transport, disabled by default.

The transport contains no retry loop.  Durable retries belong to the collector
ledger.  No code in this module is executed during Phase 2.1 offline tests
against a real endpoint.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import ssl
import time
from typing import Mapping
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from src.metadata_schema_v1_3 import RequestSpec


TRANSPORT_VERSION = "metadata_http_transport_v1"


@dataclass(frozen=True)
class HttpResponse:
    status: int
    headers: Mapping[str, str]
    body: bytes


def redact_headers(headers: Mapping[str, str]) -> dict[str, str]:
    sensitive = {"authorization", "proxy-authorization", "x-api-key", "private-token"}
    return {key: "[REDACTED]" if key.lower() in sensitive else value for key, value in headers.items()}


class RateLimiter:
    def __init__(self, minimum_interval_seconds: float, *, clock=time.monotonic, sleeper=time.sleep):
        if minimum_interval_seconds < 0:
            raise ValueError("rate interval must be nonnegative")
        self.minimum_interval_seconds = float(minimum_interval_seconds)
        self.clock = clock
        self.sleeper = sleeper
        self._last: float | None = None

    def wait(self) -> None:
        now = self.clock()
        if self._last is not None:
            remaining = self.minimum_interval_seconds - (now - self._last)
            if remaining > 0:
                self.sleeper(remaining)
                now = self.clock()
        self._last = now


class DisabledByDefaultHttpTransport:
    def __init__(
        self,
        *,
        network_authorized: bool = False,
        timeout_seconds: float = 30,
        user_agent: str = "TEG-Judge-metadata-collector/1.0",
        auth_headers: Mapping[str, str] | None = None,
        minimum_interval_seconds: float = 1.0,
    ):
        if timeout_seconds <= 0 or not user_agent.strip():
            raise ValueError("positive timeout and nonempty User-Agent are required")
        self.network_authorized = bool(network_authorized)
        self.timeout_seconds = float(timeout_seconds)
        self.user_agent = user_agent
        self.auth_headers = dict(auth_headers or {})
        self.rate_limiter = RateLimiter(minimum_interval_seconds)
        self.ssl_context = ssl.create_default_context()

    def public_configuration(self) -> dict[str, object]:
        return {
            "transport_version": TRANSPORT_VERSION,
            "network_authorized": self.network_authorized,
            "timeout_seconds": self.timeout_seconds,
            "user_agent": self.user_agent,
            "auth_headers": redact_headers(self.auth_headers),
            "tls_certificate_verification": True,
            "hidden_retries": 0,
        }

    def __call__(self, specification: RequestSpec) -> HttpResponse:
        if not self.network_authorized:
            raise RuntimeError("metadata network transport is disabled; explicit authorization required")
        if specification.method != "GET" or not specification.url.startswith("https://"):
            raise ValueError("only HTTPS GET metadata requests are permitted")
        headers = {"Accept": specification.accept, "User-Agent": self.user_agent, **self.auth_headers}
        self.rate_limiter.wait()
        request = Request(specification.url, method="GET", headers=headers)
        try:
            with urlopen(request, timeout=self.timeout_seconds, context=self.ssl_context) as response:
                return HttpResponse(response.status, dict(response.headers.items()), response.read())
        except HTTPError as exc:
            return HttpResponse(exc.code, dict(exc.headers.items()) if exc.headers else {}, exc.read())


def public_request_provenance(specification: RequestSpec, headers: Mapping[str, str]) -> str:
    """Credential-free JSON suitable for an audit ledger."""
    return json.dumps(
        {"request": specification.public_dict(), "headers": redact_headers(headers)},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
