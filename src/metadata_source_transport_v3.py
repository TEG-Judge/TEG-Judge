"""Production HD-07 transports with in-memory authentication and fenced locks."""
from __future__ import annotations

from dataclasses import dataclass
import os
import time
from typing import Any, Callable, Mapping
from urllib.parse import urlparse

from src.metadata_http_transport_v1 import DisabledByDefaultHttpTransport, redact_headers
from src.metadata_operational_lock_v1 import OperationalLockManager
from src.metadata_schema_v1_3 import RequestSpec


TRANSPORT_FACTORY_VERSION = "metadata_source_transport_v3"
SOURCES = ("npm", "pypi", "github", "gitlab")
HOSTS = {
    "npm": "registry.npmjs.org", "pypi": "pypi.org",
    "github": "api.github.com", "gitlab": "gitlab.com",
}


@dataclass(frozen=True)
class SourceConfiguration:
    source_service: str
    auth_mode: str
    minimum_interval_seconds: float
    hidden_retries: int = 0


@dataclass(frozen=True)
class DispatchRequest:
    """Ephemeral request visible to Mock backends; never serialized."""
    specification: RequestSpec
    headers: Mapping[str, str]

    def __getattr__(self, name: str) -> Any:
        return getattr(self.specification, name)


def _sanitize_exception(exc: Exception, secret: str | None) -> Exception:
    if not secret or secret not in str(exc):
        return exc
    message = str(exc).replace(secret, "[REDACTED]")
    try:
        return type(exc)(message)
    except Exception:
        return RuntimeError(message)


class SourceSpecificTransportFactory:
    def __init__(
        self,
        lock_manager: OperationalLockManager,
        *,
        network_authorized: bool = False,
        github_token: str | None = None,
        minimum_intervals: Mapping[str, float] | None = None,
        offline_backends: Mapping[str, Callable[[DispatchRequest], Any]] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        utc_epoch: Callable[[], float] = time.time,
        sleeper: Callable[[float], None] = time.sleep,
    ):
        self.lock_manager = lock_manager
        self.network_authorized = bool(network_authorized)
        self.github_token = github_token
        self.monotonic, self.utc_epoch, self.sleeper = monotonic, utc_epoch, sleeper
        intervals = dict(minimum_intervals or {name: 1.0 for name in SOURCES})
        if set(intervals) != set(SOURCES) or any(float(v) < 0 for v in intervals.values()):
            raise ValueError("one nonnegative rate interval is required for every source")
        if offline_backends is not None and set(offline_backends) != set(SOURCES):
            raise ValueError("offline tests must provide exactly four source backends")
        self.configurations = {
            name: SourceConfiguration(
                name, "github_optional_token" if name == "github" and github_token else "anonymous",
                float(intervals[name]),
            ) for name in SOURCES
        }
        self.backends: dict[str, Callable[[DispatchRequest], Any]] = {}
        for source in SOURCES:
            headers = {"Authorization": f"Bearer {github_token}"} if source == "github" and github_token else {}
            if offline_backends is not None:
                self.backends[source] = offline_backends[source]
            else:
                http = DisabledByDefaultHttpTransport(
                    network_authorized=self.network_authorized, auth_headers=headers,
                    minimum_interval_seconds=0.0,
                )
                self.backends[source] = lambda dispatch, http=http: http(dispatch.specification)

    @classmethod
    def production(
        cls,
        lock_manager: OperationalLockManager,
        *,
        network_authorized: bool,
        minimum_intervals: Mapping[str, float],
        offline_backends: Mapping[str, Callable[[DispatchRequest], Any]] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        utc_epoch: Callable[[], float] = time.time,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> "SourceSpecificTransportFactory":
        return cls(
            lock_manager, network_authorized=network_authorized,
            github_token=os.environ.get("GITHUB_TOKEN") or None,
            minimum_intervals=minimum_intervals, offline_backends=offline_backends,
            monotonic=monotonic, utc_epoch=utc_epoch, sleeper=sleeper,
        )

    def _validate_request(self, request: RequestSpec) -> None:
        source = request.source_service
        if source not in SOURCES:
            raise ValueError(f"unsupported metadata source:{source}")
        parsed = urlparse(request.url)
        if request.method != "GET" or parsed.scheme != "https" or parsed.hostname != HOSTS[source]:
            raise ValueError(f"request endpoint does not match source:{source}")

    def __call__(self, request: RequestSpec) -> Any:
        self._validate_request(request)
        source = request.source_service
        headers = {"Authorization": f"Bearer {self.github_token}"} if source == "github" and self.github_token else {}
        with self.lock_manager.lock(f"source:{source}", scope="source", source_service=source) as handle:
            self.lock_manager.wait_and_record_dispatch(
                handle, source, self.configurations[source].minimum_interval_seconds,
                monotonic=self.monotonic, sleeper=self.sleeper, utc_epoch=self.utc_epoch,
            )
            handle.assert_owned()  # final fence immediately before the backend call
            try:
                return self.backends[source](DispatchRequest(request, headers))
            except Exception as exc:
                sanitized = _sanitize_exception(exc, self.github_token)
                if sanitized is exc:
                    raise
                raise sanitized from None

    def public_configuration(self) -> dict[str, Any]:
        result: dict[str, Any] = {"factory_version": TRANSPORT_FACTORY_VERSION, "sources": {}}
        for source, config in self.configurations.items():
            headers = {"Authorization": "[REDACTED]"} if source == "github" and self.github_token else {}
            result["sources"][source] = {
                "endpoint_host": HOSTS[source], "auth_mode": config.auth_mode,
                "minimum_interval_seconds": config.minimum_interval_seconds,
                "max_concurrent": 1, "persistent_fenced_lock": True,
                "hidden_retries": 0, "headers": redact_headers(headers),
            }
        return result


__all__ = [
    "DispatchRequest", "HOSTS", "SOURCES", "SourceConfiguration",
    "SourceSpecificTransportFactory", "TRANSPORT_FACTORY_VERSION",
]
