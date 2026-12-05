"""TLS-EOF normalization successor for the production source transport.

The scientific Collector/Parser identity deliberately remains v1.8.  This
operational successor only unwraps ``URLError(reason=SSLEOFError)`` so the
existing durable Collector retry state machine can classify it as ``tls``.
Certificate-verification failures and every other URL error remain wrapped
and therefore fail closed instead of being treated as transient TLS errors.
"""
from __future__ import annotations

import ssl
import socket
from typing import Any
from urllib.error import URLError

from src.metadata_source_transport_v3 import (
    DispatchRequest,
    HOSTS,
    SOURCES,
    SourceConfiguration,
    SourceSpecificTransportFactory as _V3Factory,
    _sanitize_exception,
)


TRANSPORT_FACTORY_VERSION = "metadata_source_transport_v4_tls_eof_successor_candidate"


def normalize_url_transport_exception(exc: Exception) -> Exception:
    """Return only the narrowly approved retry-classifiable TLS EOF reason."""
    if not isinstance(exc, URLError):
        return exc
    reason = exc.reason
    if isinstance(reason, ssl.SSLCertVerificationError):
        return exc
    if isinstance(reason, (ssl.SSLEOFError, TimeoutError, socket.timeout)):
        return reason
    return exc


class SourceSpecificTransportFactory(_V3Factory):
    """V3 transport with narrow URL-error normalization before Collector."""

    def __call__(self, request) -> Any:
        self._validate_request(request)
        source = request.source_service
        headers = {
            "Authorization": f"Bearer {self.github_token}"
        } if source == "github" and self.github_token else {}
        with self.lock_manager.lock(
            f"source:{source}", scope="source", source_service=source
        ) as handle:
            self.lock_manager.wait_and_record_dispatch(
                handle,
                source,
                self.configurations[source].minimum_interval_seconds,
                monotonic=self.monotonic,
                sleeper=self.sleeper,
                utc_epoch=self.utc_epoch,
            )
            handle.assert_owned()
            try:
                return self.backends[source](DispatchRequest(request, headers))
            except Exception as exc:
                sanitized = _sanitize_exception(exc, self.github_token)
                normalized = normalize_url_transport_exception(sanitized)
                if normalized is exc:
                    raise
                if normalized is sanitized:
                    raise normalized from None
                raise normalized from exc

    def public_configuration(self) -> dict[str, Any]:
        value = super().public_configuration()
        value["factory_version"] = TRANSPORT_FACTORY_VERSION
        value["tls_url_error_policy"] = {
            "retryable_unwrap": "URLError.reason=SSLEOFError",
            "timeout_unwrap": "URLError.reason=TimeoutError/socket.timeout",
            "certificate_verification": "FAIL_CLOSED_NOT_TRANSIENT",
            "other_url_errors": "UNCHANGED",
        }
        return value


__all__ = [
    "DispatchRequest",
    "HOSTS",
    "SOURCES",
    "SourceConfiguration",
    "SourceSpecificTransportFactory",
    "TRANSPORT_FACTORY_VERSION",
    "normalize_url_transport_exception",
]
