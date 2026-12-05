from __future__ import annotations

import unittest

from src.metadata_http_transport_v1 import DisabledByDefaultHttpTransport, redact_headers
from src.metadata_public_adapter import adapt_registry_document, adapt_repository_document
from src.metadata_repository_resolution_v2 import normalize_repository_url
from src.metadata_schema_v1_3 import build_metadata_request
from src.metadata_transport_errors import classify_transport_exception


class MetadataPublicTests(unittest.TestCase):
    def test_npm_adapter(self):
        record = adapt_registry_document("npm", {
            "name": "pkg", "description": "desc", "readme": "readme", "license": "MIT",
            "maintainers": [{"name": "alice", "email": "a@example.test"}],
            "repository": {"url": "git+https://github.com/acme/pkg.git"},
            "homepage": "https://example.test", "versions": {"1.0.0": {}},
        })
        self.assertEqual(record["package_name_observed"], "pkg")
        self.assertEqual(record["versions_count_proxy"], 1)

    def test_pypi_adapter(self):
        record = adapt_registry_document("pypi", {
            "info": {"name": "pkg", "summary": "desc", "description": "readme", "project_urls": {"Source": "https://github.com/acme/pkg"}},
            "releases": {"1.0": [{"upload_time_iso_8601": "2024-01-01T00:00:00Z"}]},
        })
        self.assertEqual(record["package_name_observed"], "pkg")
        self.assertEqual(len(record["repository_candidates"]), 1)

    def test_github_adapter_and_repository_normalization(self):
        record = adapt_repository_document("github", {"full_name": "acme/pkg", "pushed_at": "2024-01-01T00:00:00Z"})
        self.assertEqual(record["repository_pushed_at_mapping_status"], "DIRECT_PUBLIC_FIELD")
        self.assertEqual(normalize_repository_url("git+https://github.com/acme/pkg.git")["status"], "VALID")

    def test_public_request_identity_and_credential_redaction(self):
        request = build_metadata_request("npm", registry="npm", package_name="@scope/Package")
        self.assertEqual(request.method, "GET")
        self.assertEqual(request.url, "https://registry.npmjs.org/@scope%2Fpackage")
        self.assertEqual(redact_headers({"Authorization": "secret", "Accept": "application/json"}), {
            "Authorization": "[REDACTED]", "Accept": "application/json",
        })

    def test_transport_is_disabled_by_default_and_has_no_hidden_retries(self):
        transport = DisabledByDefaultHttpTransport(minimum_interval_seconds=0)
        self.assertEqual(transport.public_configuration()["hidden_retries"], 0)
        request = build_metadata_request("pypi", registry="pypi", package_name="example")
        with self.assertRaisesRegex(RuntimeError, "explicit authorization required"):
            transport(request)

    def test_transport_error_classification(self):
        self.assertEqual(classify_transport_exception(TimeoutError("synthetic")), "timeout")
        self.assertIsNone(classify_transport_exception(ValueError("synthetic")))


if __name__ == "__main__":
    unittest.main()
