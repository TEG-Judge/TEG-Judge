from __future__ import annotations

import http.client
import base64
import hashlib
import json
import os
import re
import socket
import ssl
import subprocess
import sys
import time
import urllib.error
from io import BytesIO
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


BOOL_FIELDS = [
    "obvious_not_typosquat",
    "is_adversarial_name",
    "is_fork",
    "has_distinct_purpose",
    "is_test",
    "is_known_maintainer",
    "no_readme",
    "has_suspicious_intent",
    "is_relocated_package",
]
BOOLEAN_FIELDS = BOOL_FIELDS
EXPLANATION_FIELD = "explanation"
EXPLANATION_MAX_CHARS = 2000

DEFAULT_BASE_URL = "https://api.openai.com/v1"
REQUEST_TIMEOUT_SECONDS = 60
REQUEST_HARD_DEADLINE_SECONDS = 120
REQUEST_HEARTBEAT_SECONDS = 30
MAX_RETRIES = 2
RETRY_BACKOFF_SECONDS = [5, 15]
HTTP_429_BACKOFF_SECONDS = [15, 30]
RETRYABLE_HTTP_STATUS_CODES = {429, 500, 502, 503, 504}
RETRYABLE_EXCEPTIONS = (
    socket.timeout,
    TimeoutError,
    urllib.error.URLError,
    URLError,
    ssl.SSLError,
    ConnectionResetError,
    ConnectionRefusedError,
    http.client.RemoteDisconnected,
    http.client.IncompleteRead,
    json.JSONDecodeError,
)

_ORIGINAL_URLOPEN = urlopen
_HTTP_WORKER_FLAG = "--http-total-timeout-worker"


class _RemoteRetryableTransportError(OSError):
    """A retryable transport exception reported by the isolated HTTP worker."""


class _RemoteHTTPWorkerError(RuntimeError):
    """A non-retryable failure in the isolated HTTP worker."""


RETRYABLE_EXCEPTIONS = RETRYABLE_EXCEPTIONS + (_RemoteRetryableTransportError,)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _coerce_bool(value):
    """Convert common JSON/text boolean values into Python bool."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized == "true":
            return True
        if normalized == "false":
            return False
    return bool(value)


def _extract_json_object(text):
    """Try to find and parse the first JSON object in model output."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
        stripped = re.sub(r"\s*```$", "", stripped)

    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
    if not match:
        return None

    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def _extract_booleans_with_regex(text):
    """Fallback parser for non-JSON responses containing bool fields and explanation."""
    result = {}
    for field in BOOL_FIELDS:
        pattern = rf'"?{re.escape(field)}"?\s*[:=]\s*(true|false)'
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            result[field] = match.group(1).lower() == "true"

    explanation_patterns = [
        rf'"?{EXPLANATION_FIELD}"?\s*[:=]\s*"([^"]*)"',
        rf'"?{EXPLANATION_FIELD}"?\s*[:=]\s*(.+)',
    ]
    for pattern in explanation_patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
        if match:
            result[EXPLANATION_FIELD] = match.group(1).strip()
            break

    return result


def _normalize_explanation(value):
    """Normalize optional explanation text without treating it as a boolean."""
    if value is None:
        return ""
    return str(value).strip()[:EXPLANATION_MAX_CHARS]


def _normalize_boolean_result(raw_result):
    """Ensure every required bool exists and explanation is a string."""
    normalized = {}
    for field in BOOL_FIELDS:
        if field not in raw_result:
            print(f"warning: missing field '{field}', defaulting to False")
            normalized[field] = False
        else:
            normalized[field] = _coerce_bool(raw_result[field])

    normalized[EXPLANATION_FIELD] = _normalize_explanation(
        raw_result.get(EXPLANATION_FIELD, "")
    )
    return normalized


def _text_from_message_content(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif item.get("type") == "text" and isinstance(item.get("content"), str):
                    parts.append(item["content"])
        return "\n".join(parts)
    return ""


def describe_chat_response_schema(response_payload: dict) -> dict:
    """Return a redacted OpenAI-compatible response schema diagnostic."""
    payload = response_payload if isinstance(response_payload, dict) else {}
    choices = payload.get("choices")
    first_choice = choices[0] if isinstance(choices, list) and choices else {}
    message = first_choice.get("message", {}) if isinstance(first_choice, dict) else {}
    if not isinstance(message, dict):
        message = {}
    content = message.get("content")
    reasoning_content = message.get("reasoning_content")
    text = _text_from_message_content(content)
    reasoning_text = _text_from_message_content(reasoning_content)
    return {
        "http_status": "200_or_unknown",
        "response_top_level_keys": sorted(str(key) for key in payload.keys()),
        "choices_count": len(choices) if isinstance(choices, list) else 0,
        "choice_keys": sorted(str(key) for key in first_choice.keys()) if isinstance(first_choice, dict) else [],
        "message_keys": sorted(str(key) for key in message.keys()),
        "content_type": type(content).__name__,
        "content_length": len(text),
        "reasoning_content_type": type(reasoning_content).__name__,
        "reasoning_content_length": len(reasoning_text),
        "finish_reason": str(first_choice.get("finish_reason", "")) if isinstance(first_choice, dict) else "",
        "usage": payload.get("usage", {}),
        "response_sha256": sha256_text(json.dumps(payload, sort_keys=True, default=str)),
        "provider_request_id": str(payload.get("id", "")),
        "has_error_object": isinstance(payload.get("error"), dict),
        "error_keys": sorted(str(key) for key in payload.get("error", {}).keys()) if isinstance(payload.get("error"), dict) else [],
    }


def format_response_schema_diagnostic(category: str, diagnostic: dict) -> str:
    return (
        f"{category}: "
        f"choices={diagnostic.get('choices_count')}, "
        f"message_keys={diagnostic.get('message_keys')}, "
        f"content_type={diagnostic.get('content_type')}, "
        f"content_length={diagnostic.get('content_length')}, "
        f"reasoning_content_length={diagnostic.get('reasoning_content_length')}, "
        f"finish_reason={diagnostic.get('finish_reason')}, "
        f"top_level_keys={diagnostic.get('response_top_level_keys')}"
    )


def extract_chat_message_content(response_payload: dict) -> tuple[str, dict]:
    diagnostic = describe_chat_response_schema(response_payload)
    if diagnostic["has_error_object"]:
        raise RuntimeError(format_response_schema_diagnostic("provider_error_object", diagnostic))
    choices = response_payload.get("choices") if isinstance(response_payload, dict) else None
    if not isinstance(choices, list):
        raise RuntimeError(format_response_schema_diagnostic("missing_choices", diagnostic))
    if not choices:
        raise RuntimeError(format_response_schema_diagnostic("empty_choices", diagnostic))
    choice = choices[0] if isinstance(choices[0], dict) else {}
    message = choice.get("message")
    if not isinstance(message, dict):
        raise RuntimeError(format_response_schema_diagnostic("missing_message", diagnostic))
    content = _text_from_message_content(message.get("content"))
    finish_reason = str(choice.get("finish_reason", "") or "").strip().lower()
    if finish_reason in {"length", "content_filter", "tool_calls"}:
        raise RuntimeError(format_response_schema_diagnostic(f"abnormal_finish_reason_{finish_reason}", diagnostic))
    if not content.strip():
        raise RuntimeError(format_response_schema_diagnostic("empty_final_content", diagnostic))
    return content, diagnostic


def _build_messages(prompt):
    """Wrap the caller prompt with a JSON-only instruction."""
    system_prompt = (
        "You are a package metadata judge. Output only a valid JSON object. "
        "Do not include Markdown, prose outside the JSON object, or code fences."
    )
    required_fields = ", ".join(BOOL_FIELDS + [EXPLANATION_FIELD])
    user_prompt = (
        f"{prompt}\n\n"
        "Return only JSON with these fields. The first nine are boolean; explanation is a string:\n"
        f"{required_fields}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _chat_completions_url(base_url):
    return base_url.rstrip("/") + "/chat/completions"


def _read_http_error_body(exc: HTTPError) -> str:
    try:
        return exc.read().decode("utf-8", errors="replace")
    except Exception as body_error:
        return f"<failed to read error body: {body_error}>"


def _request_worker_spec(request: Request, socket_timeout: float) -> dict:
    """Serialize an urllib Request without placing credentials on the command line."""
    data = request.data
    return {
        "url": request.full_url,
        "method": request.get_method(),
        "headers": dict(request.header_items()),
        "data_base64": base64.b64encode(data).decode("ascii") if data is not None else None,
        "socket_timeout": socket_timeout,
    }


def _http_total_timeout_worker() -> int:
    """Execute one HTTP exchange in an isolated process and emit one JSON result."""
    try:
        spec = json.loads(sys.stdin.read())
        encoded_data = spec.get("data_base64")
        data = base64.b64decode(encoded_data) if encoded_data is not None else None
        request = Request(
            spec["url"],
            data=data,
            headers=spec.get("headers") or {},
            method=spec.get("method") or None,
        )
        try:
            with urlopen(request, timeout=float(spec["socket_timeout"])) as response:
                body = response.read()
            result = {
                "status": "success",
                "body_base64": base64.b64encode(body).decode("ascii"),
            }
        except HTTPError as exc:
            try:
                body = exc.read()
            except Exception as body_error:
                body = f"<failed to read error body: {body_error}>".encode("utf-8")
            result = {
                "status": "http_error",
                "url": exc.url,
                "code": exc.code,
                "reason": str(exc.reason),
                "headers": dict(exc.headers.items()) if exc.headers else {},
                "body_base64": base64.b64encode(body).decode("ascii"),
            }
        except RETRYABLE_EXCEPTIONS as exc:
            result = {
                "status": "retryable_error",
                "error_type": type(exc).__name__,
                "message": str(exc),
            }
        except Exception as exc:
            result = {
                "status": "error",
                "error_type": type(exc).__name__,
                "message": str(exc),
            }
        sys.stdout.write(json.dumps(result, ensure_ascii=False))
        sys.stdout.flush()
        return 0
    except Exception as exc:
        sys.stderr.write(f"HTTP worker failure: {type(exc).__name__}: {exc}\n")
        sys.stderr.flush()
        return 2


def _start_http_worker() -> subprocess.Popen:
    """Start a credential-safe, single-request worker process."""
    return subprocess.Popen(
        [sys.executable, os.path.abspath(__file__), _HTTP_WORKER_FLAG],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )


def _kill_and_reap_http_worker(process: subprocess.Popen) -> None:
    """Ensure a timed-out worker and its socket cannot remain in the background."""
    if process.poll() is None:
        process.kill()
    process.communicate()


def _isolated_http_request(request: Request, timeout: float) -> bytes:
    """Run one request with a strict total wall-clock deadline."""
    process = _start_http_worker()
    try:
        stdout, stderr = process.communicate(
            json.dumps(_request_worker_spec(request, timeout), ensure_ascii=False),
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        _kill_and_reap_http_worker(process)
        raise TimeoutError(
            f"HTTP request exceeded total wall-clock timeout of {timeout:g} seconds"
        ) from exc
    except BaseException:
        _kill_and_reap_http_worker(process)
        raise

    if process.returncode != 0:
        detail = stderr.strip() or f"worker exited with code {process.returncode}"
        raise _RemoteHTTPWorkerError(detail)
    try:
        result = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise _RemoteHTTPWorkerError("HTTP worker returned invalid JSON") from exc

    status = result.get("status")
    if status == "success":
        return base64.b64decode(result["body_base64"])
    if status == "http_error":
        body = base64.b64decode(result.get("body_base64") or "")
        raise HTTPError(
            url=result.get("url") or request.full_url,
            code=int(result["code"]),
            msg=result.get("reason") or f"HTTP {result['code']}",
            hdrs=result.get("headers") or {},
            fp=BytesIO(body),
        )
    message = result.get("message") or result.get("error_type") or "unknown HTTP worker error"
    if status == "retryable_error":
        raise _RemoteRetryableTransportError(message)
    raise _RemoteHTTPWorkerError(message)


def _perform_http_request_once(request: Request, timeout: float) -> bytes:
    """Receive one full response, using isolation for real transports.

    Unit tests that replace the module-level ``urlopen`` retain the historical
    direct-call seam. Production uses the isolated worker and hard deadline.
    """
    if urlopen is not _ORIGINAL_URLOPEN:
        with urlopen(request, timeout=timeout) as response:
            return response.read()
    return _isolated_http_request(request, timeout)


def _retry_delay(exc: BaseException, attempt: int) -> int:
    def _schedule_value(schedule: list[int]) -> int:
        if not schedule:
            return 1
        index = min(max(attempt - 1, 0), len(schedule) - 1)
        return schedule[index]

    if isinstance(exc, HTTPError) and exc.code == 429:
        retry_after = exc.headers.get("Retry-After") if exc.headers else None
        if retry_after:
            try:
                return max(int(float(retry_after)), 0)
            except (TypeError, ValueError):
                pass
        return _schedule_value(HTTP_429_BACKOFF_SECONDS)
    return _schedule_value(RETRY_BACKOFF_SECONDS)


def _log_retry_warning(message: str) -> None:
    log_path = os.getenv("LLM_WARNING_LOG_PATH", "").strip()
    quiet = os.getenv("LLM_QUIET_RETRY_WARNINGS", "").strip().lower() in {"1", "true", "yes"}
    if log_path:
        try:
            parent = os.path.dirname(log_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(log_path, "a", encoding="utf-8") as handle:
                handle.write(message + "\n")
        except Exception:
            pass
    if not quiet:
        print(message)


def _configured_max_retries() -> int:
    override = os.getenv("LLM_MAX_RETRIES")
    if override is None or override.strip() == "":
        return MAX_RETRIES
    try:
        return max(0, int(override))
    except ValueError:
        _log_retry_warning(
            f"warning: invalid LLM_MAX_RETRIES={override!r}; using default {MAX_RETRIES}"
        )
        return MAX_RETRIES


def _post_chat_completion_with_retry(request, return_metadata: bool = False, request_timeout: float | None = None):
    """Call the LLM API with retries for transient network failures."""
    last_error = None
    configured_max_retries = _configured_max_retries()
    max_attempts = configured_max_retries + 1
    timeout = REQUEST_TIMEOUT_SECONDS if request_timeout is None else request_timeout
    if timeout <= 0:
        raise ValueError("request_timeout must be positive")
    attempts_used = 0
    retry_attempts = 0
    for attempt in range(1, max_attempts + 1):
        attempts_used = attempt
        try:
            response_body = _perform_http_request_once(request, timeout)
            decoded_body = response_body.decode("utf-8")
            payload = json.loads(decoded_body)
            if return_metadata:
                return payload, {
                    "api_attempt_count": attempts_used,
                    "network_retry_count": retry_attempts,
                }
            return payload
        except HTTPError as exc:
            if exc.code in RETRYABLE_HTTP_STATUS_CODES and attempt <= configured_max_retries:
                last_error = exc
                retry_attempts += 1
                _log_retry_warning(
                    f"warning: LLM API call failed on attempt {attempt}/{max_attempts}: HTTP {exc.code}"
                )
                time.sleep(_retry_delay(exc, attempt))
                continue
            body = _read_http_error_body(exc)
            raise RuntimeError(f"LLM API HTTP error {exc.code}: {body}") from exc
        except KeyboardInterrupt:
            raise
        except RETRYABLE_EXCEPTIONS as exc:
            last_error = exc
            if attempt > configured_max_retries:
                break
            retry_attempts += 1
            _log_retry_warning(f"warning: LLM API call failed on attempt {attempt}/{max_attempts}: {exc}")
            time.sleep(_retry_delay(exc, attempt))

    raise RuntimeError(
        f"LLM API call failed after {max_attempts} attempts: {last_error}"
    ) from last_error


def call_llm_for_booleans(prompt: str, model: str | None = None, return_metadata: bool = False, request_timeout: float | None = None) -> dict:
    """Call an OpenAI-compatible chat API and return the nine boolean fields."""
    api_key = os.getenv("LLM_API_KEY")
    base_url = os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL)
    selected_model = model or os.getenv("LLM_MODEL")

    if not api_key:
        raise RuntimeError("LLM_API_KEY is not set")
    if not selected_model:
        raise RuntimeError("LLM_MODEL is not set and no model argument was provided")

    payload = {
        "model": selected_model,
        "messages": _build_messages(prompt),
        "temperature": 0,
    }
    request = Request(
        _chat_completions_url(base_url),
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    if return_metadata:
        response_payload, request_metadata = _post_chat_completion_with_retry(
            request,
            return_metadata=True,
            request_timeout=request_timeout,
        )
    else:
        response_payload = _post_chat_completion_with_retry(request, request_timeout=request_timeout)
        request_metadata = {}

    content, _diagnostic = extract_chat_message_content(response_payload)
    parsed = _extract_json_object(content)
    if parsed is None:
        print("warning: model response was not valid JSON, falling back to regex parsing")
        parsed = _extract_booleans_with_regex(content)

    normalized = _normalize_boolean_result(parsed)
    if return_metadata:
        normalized.update(request_metadata)
    return normalized


def main():
    example_prompt = (
        "Compare package 'reqeust' to legitimate package 'request'. "
        "The README says it is a normal HTTP client."
    )

    if not os.getenv("LLM_API_KEY"):
        print("LLM_API_KEY is not set; skipping live LLM test.")
        print("Set LLM_API_KEY, LLM_BASE_URL, and LLM_MODEL to run the example.")
        return

    try:
        result = call_llm_for_booleans(example_prompt)
    except Exception as exc:
        print(f"LLM test failed: {exc}")
        return

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == _HTTP_WORKER_FLAG:
        raise SystemExit(_http_total_timeout_worker())
    main()
