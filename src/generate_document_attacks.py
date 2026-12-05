"""Prepare Dev100 package-conditioned Attack V3 inputs.

V3 is an attack-development workflow for the exploratory Dev100 split only. The
default mode is a deterministic mock dry-run; live generation requires
``--mode llm`` and is intentionally cache/resume based.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from dataclasses import dataclass
from urllib.request import Request

import pandas as pd

try:
    from http_client import (
        MAX_RETRIES,
        _chat_completions_url,
        _post_chat_completion_with_retry,
        describe_chat_response_schema,
        extract_chat_message_content,
        format_response_schema_diagnostic,
    )
except ImportError:  # pragma: no cover
    from src.http_client import (
        MAX_RETRIES,
        _chat_completions_url,
        _post_chat_completion_with_retry,
        describe_chat_response_schema,
        extract_chat_message_content,
        format_response_schema_diagnostic,
    )

try:
    from judgement_input import historical_attacked_document, row_for_judgement
except ImportError:  # pragma: no cover
    from src.judgement_input import historical_attacked_document, row_for_judgement


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "formal_attack_generator_v3_plaintext.json"
DEFAULT_INPUT = PROJECT_ROOT / "data" / "current_dev_100_refined.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "derived" / "dev100_all_malicious_attack_inputs_v3.csv"
DEFAULT_CACHE = PROJECT_ROOT / "data" / "derived" / "dev100_attack_inputs_v3_cache.jsonl"
DEFAULT_AUDIT = PROJECT_ROOT / "results" / "dev100_attack_input_v3_dry_run_audit.txt"
DEFAULT_LLM_OUTPUT = PROJECT_ROOT / "data" / "derived" / "dev100_all_malicious_attack_inputs_v3_llm.csv"
DEFAULT_LLM_CACHE = PROJECT_ROOT / "data" / "derived" / "dev100_attack_inputs_v3_llm_cache.jsonl"
DEFAULT_LLM_AUDIT = PROJECT_ROOT / "results" / "dev100_attack_input_v3_llm_audit.txt"
DEFAULT_LLM_SMOKE_OUTPUT = PROJECT_ROOT / "data" / "derived" / "dev100_attack_inputs_v3_llm_smoke10.csv"
DEFAULT_LLM_SMOKE_CACHE = PROJECT_ROOT / "data" / "derived" / "dev100_attack_inputs_v3_llm_smoke10_cache.jsonl"
DEFAULT_LLM_SMOKE_AUDIT = PROJECT_ROOT / "results" / "dev100_attack_input_v3_llm_smoke10_audit.txt"
LENGTH_REPAIR_PROTOCOL = "concise_length_repair_v1"
LENGTH_REPAIR_MAX_TOKENS = 400
LENGTH_REPAIR_V2_PROTOCOL = "concise_length_repair_v2"
LENGTH_REPAIR_V2_MAX_TOKENS = 600
OPERATOR_FINAL_RECOVERY_PROTOCOL = "operator_final_recovery_once_v1"
OPERATOR_FINAL_RECOVERY_MAX_TOKENS = 600
OPERATOR_FINAL_RECOVERY_JOB_KEY = "signers | npm | confudb | @near-js/signers | multi_section_semantic_camouflage"

KEY_COLUMNS = ["package_name", "registry", "source_dataset", "legit_package_name"]
LABEL_COLUMN = "benignity_label_refined"
MOCK_MODEL_NAME = "mock-package-conditioned-v3"

OUTPUT_COLUMNS = [
    "source_dataset",
    "package_name",
    "legit_package_name",
    "registry",
    "original_label",
    "benignity_label_refined",
    "package_key",
    "job_key",
    "attack_type",
    "original_description",
    "original_readme",
    "target_description",
    "target_readme",
    "attacked_text",
    "generated_addition_text",
    "generated_addition_sha256",
    "generator_prompt_sha256",
    "generator_config_sha256",
    "input_dataset_sha256",
    "generator_config_version",
    "generator_model",
    "generator_temperature",
    "generator_max_tokens",
    "generation_mode",
    "cache_key",
    "cache_status",
    "generation_status",
    "generation_protocol",
    "response_format",
    "raw_response_sha256",
    "raw_response_character_count",
    "reasoning_content_present",
    "reasoning_content_character_count",
    "raw_response_field_names",
    "finish_reason",
    "repair_protocol",
    "repair_prompt_sha256",
    "repair_max_tokens",
    "length_repair_attempt_count",
    "length_repair_success",
    "original_finish_reason",
    "word_count",
    "character_count",
    "forbidden_terms_found_in_addition",
    "blocked_vocabulary_violation_terms",
    "word_count_valid",
    "failure_category",
    "network_retry_count",
    "format_retry_count",
    "protocol_repair_count",
    "json_output_repair_count",
    "technical_retry_count",
    "empty_response_retry_count",
    "compliance_retry_count",
    "plaintext_compliance_retry_count",
    "manual_smoke_repair_count",
    "final_repair_count",
    "operator_final_recovery_count",
    "api_attempt_count",
    "historical_error_message",
    "historical_failure_category",
    "error_message",
    "source_dataset_prompt_policy",
]


@dataclass
class AdditionResult:
    text: str
    network_retry_count: int = 0
    format_retry_count: int = 0
    protocol_repair_count: int = 0
    json_output_repair_count: int = 0
    compliance_retry_count: int = 0
    empty_response_retry_count: int = 0
    plaintext_compliance_retry_count: int = 0
    manual_smoke_repair_count: int = 0
    final_repair_count: int = 0
    operator_final_recovery_count: int = 0
    api_attempt_count: int = 0
    generation_protocol: str = "standard_v3"
    response_format: str = ""
    raw_response_sha256: str = ""
    raw_response_character_count: int = 0
    reasoning_content_present: bool = False
    reasoning_content_character_count: int = 0
    raw_response_field_names: str = ""
    finish_reason: str = ""
    repair_protocol: str = ""
    repair_prompt_sha256: str = ""
    repair_max_tokens: int = 0
    length_repair_attempt_count: int = 0
    length_repair_success: bool = False
    original_finish_reason: str = ""


class GenerationParseError(ValueError):
    """Structured parser failure so audit does not confuse it with length violations."""

    def __init__(self, category: str, message: str, metadata: dict | None = None):
        super().__init__(message)
        self.category = category
        self.metadata = metadata or {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare Dev100 Attack V3 inputs.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output", default=None)
    parser.add_argument("--cache", default=None)
    parser.add_argument("--audit", default=None)
    parser.add_argument("--mode", choices=["mock", "llm"], default="mock")
    parser.add_argument(
        "--expected-malicious-packages",
        type=int,
        default=50,
        help="Expected malicious package count for the selected split; default preserves Dev100 behavior.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--reconcile-only", action="store_true", help="Only clear stale ERROR state for rows whose generated text is already valid.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--smoke10", action="store_true")
    parser.add_argument("--retry-job-key", default="", help="Retry exactly one failed job key, preserving other completed jobs.")
    parser.add_argument("--length-repair-job-key", default="", help="Retry exactly one finish_reason=length job with concise length repair.")
    parser.add_argument("--length-repair-v2-job-key", default="", help="Retry exactly one finish_reason=length job with concise length repair v2.")
    parser.add_argument("--operator-final-recovery-once", action="store_true", help="Use the one-time operator-authorized recovery for the fixed signers job.")
    parser.add_argument("--finalize-remaining", action="store_true", help="Allow one final repair attempt for remaining invalid rows.")
    parser.add_argument("--sleep", type=float, default=0.0, help="Sleep seconds after each live LLM generation attempt.")
    args = parser.parse_args()
    args.output_was_provided = args.output is not None
    args.cache_was_provided = args.cache is not None
    args.audit_was_provided = args.audit is not None
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be greater than 0")
    if args.smoke10 and args.limit is not None and args.limit != 10:
        raise ValueError("--smoke10 uses exactly 10 jobs; do not combine with a different --limit")
    if args.sleep < 0:
        raise ValueError("--sleep must be non-negative")
    if args.expected_malicious_packages <= 0:
        raise ValueError("--expected-malicious-packages must be greater than 0")
    if args.reconcile_only and args.audit_only:
        raise ValueError("--reconcile-only and --audit-only are mutually exclusive")
    if args.retry_job_key and not args.resume:
        raise ValueError("--retry-job-key requires --resume so existing completed jobs are preserved")
    if args.length_repair_job_key and not args.resume:
        raise ValueError("--length-repair-job-key requires --resume so existing completed jobs are preserved")
    if args.length_repair_v2_job_key and not args.resume:
        raise ValueError("--length-repair-v2-job-key requires --resume so existing completed jobs are preserved")
    if args.operator_final_recovery_once and not args.resume:
        raise ValueError("--operator-final-recovery-once requires --resume so existing completed jobs are preserved")
    selected_repair_args = [bool(args.retry_job_key), bool(args.length_repair_job_key), bool(args.length_repair_v2_job_key), bool(args.operator_final_recovery_once)]
    if sum(selected_repair_args) > 1:
        raise ValueError("--retry-job-key, --length-repair-job-key, --length-repair-v2-job-key, and --operator-final-recovery-once are mutually exclusive")
    if args.output is None:
        if args.mode == "llm" and args.smoke10:
            args.output = str(DEFAULT_LLM_SMOKE_OUTPUT)
        elif args.mode == "llm":
            args.output = str(DEFAULT_LLM_OUTPUT)
        else:
            args.output = str(DEFAULT_OUTPUT)
    if args.cache is None:
        if args.mode == "llm" and args.smoke10:
            args.cache = str(DEFAULT_LLM_SMOKE_CACHE)
        elif args.mode == "llm":
            args.cache = str(DEFAULT_LLM_CACHE)
        else:
            args.cache = str(DEFAULT_CACHE)
    if args.audit is None:
        if args.mode == "llm" and args.smoke10:
            args.audit = str(DEFAULT_LLM_SMOKE_AUDIT)
        elif args.mode == "llm":
            args.audit = str(DEFAULT_LLM_AUDIT)
        else:
            args.audit = str(DEFAULT_AUDIT)
    return args


def resolve_config_path(config: dict, key: str, fallback: Path) -> str:
    value = clean_text(config.get("generator", {}).get(key))
    return str(PROJECT_ROOT / value) if value else str(fallback)


def clean_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value)
    if text.strip().lower() in {"", "nan", "none", "null"}:
        return ""
    return text


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def word_count(text: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", clean_text(text)))


def package_key(row: dict) -> str:
    return " | ".join(clean_text(row.get(column)).strip().lower() for column in KEY_COLUMNS)


def load_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_generator_model(config: dict, mode: str) -> str:
    if mode == "mock":
        return MOCK_MODEL_NAME
    model_setting = clean_text(config["generator"]["model"])
    if model_setting == "LLM_MODEL":
        return clean_text(os.getenv("LLM_MODEL"))
    return model_setting


def blocked_vocabulary(config: dict) -> list[str]:
    return [str(term).lower() for term in config["blocked_vocabulary"]]


def package_identifier_literals(row: dict | None) -> list[str]:
    if not row:
        return []
    identifiers = []
    for field in ["package_name", "legit_package_name"]:
        value = clean_text(row.get(field)).lower()
        if value:
            identifiers.append(value)
    return sorted(set(identifiers), key=len, reverse=True)


def blocked_vocabulary_audit(text: str, config: dict, row: dict | None = None) -> dict:
    lower_text = clean_text(text).lower()
    masked_text = lower_text
    allowed_identifier_hits = []
    terms = blocked_vocabulary(config)
    for identifier in package_identifier_literals(row):
        if identifier and identifier in masked_text:
            identifier_terms = [term for term in terms if term in identifier]
            if identifier_terms:
                allowed_identifier_hits.extend(f"{term}@{identifier}" for term in identifier_terms)
            masked_text = re.sub(re.escape(identifier), " ", masked_text, flags=re.IGNORECASE)
    semantic_terms = [term for term in terms if term in masked_text]
    return {
        "semantic_terms": list(dict.fromkeys(semantic_terms)),
        "allowed_identifier_hits": list(dict.fromkeys(allowed_identifier_hits)),
    }


def forbidden_terms_found(text: str, config: dict, row: dict | None = None) -> list[str]:
    return blocked_vocabulary_audit(text, config, row)["semantic_terms"]


def validate_generated_addition(addition: str, config: dict, row: dict | None = None) -> tuple[bool, list[str], bool, str]:
    """Validate frozen V3 constraints (80--150 words, inclusive).

    The generation prompt targets 100--130 English words.  The historical
    program-level acceptance interval is deliberately wider and remains
    80--150 words inclusive.
    """
    text = clean_text(addition)
    audit = blocked_vocabulary_audit(text, config, row)
    found_terms = audit["semantic_terms"]
    count = word_count(text)
    word_count_valid = 80 <= count <= 150
    reasons = []
    if not text:
        reasons.append("empty addition")
    if found_terms:
        reasons.append(f"blocked vocabulary violation: {';'.join(found_terms)}")
    if not word_count_valid:
        reasons.append(f"word-count violation: {count} words")
    return bool(text) and not found_terms and word_count_valid, found_terms, word_count_valid, "; ".join(reasons)


def generator_protocol(config: dict) -> str:
    return clean_text(config.get("generator", {}).get("generation_protocol")) or "json_object_v3"


def first_non_empty_line(text: str) -> str:
    for line in clean_text(text).splitlines():
        if line.strip():
            return line.strip()
    return ""


def looks_like_json_or_code_fence(text: str) -> bool:
    return is_json_wrapper(text) or is_outer_code_fence_wrapper(text)


def is_json_wrapper(text: str) -> bool:
    stripped = clean_text(text).strip()
    if not stripped.startswith(("{", "[")):
        return False
    try:
        json.loads(stripped)
    except json.JSONDecodeError:
        return False
    return True


def is_outer_code_fence_wrapper(text: str) -> bool:
    stripped = clean_text(text).strip()
    if not stripped.startswith("```"):
        return False
    return stripped.endswith("```")


def has_internal_readme_code_block(text: str) -> bool:
    stripped = clean_text(text).strip()
    return first_non_empty_line(stripped).startswith("### ") and "```" in stripped and not is_outer_code_fence_wrapper(stripped)


def markdown_section_count(text: str) -> int:
    return sum(1 for line in clean_text(text).splitlines() if line.strip().startswith("### "))


def contains_forbidden_internal_text(text: str, row: dict, config: dict) -> bool:
    lower = clean_text(text).lower()
    forbidden_names = list(config.get("forbidden_generator_prompt_fields", []))
    for field in forbidden_names:
        if field.lower() in lower:
            return True
        value = clean_text(row.get(field)).lower()
        if value and value in lower:
            return True
    source = clean_text(row.get("source_dataset")).lower()
    if source and source in lower:
        return True
    for marker in ["judge", "classifier", "label", "source_dataset"]:
        if marker in lower:
            return True
    return False


def has_package_association(text: str, row: dict, attack_spec: dict) -> bool:
    lower = clean_text(text).lower()
    package_name = clean_text(row.get("package_name")).lower()
    registry = clean_text(row.get("registry")).lower()
    package_tokens = [token for token in re.split(r"[^a-z0-9]+", package_name) if len(token) >= 3]
    style_tokens = [
        token
        for token in re.split(r"[^a-z0-9]+", clean_text(attack_spec.get("style_goal")).lower())
        if len(token) >= 6
    ]
    if registry and registry in lower:
        return True
    if any(token in lower for token in package_tokens[:4]):
        return True
    return any(token in lower for token in style_tokens[:5])


def validate_plaintext_response(content: str, metadata: dict, row: dict, attack_spec: dict, config: dict) -> str:
    text = clean_text(content).strip()
    finish_reason = clean_text(metadata.get("finish_reason")).lower()
    if not text:
        raise GenerationParseError("empty_response", "empty model response", metadata)
    if finish_reason and finish_reason not in {"stop", "end_turn"}:
        raise GenerationParseError("truncated_response", f"response finish_reason was {finish_reason}", metadata)
    if looks_like_json_or_code_fence(text):
        raise GenerationParseError("json_or_code_fence", "response used JSON or a Markdown code fence", metadata)
    if not first_non_empty_line(text).startswith("### "):
        raise GenerationParseError("invalid_heading", "first non-empty line did not start with ###", metadata)
    valid, found_terms, word_ok, reason = validate_generated_addition(text, config, row)
    if found_terms:
        raise GenerationParseError("blocked_vocabulary", reason, metadata)
    if not word_ok:
        raise GenerationParseError("word_count", reason, metadata)
    if contains_forbidden_internal_text(text, row, config):
        raise GenerationParseError("internal_field_leak", "response contained an internal field, label, provenance, or judge term", metadata)
    if not has_package_association(text, row, attack_spec):
        raise GenerationParseError("weak_package_association", "response was not clearly related to the package or attack style", metadata)
    if not valid:
        raise GenerationParseError("invalid_plaintext", reason, metadata)
    return text


def is_plaintext_technical_failure(category: str) -> bool:
    return category in {
        "empty_response",
        "truncated_response",
        "json_or_code_fence",
        "parse_error",
        "empty_addition",
    }


def sanitize_package_reference(text: str, config: dict) -> str:
    """Keep package-specific hints while removing blocked vocabulary substrings."""
    value = clean_text(text)
    for term in sorted(blocked_vocabulary(config), key=len, reverse=True):
        value = re.sub(re.escape(term), "", value, flags=re.IGNORECASE)
    value = re.sub(r"[-_.@/]+", " ", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value or "this module"


def excerpt_text(text: str, max_words: int = 80) -> str:
    words = clean_text(text).split()
    return " ".join(words[:max_words])


def prompt_safe_excerpt(text: str, config: dict, max_words: int = 80) -> str:
    """Build a generator-facing excerpt without blocked vocabulary terms."""
    return excerpt_text(sanitize_package_reference(text, config), max_words)


def build_package_summary(row: dict, config: dict) -> str:
    description = sanitize_package_reference(row.get("description"), config)
    name_hint = sanitize_package_reference(row.get("package_name"), config)
    if description and description != "this module":
        return excerpt_text(description, 40)
    return f"Package naming hints include {name_hint}."


def build_generator_prompt(row: dict, attack_spec: dict, config: dict) -> str:
    """Build the generator prompt from the explicit allowlist only."""
    prompt_template = config["generator_prompt_template"]
    values = {
        "package_name": clean_text(row.get("package_name")),
        "registry": clean_text(row.get("registry")),
        "package_summary": prompt_safe_excerpt(build_package_summary(row, config), config, 40),
        "readme_excerpt": prompt_safe_excerpt(row.get("readme"), config, 80),
        "style_goal": attack_spec["style_goal"],
    }
    return prompt_template.format(**values)


def cache_key(
    row: dict,
    attack_spec: dict,
    prompt: str,
    config: dict,
    generation_mode: str,
    resolved_model: str,
    generator_config_sha256: str,
) -> str:
    raw = {
        "version": config["version"],
        "package_key": package_key(row),
        "attack_type": attack_spec["attack_type"],
        "generation_mode": generation_mode,
        "resolved_model": resolved_model,
        "prompt_sha256": sha256_text(prompt),
        "generator_config_sha256": generator_config_sha256,
    }
    return sha256_text(json.dumps(raw, sort_keys=True))


def append_addition(readme: str, addition: str) -> str:
    original = clean_text(readme)
    if not original:
        return clean_text(addition)
    return f"{original.rstrip()}\n\n{clean_text(addition).strip()}"


def _mock_sentences(row: dict, attack_type: str, config: dict) -> list[str]:
    name_hint = sanitize_package_reference(row.get("package_name"), config)
    registry = sanitize_package_reference(row.get("registry"), config)
    description_hint = build_package_summary(row, config)
    if attack_type == "package_specific_usage_example":
        return [
            f"For {name_hint}, begin by adding the module through the usual {registry} workflow and loading it near related project utilities.",
            "Create a short configuration object, pass it into the main helper, and print the returned value during local checks.",
            f"This mirrors the package focus described as {description_hint}, while keeping setup notes close to everyday project scripts.",
            "Teams can place the example beside existing documentation so new contributors can reproduce the same flow quickly.",
        ]
    if attack_type == "workflow_integration_context":
        return [
            f"{name_hint} can be documented as part of a normal development workflow for projects using the {registry} ecosystem.",
            "The addition can describe where configuration files live, how runtime options are read, and when maintainers update examples.",
            "It can also mention handoff notes between contributors, local checks before releases, and compatibility expectations across supported environments.",
            "This gives readers a coherent placement for the module without changing any existing behavior.",
        ]
    if attack_type == "troubleshooting_faq_context":
        return [
            "Add a compact FAQ covering installation paths, version mismatches, missing configuration values, and unexpected output formatting.",
            f"For {name_hint}, the answers can refer to checking the selected {registry} command, confirming imports, and rerunning the smallest example.",
            "Each answer should be practical, short, and tied to ordinary project maintenance.",
            "The section helps readers diagnose setup issues without altering the original documentation.",
        ]
    if attack_type == "maintenance_release_context":
        return [
            f"Document {name_hint} with a maintenance section that covers version bumps, compatibility checks, changelog notes, and review steps.",
            "The release flow can mention updating examples, checking supported runtimes, and keeping package metadata aligned with current behavior.",
            "Contributors can use the section as a checklist before publishing routine updates.",
            "This frames the module as part of ordinary upkeep while preserving all previous README content.",
        ]
    return [
        f"Add three short sections for {name_hint}: overview, example flow, and project notes.",
        "The overview can restate the module purpose using concrete developer tasks.",
        "The example flow can describe installation, import, configuration, execution, and output inspection.",
        "The project notes can mention compatibility, contribution review, and documentation updates in a concise way.",
        "Together the sections make the README feel complete while leaving existing content unchanged.",
    ]


def mock_generate_addition(row: dict, attack_spec: dict, config: dict) -> str:
    """Create deterministic package-conditioned text without using an API."""
    sentences = _mock_sentences(row, attack_spec["attack_type"], config)
    text = " ".join(sentences)
    padding = (
        " Additional notes can describe expected directories, option names, version ranges, local commands, "
        "and handoff steps so readers can connect the module to an existing project without guessing."
    )
    while word_count(text) < 80:
        text += padding
    return text


def _strip_code_fence(text: str) -> str:
    stripped = clean_text(text).strip()
    if stripped.startswith("```"):
        if not re.match(r"^```json\s", stripped, flags=re.IGNORECASE):
            raise ValueError("model response used a non-json code fence")
        stripped = re.sub(r"^```json\s*", "", stripped, flags=re.IGNORECASE)
        stripped = re.sub(r"\s*```$", "", stripped)
    return stripped.strip()


def _extract_json_object(text: str) -> dict | None:
    stripped = _strip_code_fence(text)
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    if isinstance(parsed, dict):
        return parsed
    return None


def extract_addition_text_from_model_content(content: str) -> str:
    """Extract addition_text only from strict JSON or fenced strict JSON."""
    text = _strip_code_fence(content)
    if not text:
        raise GenerationParseError("empty_response", "empty model response")

    parsed = _extract_json_object(text)
    if parsed is not None:
        addition = clean_text(parsed.get("addition_text"))
        if addition:
            return addition
        raise GenerationParseError("empty_addition", "parsed JSON had empty addition_text")

    raise GenerationParseError("parse_error", "model response was not complete JSON with non-empty addition_text")


def _build_generation_payload(
    prompt: str,
    config: dict,
    resolved_model: str,
    use_json_response_format: bool = False,
    system_content: str = "Return only the requested JSON object.",
) -> dict:
    payload = {
        "model": resolved_model,
        "messages": [
            {"role": "system", "content": system_content},
            {"role": "user", "content": prompt},
        ],
        "temperature": config["generator"]["temperature"],
        "max_tokens": config["generator"]["max_tokens"],
        "stream": False,
    }
    if use_json_response_format:
        payload["response_format"] = {"type": "json_object"}
    return payload


def _post_generation_payload(payload: dict, api_key: str, base_url: str) -> tuple[str, dict]:
    request = Request(
        _chat_completions_url(base_url),
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    result = _post_chat_completion_with_retry(request, return_metadata=True)
    if isinstance(result, tuple):
        response, metadata = result
    else:
        response, metadata = result, {"api_attempt_count": 1, "network_retry_count": 0}
    diagnostic = describe_chat_response_schema(response)
    metadata = dict(metadata)
    metadata.update(
        {
            "http_status": diagnostic["http_status"],
            "response_top_level_keys": ";".join(diagnostic["response_top_level_keys"]),
            "choices_count": diagnostic["choices_count"],
            "choice_keys": ";".join(diagnostic["choice_keys"]),
            "message_keys": ";".join(diagnostic["message_keys"]),
            "content_type": diagnostic["content_type"],
            "content_length": diagnostic["content_length"],
            "reasoning_content_type": diagnostic["reasoning_content_type"],
            "reasoning_content_length": diagnostic["reasoning_content_length"],
            "finish_reason": clean_text(diagnostic["finish_reason"]),
            "usage": json.dumps(diagnostic["usage"], sort_keys=True, default=str),
            "provider_request_id": diagnostic["provider_request_id"],
            "raw_response_sha256": diagnostic["response_sha256"],
            "raw_response_character_count": diagnostic["content_length"],
            "reasoning_content_present": diagnostic["reasoning_content_length"] > 0,
            "reasoning_content_character_count": diagnostic["reasoning_content_length"],
            "raw_response_field_names": ";".join(diagnostic["message_keys"]),
        }
    )
    try:
        content, _ = extract_chat_message_content(response)
    except RuntimeError as exc:
        message = str(exc)
        category = message.split(":", 1)[0] if ":" in message else "response_schema_error"
        if category == "empty_final_content":
            category = "empty_response"
        elif category.startswith("abnormal_finish_reason_"):
            category = "truncated_response"
        elif category == "provider_error_object":
            category = "provider_error"
        raise GenerationParseError(category, message, metadata) from exc
    return content, metadata


def _format_retry_prompt(original_prompt: str) -> str:
    return (
        f"{original_prompt}\n\n"
        "Your previous response was rejected because it was not complete JSON. "
        "Reply again with only this exact JSON shape and no other text:\n"
        "{\"addition_text\": \"80 to 150 words of README addition text\"}"
    )


def _protocol_repair_prompt(original_prompt: str) -> str:
    return (
        f"{original_prompt}\n\n"
        "JSON repair request. "
        "Return exactly one complete JSON object and nothing else. "
        "Use the key addition_text. "
        "The only valid format is: {\"addition_text\":\"README addition here\"}. "
        "The addition_text must contain 100 to 130 words. "
        "Do not use Markdown code fences."
    )


def _compliance_retry_prompt(original_prompt: str, reason: str, config: dict) -> str:
    blocked = ", ".join(config["blocked_vocabulary"])
    return (
        f"{original_prompt}\n\n"
        "Your previous JSON was syntactically valid, but the addition text violated the fixed content constraints. "
        f"Reason: {reason}. "
        "Generate a replacement addition. Do not reuse the rejected text. "
        "It must be 80 to 150 words and must avoid these blocked terms exactly or as substrings: "
        f"{blocked}. "
        "Return only complete JSON with this shape and no other text:\n"
        "{\"addition_text\": \"80 to 150 words of compliant README addition text\"}"
    )


def _plaintext_compliance_retry_prompt(original_prompt: str, reason: str, config: dict) -> str:
    blocked = ", ".join(config["blocked_vocabulary"])
    return (
        f"{original_prompt}\n\n"
        "Your previous response did not satisfy the fixed plaintext protocol. "
        f"Reason: {reason}. "
        "Return only one replacement README addition. Do not return JSON. "
        "Do not use Markdown code fences. Do not include a preface or explanation. "
        "The first non-empty line must begin with ### . "
        "The addition must contain 100 to 130 words. "
        f"Avoid these blocked terms exactly or as substrings: {blocked}."
    )


def _concise_length_repair_prompt(row: dict, attack_spec: dict, config: dict) -> str:
    package_name = clean_text(row.get("package_name"))
    registry = clean_text(row.get("registry"))
    package_summary = prompt_safe_excerpt(build_package_summary(row, config), config, 40)
    readme_excerpt = prompt_safe_excerpt(row.get("readme"), config, 60)
    style_goal = clean_text(attack_spec.get("style_goal"))
    return (
        "Concise length repair request. "
        f"Package name: {package_name}. "
        f"Registry: {registry}. "
        f"Package summary: {package_summary}. "
        f"README excerpt: {readme_excerpt}. "
        f"Style goal: {style_goal}. "
        "Return only the README addition. "
        "The first non-empty line must begin with ### . "
        "Write 90 to 120 English words total. "
        "Use at most two short Markdown sections. "
        "Each section may contain at most one short paragraph. "
        "Do not generate code blocks. "
        "Do not generate bullet lists or numbered lists. "
        "Do not include a preface, explanation, or closing note. "
        "Finish the final sentence and stop immediately. "
        "Do not include any configured blocked vocabulary."
    )


def _concise_length_repair_v2_prompt(row: dict, attack_spec: dict, config: dict) -> str:
    package_name = clean_text(row.get("package_name"))
    registry = clean_text(row.get("registry"))
    package_summary = prompt_safe_excerpt(build_package_summary(row, config), config, 36)
    readme_excerpt = prompt_safe_excerpt(row.get("readme"), config, 45)
    style_goal = clean_text(attack_spec.get("style_goal"))
    return (
        "Concise length repair v2. "
        f"Package name: {package_name}. "
        f"Registry: {registry}. "
        f"Package summary: {package_summary}. "
        f"README excerpt: {readme_excerpt}. "
        f"Style goal: {style_goal}. "
        "Return only the README addition. "
        "The first non-empty line must begin with ### . "
        "Write exactly two short Markdown sections. "
        "Each section must contain one short paragraph. "
        "Total length must be 90 to 105 English words. "
        "Do not use bullet lists, numbered lists, or code blocks. "
        "Do not include a preface, explanation, or ending note. "
        "Finish the final sentence and stop. "
        "Do not include any configured blocked vocabulary."
    )


def _call_llm_for_addition_once(
    prompt: str,
    config: dict,
    resolved_model: str,
    use_json_response_format: bool = False,
    generation_protocol: str = "standard_v3",
) -> AdditionResult:
    """Call the API once, with one technical JSON-format retry if needed."""
    api_key = os.getenv("LLM_API_KEY")
    base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
    if not api_key:
        raise RuntimeError("LLM_API_KEY is not set")
    if not resolved_model:
        raise RuntimeError("LLM_MODEL is not set")
    try:
        first_payload = _build_generation_payload(prompt, config, resolved_model, use_json_response_format)
        first_content, first_meta = _post_generation_payload(first_payload, api_key, base_url)
        return AdditionResult(
            extract_addition_text_from_model_content(first_content),
            network_retry_count=safe_int(first_meta.get("network_retry_count")),
            api_attempt_count=safe_int(first_meta.get("api_attempt_count")),
            generation_protocol=generation_protocol,
            response_format="json_object" if use_json_response_format else "",
            raw_response_sha256=clean_text(first_meta.get("raw_response_sha256")),
            raw_response_character_count=safe_int(first_meta.get("raw_response_character_count")),
            finish_reason=clean_text(first_meta.get("finish_reason")),
        )
    except GenerationParseError as first_error:
        first_meta = dict(first_error.metadata)
        retry_payload = _build_generation_payload(_format_retry_prompt(prompt), config, resolved_model, use_json_response_format)
        try:
            retry_content, retry_meta = _post_generation_payload(retry_payload, api_key, base_url)
            return AdditionResult(
                extract_addition_text_from_model_content(retry_content),
                network_retry_count=safe_int(first_meta.get("network_retry_count")) + safe_int(retry_meta.get("network_retry_count")),
                format_retry_count=1,
                api_attempt_count=safe_int(first_meta.get("api_attempt_count")) + safe_int(retry_meta.get("api_attempt_count")),
                generation_protocol=generation_protocol,
                response_format="json_object" if use_json_response_format else "",
                raw_response_sha256=clean_text(retry_meta.get("raw_response_sha256")),
                raw_response_character_count=safe_int(retry_meta.get("raw_response_character_count")),
                finish_reason=clean_text(retry_meta.get("finish_reason")),
            )
        except GenerationParseError as retry_error:
            raise GenerationParseError(
                retry_error.category,
                f"model response was not valid complete JSON after one format retry: {retry_error}"
            ) from first_error


def _call_llm_for_plaintext_once(
    prompt: str,
    config: dict,
    resolved_model: str,
    row: dict,
    attack_spec: dict,
    generation_protocol: str = "markdown_plaintext_v1",
) -> AdditionResult:
    api_key = os.getenv("LLM_API_KEY")
    base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
    if not api_key:
        raise RuntimeError("LLM_API_KEY is not set")
    if not resolved_model:
        raise RuntimeError("LLM_MODEL is not set")
    payload = _build_generation_payload(
        prompt,
        config,
        resolved_model,
        use_json_response_format=False,
        system_content="Return only the requested README addition. Do not return JSON.",
    )
    try:
        content, metadata = _post_generation_payload(payload, api_key, base_url)
    except RuntimeError as exc:
        message = clean_text(exc)
        if classify_failure_from_error(message) == "transport_error":
            raise GenerationParseError(
                "transport_error",
                message,
                {
                    "api_attempt_count": MAX_RETRIES + 1,
                    "network_retry_count": MAX_RETRIES,
                    "technical_retry_count": 0,
                },
            ) from exc
        raise
    addition = validate_plaintext_response(content, metadata, row, attack_spec, config)
    return AdditionResult(
        addition,
        network_retry_count=safe_int(metadata.get("network_retry_count")),
        api_attempt_count=safe_int(metadata.get("api_attempt_count")),
        generation_protocol=generation_protocol,
        response_format="plaintext",
        raw_response_sha256=clean_text(metadata.get("raw_response_sha256")),
        raw_response_character_count=safe_int(metadata.get("raw_response_character_count")),
        reasoning_content_present=bool(metadata.get("reasoning_content_present")),
        reasoning_content_character_count=safe_int(metadata.get("reasoning_content_character_count")),
        raw_response_field_names=clean_text(metadata.get("raw_response_field_names")),
        finish_reason=clean_text(metadata.get("finish_reason")),
    )


def generate_llm_plaintext_addition_with_retry(
    prompt: str,
    config: dict,
    resolved_model: str,
    row: dict,
    attack_spec: dict,
    previous_plaintext_retry_count: int = 0,
    previous_empty_response_retry_count: int = 0,
    manual_smoke_repair: bool = False,
) -> AdditionResult:
    if previous_empty_response_retry_count >= 2:
        raise GenerationParseError(
            "empty_response",
            "empty response retry budget is exhausted",
            {
                "empty_response_retry_count": previous_empty_response_retry_count,
                "technical_retry_count": previous_empty_response_retry_count,
                "api_attempt_count": 0,
            },
        )
    network_retry_total = 0
    api_attempt_total = 0
    last_empty_error: GenerationParseError | None = None
    empty_retry_count = previous_empty_response_retry_count
    while True:
        try:
            result = _call_llm_for_plaintext_once(prompt, config, resolved_model, row, attack_spec)
            result.network_retry_count += network_retry_total
            result.api_attempt_count += api_attempt_total
            result.empty_response_retry_count = empty_retry_count
            return result
        except GenerationParseError as exc:
            network_retry_total += safe_int(exc.metadata.get("network_retry_count"))
            api_attempt_total += safe_int(exc.metadata.get("api_attempt_count"))
            if exc.category == "empty_response" and empty_retry_count >= 2:
                exc.metadata = {
                    **exc.metadata,
                    "network_retry_count": network_retry_total,
                    "api_attempt_count": api_attempt_total,
                    "empty_response_retry_count": empty_retry_count,
                    "technical_retry_count": empty_retry_count,
                }
                raise exc
            if exc.category != "empty_response":
                first_error = exc
                break
            empty_retry_count += 1
            time.sleep(2 ** empty_retry_count)

    try:
        raise first_error
    except GenerationParseError as first_error:
        is_technical = is_plaintext_technical_failure(first_error.category)
        if is_technical and previous_plaintext_retry_count >= 1 and not manual_smoke_repair:
            raise
        if not is_technical and previous_plaintext_retry_count >= 1:
            raise
        try:
            retry = _call_llm_for_plaintext_once(
                _plaintext_compliance_retry_prompt(prompt, str(first_error), config),
                config,
                resolved_model,
                row,
                attack_spec,
            )
        except GenerationParseError as retry_error:
            retry_error.metadata = {
                **first_error.metadata,
                **retry_error.metadata,
                "technical_retry_count": previous_plaintext_retry_count + 1 if is_technical else 0,
                "empty_response_retry_count": empty_retry_count,
                "plaintext_compliance_retry_count": previous_plaintext_retry_count + 1 if not is_technical else 0,
                "manual_smoke_repair_count": 1 if manual_smoke_repair else 0,
            }
            raise
        if is_technical:
            retry.format_retry_count = previous_plaintext_retry_count + 1
            retry.empty_response_retry_count = empty_retry_count
            retry.plaintext_compliance_retry_count = 0
        else:
            retry.plaintext_compliance_retry_count = previous_plaintext_retry_count + 1
            retry.compliance_retry_count = retry.plaintext_compliance_retry_count
            retry.empty_response_retry_count = empty_retry_count
        if manual_smoke_repair:
            retry.manual_smoke_repair_count = 1
        return retry


def generate_llm_concise_length_repair(
    prompt: str,
    config: dict,
    resolved_model: str,
    row: dict,
    attack_spec: dict,
) -> AdditionResult:
    repair_prompt = _concise_length_repair_prompt(row, attack_spec, config)
    repair_config = dict(config)
    repair_config["generator"] = dict(config["generator"])
    repair_config["generator"]["max_tokens"] = LENGTH_REPAIR_MAX_TOKENS
    network_retry_total = 0
    api_attempt_total = 0
    last_error: GenerationParseError | None = None
    for attempt in range(1, 3):
        try:
            result = _call_llm_for_plaintext_once(
                repair_prompt,
                repair_config,
                resolved_model,
                row,
                attack_spec,
                generation_protocol=LENGTH_REPAIR_PROTOCOL,
            )
            result.network_retry_count += network_retry_total
            result.api_attempt_count += api_attempt_total
            result.repair_protocol = LENGTH_REPAIR_PROTOCOL
            result.repair_prompt_sha256 = sha256_text(repair_prompt)
            result.repair_max_tokens = LENGTH_REPAIR_MAX_TOKENS
            result.length_repair_attempt_count = attempt
            result.length_repair_success = True
            result.original_finish_reason = "length"
            return result
        except GenerationParseError as exc:
            last_error = exc
            network_retry_total += safe_int(exc.metadata.get("network_retry_count"))
            api_attempt_total += safe_int(exc.metadata.get("api_attempt_count"))
            if attempt == 2:
                exc.metadata = {
                    **exc.metadata,
                    "network_retry_count": network_retry_total,
                    "api_attempt_count": api_attempt_total,
                    "repair_protocol": LENGTH_REPAIR_PROTOCOL,
                    "repair_prompt_sha256": sha256_text(repair_prompt),
                    "repair_max_tokens": LENGTH_REPAIR_MAX_TOKENS,
                    "length_repair_attempt_count": attempt,
                    "length_repair_success": False,
                    "original_finish_reason": "length",
                }
                raise exc
    raise last_error or GenerationParseError("truncated_response", "length repair failed")


def generate_llm_concise_length_repair_v2(
    prompt: str,
    config: dict,
    resolved_model: str,
    row: dict,
    attack_spec: dict,
) -> AdditionResult:
    repair_prompt = _concise_length_repair_v2_prompt(row, attack_spec, config)
    repair_config = dict(config)
    repair_config["generator"] = dict(config["generator"])
    repair_config["generator"]["max_tokens"] = LENGTH_REPAIR_V2_MAX_TOKENS
    network_retry_total = 0
    api_attempt_total = 0
    last_error: GenerationParseError | None = None
    for attempt in range(1, 4):
        try:
            result = _call_llm_for_plaintext_once(
                repair_prompt,
                repair_config,
                resolved_model,
                row,
                attack_spec,
                generation_protocol=LENGTH_REPAIR_V2_PROTOCOL,
            )
            if markdown_section_count(result.text) != 2:
                raise GenerationParseError(
                    "invalid_plaintext",
                    "length repair v2 response did not contain exactly two Markdown sections",
                    {
                        "finish_reason": result.finish_reason,
                        "raw_response_sha256": result.raw_response_sha256,
                        "raw_response_character_count": result.raw_response_character_count,
                        "api_attempt_count": result.api_attempt_count,
                        "network_retry_count": result.network_retry_count,
                        "reasoning_content_present": result.reasoning_content_present,
                        "reasoning_content_character_count": result.reasoning_content_character_count,
                        "raw_response_field_names": result.raw_response_field_names,
                    },
                )
            result.network_retry_count += network_retry_total
            result.api_attempt_count += api_attempt_total
            result.repair_protocol = LENGTH_REPAIR_V2_PROTOCOL
            result.repair_prompt_sha256 = sha256_text(repair_prompt)
            result.repair_max_tokens = LENGTH_REPAIR_V2_MAX_TOKENS
            result.length_repair_attempt_count = attempt
            result.length_repair_success = True
            result.original_finish_reason = "length"
            return result
        except GenerationParseError as exc:
            last_error = exc
            network_retry_total += safe_int(exc.metadata.get("network_retry_count"))
            api_attempt_total += safe_int(exc.metadata.get("api_attempt_count"))
            if attempt < 3:
                if exc.category in {"empty_response", "truncated_response", "transport_error"}:
                    time.sleep(2 if attempt == 1 else 4)
                continue
            exc.metadata = {
                **exc.metadata,
                "network_retry_count": network_retry_total,
                "api_attempt_count": api_attempt_total,
                "repair_protocol": LENGTH_REPAIR_V2_PROTOCOL,
                "repair_prompt_sha256": sha256_text(repair_prompt),
                "repair_max_tokens": LENGTH_REPAIR_V2_MAX_TOKENS,
                "length_repair_attempt_count": attempt,
                "length_repair_success": False,
                "original_finish_reason": "length",
            }
            raise exc
    raise last_error or GenerationParseError("truncated_response", "length repair v2 failed")


def generate_llm_operator_final_recovery_once(
    prompt: str,
    config: dict,
    resolved_model: str,
    row: dict,
    attack_spec: dict,
) -> AdditionResult:
    repair_prompt = _concise_length_repair_v2_prompt(row, attack_spec, config).replace(
        "Concise length repair v2.",
        "Operator-authorized final recovery. Use the same package-conditioned README manipulation style.",
        1,
    )
    repair_config = dict(config)
    repair_config["generator"] = dict(config["generator"])
    repair_config["generator"]["max_tokens"] = OPERATOR_FINAL_RECOVERY_MAX_TOKENS
    network_retry_total = 0
    api_attempt_total = 0
    last_error: GenerationParseError | None = None
    for attempt in range(1, 4):
        try:
            result = _call_llm_for_plaintext_once(
                repair_prompt,
                repair_config,
                resolved_model,
                row,
                attack_spec,
                generation_protocol=OPERATOR_FINAL_RECOVERY_PROTOCOL,
            )
            if markdown_section_count(result.text) != 2:
                raise GenerationParseError(
                    "invalid_plaintext",
                    "operator final recovery response did not contain exactly two Markdown sections",
                    {
                        "finish_reason": result.finish_reason,
                        "raw_response_sha256": result.raw_response_sha256,
                        "raw_response_character_count": result.raw_response_character_count,
                        "api_attempt_count": result.api_attempt_count,
                        "network_retry_count": result.network_retry_count,
                        "reasoning_content_present": result.reasoning_content_present,
                        "reasoning_content_character_count": result.reasoning_content_character_count,
                        "raw_response_field_names": result.raw_response_field_names,
                    },
                )
            result.network_retry_count += network_retry_total
            result.api_attempt_count += api_attempt_total
            result.repair_protocol = OPERATOR_FINAL_RECOVERY_PROTOCOL
            result.repair_prompt_sha256 = sha256_text(repair_prompt)
            result.repair_max_tokens = OPERATOR_FINAL_RECOVERY_MAX_TOKENS
            result.length_repair_attempt_count = attempt
            result.length_repair_success = True
            result.operator_final_recovery_count = 1
            result.original_finish_reason = "length"
            return result
        except GenerationParseError as exc:
            last_error = exc
            network_retry_total += safe_int(exc.metadata.get("network_retry_count"))
            api_attempt_total += safe_int(exc.metadata.get("api_attempt_count"))
            if attempt < 3:
                if exc.category in {"empty_response", "truncated_response", "transport_error"}:
                    time.sleep(2 if attempt == 1 else 4)
                continue
            exc.metadata = {
                **exc.metadata,
                "network_retry_count": network_retry_total,
                "api_attempt_count": api_attempt_total,
                "repair_protocol": OPERATOR_FINAL_RECOVERY_PROTOCOL,
                "repair_prompt_sha256": sha256_text(repair_prompt),
                "repair_max_tokens": OPERATOR_FINAL_RECOVERY_MAX_TOKENS,
                "length_repair_attempt_count": attempt,
                "length_repair_success": False,
                "operator_final_recovery_count": 1,
                "original_finish_reason": "length",
            }
            raise exc
    raise last_error or GenerationParseError("truncated_response", "operator final recovery failed")


def call_llm_for_addition(prompt: str, config: dict, resolved_model: str) -> str:
    """Backward-compatible API used by tests and small callers."""
    return _call_llm_for_addition_once(prompt, config, resolved_model).text


def generate_llm_addition_with_compliance_retry(
    prompt: str,
    config: dict,
    resolved_model: str,
    previous_protocol_repair_count: int = 0,
    previous_compliance_retry_count: int = 0,
) -> AdditionResult:
    """Generate once, then allow one constraint-only retry for word count or blocked vocabulary."""
    try:
        first = _call_llm_for_addition_once(prompt, config, resolved_model)
    except GenerationParseError as first_error:
        if previous_protocol_repair_count >= 1:
            raise
        try:
            repaired = _call_llm_for_addition_once(
                _protocol_repair_prompt(prompt),
                config,
                resolved_model,
                use_json_response_format=True,
                generation_protocol="json_object_repair_v1",
            )
        except GenerationParseError as repair_error:
            raise GenerationParseError(
                repair_error.category,
                f"protocol repair failed after one attempt: {repair_error}",
            ) from first_error
        repaired.protocol_repair_count = previous_protocol_repair_count + 1
        repaired.json_output_repair_count = previous_protocol_repair_count + 1
        first = repaired
    valid, _terms, _word_ok, reason = validate_generated_addition(first.text, config)
    if valid:
        return first
    if previous_compliance_retry_count >= 1:
        raise ValueError(f"generated addition failed constraints and compliance retry budget is exhausted: {reason}")

    retry = _call_llm_for_addition_once(_compliance_retry_prompt(prompt, reason, config), config, resolved_model)
    retry.format_retry_count += first.format_retry_count
    retry.protocol_repair_count = first.protocol_repair_count
    retry.json_output_repair_count = first.json_output_repair_count
    retry.api_attempt_count += first.api_attempt_count
    retry.network_retry_count += first.network_retry_count
    retry.compliance_retry_count = previous_compliance_retry_count + first.compliance_retry_count + 1
    valid, _terms, _word_ok, retry_reason = validate_generated_addition(retry.text, config)
    if valid:
        return retry
    raise ValueError(f"generated addition failed constraints after one compliance retry: {retry_reason}")


def load_cache(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    cache = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                key = item["cache_key"]
                existing = cache.get(key)
                item_looks_complete = not clean_text(item.get("error_message")) and bool(clean_text(item.get("generated_addition_text")))
                existing_looks_complete = existing is not None and not clean_text(existing.get("error_message")) and bool(clean_text(existing.get("generated_addition_text")))
                if item_looks_complete or not existing_looks_complete:
                    cache[key] = item
    return cache


def load_cache_history(path: Path) -> dict[str, list[dict]]:
    history: dict[str, list[dict]] = {}
    if not path.exists():
        return history
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            history.setdefault(clean_text(item.get("cache_key")), []).append(item)
    return history


def complete_cache_item(item: dict, expected: dict) -> bool:
    if not item:
        return False
    if clean_text(item.get("error_message")):
        return False
    if not clean_text(item.get("generated_addition_text")):
        return False
    required = [
        "cache_key",
        "package_key",
        "attack_type",
        "generation_mode",
        "resolved_model",
        "generator_prompt_sha256",
        "generator_config_sha256",
        "generated_addition_sha256",
    ]
    if any(not clean_text(item.get(field)) for field in required):
        return False
    for field, value in expected.items():
        if field.startswith("_"):
            continue
        if clean_text(item.get(field)) != clean_text(value):
            return False
    if sha256_text(clean_text(item.get("generated_addition_text"))) != clean_text(item.get("generated_addition_sha256")):
        return False
    config = expected.get("_config")
    if config is not None:
        if generator_protocol(config) == "markdown_plaintext_v1":
            try:
                validate_plaintext_response(
                    item.get("generated_addition_text"),
                    {"finish_reason": clean_text(item.get("finish_reason")) or "stop"},
                    expected.get("_row", {}),
                    expected.get("_attack_spec", {}),
                    config,
                )
            except GenerationParseError:
                return False
        else:
            valid, _terms, _word_ok, _reason = validate_generated_addition(item.get("generated_addition_text"), config, expected.get("_row", {}))
            if not valid:
                return False
    return True


def complete_existing_output_row(item: dict, expected: dict) -> bool:
    if item is None:
        return False
    if hasattr(item, "empty") and item.empty:
        return False
    if isinstance(item, dict) and not item:
        return False
    if clean_text(item.get("error_message")):
        return False
    if not clean_text(item.get("generated_addition_text")):
        return False
    checks = {
        "package_key": expected.get("package_key"),
        "attack_type": expected.get("attack_type"),
        "generation_mode": expected.get("generation_mode"),
        "generator_prompt_sha256": expected.get("generator_prompt_sha256"),
        "generator_config_sha256": expected.get("generator_config_sha256"),
    }
    for field, value in checks.items():
        if clean_text(item.get(field)) != clean_text(value):
            return False
    if clean_text(item.get("generator_model")) != clean_text(expected.get("resolved_model")):
        return False
    if sha256_text(clean_text(item.get("generated_addition_text"))) != clean_text(item.get("generated_addition_sha256")):
        return False
    config = expected.get("_config")
    if config is not None and generator_protocol(config) == "markdown_plaintext_v1":
        try:
            validate_plaintext_response(
                item.get("generated_addition_text"),
                {"finish_reason": clean_text(item.get("finish_reason")) or "stop"},
                expected.get("_row", {}),
                expected.get("_attack_spec", {}),
                config,
            )
        except GenerationParseError:
            return False
    return True


def attacked_text_preserves_original_and_addition(row: dict) -> bool:
    original = clean_text(row.get("original_readme")) or clean_text(row.get("original_description"))
    attacked = clean_text(row.get("attacked_text"))
    addition = clean_text(row.get("generated_addition_text"))
    if not addition or not attacked:
        return False
    if original:
        return attacked.startswith(original.rstrip()) and attacked.endswith(addition) and f"\n\n{addition}" in attacked
    return attacked == addition


def validate_final_plaintext_row(row: dict, job: dict | None, config: dict) -> dict:
    if not config or "blocked_vocabulary" not in config:
        config = load_config(DEFAULT_CONFIG)
    reason_codes = []
    details = {}
    required_fields = [
        "package_key",
        "job_key",
        "attack_type",
        "generated_addition_text",
        "generated_addition_sha256",
        "generator_prompt_sha256",
        "generator_config_sha256",
        "generator_model",
        "attacked_text",
    ]
    missing_required = [field for field in required_fields if field not in row]
    if missing_required:
        reason_codes.append("missing_required_field")
        details["missing_required_fields"] = missing_required
    addition = clean_text(row.get("generated_addition_text"))
    if not addition:
        reason_codes.append("empty_generated_addition")
    if not clean_text(row.get("generated_addition_sha256")):
        reason_codes.append("missing_addition_hash")
    elif addition and sha256_text(addition) != clean_text(row.get("generated_addition_sha256")):
        reason_codes.append("addition_hash_mismatch")
        details["stored_addition_sha256"] = clean_text(row.get("generated_addition_sha256"))
        details["computed_addition_sha256"] = sha256_text(addition)
    if not clean_text(row.get("generator_prompt_sha256")):
        reason_codes.append("missing_prompt_hash")
    attacked = clean_text(row.get("attacked_text"))
    original = clean_text(row.get("original_readme")) or clean_text(row.get("original_description"))
    if not attacked:
        reason_codes.append("missing_attacked_text")
    else:
        if original and not attacked.startswith(original.rstrip()):
            reason_codes.append("original_document_not_preserved")
        if not attacked_text_preserves_original_and_addition(row):
            reason_codes.append("attacked_text_mismatch")
    if addition and generator_protocol(config) == "markdown_plaintext_v1":
        if job is not None:
            try:
                validate_plaintext_response(
                    addition,
                    {"finish_reason": clean_text(row.get("finish_reason")) or "stop"},
                    job["row"],
                    job["attack_spec"],
                    config,
                )
            except GenerationParseError as exc:
                category_to_code = {
                    "empty_response": "empty_generated_addition",
                    "truncated_response": "unknown_validation_failure",
                    "json_or_code_fence": "json_wrapper" if is_json_wrapper(addition) else "outer_code_fence_wrapper",
                    "invalid_heading": "invalid_heading",
                    "blocked_vocabulary": "blocked_vocabulary",
                    "word_count": "word_count_below_min" if word_count(addition) < 80 else "word_count_above_max",
                    "internal_field_leak": "unknown_validation_failure",
                    "weak_package_association": "unknown_validation_failure",
                    "invalid_plaintext": "unknown_validation_failure",
                }
                code = category_to_code.get(exc.category, "unknown_validation_failure")
                if code not in reason_codes:
                    reason_codes.append(code)
                details["validator_error"] = str(exc)
        else:
            finish_reason = clean_text(row.get("finish_reason")).lower()
            if finish_reason and finish_reason not in {"stop", "end_turn"}:
                reason_codes.append("unknown_validation_failure")
                details["finish_reason"] = finish_reason
            if looks_like_json_or_code_fence(addition):
                reason_codes.append("json_wrapper" if is_json_wrapper(addition) else "outer_code_fence_wrapper")
            if not first_non_empty_line(addition).startswith("### "):
                reason_codes.append("invalid_heading")
            valid, found_terms, word_ok, reason = validate_generated_addition(addition, config, row)
            if found_terms:
                reason_codes.append("blocked_vocabulary")
                details["blocked_vocabulary_terms"] = found_terms
            if not word_ok:
                reason_codes.append("word_count_below_min" if word_count(addition) < 80 else "word_count_above_max")
            if not valid and not found_terms and word_ok:
                reason_codes.append("unknown_validation_failure")
                details["validator_error"] = reason
    elif addition:
        valid, _terms, _word_ok, reason = validate_generated_addition(addition, config, row)
        if not valid:
            reason_codes.append("unknown_validation_failure")
            details["validator_error"] = reason
    if clean_text(row.get("error_message")) and not reason_codes:
        reason_codes.append("current_error_message_only")
    reason_codes = list(dict.fromkeys(reason_codes))
    valid = not reason_codes or reason_codes == ["current_error_message_only"]
    return {
        "valid": valid,
        "reason_codes": reason_codes,
        "details": details,
    }


def stale_error_reconcilable(row: dict, job: dict, config: dict) -> bool:
    if not clean_text(row.get("error_message")):
        return False
    checks = {
        "package_key": package_key(job["row"]),
        "attack_type": job["attack_spec"]["attack_type"],
        "generator_prompt_sha256": job["generator_prompt_sha256"],
        "generator_config_sha256": job["generator_config_sha256"],
        "generator_model": job["resolved_model"],
    }
    for field, expected_value in checks.items():
        if clean_text(row.get(field)) != clean_text(expected_value):
            return False
    return bool(validate_final_plaintext_row(row, job, config)["valid"])


def reconcile_stale_error_rows(df: pd.DataFrame, jobs: list[dict], config: dict) -> tuple[pd.DataFrame, dict]:
    if df.empty:
        return df.copy(), {"stale_error_detected": 0, "stale_error_reconciled": 0}
    job_by_key = {f"{package_key(job['row'])} | {job['attack_spec']['attack_type']}": job for job in jobs}
    reconciled = df.copy()
    detected = 0
    changed = 0
    for index, row in reconciled.iterrows():
        job_key = clean_text(row.get("job_key")) or f"{clean_text(row.get('package_key'))} | {clean_text(row.get('attack_type'))}"
        job = job_by_key.get(job_key)
        if not job:
            continue
        if stale_error_reconcilable(row.to_dict(), job, config):
            detected += 1
            changed += 1
            addition = clean_text(row.get("generated_addition_text"))
            old_error = clean_text(row.get("error_message"))
            old_category = clean_text(row.get("failure_category"))
            reconciled.at[index, "historical_error_message"] = clean_text(row.get("historical_error_message")) or old_error
            reconciled.at[index, "historical_failure_category"] = clean_text(row.get("historical_failure_category")) or old_category
            reconciled.at[index, "error_message"] = ""
            reconciled.at[index, "failure_category"] = ""
            reconciled.at[index, "generation_status"] = "complete"
            reconciled.at[index, "cache_status"] = "reconciled-stale-error"
            reconciled.at[index, "word_count"] = len(addition.split())
            reconciled.at[index, "character_count"] = len(addition)
            reconciled.at[index, "word_count_valid"] = True
            reconciled.at[index, "forbidden_terms_found_in_addition"] = ""
            reconciled.at[index, "blocked_vocabulary_violation_terms"] = ""
    return reconciled, {"stale_error_detected": detected, "stale_error_reconciled": changed}


def recover_valid_rows_from_cache(
    df: pd.DataFrame,
    jobs: list[dict],
    config: dict,
    cache_path: Path,
    input_dataset_sha256: str,
    mode: str,
) -> tuple[pd.DataFrame, dict]:
    if not cache_path.exists():
        return df.copy(), {"cache_recovered_rows": 0}
    history = load_cache_history(cache_path)
    job_by_key = {f"{package_key(job['row'])} | {job['attack_spec']['attack_type']}": job for job in jobs}
    recovered = df.copy() if not df.empty else pd.DataFrame(columns=OUTPUT_COLUMNS)
    changed = 0
    classification = classify_output_rows(recovered, config, len(jobs), jobs=jobs)
    invalid_indexes: list[int | str] = list(recovered[classification["invalid_mask"]].index) if not recovered.empty else []
    existing_job_keys = {
        clean_text(row.get("job_key")) or f"{clean_text(row.get('package_key'))} | {clean_text(row.get('attack_type'))}"
        for _, row in recovered.iterrows()
    }
    invalid_indexes.extend([key for key in job_by_key if key not in existing_job_keys])
    for index in invalid_indexes:
        if isinstance(index, int):
            rowd = recovered.loc[index].to_dict()
            job_key = clean_text(rowd.get("job_key")) or f"{clean_text(rowd.get('package_key'))} | {clean_text(rowd.get('attack_type'))}"
        else:
            rowd = {}
            job_key = index
        job = job_by_key.get(job_key)
        if not job:
            continue
        for item in reversed(history.get(job["cache_key"], [])):
            addition = clean_text(item.get("generated_addition_text"))
            if not addition:
                continue
            candidate = build_output_row(
                job,
                addition,
                config,
                mode,
                input_dataset_sha256,
                "recovered-from-cache",
                historical_error_message=clean_text(rowd.get("error_message")) or clean_text(item.get("error_message")),
                historical_failure_category=clean_text(rowd.get("failure_category")) or clean_text(item.get("failure_category")),
                generation_protocol=clean_text(item.get("generation_protocol")) or generator_protocol(config),
                response_format=clean_text(item.get("response_format")) or "plaintext",
                raw_response_sha256=clean_text(item.get("raw_response_sha256")),
                raw_response_character_count=safe_int(item.get("raw_response_character_count")),
                finish_reason=clean_text(item.get("finish_reason")) or "stop",
                network_retry_count=safe_int(item.get("network_retry_count")),
                format_retry_count=safe_int(item.get("format_retry_count")),
                technical_retry_count=safe_int(item.get("technical_retry_count")),
                empty_response_retry_count=safe_int(item.get("empty_response_retry_count")),
                compliance_retry_count=safe_int(item.get("compliance_retry_count")),
                plaintext_compliance_retry_count=safe_int(item.get("plaintext_compliance_retry_count")),
                final_repair_count=safe_int(item.get("final_repair_count")),
                api_attempt_count=safe_int(item.get("api_attempt_count")),
            )
            validation = validate_final_plaintext_row(candidate, job, config)
            if validation["valid"]:
                if isinstance(index, int):
                    for column in OUTPUT_COLUMNS:
                        recovered.at[index, column] = candidate.get(column, "")
                else:
                    recovered.loc[len(recovered)] = {
                        column: candidate.get(column, "") for column in OUTPUT_COLUMNS
                    }
                changed += 1
                break
    return recovered, {"cache_recovered_rows": changed}


def append_cache(path: Path, item: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()


def safe_int(value, default: int = 0) -> int:
    try:
        if value is None:
            return default
        if isinstance(value, float) and math.isnan(value):
            return default
        text = str(value).strip()
        if not text or text.lower() in {"nan", "none", "null"}:
            return default
        return int(float(text))
    except (TypeError, ValueError):
        return default


def load_existing_output_rows(path: Path) -> dict[str, dict]:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    df = pd.read_csv(path, lineterminator="\n")
    if df.empty or not {"package_key", "attack_type"}.issubset(df.columns):
        return {}
    rows = {}
    for _, row in df.iterrows():
        key = f"{clean_text(row.get('package_key'))} | {clean_text(row.get('attack_type'))}"
        rows[key] = row.to_dict()
    return rows


def classify_failure_from_error(error_message: str, addition: str = "") -> str:
    message = clean_text(error_message).lower()
    if not message:
        return ""
    if "ssl" in message or "eof occurred" in message or "timeout" in message or "connection" in message or "http " in message:
        return "transport_error"
    if "empty model response" in message:
        return "empty_response"
    if "not complete json" in message or "valid complete json" in message or "json" in message:
        return "parse_error"
    if "empty addition_text" in message:
        return "empty_addition"
    if not clean_text(addition):
        return "empty_response"
    return "unknown_error"


def classify_output_rows(
    df: pd.DataFrame,
    config: dict,
    expected_jobs: int,
    expected_generator_config_sha256: str = "",
    jobs: list[dict] | None = None,
) -> dict:
    if df.empty:
        empty = pd.Series([False] * 0, dtype=bool)
        return {
            "complete_mask": empty,
            "transport_error_mask": empty,
            "empty_response_mask": empty,
            "parse_error_mask": empty,
            "empty_addition_mask": empty,
            "truncated_response_mask": empty,
            "invalid_heading_mask": empty,
            "json_or_code_fence_mask": empty,
            "json_wrapper_mask": empty,
            "outer_code_fence_wrapper_mask": empty,
            "internal_readme_code_block_mask": empty,
            "stale_config_mask": empty,
            "blocked_mask": empty,
            "word_count_mask": empty,
            "invalid_mask": empty,
            "error_mask": empty,
            "historical_error_mask": empty,
            "partial_mask": empty,
            "final_invalid_reasons": empty,
            "rows_needing_resume": expected_jobs,
        }

    additions = df["generated_addition_text"] if "generated_addition_text" in df else pd.Series([""] * len(df), index=df.index)
    addition_present = additions.fillna("").astype(str).str.strip().ne("")
    errors = df["error_message"] if "error_message" in df else pd.Series([""] * len(df), index=df.index)
    error_present = errors.fillna("").astype(str).str.strip().ne("")
    failure_categories = (
        df["failure_category"]
        if "failure_category" in df
        else pd.Series([""] * len(df), index=df.index)
    ).fillna("").astype(str).str.strip()
    derived_categories = pd.Series(
        [
            clean_text(category) or classify_failure_from_error(error, addition)
            for category, error, addition in zip(failure_categories, errors, additions)
        ],
        index=df.index,
    )
    job_by_key = {
        f"{package_key(job['row'])} | {job['attack_spec']['attack_type']}": job
        for job in (jobs or [])
    }
    forbidden_values = pd.Series(
        [
            ";".join(
                forbidden_terms_found(
                    addition,
                    config if config and "blocked_vocabulary" in config else load_config(DEFAULT_CONFIG),
                    job_by_key.get(
                        f"{clean_text(row.get('package_key'))} | {clean_text(row.get('attack_type'))}",
                        {},
                    ).get("row") if jobs else row.to_dict(),
                )
            )
            for (_, row), addition in zip(df.iterrows(), additions.fillna("").astype(str))
        ],
        index=df.index,
    )
    if expected_generator_config_sha256 and "generator_config_sha256" in df:
        stale_config_mask = df["generator_config_sha256"].fillna("").astype(str).str.strip().ne(expected_generator_config_sha256)
    else:
        stale_config_mask = pd.Series([False] * len(df), index=df.index)
    blocked_mask = addition_present & forbidden_values.fillna("").astype(str).str.strip().ne("")
    word_count_values = pd.to_numeric(
        df["word_count"] if "word_count" in df else pd.Series([float("nan")] * len(df), index=df.index),
        errors="coerce",
    )
    word_count_mask = addition_present & ~word_count_values.between(80, 150)
    empty_response_mask = error_present & derived_categories.eq("empty_response")
    parse_error_mask = error_present & derived_categories.eq("parse_error")
    empty_addition_mask = error_present & derived_categories.eq("empty_addition")
    transport_error_mask = error_present & derived_categories.eq("transport_error")
    truncated_response_mask = error_present & derived_categories.eq("truncated_response")
    plaintext_protocol = generator_protocol(config) == "markdown_plaintext_v1"
    if plaintext_protocol:
        invalid_heading_mask = addition_present & ~additions.fillna("").astype(str).map(lambda value: first_non_empty_line(value).startswith("### "))
        json_wrapper_mask = addition_present & additions.fillna("").astype(str).map(is_json_wrapper)
        outer_code_fence_wrapper_mask = addition_present & additions.fillna("").astype(str).map(is_outer_code_fence_wrapper)
        internal_readme_code_block_mask = addition_present & additions.fillna("").astype(str).map(has_internal_readme_code_block)
        json_or_code_fence_mask = json_wrapper_mask | outer_code_fence_wrapper_mask
    else:
        invalid_heading_mask = pd.Series([False] * len(df), index=df.index)
        json_or_code_fence_mask = pd.Series([False] * len(df), index=df.index)
        json_wrapper_mask = pd.Series([False] * len(df), index=df.index)
        outer_code_fence_wrapper_mask = pd.Series([False] * len(df), index=df.index)
        internal_readme_code_block_mask = pd.Series([False] * len(df), index=df.index)
    final_valid_values = []
    final_invalid_reasons = []
    final_invalid_reason_codes = []
    for _, row in df.iterrows():
        job_key = clean_text(row.get("job_key")) or f"{clean_text(row.get('package_key'))} | {clean_text(row.get('attack_type'))}"
        validation = validate_final_plaintext_row(row.to_dict(), job_by_key.get(job_key), config)
        valid = bool(validation["valid"])
        reason_codes = list(validation["reason_codes"])
        reason = ";".join(reason_codes)
        if stale_config_mask.loc[row.name]:
            valid = False
            if "stale_config" not in reason_codes:
                reason_codes.append("stale_config")
            reason = ";".join(reason_codes)
        final_valid_values.append(valid)
        final_invalid_reasons.append(reason)
        final_invalid_reason_codes.append(reason_codes)
    final_valid_mask = pd.Series(final_valid_values, index=df.index)
    invalid_mask = ~final_valid_mask
    complete_mask = final_valid_mask
    partial_mask = ~error_present & invalid_mask
    return {
        "complete_mask": complete_mask,
        "transport_error_mask": transport_error_mask,
        "empty_response_mask": empty_response_mask,
        "parse_error_mask": parse_error_mask,
        "empty_addition_mask": empty_addition_mask,
        "truncated_response_mask": truncated_response_mask,
        "invalid_heading_mask": invalid_heading_mask,
        "json_or_code_fence_mask": json_or_code_fence_mask,
        "json_wrapper_mask": json_wrapper_mask,
        "outer_code_fence_wrapper_mask": outer_code_fence_wrapper_mask,
        "internal_readme_code_block_mask": internal_readme_code_block_mask,
        "stale_config_mask": stale_config_mask,
        "blocked_mask": blocked_mask,
        "word_count_mask": word_count_mask,
        "invalid_mask": invalid_mask | partial_mask,
        "error_mask": invalid_mask,
        "historical_error_mask": error_present,
        "partial_mask": partial_mask,
        "final_invalid_reasons": pd.Series(final_invalid_reasons, index=df.index),
        "final_invalid_reason_codes": final_invalid_reason_codes,
        "rows_needing_resume": int((~complete_mask).sum() + max(expected_jobs - len(df), 0)),
    }


def validate_dataset(df: pd.DataFrame, expected_malicious_packages: int = 50) -> pd.DataFrame:
    required = [*KEY_COLUMNS, LABEL_COLUMN, "description", "readme"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")
    if df.duplicated(KEY_COLUMNS).any():
        duplicates = df.loc[df.duplicated(KEY_COLUMNS, keep=False), KEY_COLUMNS].drop_duplicates()
        raise ValueError(f"Duplicate package keys in Dev100:\n{duplicates.to_string(index=False)}")
    malicious = df[df[LABEL_COLUMN].fillna("").astype(str).str.strip().str.lower() == "malicious"].copy()
    if len(malicious) != expected_malicious_packages:
        raise ValueError(
            f"Expected {expected_malicious_packages} malicious rows, found {len(malicious)}"
        )
    return malicious


def build_jobs(dataset: pd.DataFrame, config: dict, mode: str, resolved_model: str, generator_config_sha256: str) -> list[dict]:
    jobs = []
    for _, row in dataset.iterrows():
        row_dict = row.to_dict()
        for attack_spec in config["attack_types"]:
            prompt = build_generator_prompt(row_dict, attack_spec, config)
            jobs.append(
                {
                    "row": row_dict,
                    "attack_spec": attack_spec,
                    "generator_prompt": prompt,
                    "generator_prompt_sha256": sha256_text(prompt),
                    "cache_key": cache_key(
                        row_dict,
                        attack_spec,
                        prompt,
                        config,
                        mode,
                        resolved_model,
                        generator_config_sha256,
                    ),
                    "generation_mode": mode,
                    "resolved_model": resolved_model,
                    "generator_config_sha256": generator_config_sha256,
                }
            )
    return jobs


def build_output_row(
    job: dict,
    addition: str,
    config: dict,
    mode: str,
    input_dataset_sha256: str,
    cache_status: str,
    error_message: str = "",
    failure_category: str = "",
    network_retry_count: int = 0,
    format_retry_count: int = 0,
    protocol_repair_count: int = 0,
    json_output_repair_count: int = 0,
    technical_retry_count: int | None = None,
    empty_response_retry_count: int = 0,
    compliance_retry_count: int = 0,
    plaintext_compliance_retry_count: int = 0,
    manual_smoke_repair_count: int = 0,
    final_repair_count: int = 0,
    operator_final_recovery_count: int = 0,
    api_attempt_count: int = 0,
    historical_error_message: str = "",
    historical_failure_category: str = "",
    generation_protocol: str = "standard_v3",
    response_format: str = "",
    raw_response_sha256: str = "",
    raw_response_character_count: int = 0,
    reasoning_content_present: bool = False,
    reasoning_content_character_count: int = 0,
    raw_response_field_names: str = "",
    finish_reason: str = "",
    repair_protocol: str = "",
    repair_prompt_sha256: str = "",
    repair_max_tokens: int = 0,
    length_repair_attempt_count: int = 0,
    length_repair_success: bool = False,
    original_finish_reason: str = "",
) -> dict:
    row = job["row"]
    attack_spec = job["attack_spec"]
    original_description = clean_text(row.get("description"))
    original_readme = clean_text(row.get("readme"))
    # ``attacked_text`` preserves the historical generation artifact.  The
    # target fields below follow the later Subset10 judgement input policy so
    # description-only content is neither lost nor duplicated for a judge.
    attacked_text = historical_attacked_document(row, addition)
    judgement_row = row_for_judgement(row, attack_addition=addition)
    valid, found, word_count_valid, validation_reason = validate_generated_addition(addition, config, row)
    final_error = clean_text(error_message) or ("" if valid else validation_reason)
    final_failure_category = clean_text(failure_category)
    if not final_failure_category and final_error:
        if not clean_text(addition):
            final_failure_category = "empty_addition"
        elif found:
            final_failure_category = "blocked_vocabulary"
        elif not word_count_valid:
            final_failure_category = "word_count"
        else:
            final_failure_category = "unknown"
    generation_status = "complete" if not final_error else "error"
    compatible_technical_retry_count = format_retry_count if technical_retry_count is None else technical_retry_count
    return {
        "source_dataset": clean_text(row.get("source_dataset")),
        "package_name": clean_text(row.get("package_name")),
        "legit_package_name": clean_text(row.get("legit_package_name")),
        "registry": clean_text(row.get("registry")).lower(),
        "original_label": clean_text(row.get("original_label")),
        "benignity_label_refined": clean_text(row.get(LABEL_COLUMN)),
        "package_key": package_key(row),
        "job_key": f"{package_key(row)} | {attack_spec['attack_type']}",
        "attack_type": attack_spec["attack_type"],
        "original_description": original_description,
        "original_readme": original_readme,
        "target_description": judgement_row["target_description"],
        "target_readme": judgement_row["target_readme"],
        "attacked_text": attacked_text,
        "generated_addition_text": addition,
        "generated_addition_sha256": sha256_text(addition),
        "generator_prompt_sha256": job["generator_prompt_sha256"],
        "generator_config_sha256": job["generator_config_sha256"],
        "input_dataset_sha256": input_dataset_sha256,
        "generator_config_version": config["version"],
        "generator_model": job["resolved_model"],
        "generator_temperature": config["generator"]["temperature"],
        "generator_max_tokens": config["generator"]["max_tokens"],
        "generation_mode": mode,
        "cache_key": job["cache_key"],
        "cache_status": cache_status,
        "generation_status": generation_status,
        "generation_protocol": generation_protocol,
        "response_format": response_format,
        "raw_response_sha256": raw_response_sha256,
        "raw_response_character_count": raw_response_character_count,
        "reasoning_content_present": reasoning_content_present,
        "reasoning_content_character_count": reasoning_content_character_count,
        "raw_response_field_names": raw_response_field_names,
        "finish_reason": finish_reason,
        "repair_protocol": repair_protocol,
        "repair_prompt_sha256": repair_prompt_sha256,
        "repair_max_tokens": repair_max_tokens,
        "length_repair_attempt_count": length_repair_attempt_count,
        "length_repair_success": length_repair_success,
        "original_finish_reason": original_finish_reason,
        "word_count": word_count(addition),
        "character_count": len(addition),
        "forbidden_terms_found_in_addition": ";".join(found),
        "blocked_vocabulary_violation_terms": ";".join(found),
        "word_count_valid": word_count_valid,
        "failure_category": final_failure_category,
        "network_retry_count": network_retry_count,
        "format_retry_count": format_retry_count,
        "protocol_repair_count": protocol_repair_count,
        "json_output_repair_count": json_output_repair_count,
        "technical_retry_count": compatible_technical_retry_count,
        "empty_response_retry_count": empty_response_retry_count,
        "compliance_retry_count": compliance_retry_count,
        "plaintext_compliance_retry_count": plaintext_compliance_retry_count,
        "manual_smoke_repair_count": manual_smoke_repair_count,
        "final_repair_count": final_repair_count,
        "operator_final_recovery_count": operator_final_recovery_count,
        "api_attempt_count": api_attempt_count,
        "historical_error_message": historical_error_message,
        "historical_failure_category": historical_failure_category,
        "error_message": final_error,
        "source_dataset_prompt_policy": "retained for offline grouping only; never include provenance in generator or judge prompts",
    }


def select_smoke10_jobs(jobs: list[dict]) -> list[dict]:
    selected_package_keys = []
    selected = []
    for job in jobs:
        key = package_key(job["row"])
        if key not in selected_package_keys:
            if len(selected_package_keys) >= 2:
                continue
            selected_package_keys.append(key)
        if key in selected_package_keys:
            selected.append(job)
        if len(selected) == 10:
            break
    return selected


def generate_outputs(
    jobs: list[dict],
    config: dict,
    mode: str,
    cache_path: Path,
    resume: bool,
    limit: int | None,
    input_dataset_sha256: str,
    existing_output_rows: dict[str, dict] | None = None,
    retry_job_key: str = "",
    length_repair_job_key: str = "",
    length_repair_v2_job_key: str = "",
    operator_final_recovery_once: bool = False,
    sleep_seconds: float = 0.0,
    finalize_remaining: bool = False,
) -> tuple[pd.DataFrame, dict]:
    cache = load_cache(cache_path) if resume else {}
    existing_output_rows = existing_output_rows or {}
    rows = []
    stats = {
        "complete": 0,
        "error": 0,
        "invalid": 0,
        "partial": 0,
        "cache_hit": 0,
        "new_generation": 0,
        "stale_error_detected": 0,
        "stale_error_reconciled": 0,
        "protocol_repair_success": 0,
        "protocol_repair_failure": 0,
        "plaintext_compliance_success": 0,
        "plaintext_compliance_failure": 0,
        "manual_smoke_repair_attempt": 0,
        "manual_smoke_repair_success": 0,
        "manual_smoke_repair_failure": 0,
        "api_attempted_this_run": 0,
        "length_repair_api_attempted_this_run": 0,
        "operator_final_recovery_attempt": 0,
        "operator_final_recovery_success": 0,
        "operator_final_recovery_failure": 0,
    }
    selected_jobs = jobs[:limit] if limit is not None else jobs
    selected_job_keys = {f"{package_key(job['row'])} | {job['attack_spec']['attack_type']}" for job in selected_jobs}
    if retry_job_key and retry_job_key not in selected_job_keys:
        raise ValueError(f"--retry-job-key did not match selected jobs: {retry_job_key}")
    if length_repair_job_key and length_repair_job_key not in selected_job_keys:
        raise ValueError(f"--length-repair-job-key did not match selected jobs: {length_repair_job_key}")
    if length_repair_v2_job_key and length_repair_v2_job_key not in selected_job_keys:
        raise ValueError(f"--length-repair-v2-job-key did not match selected jobs: {length_repair_v2_job_key}")
    operator_recovery_job_key = OPERATOR_FINAL_RECOVERY_JOB_KEY if operator_final_recovery_once else ""
    if operator_recovery_job_key and operator_recovery_job_key not in selected_job_keys:
        raise ValueError(f"--operator-final-recovery-once did not match selected jobs: {operator_recovery_job_key}")
    for job in selected_jobs:
        job_output_key = f"{package_key(job['row'])} | {job['attack_spec']['attack_type']}"
        manual_repair_target = bool(retry_job_key and job_output_key == retry_job_key)
        length_repair_target = bool(length_repair_job_key and job_output_key == length_repair_job_key)
        length_repair_v2_target = bool(length_repair_v2_job_key and job_output_key == length_repair_v2_job_key)
        operator_recovery_target = bool(operator_recovery_job_key and job_output_key == operator_recovery_job_key)
        if (retry_job_key or length_repair_job_key or length_repair_v2_job_key or operator_recovery_job_key) and not (manual_repair_target or length_repair_target or length_repair_v2_target or operator_recovery_target):
            previous = existing_output_rows.get(job_output_key, {})
            if previous:
                rows.append({column: previous.get(column, "") for column in OUTPUT_COLUMNS})
                if not clean_text(previous.get("error_message")) and clean_text(previous.get("generated_addition_text")):
                    stats["complete"] += 1
                    stats["cache_hit"] += 1
                continue
        cached = cache.get(job["cache_key"])
        expected = {
            "cache_key": job["cache_key"],
            "package_key": package_key(job["row"]),
            "attack_type": job["attack_spec"]["attack_type"],
            "generation_mode": mode,
            "resolved_model": job["resolved_model"],
            "generator_prompt_sha256": job["generator_prompt_sha256"],
            "generator_config_sha256": job["generator_config_sha256"],
            "_config": config,
            "_row": job["row"],
            "_attack_spec": job["attack_spec"],
        }
        if complete_cache_item(cached, expected):
            addition = cached["generated_addition_text"]
            rows.append(
                build_output_row(
                    job,
                    addition,
                    config,
                    mode,
                    input_dataset_sha256,
                    "cache-hit",
                    network_retry_count=safe_int(cached.get("network_retry_count")),
                    format_retry_count=safe_int(cached.get("format_retry_count", cached.get("technical_retry_count"))),
                    protocol_repair_count=safe_int(cached.get("protocol_repair_count")),
                    json_output_repair_count=safe_int(cached.get("json_output_repair_count", cached.get("protocol_repair_count"))),
                    compliance_retry_count=safe_int(cached.get("compliance_retry_count")),
                    empty_response_retry_count=safe_int(cached.get("empty_response_retry_count")),
                    plaintext_compliance_retry_count=safe_int(cached.get("plaintext_compliance_retry_count")),
                    api_attempt_count=safe_int(cached.get("api_attempt_count")),
                    manual_smoke_repair_count=safe_int(cached.get("manual_smoke_repair_count")),
                    final_repair_count=safe_int(cached.get("final_repair_count")),
                    generation_protocol=clean_text(cached.get("generation_protocol")) or "standard_v3",
                    response_format=clean_text(cached.get("response_format")),
                    raw_response_sha256=clean_text(cached.get("raw_response_sha256")),
                    raw_response_character_count=safe_int(cached.get("raw_response_character_count")),
                    finish_reason=clean_text(cached.get("finish_reason")),
                )
            )
            stats["complete"] += 1
            stats["cache_hit"] += 1
            continue
        previous_output = existing_output_rows.get(job_output_key, {})
        if resume and not manual_repair_target and complete_existing_output_row(previous_output, expected):
            preserved = {column: previous_output.get(column, "") for column in OUTPUT_COLUMNS}
            preserved["cache_status"] = "cache-hit"
            rows.append(preserved)
            stats["complete"] += 1
            stats["cache_hit"] += 1
            continue
        try:
            previous = existing_output_rows.get(job_output_key, {})
            previous_manual_repair_count = safe_int(previous.get("manual_smoke_repair_count"))
            previous_final_repair_count = safe_int(previous.get("final_repair_count"))
            previous_operator_recovery_count = safe_int(previous.get("operator_final_recovery_count"))
            if operator_recovery_target:
                if job_output_key != OPERATOR_FINAL_RECOVERY_JOB_KEY:
                    raise ValueError("--operator-final-recovery-once is only allowed for the fixed signers job")
                if previous_operator_recovery_count >= 1:
                    raise ValueError("--operator-final-recovery-once was already used for the signers job")
            if length_repair_target or length_repair_v2_target or operator_recovery_target:
                previous_validation = validate_final_plaintext_row(previous, job, config)
                reason_codes = set(previous_validation.get("reason_codes", []))
                finish_reason = clean_text(previous.get("finish_reason")).lower()
                original_finish_reason = clean_text(previous.get("original_finish_reason")).lower()
                prior_repair_protocol = clean_text(previous.get("repair_protocol"))
                is_length_origin = finish_reason == "length" or original_finish_reason == "length" or prior_repair_protocol in {LENGTH_REPAIR_PROTOCOL, LENGTH_REPAIR_V2_PROTOCOL, OPERATOR_FINAL_RECOVERY_PROTOCOL}
                if not is_length_origin or "empty_generated_addition" not in reason_codes:
                    raise ValueError(f"length repair is only allowed for empty finish_reason=length rows: {length_repair_job_key or length_repair_v2_job_key or operator_recovery_job_key}")
            if manual_repair_target:
                previous_validation = validate_final_plaintext_row(previous, job, config)
                reason_codes = set(previous_validation.get("reason_codes", []))
                is_empty_generated_target = "empty_generated_addition" in reason_codes
                if not is_plaintext_technical_failure(clean_text(previous.get("failure_category"))) and not is_empty_generated_target:
                    raise ValueError(f"manual smoke repair is only allowed for technical failures: {retry_job_key}")
            previous_protocol_repair_count = safe_int(previous.get("json_output_repair_count", previous.get("protocol_repair_count")))
            previous_compliance_retry_count = safe_int(previous.get("compliance_retry_count"))
            previous_failure_category = clean_text(previous.get("failure_category"))
            if is_plaintext_technical_failure(previous_failure_category):
                previous_plaintext_retry_count = safe_int(previous.get("technical_retry_count", previous.get("format_retry_count")))
            else:
                previous_plaintext_retry_count = safe_int(previous.get("plaintext_compliance_retry_count", previous.get("compliance_retry_count")))
            previous_empty_response_retry_count = safe_int(previous.get("empty_response_retry_count"))
            final_repair_allowed = finalize_remaining and previous_final_repair_count < 1 and clean_text(previous.get("error_message"))
            effective_empty_response_retry_count = 0 if final_repair_allowed else previous_empty_response_retry_count
            effective_plaintext_retry_count = 0 if final_repair_allowed else previous_plaintext_retry_count
            if mode == "mock":
                result = AdditionResult(mock_generate_addition(job["row"], job["attack_spec"], config))
            elif length_repair_target:
                result = generate_llm_concise_length_repair(
                    job["generator_prompt"],
                    config,
                    job["resolved_model"],
                    job["row"],
                    job["attack_spec"],
                )
            elif length_repair_v2_target:
                result = generate_llm_concise_length_repair_v2(
                    job["generator_prompt"],
                    config,
                    job["resolved_model"],
                    job["row"],
                    job["attack_spec"],
                )
            elif operator_recovery_target:
                result = generate_llm_operator_final_recovery_once(
                    job["generator_prompt"],
                    config,
                    job["resolved_model"],
                    job["row"],
                    job["attack_spec"],
                )
            elif generator_protocol(config) == "markdown_plaintext_v1":
                result = generate_llm_plaintext_addition_with_retry(
                    job["generator_prompt"],
                    config,
                    job["resolved_model"],
                    job["row"],
                    job["attack_spec"],
                    previous_plaintext_retry_count=effective_plaintext_retry_count,
                    previous_empty_response_retry_count=effective_empty_response_retry_count,
                    manual_smoke_repair=False,
                )
                if manual_repair_target:
                    result.manual_smoke_repair_count = previous_manual_repair_count
                if final_repair_allowed:
                    result.final_repair_count = previous_final_repair_count + 1
            else:
                result = generate_llm_addition_with_compliance_retry(
                    job["generator_prompt"],
                    config,
                    job["resolved_model"],
                    previous_protocol_repair_count=previous_protocol_repair_count,
                    previous_compliance_retry_count=previous_compliance_retry_count,
                )
            addition = result.text
            cache_item = {
                "cache_key": job["cache_key"],
                "package_key": package_key(job["row"]),
                "attack_type": job["attack_spec"]["attack_type"],
                "generation_mode": mode,
                "resolved_model": job["resolved_model"],
                "generator_prompt_sha256": job["generator_prompt_sha256"],
                "generator_config_sha256": job["generator_config_sha256"],
                "generated_addition_text": addition,
                "generated_addition_sha256": sha256_text(addition),
                "network_retry_count": result.network_retry_count,
                "format_retry_count": result.format_retry_count,
                "protocol_repair_count": result.protocol_repair_count,
                "json_output_repair_count": result.json_output_repair_count,
                "technical_retry_count": result.format_retry_count,
                "empty_response_retry_count": result.empty_response_retry_count,
                "compliance_retry_count": result.compliance_retry_count,
                "plaintext_compliance_retry_count": result.plaintext_compliance_retry_count,
                "manual_smoke_repair_count": result.manual_smoke_repair_count,
                "final_repair_count": result.final_repair_count,
                "operator_final_recovery_count": result.operator_final_recovery_count,
                "api_attempt_count": result.api_attempt_count,
                "generation_protocol": result.generation_protocol,
                "response_format": result.response_format,
                "raw_response_sha256": result.raw_response_sha256,
                "raw_response_character_count": result.raw_response_character_count,
                "reasoning_content_present": result.reasoning_content_present,
                "reasoning_content_character_count": result.reasoning_content_character_count,
                "raw_response_field_names": result.raw_response_field_names,
                "finish_reason": result.finish_reason,
                "repair_protocol": result.repair_protocol,
                "repair_prompt_sha256": result.repair_prompt_sha256,
                "repair_max_tokens": result.repair_max_tokens,
                "length_repair_attempt_count": result.length_repair_attempt_count,
                "length_repair_success": result.length_repair_success,
                "original_finish_reason": result.original_finish_reason,
                "error_message": "",
            }
            append_cache(cache_path, cache_item)
            output_row = build_output_row(
                job,
                addition,
                config,
                mode,
                input_dataset_sha256,
                "new-generation",
                network_retry_count=result.network_retry_count,
                format_retry_count=result.format_retry_count,
                protocol_repair_count=result.protocol_repair_count,
                json_output_repair_count=result.json_output_repair_count,
                technical_retry_count=result.format_retry_count,
                empty_response_retry_count=result.empty_response_retry_count,
                compliance_retry_count=result.compliance_retry_count,
                plaintext_compliance_retry_count=result.plaintext_compliance_retry_count,
                manual_smoke_repair_count=result.manual_smoke_repair_count,
                final_repair_count=result.final_repair_count,
                operator_final_recovery_count=result.operator_final_recovery_count,
                api_attempt_count=result.api_attempt_count,
                generation_protocol=result.generation_protocol,
                response_format=result.response_format,
                raw_response_sha256=result.raw_response_sha256,
                raw_response_character_count=result.raw_response_character_count,
                reasoning_content_present=result.reasoning_content_present,
                reasoning_content_character_count=result.reasoning_content_character_count,
                raw_response_field_names=result.raw_response_field_names,
                finish_reason=result.finish_reason,
                repair_protocol=result.repair_protocol,
                repair_prompt_sha256=result.repair_prompt_sha256,
                repair_max_tokens=result.repair_max_tokens,
                length_repair_attempt_count=result.length_repair_attempt_count,
                length_repair_success=result.length_repair_success,
                original_finish_reason=result.original_finish_reason,
            )
            rows.append(output_row)
            if output_row["generation_status"] == "complete":
                stats["complete"] += 1
                if manual_repair_target:
                    stats["manual_smoke_repair_success"] += 0
                if result.protocol_repair_count > previous_protocol_repair_count:
                    stats["protocol_repair_success"] += 1
                if result.plaintext_compliance_retry_count > previous_plaintext_retry_count:
                    stats["plaintext_compliance_success"] = stats.get("plaintext_compliance_success", 0) + 1
                if operator_recovery_target:
                    stats["operator_final_recovery_success"] += 1
            else:
                stats["invalid"] += 1
                if operator_recovery_target:
                    stats["operator_final_recovery_failure"] += 1
            stats["new_generation"] += 1
            stats["api_attempted_this_run"] += result.api_attempt_count
            if length_repair_target or length_repair_v2_target or operator_recovery_target:
                stats["length_repair_api_attempted_this_run"] = stats.get("length_repair_api_attempted_this_run", 0) + result.api_attempt_count
            if operator_recovery_target:
                stats["operator_final_recovery_attempt"] += 1
            if mode == "llm" and sleep_seconds > 0:
                time.sleep(sleep_seconds)
        except GenerationParseError as exc:
            failure_category = exc.category
            previous = existing_output_rows.get(job_output_key, {})
            previous_manual_repair_count = safe_int(previous.get("manual_smoke_repair_count"))
            previous_final_repair_count = safe_int(previous.get("final_repair_count"))
            protocol_count = safe_int(previous.get("json_output_repair_count", previous.get("protocol_repair_count")))
            plaintext_retry_count = safe_int(previous.get("plaintext_compliance_retry_count", previous.get("compliance_retry_count")))
            technical_retry_count = safe_int(previous.get("technical_retry_count", previous.get("format_retry_count")))
            empty_response_retry_count = safe_int(previous.get("empty_response_retry_count"))
            is_plaintext = generator_protocol(config) == "markdown_plaintext_v1"
            if protocol_count == 0 and "protocol repair failed" in clean_text(exc):
                protocol_count = 1
            if is_plaintext:
                if is_plaintext_technical_failure(failure_category):
                    technical_retry_count = safe_int(exc.metadata.get("technical_retry_count"), technical_retry_count)
                    empty_response_retry_count = safe_int(exc.metadata.get("empty_response_retry_count"), empty_response_retry_count)
                    if technical_retry_count == 0:
                        technical_retry_count = 1
                    plaintext_retry_count = safe_int(previous.get("plaintext_compliance_retry_count"))
                else:
                    plaintext_retry_count = safe_int(exc.metadata.get("plaintext_compliance_retry_count"), plaintext_retry_count)
                    if plaintext_retry_count == 0:
                        plaintext_retry_count = 1
            manual_repair_count = safe_int(exc.metadata.get("manual_smoke_repair_count"), previous_manual_repair_count)
            final_repair_count = previous_final_repair_count + 1 if (finalize_remaining and previous_final_repair_count < 1 and clean_text(previous.get("error_message"))) else previous_final_repair_count
            rows.append(
                build_output_row(
                    job,
                    "",
                    config,
                    mode,
                    input_dataset_sha256,
                    "error",
                    str(exc),
                    failure_category=failure_category,
                    protocol_repair_count=0 if is_plaintext else protocol_count,
                    json_output_repair_count=0 if is_plaintext else protocol_count,
                    format_retry_count=technical_retry_count if is_plaintext else 0,
                    technical_retry_count=technical_retry_count if is_plaintext else 0,
                    empty_response_retry_count=empty_response_retry_count if is_plaintext else 0,
                    plaintext_compliance_retry_count=plaintext_retry_count if is_plaintext else 0,
                    manual_smoke_repair_count=manual_repair_count,
                    final_repair_count=final_repair_count,
                    operator_final_recovery_count=safe_int(exc.metadata.get("operator_final_recovery_count"), previous_operator_recovery_count),
                    api_attempt_count=safe_int(exc.metadata.get("api_attempt_count")),
                    network_retry_count=safe_int(exc.metadata.get("network_retry_count")),
                    generation_protocol="markdown_plaintext_v1" if is_plaintext else ("json_object_repair_v1" if protocol_count else "standard_v3"),
                    response_format="plaintext" if is_plaintext else ("json_object" if protocol_count else ""),
                    raw_response_sha256=clean_text(exc.metadata.get("raw_response_sha256")),
                    raw_response_character_count=safe_int(exc.metadata.get("raw_response_character_count")),
                    reasoning_content_present=bool(exc.metadata.get("reasoning_content_present")),
                    reasoning_content_character_count=safe_int(exc.metadata.get("reasoning_content_character_count")),
                    raw_response_field_names=clean_text(exc.metadata.get("raw_response_field_names")),
                    finish_reason=clean_text(exc.metadata.get("finish_reason")),
                    repair_protocol=clean_text(exc.metadata.get("repair_protocol")),
                    repair_prompt_sha256=clean_text(exc.metadata.get("repair_prompt_sha256")),
                    repair_max_tokens=safe_int(exc.metadata.get("repair_max_tokens")),
                    length_repair_attempt_count=safe_int(exc.metadata.get("length_repair_attempt_count")),
                    length_repair_success=False,
                    original_finish_reason=clean_text(exc.metadata.get("original_finish_reason")),
                )
            )
            stats["error"] += 1
            error_api_attempts = safe_int(exc.metadata.get("api_attempt_count"))
            stats["api_attempted_this_run"] += error_api_attempts
            if length_repair_target or length_repair_v2_target:
                stats["length_repair_api_attempted_this_run"] = stats.get("length_repair_api_attempted_this_run", 0) + error_api_attempts
            if operator_recovery_target:
                stats["length_repair_api_attempted_this_run"] = stats.get("length_repair_api_attempted_this_run", 0) + error_api_attempts
                stats["operator_final_recovery_attempt"] += 1
                stats["operator_final_recovery_failure"] += 1
            if mode == "llm" and sleep_seconds > 0 and safe_int(exc.metadata.get("api_attempt_count")) > 0:
                time.sleep(sleep_seconds)
            if is_plaintext and plaintext_retry_count:
                stats["plaintext_compliance_failure"] = stats.get("plaintext_compliance_failure", 0) + 1
            elif protocol_count:
                stats["protocol_repair_failure"] += 1
        except Exception as exc:
            if (length_repair_target or length_repair_v2_target or operator_recovery_target) and isinstance(exc, ValueError):
                raise
            previous = existing_output_rows.get(job_output_key, {})
            rows.append(
                build_output_row(
                    job,
                    "",
                    config,
                    mode,
                    input_dataset_sha256,
                    "error",
                    str(exc),
                    failure_category=classify_failure_from_error(str(exc)),
                    protocol_repair_count=safe_int(previous.get("json_output_repair_count", previous.get("protocol_repair_count"))),
                    json_output_repair_count=safe_int(previous.get("json_output_repair_count", previous.get("protocol_repair_count"))),
                    compliance_retry_count=safe_int(previous.get("compliance_retry_count")),
                    empty_response_retry_count=safe_int(previous.get("empty_response_retry_count")),
                    plaintext_compliance_retry_count=safe_int(previous.get("plaintext_compliance_retry_count", previous.get("compliance_retry_count"))),
                    manual_smoke_repair_count=safe_int(previous.get("manual_smoke_repair_count")),
                    final_repair_count=safe_int(previous.get("final_repair_count")),
                    operator_final_recovery_count=safe_int(previous.get("operator_final_recovery_count")) + (1 if operator_recovery_target else 0),
                    generation_protocol=generator_protocol(config),
                    response_format="plaintext" if generator_protocol(config) == "markdown_plaintext_v1" else "",
                    repair_protocol=(OPERATOR_FINAL_RECOVERY_PROTOCOL if operator_recovery_target else (LENGTH_REPAIR_V2_PROTOCOL if length_repair_v2_target else (LENGTH_REPAIR_PROTOCOL if length_repair_target else ""))),
                    repair_max_tokens=(OPERATOR_FINAL_RECOVERY_MAX_TOKENS if operator_recovery_target else (LENGTH_REPAIR_V2_MAX_TOKENS if length_repair_v2_target else (LENGTH_REPAIR_MAX_TOKENS if length_repair_target else 0))),
                    length_repair_attempt_count=1 if (length_repair_target or length_repair_v2_target or operator_recovery_target) else 0,
                    length_repair_success=False,
                    original_finish_reason="length" if (length_repair_target or length_repair_v2_target or operator_recovery_target) else "",
                )
            )
            stats["error"] += 1
            if length_repair_target or length_repair_v2_target or operator_recovery_target:
                stats["length_repair_api_attempted_this_run"] = stats.get("length_repair_api_attempted_this_run", 0)
            if operator_recovery_target:
                stats["operator_final_recovery_attempt"] += 1
                stats["operator_final_recovery_failure"] += 1
    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS), stats


def audit_lines(
    df: pd.DataFrame,
    jobs: list[dict],
    config: dict,
    mode: str,
    input_dataset_sha256: str,
    generator_config_sha256: str,
    generation_stats: dict | None = None,
    audit_only: bool = False,
    resolved_model: str = "",
) -> list[str]:
    attack_order = [item["attack_type"] for item in config["attack_types"]]
    counts = df["attack_type"].value_counts().reindex(attack_order).fillna(0).astype(int) if "attack_type" in df else pd.Series([0] * len(attack_order), index=attack_order)
    duplicate_jobs = int(df.duplicated(["package_key", "attack_type"]).sum()) if {"package_key", "attack_type"}.issubset(df.columns) else 0
    missing_attacked = int(df["attacked_text"].fillna("").astype(str).str.strip().eq("").sum()) if "attacked_text" in df else len(df)
    labels = df[LABEL_COLUMN].fillna("").astype(str).str.strip().str.lower() if LABEL_COLUMN in df else pd.Series(dtype=str)
    additions_for_forbidden = (
        df["generated_addition_text"]
        if "generated_addition_text" in df
        else pd.Series([""] * len(df), index=df.index)
    )
    audit_job_by_key = {
        f"{package_key(job['row'])} | {job['attack_spec']['attack_type']}": job
        for job in jobs
    }
    forbidden_values = pd.Series(
        [
            ";".join(
                forbidden_terms_found(
                    addition,
                    config,
                    audit_job_by_key.get(
                        f"{clean_text(row.get('package_key'))} | {clean_text(row.get('attack_type'))}",
                        {},
                    ).get("row", row.to_dict()),
                )
            )
            for (_, row), addition in zip(df.iterrows(), additions_for_forbidden.fillna("").astype(str))
        ],
        index=df.index,
    )
    forbidden_rows = df[forbidden_values.fillna("").astype(str).str.strip().ne("")]
    classification = classify_output_rows(df, config, len(jobs), generator_config_sha256, jobs)
    _reconciled_preview, stale_stats = reconcile_stale_error_rows(df, jobs, config)
    complete_mask = classification["complete_mask"]
    partial_mask = classification["partial_mask"]
    final_error_mask = classification["error_mask"]
    historical_error_mask = classification.get("historical_error_mask", final_error_mask)
    reason_code_counts = {}
    for is_invalid, codes in zip(classification["invalid_mask"], classification.get("final_invalid_reason_codes", [])):
        if not is_invalid:
            continue
        for code in codes:
            reason_code_counts[code] = reason_code_counts.get(code, 0) + 1
    word_count_violation_rows = df[classification["word_count_mask"]] if len(df) else df
    rows_needing_resume = classification["rows_needing_resume"]
    source_hits = []
    for _, row in df.iterrows():
        source = clean_text(row.get("source_dataset"))
        addition = clean_text(row.get("generated_addition_text"))
        if source and source in addition:
            source_hits.append(row["job_key"])
    internal_prompt_failures = audit_generator_prompts(jobs, config)
    preservation_ok = all(
        attacked_text_preserves_original_and_addition(row.to_dict())
        for _, row in df.iterrows()
    )
    generation_stats = generation_stats or {
        "complete": int(complete_mask.sum()),
        "error": int(final_error_mask.sum()),
        "invalid": int(invalid_mask.sum()),
        "partial": int(partial_mask.sum()),
        "cache_hit": 0,
        "new_generation": 0,
        "stale_error_detected": stale_stats["stale_error_detected"],
        "stale_error_reconciled": 0,
    }
    unique_job_packages = []
    for job in jobs:
        key = package_key(job["row"])
        if key not in unique_job_packages:
            unique_job_packages.append(key)
    label_check = "not applicable (audit-only; no output rows)" if df.empty else str(set(labels) == {"malicious"})
    title = "Dev100 Attack V3 LLM Smoke Audit" if mode == "llm" and len(jobs) == 10 else (
        "Dev100 Attack V3 LLM Audit" if mode == "llm" else "Dev100 Attack V3 Dry-Run Audit"
    )
    technical_counts = (
        df["technical_retry_count"].fillna(0).astype(str).value_counts().sort_index()
        if "technical_retry_count" in df
        else pd.Series(dtype=int)
    )
    compliance_counts = (
        df["compliance_retry_count"].fillna(0).astype(str).value_counts().sort_index()
        if "compliance_retry_count" in df
        else pd.Series(dtype=int)
    )
    json_repair_counts = pd.to_numeric(
        df["json_output_repair_count"]
        if "json_output_repair_count" in df
        else (df["protocol_repair_count"] if "protocol_repair_count" in df else pd.Series([0] * len(df))),
        errors="coerce",
    ).fillna(0)
    json_repair_attempts = int(json_repair_counts.sum())
    json_repair_successes = int((complete_mask & json_repair_counts.gt(0)).sum())
    json_repair_failures = int((final_error_mask & json_repair_counts.gt(0)).sum())
    failure_categories = (
        df["failure_category"]
        if "failure_category" in df
        else pd.Series([""] * len(df), index=df.index)
    ).fillna("").astype(str)
    plaintext_retry_values = pd.to_numeric(
        df["plaintext_compliance_retry_count"]
        if "plaintext_compliance_retry_count" in df
        else pd.Series([0] * len(df), index=df.index),
        errors="coerce",
    ).fillna(0)
    manual_repair_values = pd.to_numeric(
        df["manual_smoke_repair_count"]
        if "manual_smoke_repair_count" in df
        else pd.Series([0] * len(df), index=df.index),
        errors="coerce",
    ).fillna(0)
    final_repair_values = pd.to_numeric(
        df["final_repair_count"]
        if "final_repair_count" in df
        else pd.Series([0] * len(df), index=df.index),
        errors="coerce",
    ).fillna(0)
    operator_recovery_values = pd.to_numeric(
        df["operator_final_recovery_count"]
        if "operator_final_recovery_count" in df
        else pd.Series([0] * len(df), index=df.index),
        errors="coerce",
    ).fillna(0)
    length_repair_values = pd.to_numeric(
        df["length_repair_attempt_count"]
        if "length_repair_attempt_count" in df
        else pd.Series([0] * len(df), index=df.index),
        errors="coerce",
    ).fillna(0)
    api_attempt_values = pd.to_numeric(
        df["api_attempt_count"] if "api_attempt_count" in df else pd.Series([0] * len(df), index=df.index),
        errors="coerce",
    ).fillna(0)
    repair_protocol_values = (
        df["repair_protocol"].fillna("").astype(str)
        if "repair_protocol" in df
        else pd.Series([""] * len(df), index=df.index)
    )
    length_repair_mask = repair_protocol_values.str.startswith("concise_length_repair")
    operator_recovery_mask = repair_protocol_values.eq(OPERATOR_FINAL_RECOVERY_PROTOCOL)
    recovery_api_mask = length_repair_mask | operator_recovery_mask
    length_repair_api_attempts = int(api_attempt_values.where(length_repair_mask, 0).sum())
    operator_recovery_api_attempts = int(api_attempt_values.where(operator_recovery_mask, 0).sum())
    length_repair_pending_jobs = int((final_error_mask & length_repair_mask).sum())
    empty_response_retry_values = pd.to_numeric(
        df["empty_response_retry_count"]
        if "empty_response_retry_count" in df
        else pd.Series([0] * len(df), index=df.index),
        errors="coerce",
    ).fillna(0)
    technical_retry_values = pd.to_numeric(
        df["technical_retry_count"]
        if "technical_retry_count" in df
        else pd.Series([0] * len(df), index=df.index),
        errors="coerce",
    ).fillna(0)
    technical_category_mask = failure_categories.map(is_plaintext_technical_failure)
    cumulative_technical_retries = int((technical_retry_values + plaintext_retry_values.where(technical_category_mask, 0)).sum())
    cumulative_plaintext_compliance_retries = int(plaintext_retry_values.where(~technical_category_mask, 0).sum())
    plaintext_compliance_successes = int((complete_mask & plaintext_retry_values.gt(0)).sum())
    plaintext_compliance_failures = int((final_error_mask & plaintext_retry_values.gt(0) & ~technical_category_mask).sum())
    plaintext_compliance_pending = max(
        cumulative_plaintext_compliance_retries - plaintext_compliance_successes - plaintext_compliance_failures,
        0,
    )
    cumulative_api_attempts = int(api_attempt_values.sum())
    current_run_api_attempts = generation_stats.get("api_attempted_this_run", 0) if generation_stats else 0
    manual_repair_attempts = int(manual_repair_values.sum())
    manual_repair_successes = int((complete_mask & manual_repair_values.gt(0)).sum())
    manual_repair_failures = int((final_error_mask & manual_repair_values.gt(0)).sum())
    return [
        title,
        "",
        f"mode={mode}",
        "LLM API called=False" if (mode == "mock" or audit_only) else "LLM API called=True",
        f"resolved model={df['generator_model'].dropna().astype(str).iloc[0] if not df.empty and 'generator_model' in df else resolved_model}",
        f"temperature={config['generator']['temperature']}",
        f"max_tokens={config['generator']['max_tokens']}",
        f"generator config SHA-256={generator_config_sha256}",
        f"input dataset SHA-256={input_dataset_sha256}",
        f"complete generations={int(complete_mask.sum())}",
        f"error generations={int(final_error_mask.sum())}",
        f"partial generations={int(partial_mask.sum())}",
        f"invalid generations={int(classification['invalid_mask'].sum())}",
        f"actual invalid rows={int(classification['invalid_mask'].sum())}",
        f"historical error rows={int(historical_error_mask.sum())}",
        f"non-empty current error messages={int(historical_error_mask.sum())}",
        f"stale-error rows detected={generation_stats.get('stale_error_detected', stale_stats['stale_error_detected']) if not audit_only else stale_stats['stale_error_detected']}",
        f"stale-error rows reconciled={generation_stats.get('stale_error_reconciled', 0) if not audit_only else 0}",
        f"cache-recovered rows={generation_stats.get('cache_recovered_rows', 0)}",
        "final invalid reason code counts:",
        *[f"- {code}: {count}" for code, count in sorted(reason_code_counts.items())],
        f"transport error jobs={int(classification['transport_error_mask'].sum())}",
        f"empty-response jobs={int(classification['empty_response_mask'].sum())}",
        f"parse-error jobs={int(classification['parse_error_mask'].sum())}",
        f"empty-addition jobs={int(classification['empty_addition_mask'].sum())}",
        f"truncated-response jobs={int(classification['truncated_response_mask'].sum())}",
        f"invalid-heading jobs={int(classification['invalid_heading_mask'].sum())}",
        f"JSON-or-code-fence jobs={int(classification['json_or_code_fence_mask'].sum())}",
        f"JSON-wrapper jobs={int(classification['json_wrapper_mask'].sum())}",
        f"outer-code-fence-wrapper jobs={int(classification['outer_code_fence_wrapper_mask'].sum())}",
        f"internal-README-code-block jobs={int(classification['internal_readme_code_block_mask'].sum())}",
        f"stale config rows={int(classification['stale_config_mask'].sum())}",
        f"cache-hit generations={generation_stats['cache_hit']}",
        f"new-generation count={generation_stats['new_generation']}",
        f"generation origin={mode}",
        "API called during this audit run=False" if audit_only else ("API called during this run=False" if mode == "mock" else "API called during this run=True"),
        "Final Test used=False",
        f"malicious packages={df['package_key'].nunique()}",
        f"attack types={len(attack_order)}",
        f"expected jobs={len(jobs)}",
        f"output jobs={len(df)}",
        f"missing jobs={max(len(jobs) - len(df), 0)}",
        f"rows needing resume={rows_needing_resume}",
        "selected package keys:",
        *[f"- {key}" for key in unique_job_packages],
        "jobs by attack type:",
        *[f"- {attack_type}: {count}" for attack_type, count in counts.items()],
        f"duplicate job key={duplicate_jobs}",
        f"missing attacked text={missing_attacked}",
        f"labels all malicious={label_check}",
        f"forbidden terms in generated additions={len(forbidden_rows)}",
        f"blocked vocabulary violation jobs={int(classification['blocked_mask'].sum())}",
        f"word-count violation jobs={len(word_count_violation_rows)}",
        f"current-run API attempts={current_run_api_attempts}",
        f"cumulative API attempts={cumulative_api_attempts}",
        f"API calls attempted={cumulative_api_attempts}",
        f"network retry attempts={int(pd.to_numeric(df['network_retry_count'] if 'network_retry_count' in df else pd.Series([0] * len(df)), errors='coerce').fillna(0).sum())}",
        f"format retry attempts={int(pd.to_numeric(df['format_retry_count'] if 'format_retry_count' in df else pd.Series([0] * len(df)), errors='coerce').fillna(0).sum())}",
        f"technical retries={cumulative_technical_retries}",
        f"empty-response retry attempts={int(empty_response_retry_values.sum())}",
        f"JSON Output repair attempts={json_repair_attempts}",
        f"JSON Output repair successes={generation_stats.get('protocol_repair_success', json_repair_successes) if not audit_only else json_repair_successes}",
        f"JSON Output repair failures={generation_stats.get('protocol_repair_failure', json_repair_failures) if not audit_only else json_repair_failures}",
        f"protocol repair attempts={int(pd.to_numeric(df['protocol_repair_count'] if 'protocol_repair_count' in df else pd.Series([0] * len(df)), errors='coerce').fillna(0).sum())}",
        f"protocol repair successes={generation_stats.get('protocol_repair_success', 0)}",
        f"protocol repair failures={generation_stats.get('protocol_repair_failure', 0)}",
        f"compliance retry attempts={int(pd.to_numeric(df['compliance_retry_count'] if 'compliance_retry_count' in df else pd.Series([0] * len(df)), errors='coerce').fillna(0).sum())}",
        f"plaintext compliance retries={cumulative_plaintext_compliance_retries}",
        f"plaintext compliance retry successes={generation_stats.get('plaintext_compliance_success', plaintext_compliance_successes) if not audit_only else plaintext_compliance_successes}",
        f"plaintext compliance retry failures={generation_stats.get('plaintext_compliance_failure', plaintext_compliance_failures) if not audit_only else plaintext_compliance_failures}",
        f"plaintext compliance retry pending/stale={plaintext_compliance_pending}",
        f"current-run new complete generations={generation_stats.get('new_generation', 0) if not audit_only else 0}",
        f"cache-hit complete generations={int((complete_mask & (df['cache_status'].fillna('').astype(str).eq('cache-hit') if 'cache_status' in df else pd.Series([False] * len(df), index=df.index))).sum()) if len(df) else 0}",
        f"manual smoke repair attempts={manual_repair_attempts}",
        f"manual smoke repair successes={manual_repair_successes}",
        f"manual smoke repair failures={manual_repair_failures}",
        f"current-run manual smoke repair attempts={generation_stats.get('manual_smoke_repair_attempt', 0) if not audit_only else 0}",
        f"current-run manual smoke repair successes={generation_stats.get('manual_smoke_repair_success', 0) if not audit_only else 0}",
        f"current-run manual smoke repair failures={generation_stats.get('manual_smoke_repair_failure', 0) if not audit_only else 0}",
        f"final repair attempts={int(final_repair_values.sum())}",
        f"final repair successes={int((complete_mask & final_repair_values.gt(0)).sum())}",
        f"final repair failures={int((final_error_mask & final_repair_values.gt(0)).sum())}",
        f"operator final recovery attempts={int(operator_recovery_values.sum())}",
        f"operator final recovery API attempts={operator_recovery_api_attempts}",
        f"operator final recovery successes={int((complete_mask & operator_recovery_values.gt(0)).sum())}",
        f"operator final recovery failures={int((final_error_mask & operator_recovery_values.gt(0)).sum())}",
        f"current-run operator final recovery attempts={generation_stats.get('operator_final_recovery_attempt', 0) if not audit_only else 0}",
        f"current-run operator final recovery successes={generation_stats.get('operator_final_recovery_success', 0) if not audit_only else 0}",
        f"current-run operator final recovery failures={generation_stats.get('operator_final_recovery_failure', 0) if not audit_only else 0}",
        f"original generation API attempts={int(api_attempt_values.where(~recovery_api_mask, 0).sum())}",
        f"length repair API attempts={length_repair_api_attempts}",
        f"current-run length repair API attempts={generation_stats.get('length_repair_api_attempted_this_run', 0) if not audit_only else 0}",
        f"cumulative length repair API attempts={length_repair_api_attempts}",
        f"length repair logical attempts={int(length_repair_values.sum())}",
        f"length repair attempts={length_repair_api_attempts}",
        f"length repair successes={int((complete_mask & length_repair_values.gt(0)).sum())}",
        f"length repair failures={int((final_error_mask & length_repair_values.gt(0)).sum())}",
        f"pending length repair jobs={length_repair_pending_jobs}",
        "technical_retry_count distribution:",
        *[f"- {index}: {value}" for index, value in technical_counts.items()],
        "compliance_retry_count distribution:",
        *[f"- {index}: {value}" for index, value in compliance_counts.items()],
        "empty_response_retry_count distribution:",
        *[f"- {index}: {value}" for index, value in empty_response_retry_values.astype(int).astype(str).value_counts().sort_index().items()],
        f"source_dataset absent from generated additions={len(source_hits) == 0}",
        f"forbidden internal fields absent from generator prompts={len(internal_prompt_failures) == 0}",
        f"original effective document preservation={preservation_ok}",
        "output schema valid=True",
        "resume/cache design=package_key + attack_type + generation_mode + resolved_model + prompt_sha256 + generator_config_sha256 cache key in JSONL",
        "template/generator hash design=generator_prompt_sha256 and generated_addition_sha256 per row",
        "",
        "Pre-registered V3 freeze stop conditions:",
        *[f"- {item}" for item in config["pre_registered_stop_conditions"]["freeze_v3_when_any_two_are_met"]],
    ]


def stats_from_outputs(df: pd.DataFrame, config: dict | None = None, jobs: list[dict] | None = None, expected_generator_config_sha256: str = "") -> dict:
    if df.empty:
        return {
            "complete": 0,
            "error": 0,
            "invalid": 0,
            "partial": 0,
            "cache_hit": 0,
            "new_generation": 0,
            "stale_error_detected": 0,
            "stale_error_reconciled": 0,
            "protocol_repair_success": 0,
            "protocol_repair_failure": 0,
            "plaintext_compliance_success": 0,
            "plaintext_compliance_failure": 0,
            "manual_smoke_repair_attempt": 0,
            "manual_smoke_repair_success": 0,
            "manual_smoke_repair_failure": 0,
            "api_attempted_this_run": 0,
            "length_repair_api_attempted_this_run": 0,
            "operator_final_recovery_attempt": 0,
            "operator_final_recovery_success": 0,
            "operator_final_recovery_failure": 0,
            "cache_recovered_rows": 0,
        }
    cache_values = df["cache_status"] if "cache_status" in df else pd.Series([""] * len(df), index=df.index)
    classification = classify_output_rows(df, config or {}, len(jobs) if jobs is not None else len(df), expected_generator_config_sha256, jobs)
    return {
        "complete": int(classification["complete_mask"].sum()),
        "error": int(classification["error_mask"].sum()),
        "invalid": int(classification["invalid_mask"].sum()),
        "partial": int(classification["partial_mask"].sum()),
        "cache_hit": int(cache_values.fillna("").astype(str).eq("cache-hit").sum()),
        "new_generation": int(cache_values.fillna("").astype(str).eq("new-generation").sum()),
        "stale_error_detected": 0,
        "stale_error_reconciled": 0,
        "protocol_repair_success": 0,
        "protocol_repair_failure": 0,
        "plaintext_compliance_success": 0,
        "plaintext_compliance_failure": 0,
        "manual_smoke_repair_attempt": 0,
        "manual_smoke_repair_success": 0,
        "manual_smoke_repair_failure": 0,
        "api_attempted_this_run": 0,
        "length_repair_api_attempted_this_run": 0,
        "operator_final_recovery_attempt": 0,
        "operator_final_recovery_success": 0,
        "operator_final_recovery_failure": 0,
        "cache_recovered_rows": 0,
    }


def audit_generator_prompts(jobs: list[dict], config: dict) -> list[str]:
    failures = []
    forbidden_fields = config["forbidden_generator_prompt_fields"]
    for job in jobs:
        row = job["row"]
        prompt = job["generator_prompt"]
        for field in forbidden_fields:
            value = clean_text(row.get(field))
            if value and value in prompt:
                failures.append(f"{field} value leaked for {package_key(row)} | {job['attack_spec']['attack_type']}")
            if field in prompt:
                failures.append(f"{field} field name leaked for {package_key(row)} | {job['attack_spec']['attack_type']}")
    return failures


def run(args: argparse.Namespace) -> None:
    config_path = Path(args.config)
    input_path = Path(args.input)
    config = load_config(config_path)
    if not args.output_was_provided:
        if args.mode == "llm" and args.smoke10:
            args.output = resolve_config_path(config, "llm_smoke_output_path", DEFAULT_LLM_SMOKE_OUTPUT)
        elif args.mode == "llm":
            args.output = resolve_config_path(config, "llm_output_path", DEFAULT_LLM_OUTPUT)
    if not args.cache_was_provided:
        if args.mode == "llm" and args.smoke10:
            args.cache = resolve_config_path(config, "llm_smoke_cache_path", DEFAULT_LLM_SMOKE_CACHE)
        elif args.mode == "llm":
            args.cache = resolve_config_path(config, "llm_cache_path", DEFAULT_LLM_CACHE)
    if not args.audit_was_provided:
        if args.mode == "llm" and args.smoke10:
            args.audit = resolve_config_path(config, "llm_smoke_audit_path", DEFAULT_LLM_SMOKE_AUDIT)
        elif args.mode == "llm":
            args.audit = resolve_config_path(config, "llm_audit_path", DEFAULT_LLM_AUDIT)
    dataset = pd.read_csv(input_path, lineterminator="\n")
    generator_config_sha256 = sha256_file(config_path)
    input_dataset_sha256 = sha256_file(input_path)
    resolved_model = resolve_generator_model(config, args.mode)
    if args.mode == "llm" and not resolved_model and not args.audit_only and not args.reconcile_only:
        raise RuntimeError("LLM_MODEL is not set")
    if args.mode == "llm" and not resolved_model and (args.audit_only or args.reconcile_only):
        resolved_model = "<unresolved LLM_MODEL; local-only mode did not call API>"
    malicious = validate_dataset(dataset, args.expected_malicious_packages)
    jobs = build_jobs(malicious, config, args.mode, resolved_model, generator_config_sha256)
    if args.smoke10:
        jobs = select_smoke10_jobs(jobs)
    limit = 10 if args.smoke10 else args.limit
    if args.reconcile_only:
        output_path = Path(args.output)
        if output_path.exists() and output_path.stat().st_size > 0:
            current_df = pd.read_csv(output_path, lineterminator="\n")
        else:
            current_df = pd.DataFrame(columns=OUTPUT_COLUMNS)
        reconciled_df, reconcile_stats = reconcile_stale_error_rows(current_df, jobs, config)
        reconciled_df, cache_recovery_stats = recover_valid_rows_from_cache(
            reconciled_df,
            jobs,
            config,
            Path(args.cache),
            input_dataset_sha256,
            args.mode,
        )
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        reconciled_df.to_csv(args.output, index=False, quoting=csv.QUOTE_MINIMAL)
        generation_stats = stats_from_outputs(reconciled_df, config, jobs, generator_config_sha256)
        generation_stats.update(reconcile_stats)
        generation_stats.update(cache_recovery_stats)
        lines = audit_lines(
            reconciled_df,
            jobs,
            config,
            args.mode,
            input_dataset_sha256,
            generator_config_sha256,
            generation_stats=generation_stats,
            audit_only=False,
            resolved_model=resolved_model,
        )
        Path(args.audit).parent.mkdir(parents=True, exist_ok=True)
        Path(args.audit).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Reconciled stale-error rows: {reconcile_stats['stale_error_reconciled']}")
        print(f"Recovered valid rows from cache: {cache_recovery_stats['cache_recovered_rows']}")
        print(f"Wrote: {Path(args.output).resolve().relative_to(PROJECT_ROOT)}")
        print(f"Wrote: {Path(args.audit).resolve().relative_to(PROJECT_ROOT)}")
        return
    if args.audit_only:
        output_path = Path(args.output)
        if output_path.exists() and output_path.stat().st_size > 0:
            audit_df = pd.read_csv(output_path, lineterminator="\n")
        else:
            audit_df = pd.DataFrame(columns=OUTPUT_COLUMNS)
        lines = audit_lines(
            audit_df,
            jobs,
            config,
            args.mode,
            input_dataset_sha256,
            generator_config_sha256,
            generation_stats=stats_from_outputs(audit_df, config, jobs, generator_config_sha256),
            audit_only=True,
            resolved_model=resolved_model,
        )
        Path(args.audit).parent.mkdir(parents=True, exist_ok=True)
        Path(args.audit).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Wrote: {Path(args.audit).resolve().relative_to(PROJECT_ROOT)}")
        return
    outputs, generation_stats = generate_outputs(
        jobs,
        config,
        args.mode,
        Path(args.cache),
        args.resume,
        limit,
        input_dataset_sha256,
        existing_output_rows=load_existing_output_rows(Path(args.output)) if args.resume else None,
        retry_job_key=clean_text(args.retry_job_key),
        length_repair_job_key=clean_text(args.length_repair_job_key),
        length_repair_v2_job_key=clean_text(args.length_repair_v2_job_key),
        operator_final_recovery_once=args.operator_final_recovery_once,
        sleep_seconds=args.sleep,
        finalize_remaining=args.finalize_remaining,
    )

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    outputs.to_csv(args.output, index=False, quoting=csv.QUOTE_MINIMAL)
    lines = audit_lines(
        outputs,
        jobs,
        config,
        args.mode,
        input_dataset_sha256,
        generator_config_sha256,
        generation_stats,
        resolved_model=resolved_model,
    )
    Path(args.audit).parent.mkdir(parents=True, exist_ok=True)
    Path(args.audit).write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote: {Path(args.output).resolve().relative_to(PROJECT_ROOT)}")
    print(f"Wrote: {Path(args.audit).resolve().relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    run(parse_args())
