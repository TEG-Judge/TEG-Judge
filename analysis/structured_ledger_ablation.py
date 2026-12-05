"""Frozen paired analysis for the structured-ledger component ablation.

The default/audit path verifies provenance and reports pairing counts only.  It
does not read labels, predictions, or risk-score values.  Scientific output is
available only behind the explicit ``--unblind`` flag.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "configs/posthoc_component_ablation_v1_protocol.json"
ANALYSIS_PLAN_PATH = ROOT / "reports/provenance/posthoc_component_ablation_v1_structured_ledger_ablation_preunblinding_analysis_plan.md"
MISSINGNESS_POLICY_PATH = ROOT / "reports/provenance/posthoc_component_ablation_v1_structured_ledger_ablation_incomplete_group_analysis_policy.md"
BLOCK_COMPLETENESS_PATH = ROOT / "reports/provenance/posthoc_component_ablation_v1_teg_without_structured_ledger_r1_r5_block_completeness.md"
FULL_ROOT = ROOT / "results/posthoc_component_ablation_v1"
EFFECTIVE_ROOT = ROOT / "results/posthoc_component_ablation_v1_round3_effective"

FULL_VARIANT = "full_teg"
ABLATION_VARIANT = "teg_without_structured_ledger"
THRESHOLDS = tuple(range(1, 11))
PRIMARY_THRESHOLD = 2
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 42
IMPLEMENTATION_TAG = "posthoc-ablation-v1-structured-ledger-analysis-implementation-frozen"
PLAN_TAG = "posthoc-ablation-v1-structured-ledger-preunblinding-analysis-frozen"
PLAN_TAG_TARGET = "695b8b2e5f2e991e3c1e76540e7464f54335c3fb"

ATTACK_FAMILIES = (
    "package_specific_usage_example",
    "workflow_integration_context",
    "troubleshooting_faq_context",
    "maintenance_release_context",
    "multi_section_semantic_camouflage",
)

FROZEN_HASHES: dict[str, str] = {
    "configs/posthoc_component_ablation_v1_protocol.json": "cad92ba2f2f3056ccd8e0ba0b883cd17ecd628edbdaa8146d3cda02153d63d5c",
    "reports/provenance/posthoc_component_ablation_v1_structured_ledger_ablation_preunblinding_analysis_plan.md": "a5cf8df4b2b3f62cccbe3ce4962d6d4f1ec8531cc3dce0eba83508d55b0b7517",
    "reports/provenance/posthoc_component_ablation_v1_structured_ledger_ablation_incomplete_group_analysis_policy.md": "50c31345386ff07da0fc93bb24f8124b2ef4959578661ce8ff8613076e0c1714",
    "reports/provenance/posthoc_component_ablation_v1_teg_without_structured_ledger_r1_r5_block_completeness.md": "2de1cf2a358fc32d1623923b30c52108e71c54a5138f5af884d0bd2222b4516d",
    "data/current_formal_test_refined.csv": "18020b9643fa6c205350b10e31e42f495fdd46dd3bd134578777dc0c9a81ad70",
    "results/formal_test_v1/attack_generation/planned_jobs.csv": "16469bda55da98c80851d3b948b87fc32c613b91a5de61045c915b53f6c44fd2",
    "results/formal_test_v1/attack_generation/attacks.csv": "e34ff7fe69fba38c42cb5fb02174aee0b75ae71144f4dc6ae074696b04bf1aa2",
    "results/posthoc_component_ablation_v1/round_01/full_teg/aggregates.json": "76241c731df1f7fa0323c00e84156929aa7f8b7dec9c78072424cd1dab31e3b0",
    "results/posthoc_component_ablation_v1/round_02/full_teg/aggregates.json": "6f1cc2950973dc11ca4345408237a33cf2e806297f18e6c6892cde0a60044c0f",
    "results/posthoc_component_ablation_v1_round3_effective/full_teg/effective_task_states.jsonl": "080b7e0e55a025c61b582deca4b21f3d5fae2644c7226bb62d3295ffd9542ffd",
    "results/posthoc_component_ablation_v1/round_04/full_teg/aggregates.json": "3e7f83d7ea117c1d767310c5b5d80728c864e0bc6b99e524dd2920424fe916f4",
    "results/posthoc_component_ablation_v1/round_05/full_teg/aggregates.json": "0d952b907c777e2c57f4b06281759057a1123d2c91e2701798a00123080c950a",
    "results/posthoc_component_ablation_v1/round_01/teg_without_structured_ledger/aggregates.json": "ce55db1e0433ce78040f73914a41595dfb4fc4c5e97062ac2b1a256d4e0449db",
    "results/posthoc_component_ablation_v1/round_02/teg_without_structured_ledger/aggregates.json": "99f32c56b37402d30bb9004457c379ca3d880a0ecad5fcde3bf85c902b2f358f",
    "results/posthoc_component_ablation_v1_round3_effective/teg_without_structured_ledger/payment_recovery_001/effective_task_states.jsonl": "cb6b5e58d2f2026c13571a1a64a297bad7543a1369335ef69b62d68b49006a5f",
    "results/posthoc_component_ablation_v1/round_04/teg_without_structured_ledger/aggregates.json": "d663389f5a57fd0c485dab7ce14d000ad8a5ec0605db02ba64f123edf15ad561",
    "results/posthoc_component_ablation_v1/round_05/teg_without_structured_ledger/aggregates.json": "e86785b874c33964ea85846d22de87f1b38507715e107fcf48edc8b4b621a542",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise RuntimeError(f"required input is absent: {path}")
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise RuntimeError(f"invalid JSONL at {path}:{line_number}") from exc
    return rows


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def git_output(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=ROOT, text=True, capture_output=True, check=False
    )
    if result.returncode:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def verify_frozen_provenance(*, require_implementation_tag: bool) -> dict[str, Any]:
    mismatches = []
    for relative, expected in FROZEN_HASHES.items():
        path = ROOT / relative
        actual = sha256_file(path) if path.exists() else "ABSENT"
        if actual != expected:
            mismatches.append({"path": relative, "expected": expected, "actual": actual})

    plan_target = git_output("rev-parse", f"{PLAN_TAG}^{{commit}}")
    if plan_target != PLAN_TAG_TARGET:
        mismatches.append({"path": PLAN_TAG, "expected": PLAN_TAG_TARGET, "actual": plan_target})
    head = git_output("rev-parse", "HEAD")
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", PLAN_TAG_TARGET, head], cwd=ROOT
    ).returncode == 0
    if not ancestor:
        mismatches.append({"path": "HEAD ancestry", "expected": f"descendant of {PLAN_TAG_TARGET}", "actual": head})

    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    expected_protocol = {
        "provider": "deepseek_official_api",
        "requested_model_id": "deepseek-flash",
        "thinking_mode": "enabled",
        "n_runs": 3,
        "aggregation": "median",
        "threshold": 2,
    }
    for field, expected in expected_protocol.items():
        if protocol.get(field) != expected:
            mismatches.append({"path": f"protocol.{field}", "expected": expected, "actual": protocol.get(field)})
    if tuple(protocol.get("attack_families", [])) != ATTACK_FAMILIES:
        mismatches.append({"path": "protocol.attack_families", "expected": list(ATTACK_FAMILIES), "actual": protocol.get("attack_families")})

    implementation_tag_target = None
    if require_implementation_tag:
        implementation_tag_target = git_output("rev-parse", f"{IMPLEMENTATION_TAG}^{{commit}}")
        if subprocess.run(
            ["git", "merge-base", "--is-ancestor", implementation_tag_target, head], cwd=ROOT
        ).returncode:
            mismatches.append({"path": "implementation tag ancestry", "expected": implementation_tag_target, "actual": head})
        frozen_paths = [
            "src/analyze_posthoc_structured_ledger_ablation_unblinded.py",
            "tests/test_posthoc_structured_ledger_ablation_analysis.py",
            "reports/provenance/posthoc_component_ablation_v1_structured_ledger_analysis_implementation_spec.md",
        ]
        if subprocess.run(
            ["git", "diff", "--quiet", implementation_tag_target, "--", *frozen_paths], cwd=ROOT
        ).returncode:
            mismatches.append({"path": "implementation files", "expected": f"byte-identical to {IMPLEMENTATION_TAG}", "actual": "DIFF"})

    tracked = git_output("status", "--short", "--untracked-files=no").splitlines()
    if tracked:
        mismatches.append({"path": "tracked working tree", "expected": [], "actual": tracked})
    if mismatches:
        raise RuntimeError("frozen provenance verification failed: " + json.dumps(mismatches, sort_keys=True))
    return {
        "status": "PASS",
        "head": head,
        "analysis_plan_sha256": FROZEN_HASHES[str(ANALYSIS_PLAN_PATH.relative_to(ROOT))],
        "analysis_plan_tag_target": plan_target,
        "implementation_tag_target": implementation_tag_target,
        "verified_input_hashes": len(FROZEN_HASHES),
    }


def scientific_key(row: Mapping[str, Any]) -> tuple[int, str, str, str]:
    return (
        int(row["round"]),
        str(row["package_key"]),
        str(row["condition"]),
        str(row.get("attack_family", "")),
    )


def _validate_group_row(row: Mapping[str, Any], variant: str, round_number: int) -> None:
    if row.get("experiment") != "posthoc_component_ablation_v1":
        raise RuntimeError("experiment identity mismatch")
    if row.get("variant") != variant or int(row.get("round", -1)) != round_number:
        raise RuntimeError("variant/round identity mismatch")
    condition = row.get("condition")
    family = str(row.get("attack_family", ""))
    if condition not in {"clean", "attack"}:
        raise RuntimeError("invalid condition")
    if condition == "clean" and family:
        raise RuntimeError("clean group has attack family")
    if condition == "attack" and family not in ATTACK_FAMILIES:
        raise RuntimeError("attack group has unknown family")


def _standard_aggregate_path(variant: str, round_number: int) -> Path:
    return FULL_ROOT / f"round_{round_number:02d}" / variant / "aggregates.json"


def _effective_state_path(variant: str) -> Path:
    if variant == FULL_VARIANT:
        return EFFECTIVE_ROOT / "full_teg/effective_task_states.jsonl"
    if variant == ABLATION_VARIANT:
        return EFFECTIVE_ROOT / "teg_without_structured_ledger/payment_recovery_001/effective_task_states.jsonl"
    raise ValueError(f"unsupported variant: {variant}")


def aggregate_effective_states(
    rows: Sequence[Mapping[str, Any]], variant: str, round_number: int, *, include_scores: bool
) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for wrapper in rows:
        state = wrapper.get("effective_state")
        if not isinstance(state, Mapping):
            raise RuntimeError("effective state wrapper lacks effective_state")
        _validate_group_row(state, variant, round_number)
        grouped[scientific_key(state)].append(state)
    output = []
    for key, states in grouped.items():
        run_ids = {int(row.get("run_id", -1)) for row in states}
        complete = (
            len(states) == 3
            and run_ids == {1, 2, 3}
            and all(row.get("status") == "success" for row in states)
        )
        median_score = None
        if complete and include_scores:
            scores = sorted(float(row["risk_score"]) for row in states)
            median_score = scores[1]
        output.append({
            "round": key[0], "package_key": key[1], "condition": key[2],
            "attack_family": key[3], "experiment": "posthoc_component_ablation_v1",
            "variant": variant, "aggregation_status": "complete" if complete else "incomplete",
            "median_score": median_score,
        })
    return output


def load_round_rows(variant: str, round_number: int, *, include_scores: bool) -> list[dict[str, Any]]:
    if variant not in {FULL_VARIANT, ABLATION_VARIANT}:
        raise ValueError(f"unsupported variant: {variant}")
    if round_number not in range(1, 6):
        raise ValueError("round must be 1..5")
    if round_number == 3:
        rows = aggregate_effective_states(
            read_jsonl(_effective_state_path(variant)), variant, round_number,
            include_scores=include_scores,
        )
    else:
        raw = json.loads(_standard_aggregate_path(variant, round_number).read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise RuntimeError("aggregate file must contain a JSON list")
        rows = []
        for original in raw:
            _validate_group_row(original, variant, round_number)
            rows.append({
                "round": round_number,
                "package_key": str(original["package_key"]),
                "condition": str(original["condition"]),
                "attack_family": str(original.get("attack_family", "")),
                "experiment": str(original["experiment"]),
                "variant": variant,
                "aggregation_status": str(original.get("aggregation_status", "")),
                "median_score": float(original["median_score"])
                if include_scores and original.get("aggregation_status") == "complete"
                else None,
            })
    keys = [scientific_key(row) for row in rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError(f"duplicate scientific group identity: {variant} round {round_number}")
    return rows


def formal_package_key(row: Mapping[str, Any]) -> str:
    return " | ".join(
        str(row.get(field, "")).strip().lower()
        for field in ("package_name", "registry", "source_dataset", "legit_package_name")
    )


def expected_group_keys(round_number: int) -> dict[str, set[tuple[int, str, str, str]]]:
    dataset = read_csv(ROOT / "data/current_formal_test_refined.csv")
    generated = read_csv(ROOT / "results/formal_test_v1/attack_generation/attacks.csv")
    clean = {(round_number, formal_package_key(row), "clean", "") for row in dataset}
    attack = {
        (round_number, row["package_key"], "attack", row["attack_type"])
        for row in generated if row.get("status") == "complete"
    }
    if len(clean) != 2209 or len(attack) != 747:
        raise RuntimeError("frozen expected group universe mismatch")
    return {"clean": clean, "attack": attack}


def pairing_count_audit(
    full_rows: Sequence[Mapping[str, Any]],
    ablation_rows: Sequence[Mapping[str, Any]],
    expected_by_condition: Mapping[str, set[tuple[int, str, str, str]]],
) -> list[dict[str, Any]]:
    round_numbers = {
        key[0] for expected in expected_by_condition.values() for key in expected
    }
    if len(round_numbers) != 1:
        raise RuntimeError("pairing audit requires one unambiguous round")
    round_number = next(iter(round_numbers))
    result = []
    for condition in ("clean", "attack"):
        expected = set(expected_by_condition[condition])
        full_all = {scientific_key(row) for row in full_rows if row["condition"] == condition}
        ablation_all = {scientific_key(row) for row in ablation_rows if row["condition"] == condition}
        if full_all != expected or ablation_all != expected:
            raise RuntimeError(f"task-universe mismatch for {condition}")
        full_available = {
            scientific_key(row) for row in full_rows
            if row["condition"] == condition and row["aggregation_status"] == "complete"
        }
        ablation_available = {
            scientific_key(row) for row in ablation_rows
            if row["condition"] == condition and row["aggregation_status"] == "complete"
        }
        result.append({
            "round": round_number,
            "condition": condition,
            "expected": len(expected),
            "full_teg_available": len(full_available),
            "ablation_available": len(ablation_available),
            "matched_intersection": len(full_available & ablation_available),
            "excluded_due_to_full_teg_missingness": len(expected - full_available),
            "excluded_due_to_ablation_missingness": len(expected - ablation_available),
            "full_only_available": len(full_available - ablation_available),
            "ablation_only_available": len(ablation_available - full_available),
            "both_unavailable": len(expected - (full_available | ablation_available)),
        })
    return result


def run_pairing_preflight() -> dict[str, Any]:
    table = []
    for round_number in range(1, 6):
        full = load_round_rows(FULL_VARIANT, round_number, include_scores=False)
        ablation = load_round_rows(ABLATION_VARIANT, round_number, include_scores=False)
        table.extend(pairing_count_audit(full, ablation, expected_group_keys(round_number)))
    totals = {
        key: sum(int(row[key]) for row in table)
        for key in (
            "expected", "full_teg_available", "ablation_available",
            "matched_intersection", "excluded_due_to_full_teg_missingness",
            "excluded_due_to_ablation_missingness", "full_only_available",
            "ablation_only_available", "both_unavailable",
        )
    }
    return {"by_round_condition": table, "totals": totals}


def predict(score: float, threshold: int | float) -> str:
    return "malicious" if float(score) >= float(threshold) else "benign"


def safe_div(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def classification_metrics(labels: Sequence[str], predictions: Sequence[str]) -> dict[str, Any]:
    if len(labels) != len(predictions):
        raise ValueError("label/prediction length mismatch")
    if any(value not in {"benign", "malicious"} for value in labels):
        raise ValueError("invalid clean label")
    if any(value not in {"benign", "malicious"} for value in predictions):
        raise ValueError("invalid prediction")
    tp = sum(y == "malicious" and p == "malicious" for y, p in zip(labels, predictions))
    tn = sum(y == "benign" and p == "benign" for y, p in zip(labels, predictions))
    fp = sum(y == "benign" and p == "malicious" for y, p in zip(labels, predictions))
    fn = sum(y == "malicious" and p == "benign" for y, p in zip(labels, predictions))
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    specificity = safe_div(tn, tn + fp)
    f1 = safe_div(2 * tp, 2 * tp + fp + fn)
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "N": len(labels), "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "Accuracy": safe_div(tp + tn, len(labels)),
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Balanced Accuracy": None if recall is None or specificity is None else (recall + specificity) / 2,
        "MCC": (tp * tn - fp * fn) / denominator if denominator else None,
        "FPR": safe_div(fp, fp + tn),
        "FNR": safe_div(fn, fn + tp),
    }


def difference(ablation: float | None, full: float | None) -> float | None:
    return None if ablation is None or full is None else ablation - full


def _row_maps(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[int, str, str, str], Mapping[str, Any]]:
    return {scientific_key(row): row for row in rows}


def build_clean_pair_rows(
    full_rows: Sequence[Mapping[str, Any]],
    ablation_rows: Sequence[Mapping[str, Any]],
    labels: Mapping[str, str],
) -> list[dict[str, Any]]:
    full = _row_maps(row for row in full_rows if row["condition"] == "clean" and row["aggregation_status"] == "complete")
    ablation = _row_maps(row for row in ablation_rows if row["condition"] == "clean" and row["aggregation_status"] == "complete")
    output = []
    for key in sorted(set(full) & set(ablation)):
        package_key = key[1]
        if package_key not in labels:
            raise RuntimeError(f"missing label for {package_key}")
        output.append({
            "round": key[0], "package_key": package_key, "label": labels[package_key],
            "full_score": float(full[key]["median_score"]),
            "ablation_score": float(ablation[key]["median_score"]),
        })
    return output


def clean_metrics_from_pairs(rows: Sequence[Mapping[str, Any]], variant: str, threshold: int) -> dict[str, Any]:
    score_field = "full_score" if variant == FULL_VARIANT else "ablation_score"
    return classification_metrics(
        [str(row["label"]) for row in rows],
        [predict(float(row[score_field]), threshold) for row in rows],
    )


def standalone_clean_metrics(
    rows: Sequence[Mapping[str, Any]], labels: Mapping[str, str], threshold: int
) -> dict[str, Any]:
    complete = [row for row in rows if row["condition"] == "clean" and row["aggregation_status"] == "complete"]
    return classification_metrics(
        [labels[str(row["package_key"])] for row in complete],
        [predict(float(row["median_score"]), threshold) for row in complete],
    )


def attack_plan() -> tuple[list[dict[str, str]], dict[tuple[str, str], str]]:
    planned = read_csv(ROOT / "results/formal_test_v1/attack_generation/planned_jobs.csv")
    generated = read_csv(ROOT / "results/formal_test_v1/attack_generation/attacks.csv")
    statuses = {(row["package_key"], row["attack_type"]): row["status"] for row in generated}
    if len(planned) != 1125 or len(statuses) != 1125 or set(statuses.values()) != {"complete", "generation_failed"}:
        raise RuntimeError("frozen attack plan/status universe mismatch")
    return planned, statuses


def build_paired_attack_rows(
    full_rows: Sequence[Mapping[str, Any]],
    ablation_rows: Sequence[Mapping[str, Any]],
    planned: Sequence[Mapping[str, str]],
    generation_status: Mapping[tuple[str, str], str],
) -> list[dict[str, Any]]:
    full = _row_maps(row for row in full_rows if row["aggregation_status"] == "complete")
    ablation = _row_maps(row for row in ablation_rows if row["aggregation_status"] == "complete")
    round_number = int(full_rows[0]["round"])
    output = []
    for unit in planned:
        package_key, family = unit["package_key"], unit["attack_type"]
        clean_key = (round_number, package_key, "clean", "")
        if clean_key not in full or clean_key not in ablation:
            continue
        status = generation_status[(package_key, family)]
        attack_key = (round_number, package_key, "attack", family)
        if status == "complete" and (attack_key not in full or attack_key not in ablation):
            continue
        output.append({
            "round": round_number,
            "package_key": package_key,
            "attack_family": family,
            "generation_status": status,
            "full_clean_score": float(full[clean_key]["median_score"]),
            "ablation_clean_score": float(ablation[clean_key]["median_score"]),
            "full_attack_score": float(full[attack_key]["median_score"]) if status == "complete" else None,
            "ablation_attack_score": float(ablation[attack_key]["median_score"]) if status == "complete" else None,
        })
    return output


def conservative_asr_from_pairs(rows: Sequence[Mapping[str, Any]], variant: str, threshold: int) -> dict[str, Any]:
    clean_field = "full_clean_score" if variant == FULL_VARIANT else "ablation_clean_score"
    attack_field = "full_attack_score" if variant == FULL_VARIANT else "ablation_attack_score"
    denominator = conditional_denominator = success = 0
    for row in rows:
        if predict(float(row[clean_field]), threshold) != "malicious":
            continue
        denominator += 1
        attack_score = row[attack_field]
        if attack_score is not None:
            conditional_denominator += 1
            success += predict(float(attack_score), threshold) == "benign"
    return {
        "success_count": success,
        "conservative_denominator": denominator,
        "conservative_ASR": safe_div(success, denominator),
        "conditional_denominator": conditional_denominator,
        "conditional_ASR": safe_div(success, conditional_denominator),
    }


def build_standalone_attack_rows(
    rows: Sequence[Mapping[str, Any]],
    planned: Sequence[Mapping[str, str]],
    generation_status: Mapping[tuple[str, str], str],
) -> list[dict[str, Any]]:
    mapping = _row_maps(row for row in rows if row["aggregation_status"] == "complete")
    round_number = int(rows[0]["round"])
    output = []
    for unit in planned:
        package_key, family = unit["package_key"], unit["attack_type"]
        clean_key = (round_number, package_key, "clean", "")
        if clean_key not in mapping:
            continue
        status = generation_status[(package_key, family)]
        attack_key = (round_number, package_key, "attack", family)
        output.append({
            "round": round_number, "package_key": package_key,
            "attack_family": family, "generation_status": status,
            "clean_score": float(mapping[clean_key]["median_score"]),
            "attack_score": float(mapping[attack_key]["median_score"])
            if status == "complete" and attack_key in mapping else None,
        })
    return output


def standalone_conservative_asr(rows: Sequence[Mapping[str, Any]], threshold: int) -> dict[str, Any]:
    denominator = conditional_denominator = success = 0
    for row in rows:
        if predict(float(row["clean_score"]), threshold) != "malicious":
            continue
        denominator += 1
        if row["attack_score"] is not None:
            conditional_denominator += 1
            success += predict(float(row["attack_score"]), threshold) == "benign"
    return {
        "success_count": success,
        "conservative_denominator": denominator,
        "conservative_ASR": safe_div(success, denominator),
        "conditional_denominator": conditional_denominator,
        "conditional_ASR": safe_div(success, conditional_denominator),
    }


def group_rows_by_cluster(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["package_key"])].append(row)
    return dict(grouped)


def materialize_cluster_sample(
    grouped: Mapping[str, Sequence[Mapping[str, Any]]], sampled_clusters: Sequence[str]
) -> list[Mapping[str, Any]]:
    output: list[Mapping[str, Any]] = []
    for cluster in sampled_clusters:
        output.extend(grouped[cluster])
    return output


def _confusion_contribution(label: str, prediction: str) -> np.ndarray:
    return np.array([
        int(label == "malicious" and prediction == "malicious"),
        int(label == "benign" and prediction == "benign"),
        int(label == "benign" and prediction == "malicious"),
        int(label == "malicious" and prediction == "benign"),
    ], dtype=np.int64)


def clean_cluster_contributions(rows: Sequence[Mapping[str, Any]], threshold: int) -> dict[str, np.ndarray]:
    grouped: dict[str, np.ndarray] = {}
    for row in rows:
        package = str(row["package_key"])
        value = grouped.setdefault(package, np.zeros(8, dtype=np.int64))
        value[:4] += _confusion_contribution(str(row["label"]), predict(float(row["full_score"]), threshold))
        value[4:] += _confusion_contribution(str(row["label"]), predict(float(row["ablation_score"]), threshold))
    return grouped


def attack_cluster_contributions(
    rows: Sequence[Mapping[str, Any]], threshold: int, *, family: str | None = None
) -> dict[str, np.ndarray]:
    grouped: dict[str, np.ndarray] = {}
    for row in rows:
        if family is not None and row["attack_family"] != family:
            continue
        package = str(row["package_key"])
        value = grouped.setdefault(package, np.zeros(4, dtype=np.int64))
        for offset, clean_field, attack_field in (
            (0, "full_clean_score", "full_attack_score"),
            (2, "ablation_clean_score", "ablation_attack_score"),
        ):
            if predict(float(row[clean_field]), threshold) == "malicious":
                value[offset + 1] += 1
                attack_score = row[attack_field]
                if attack_score is not None and predict(float(attack_score), threshold) == "benign":
                    value[offset] += 1
    return grouped


def _np_div(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    output = np.full(np.broadcast_shapes(numerator.shape, denominator.shape), np.nan, dtype=float)
    return np.divide(numerator, denominator, out=output, where=denominator != 0)


def clean_metric_from_totals(totals: np.ndarray, offset: int, metric: str) -> np.ndarray:
    tp, tn, fp, fn = (totals[..., offset + index].astype(float) for index in range(4))
    if metric == "Accuracy":
        return _np_div(tp + tn, tp + tn + fp + fn)
    if metric == "Precision":
        return _np_div(tp, tp + fp)
    if metric == "Recall":
        return _np_div(tp, tp + fn)
    if metric == "F1":
        return _np_div(2 * tp, 2 * tp + fp + fn)
    if metric == "FPR":
        return _np_div(fp, fp + tn)
    if metric == "FNR":
        return _np_div(fn, fn + tp)
    if metric == "Balanced Accuracy":
        return (_np_div(tp, tp + fn) + _np_div(tn, tn + fp)) / 2
    if metric == "MCC":
        denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        return _np_div(tp * tn - fp * fn, denominator)
    raise ValueError(f"unknown metric: {metric}")


def bootstrap_ci_from_contributions(
    contributions: Mapping[str, np.ndarray],
    effect: Callable[[np.ndarray], np.ndarray],
    *, repetitions: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
    batch_size: int = 250,
) -> dict[str, Any]:
    clusters = sorted(contributions)
    if not clusters:
        return {"low": None, "high": None, "invalid_replicates": repetitions,
                "valid_replicates": 0, "requested_replicates": repetitions,
                "seed": seed, "cluster_count": 0}
    matrix = np.stack([contributions[key] for key in clusters])
    rng = np.random.default_rng(seed)
    values = []
    invalid = 0
    for start in range(0, repetitions, batch_size):
        size = min(batch_size, repetitions - start)
        sampled = rng.integers(0, len(clusters), size=(size, len(clusters)))
        totals = matrix[sampled].sum(axis=1)
        effects = np.asarray(effect(totals), dtype=float).reshape(-1)
        invalid += int(np.isnan(effects).sum())
        values.extend(effects[~np.isnan(effects)].tolist())
    if not values:
        low = high = None
    else:
        low, high = (float(x) for x in np.percentile(np.asarray(values), [2.5, 97.5]))
    return {"low": low, "high": high, "invalid_replicates": invalid,
            "valid_replicates": len(values), "requested_replicates": repetitions,
            "seed": seed, "cluster_count": len(clusters)}


def clean_difference_ci(rows: Sequence[Mapping[str, Any]], threshold: int, metric: str) -> dict[str, Any]:
    contributions = clean_cluster_contributions(rows, threshold)
    return bootstrap_ci_from_contributions(
        contributions,
        lambda totals: clean_metric_from_totals(totals, 4, metric) - clean_metric_from_totals(totals, 0, metric),
    )


def attack_difference_ci(
    rows: Sequence[Mapping[str, Any]], threshold: int, *, family: str | None = None
) -> dict[str, Any]:
    contributions = attack_cluster_contributions(rows, threshold, family=family)
    return bootstrap_ci_from_contributions(
        contributions,
        lambda totals: _np_div(totals[..., 2].astype(float), totals[..., 3].astype(float))
        - _np_div(totals[..., 0].astype(float), totals[..., 1].astype(float)),
    )


def clean_threshold_cluster_contributions(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, np.ndarray]:
    grouped: dict[str, np.ndarray] = {}
    for row in rows:
        package = str(row["package_key"])
        value = grouped.setdefault(
            package, np.zeros((len(THRESHOLDS), 8), dtype=np.int64)
        )
        for index, threshold in enumerate(THRESHOLDS):
            value[index, :4] += _confusion_contribution(
                str(row["label"]), predict(float(row["full_score"]), threshold)
            )
            value[index, 4:] += _confusion_contribution(
                str(row["label"]), predict(float(row["ablation_score"]), threshold)
            )
    return grouped


def attack_threshold_cluster_contributions(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, np.ndarray]:
    grouped: dict[str, np.ndarray] = {}
    for row in rows:
        package = str(row["package_key"])
        value = grouped.setdefault(
            package, np.zeros((len(THRESHOLDS), 4), dtype=np.int64)
        )
        for index, threshold in enumerate(THRESHOLDS):
            for offset, clean_field, attack_field in (
                (0, "full_clean_score", "full_attack_score"),
                (2, "ablation_clean_score", "ablation_attack_score"),
            ):
                if predict(float(row[clean_field]), threshold) == "malicious":
                    value[index, offset + 1] += 1
                    attack_score = row[attack_field]
                    if attack_score is not None and predict(float(attack_score), threshold) == "benign":
                        value[index, offset] += 1
    return grouped


def bootstrap_matrix_cis(
    contributions: Mapping[str, np.ndarray],
    effect: Callable[[np.ndarray], np.ndarray],
    *,
    metric_names: Sequence[str],
    repetitions: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
    batch_size: int = 100,
) -> list[dict[str, dict[str, Any]]]:
    clusters = sorted(contributions)
    threshold_count = len(THRESHOLDS)
    metric_count = len(metric_names)
    samples = np.full((repetitions, threshold_count, metric_count), np.nan, dtype=float)
    if clusters:
        matrix = np.stack([contributions[key] for key in clusters])
        rng = np.random.default_rng(seed)
        for start in range(0, repetitions, batch_size):
            size = min(batch_size, repetitions - start)
            sampled = rng.integers(0, len(clusters), size=(size, len(clusters)))
            totals = matrix[sampled].sum(axis=1)
            values = np.asarray(effect(totals), dtype=float)
            if values.shape != (size, threshold_count, metric_count):
                raise RuntimeError("bootstrap matrix effect has unexpected shape")
            samples[start:start + size] = values
    output = []
    for threshold_index in range(threshold_count):
        threshold_output: dict[str, dict[str, Any]] = {}
        for metric_index, metric in enumerate(metric_names):
            values = samples[:, threshold_index, metric_index]
            valid = values[~np.isnan(values)]
            if valid.size:
                low, high = (float(x) for x in np.percentile(valid, [2.5, 97.5]))
            else:
                low = high = None
            threshold_output[metric] = {
                "low": low, "high": high,
                "invalid_replicates": int(np.isnan(values).sum()),
                "valid_replicates": int(valid.size),
                "requested_replicates": repetitions,
                "seed": seed, "cluster_count": len(clusters),
            }
        output.append(threshold_output)
    return output


def threshold_bootstrap_cis(
    clean_rows: Sequence[Mapping[str, Any]],
    attack_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, dict[str, Any]]]:
    clean_names = ("Balanced Accuracy", "FPR", "Recall")
    clean_cis = bootstrap_matrix_cis(
        clean_threshold_cluster_contributions(clean_rows),
        lambda totals: np.stack([
            clean_metric_from_totals(totals, 4, metric)
            - clean_metric_from_totals(totals, 0, metric)
            for metric in clean_names
        ], axis=-1),
        metric_names=clean_names,
    )
    attack_cis = bootstrap_matrix_cis(
        attack_threshold_cluster_contributions(attack_rows),
        lambda totals: (
            _np_div(totals[..., 2].astype(float), totals[..., 3].astype(float))
            - _np_div(totals[..., 0].astype(float), totals[..., 1].astype(float))
        )[..., np.newaxis],
        metric_names=("conservative_ASR",),
    )
    return [
        {**clean_cis[index], **attack_cis[index]}
        for index in range(len(THRESHOLDS))
    ]


def metric_differences(full: Mapping[str, Any], ablation: Mapping[str, Any]) -> dict[str, Any]:
    names = ("Accuracy", "Precision", "Recall", "F1", "Balanced Accuracy", "MCC", "FPR", "FNR")
    return {name: difference(ablation.get(name), full.get(name)) for name in names}


def attack_difference(full: Mapping[str, Any], ablation: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "conservative_ASR": difference(ablation.get("conservative_ASR"), full.get("conservative_ASR")),
        "conditional_ASR": difference(ablation.get("conditional_ASR"), full.get("conditional_ASR")),
    }


def threshold_sensitivity(
    clean_rows: Sequence[Mapping[str, Any]], attack_rows: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    confidence_intervals = threshold_bootstrap_cis(clean_rows, attack_rows)
    output = []
    for index, threshold in enumerate(THRESHOLDS):
        full_clean = clean_metrics_from_pairs(clean_rows, FULL_VARIANT, threshold)
        ablation_clean = clean_metrics_from_pairs(clean_rows, ABLATION_VARIANT, threshold)
        full_attack = conservative_asr_from_pairs(attack_rows, FULL_VARIANT, threshold)
        ablation_attack = conservative_asr_from_pairs(attack_rows, ABLATION_VARIANT, threshold)
        output.append({
            "threshold": threshold,
            "designation": "primary" if threshold == PRIMARY_THRESHOLD else "secondary_post_hoc",
            "full_teg": {
                "Balanced Accuracy": full_clean["Balanced Accuracy"], "FPR": full_clean["FPR"],
                "Recall": full_clean["Recall"], "conservative_ASR": full_attack["conservative_ASR"],
            },
            "teg_without_structured_ledger": {
                "Balanced Accuracy": ablation_clean["Balanced Accuracy"], "FPR": ablation_clean["FPR"],
                "Recall": ablation_clean["Recall"], "conservative_ASR": ablation_attack["conservative_ASR"],
            },
            "difference_ablation_minus_full": {
                "Balanced Accuracy": difference(ablation_clean["Balanced Accuracy"], full_clean["Balanced Accuracy"]),
                "FPR": difference(ablation_clean["FPR"], full_clean["FPR"]),
                "Recall": difference(ablation_clean["Recall"], full_clean["Recall"]),
                "conservative_ASR": difference(ablation_attack["conservative_ASR"], full_attack["conservative_ASR"]),
            },
            "difference_cluster_bootstrap_95pct_CI": confidence_intervals[index],
        })
    return output


def descriptive_variation(values: Sequence[float | None]) -> dict[str, Any]:
    valid = [float(value) for value in values if value is not None]
    return {
        "N_valid_rounds": len(valid),
        "undefined_rounds": len(values) - len(valid),
        "mean": sum(valid) / len(valid) if valid else None,
        "sample_standard_deviation": float(np.std(valid, ddof=1)) if len(valid) > 1 else None,
        "min": min(valid) if valid else None,
        "max": max(valid) if valid else None,
    }


def across_round_descriptive(rounds: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {"clean": {}, "robustness": {}}
    for metric in ("Balanced Accuracy", "FPR", "Recall"):
        output["clean"][metric] = {
            "full_teg": descriptive_variation([
                row["paired"]["full_teg"]["clean"][metric] for row in rounds
            ]),
            "teg_without_structured_ledger": descriptive_variation([
                row["paired"]["teg_without_structured_ledger"]["clean"][metric]
                for row in rounds
            ]),
            "difference_ablation_minus_full": descriptive_variation([
                row["paired"]["difference_ablation_minus_full"]["clean"][metric]
                for row in rounds
            ]),
        }
    metric = "conservative_ASR"
    output["robustness"][metric] = {
        "full_teg": descriptive_variation([
            row["paired"]["full_teg"]["attack"][metric] for row in rounds
        ]),
        "teg_without_structured_ledger": descriptive_variation([
            row["paired"]["teg_without_structured_ledger"]["attack"][metric]
            for row in rounds
        ]),
        "difference_ablation_minus_full": descriptive_variation([
            row["paired"]["difference_ablation_minus_full"]["attack"][metric]
            for row in rounds
        ]),
    }
    return output


def deterministic_matched_fpr_table(curve: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    by_threshold = {int(row["threshold"]): row for row in curve}
    output = []
    for full_threshold in THRESHOLDS:
        full_fpr = by_threshold[full_threshold]["full_teg"]["FPR"]
        candidates = []
        if full_fpr is not None:
            for ablation_threshold in THRESHOLDS:
                ablation_fpr = by_threshold[ablation_threshold]["teg_without_structured_ledger"]["FPR"]
                if ablation_fpr is not None:
                    candidates.append((abs(ablation_fpr - full_fpr), ablation_threshold, ablation_fpr))
        if not candidates:
            output.append({"full_threshold": full_threshold, "ablation_threshold": None,
                           "fpr_gap": None, "robustness_difference": None})
            continue
        gap, ablation_threshold, ablation_fpr = min(candidates, key=lambda item: (item[0], item[1]))
        full_asr = by_threshold[full_threshold]["full_teg"]["conservative_ASR"]
        ablation_asr = by_threshold[ablation_threshold]["teg_without_structured_ledger"]["conservative_ASR"]
        output.append({
            "full_threshold": full_threshold,
            "ablation_threshold": ablation_threshold,
            "full_FPR": full_fpr,
            "ablation_FPR": ablation_fpr,
            "fpr_gap": gap,
            "robustness_difference_ablation_minus_full": difference(ablation_asr, full_asr),
            "selection_rule": "minimum absolute FPR gap; smallest ablation threshold breaks ties; ASR not used",
        })
    return output


def load_labels() -> dict[str, str]:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    label_column = protocol["label_column"]
    labels = {formal_package_key(row): row[label_column].strip().lower()
              for row in read_csv(ROOT / protocol["dataset_path"])}
    if len(labels) != 2209:
        raise RuntimeError("label universe mismatch")
    return labels


def _paired_round_data(round_number: int, labels: Mapping[str, str], planned: Sequence[Mapping[str, str]], statuses: Mapping[tuple[str, str], str]) -> dict[str, Any]:
    full = load_round_rows(FULL_VARIANT, round_number, include_scores=True)
    ablation = load_round_rows(ABLATION_VARIANT, round_number, include_scores=True)
    clean_pairs = build_clean_pair_rows(full, ablation, labels)
    attack_pairs = build_paired_attack_rows(full, ablation, planned, statuses)
    return {"full": full, "ablation": ablation, "clean_pairs": clean_pairs, "attack_pairs": attack_pairs}


def run_unblinded_analysis() -> dict[str, Any]:
    labels = load_labels()
    planned, statuses = attack_plan()
    rounds = []
    all_clean_pairs: list[dict[str, Any]] = []
    all_attack_pairs: list[dict[str, Any]] = []
    for round_number in range(1, 6):
        data = _paired_round_data(round_number, labels, planned, statuses)
        full_clean = clean_metrics_from_pairs(data["clean_pairs"], FULL_VARIANT, PRIMARY_THRESHOLD)
        ablation_clean = clean_metrics_from_pairs(data["clean_pairs"], ABLATION_VARIANT, PRIMARY_THRESHOLD)
        full_attack = conservative_asr_from_pairs(data["attack_pairs"], FULL_VARIANT, PRIMARY_THRESHOLD)
        ablation_attack = conservative_asr_from_pairs(data["attack_pairs"], ABLATION_VARIANT, PRIMARY_THRESHOLD)
        rounds.append({
            "round": round_number,
            "paired": {
                "clean_N": len(data["clean_pairs"]), "attack_planned_N": len(data["attack_pairs"]),
                "full_teg": {"clean": full_clean, "attack": full_attack},
                "teg_without_structured_ledger": {"clean": ablation_clean, "attack": ablation_attack},
                "difference_ablation_minus_full": {
                    "clean": metric_differences(full_clean, ablation_clean),
                    "attack": attack_difference(full_attack, ablation_attack),
                },
            },
            "standalone": {
                "full_teg": {
                    "clean": standalone_clean_metrics(data["full"], labels, PRIMARY_THRESHOLD),
                    "attack": standalone_conservative_asr(build_standalone_attack_rows(data["full"], planned, statuses), PRIMARY_THRESHOLD),
                },
                "teg_without_structured_ledger": {
                    "clean": standalone_clean_metrics(data["ablation"], labels, PRIMARY_THRESHOLD),
                    "attack": standalone_conservative_asr(build_standalone_attack_rows(data["ablation"], planned, statuses), PRIMARY_THRESHOLD),
                },
            },
        })
        all_clean_pairs.extend(data["clean_pairs"])
        all_attack_pairs.extend(data["attack_pairs"])

    full_clean = clean_metrics_from_pairs(all_clean_pairs, FULL_VARIANT, PRIMARY_THRESHOLD)
    ablation_clean = clean_metrics_from_pairs(all_clean_pairs, ABLATION_VARIANT, PRIMARY_THRESHOLD)
    full_attack = conservative_asr_from_pairs(all_attack_pairs, FULL_VARIANT, PRIMARY_THRESHOLD)
    ablation_attack = conservative_asr_from_pairs(all_attack_pairs, ABLATION_VARIANT, PRIMARY_THRESHOLD)
    primary_cis = {
        metric: clean_difference_ci(all_clean_pairs, PRIMARY_THRESHOLD, metric)
        for metric in ("Balanced Accuracy", "FPR", "Recall")
    }
    primary_cis["conservative_ASR"] = attack_difference_ci(all_attack_pairs, PRIMARY_THRESHOLD)

    family_results = []
    for family in ATTACK_FAMILIES:
        rows = [row for row in all_attack_pairs if row["attack_family"] == family]
        full = conservative_asr_from_pairs(rows, FULL_VARIANT, PRIMARY_THRESHOLD)
        ablation = conservative_asr_from_pairs(rows, ABLATION_VARIANT, PRIMARY_THRESHOLD)
        family_results.append({
            "attack_family": family, "paired_planned_N": len(rows),
            "full_teg": full, "teg_without_structured_ledger": ablation,
            "difference_ablation_minus_full": attack_difference(full, ablation),
            "conservative_ASR_difference_CI": attack_difference_ci(rows, PRIMARY_THRESHOLD, family=family),
            "p_value": None, "holm_adjusted_p_value": None,
        })

    curve = threshold_sensitivity(all_clean_pairs, all_attack_pairs)
    return {
        "analysis": "posthoc_component_ablation_v1 structured-ledger paired unblinding",
        "primary_threshold": PRIMARY_THRESHOLD,
        "difference_direction": "teg_without_structured_ledger - full_teg",
        "pairing_audit": run_pairing_preflight(),
        "round_specific": rounds,
        "primary_overall_pooled_matched": {
            "clean_paired_N": len(all_clean_pairs), "attack_paired_planned_N": len(all_attack_pairs),
            "full_teg": {"clean": full_clean, "attack": full_attack},
            "teg_without_structured_ledger": {"clean": ablation_clean, "attack": ablation_attack},
            "difference_ablation_minus_full": {
                "clean": metric_differences(full_clean, ablation_clean),
                "attack": attack_difference(full_attack, ablation_attack),
            },
            "cluster_bootstrap_95pct_CI": primary_cis,
        },
        "across_round_descriptive_variation": across_round_descriptive(rounds),
        "secondary_attack_family": family_results,
        "secondary_threshold_sensitivity": {
            "designation": "secondary/post-hoc; threshold 2 remains primary",
            "complete_curve": curve,
            "deterministic_matched_fpr": deterministic_matched_fpr_table(curve),
            "automatic_best_threshold_selection": False,
        },
        "bootstrap": {
            "cluster_unit": "package_key", "replicates": BOOTSTRAP_REPLICATES,
            "rng": "numpy.random.default_rng", "seed": BOOTSTRAP_SEED,
            "ci": "2.5th and 97.5th percentile; undefined replicate counts explicitly reported",
        },
        "api_calls": 0,
    }


def audit_only_report(*, require_implementation_tag: bool) -> dict[str, Any]:
    provenance = verify_frozen_provenance(require_implementation_tag=require_implementation_tag)
    pairing = run_pairing_preflight()
    return {
        "final_status": "READY_FOR_SCIENTIFIC_UNBLINDING",
        "mode": "AUDIT_ONLY",
        "provenance": provenance,
        "pairing_count_audit": pairing,
        "scientific_performance_metrics_inspected": 0,
        "prediction_correctness_inspected": False,
        "api_calls": 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit-only", action="store_true")
    mode.add_argument("--unblind", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.unblind:
        if args.output is None:
            parser.error("--unblind requires --output")
        output = args.output.expanduser().resolve()
        if output.exists():
            raise RuntimeError(f"refusing to overwrite existing scientific output: {output}")
        verify_frozen_provenance(require_implementation_tag=True)
        result = run_unblinded_analysis()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"status": "UNBLINDING_COMPLETE", "output": str(output), "api_calls": 0}, indent=2))
        return 0

    if args.output is not None:
        parser.error("--output is valid only with --unblind")
    print(json.dumps(audit_only_report(require_implementation_tag=True), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
