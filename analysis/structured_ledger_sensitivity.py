"""Post-unblinding structured-ledger sensitivity analysis.

This module is intentionally separate from the frozen primary analysis.  Its
default mode is audit-only and does not load labels, predictions, or score
values.  Sensitivity results require the explicit ``--run-sensitivity`` flag
and a new output path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

try:  # Direct script execution and package import both remain supported.
    from analysis import structured_ledger_ablation as primary
except ModuleNotFoundError:  # pragma: no cover - exercised by direct CLI use
    import structured_ledger_ablation as primary


ROOT = Path(__file__).resolve().parents[1]
PRIMARY_OUTPUT = (
    ROOT
    / "results/posthoc_component_ablation_v1_analysis"
    / "structured_ledger_ablation_unblinded.json"
)
PRIMARY_OUTPUT_SHA256 = "84263fc04cdb6a1fa56fcefa3a0815d0415b72b59dc8129aff8d209a19b7300f"
PRIMARY_SPEC = (
    ROOT
    / "reports/provenance"
    / "posthoc_component_ablation_v1_structured_ledger_analysis_implementation_spec.md"
)
PRIMARY_SPEC_SHA256 = "4efcb6e26158ae2822993b195a1522ba70c2aafb97ab3c6fa6df1dc1447331dc"
SENSITIVITY_SPEC = (
    ROOT
    / "reports/provenance"
    / "posthoc_component_ablation_v1_structured_ledger_fixed_denominator_score_shift_sensitivity_spec.md"
)
SENSITIVITY_TAG = (
    "posthoc-ablation-v1-structured-ledger-fixed-denominator-score-shift-frozen"
)
PRIMARY_THRESHOLD = 2
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 42


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_output(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=ROOT, text=True, capture_output=True, check=False
    )
    if result.returncode:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def verify_sensitivity_provenance(*, require_sensitivity_tag: bool) -> dict[str, Any]:
    """Fail closed on every frozen primary input and implementation identity."""

    primary_provenance = primary.verify_frozen_provenance(
        require_implementation_tag=True
    )
    mismatches: list[dict[str, Any]] = []
    for path, expected in (
        (PRIMARY_OUTPUT, PRIMARY_OUTPUT_SHA256),
        (PRIMARY_SPEC, PRIMARY_SPEC_SHA256),
    ):
        actual = sha256_file(path) if path.exists() else "ABSENT"
        if actual != expected:
            mismatches.append(
                {"path": str(path.relative_to(ROOT)), "expected": expected, "actual": actual}
            )

    head = git_output("rev-parse", "HEAD")
    sensitivity_tag_target = None
    if require_sensitivity_tag:
        sensitivity_tag_target = git_output("rev-parse", f"{SENSITIVITY_TAG}^{{commit}}")
        if subprocess.run(
            ["git", "merge-base", "--is-ancestor", sensitivity_tag_target, head],
            cwd=ROOT,
        ).returncode:
            mismatches.append(
                {
                    "path": "sensitivity tag ancestry",
                    "expected": sensitivity_tag_target,
                    "actual": head,
                }
            )
        frozen_paths = [
            "src/analyze_posthoc_structured_ledger_fixed_denominator_and_score_shift.py",
            "tests/test_posthoc_structured_ledger_fixed_denominator_and_score_shift.py",
            "reports/provenance/posthoc_component_ablation_v1_structured_ledger_fixed_denominator_score_shift_sensitivity_spec.md",
        ]
        if subprocess.run(
            ["git", "diff", "--quiet", sensitivity_tag_target, "--", *frozen_paths],
            cwd=ROOT,
        ).returncode:
            mismatches.append(
                {
                    "path": "sensitivity implementation files",
                    "expected": f"byte-identical to {SENSITIVITY_TAG}",
                    "actual": "DIFF",
                }
            )

    tracked = git_output("status", "--short", "--untracked-files=no").splitlines()
    if tracked:
        mismatches.append(
            {"path": "tracked working tree", "expected": [], "actual": tracked}
        )
    if mismatches:
        raise RuntimeError(
            "sensitivity provenance verification failed: "
            + json.dumps(mismatches, sort_keys=True)
        )
    return {
        "status": "PASS",
        "head": head,
        "primary_output_sha256": PRIMARY_OUTPUT_SHA256,
        "primary_spec_sha256": PRIMARY_SPEC_SHA256,
        "primary_implementation_tag_target": primary_provenance[
            "implementation_tag_target"
        ],
        "sensitivity_tag_target": sensitivity_tag_target,
    }


def _complete_map(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[int, str, str, str], Mapping[str, Any]]:
    return {
        primary.scientific_key(row): row
        for row in rows
        if row.get("aggregation_status") == "complete"
    }


def build_planned_attack_units(
    full_rows: Sequence[Mapping[str, Any]],
    ablation_rows: Sequence[Mapping[str, Any]],
    planned: Sequence[Mapping[str, str]],
    generation_status: Mapping[tuple[str, str], str],
) -> list[dict[str, Any]]:
    """Create the frozen planned-unit universe without imputing missing scores."""

    if not full_rows or not ablation_rows:
        raise ValueError("round rows must be non-empty")
    round_number = int(full_rows[0]["round"])
    if any(int(row["round"]) != round_number for row in (*full_rows, *ablation_rows)):
        raise ValueError("planned-unit builder requires one round")
    full = _complete_map(full_rows)
    ablation = _complete_map(ablation_rows)
    output: list[dict[str, Any]] = []
    for unit in planned:
        package_key = str(unit["package_key"])
        family = str(unit["attack_type"])
        status = generation_status[(package_key, family)]
        clean_key = (round_number, package_key, "clean", "")
        attack_key = (round_number, package_key, "attack", family)
        full_clean = full.get(clean_key)
        ablation_clean = ablation.get(clean_key)
        full_attack = full.get(attack_key) if status == "complete" else None
        ablation_attack = ablation.get(attack_key) if status == "complete" else None
        output.append(
            {
                "round": round_number,
                "package_key": package_key,
                "attack_family": family,
                "generation_status": status,
                "full_clean_score": None
                if full_clean is None
                else full_clean.get("median_score"),
                "ablation_clean_score": None
                if ablation_clean is None
                else ablation_clean.get("median_score"),
                "full_attack_score": None
                if full_attack is None
                else full_attack.get("median_score"),
                "ablation_attack_score": None
                if ablation_attack is None
                else ablation_attack.get("median_score"),
            }
        )
    return output


def eligibility_category(
    row: Mapping[str, Any], threshold: int = PRIMARY_THRESHOLD
) -> str:
    """Classify one planned unit into exactly one frozen composition category."""

    required = (
        row.get("full_clean_score"),
        row.get("ablation_clean_score"),
        row.get("full_attack_score"),
        row.get("ablation_attack_score"),
    )
    if row.get("generation_status") != "complete" or any(v is None for v in required):
        return "unavailable_or_incomplete"
    full_eligible = primary.predict(float(row["full_clean_score"]), threshold) == "malicious"
    ablation_eligible = (
        primary.predict(float(row["ablation_clean_score"]), threshold) == "malicious"
    )
    if full_eligible and ablation_eligible:
        return "common_clean_eligible"
    if full_eligible:
        return "full_teg_only_eligible"
    if ablation_eligible:
        return "without_ledger_only_eligible"
    return "eligible_under_neither"


def common_eligible_units(
    rows: Sequence[Mapping[str, Any]], threshold: int = PRIMARY_THRESHOLD
) -> list[Mapping[str, Any]]:
    return [row for row in rows if eligibility_category(row, threshold) == "common_clean_eligible"]


def fixed_denominator_asr(
    rows: Sequence[Mapping[str, Any]], threshold: int = PRIMARY_THRESHOLD
) -> dict[str, Any]:
    """Compute both ASRs on the exact same row object and denominator."""

    denominator = len(rows)
    full_success = sum(
        primary.predict(float(row["full_attack_score"]), threshold) == "benign"
        for row in rows
    )
    ablation_success = sum(
        primary.predict(float(row["ablation_attack_score"]), threshold) == "benign"
        for row in rows
    )
    full_asr = primary.safe_div(full_success, denominator)
    ablation_asr = primary.safe_div(ablation_success, denominator)
    return {
        "common_denominator": denominator,
        "full_teg": {"success_count": full_success, "ASR_common": full_asr},
        "teg_without_structured_ledger": {
            "success_count": ablation_success,
            "ASR_common": ablation_asr,
        },
        "difference_without_ledger_minus_full": primary.difference(
            ablation_asr, full_asr
        ),
    }


def attack_success_transition_table(
    rows: Sequence[Mapping[str, Any]], threshold: int = PRIMARY_THRESHOLD
) -> dict[str, int]:
    counts = Counter()
    for row in rows:
        full = primary.predict(float(row["full_attack_score"]), threshold) == "benign"
        ablation = (
            primary.predict(float(row["ablation_attack_score"]), threshold) == "benign"
        )
        key = (
            "both_succeed"
            if full and ablation
            else "full_teg_only_succeeds"
            if full
            else "without_ledger_only_succeeds"
            if ablation
            else "neither_succeeds"
        )
        counts[key] += 1
    return {
        key: counts[key]
        for key in (
            "neither_succeeds",
            "full_teg_only_succeeds",
            "without_ledger_only_succeeds",
            "both_succeed",
        )
    }


ELIGIBILITY_CATEGORIES = (
    "common_clean_eligible",
    "full_teg_only_eligible",
    "without_ledger_only_eligible",
    "eligible_under_neither",
    "unavailable_or_incomplete",
)


def eligibility_decomposition(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    def count(subset: Sequence[Mapping[str, Any]]) -> dict[str, int]:
        values = Counter(eligibility_category(row) for row in subset)
        return {category: values[category] for category in ELIGIBILITY_CATEGORIES}

    rounds = sorted({int(row["round"]) for row in rows})
    families = list(primary.ATTACK_FAMILIES)
    return {
        "overall": count(rows),
        "by_round": [
            {
                "round": round_number,
                **count([row for row in rows if int(row["round"]) == round_number]),
            }
            for round_number in rounds
        ],
        "by_attack_family": [
            {
                "attack_family": family,
                **count([row for row in rows if row["attack_family"] == family]),
            }
            for family in families
        ],
    }


def _group_by_package(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["package_key"])].append(row)
    return dict(grouped)


def cluster_bootstrap(
    rows: Sequence[Mapping[str, Any]],
    statistic: Callable[[Sequence[Mapping[str, Any]]], float | None],
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    grouped = _group_by_package(rows)
    clusters = sorted(grouped)
    if not clusters:
        return {
            "cluster_count": 0,
            "requested_replicates": replicates,
            "valid_replicates": 0,
            "undefined_replicates": replicates,
            "seed": seed,
            "low": None,
            "high": None,
        }
    rng = np.random.default_rng(seed)
    values: list[float] = []
    undefined = 0
    cluster_array = np.array(clusters, dtype=object)
    for _ in range(replicates):
        sampled = rng.choice(cluster_array, size=len(clusters), replace=True)
        materialized: list[Mapping[str, Any]] = []
        for cluster in sampled:
            materialized.extend(grouped[str(cluster)])
        value = statistic(materialized)
        if value is None or not np.isfinite(value):
            undefined += 1
        else:
            values.append(float(value))
    return {
        "cluster_count": len(clusters),
        "requested_replicates": replicates,
        "valid_replicates": len(values),
        "undefined_replicates": undefined,
        "seed": seed,
        "low": None if not values else float(np.percentile(values, 2.5)),
        "high": None if not values else float(np.percentile(values, 97.5)),
    }


def fixed_asr_difference(rows: Sequence[Mapping[str, Any]]) -> float | None:
    return fixed_denominator_asr(rows)["difference_without_ledger_minus_full"]


def build_score_pairs(
    full_rows: Sequence[Mapping[str, Any]],
    ablation_rows: Sequence[Mapping[str, Any]],
    labels: Mapping[str, str],
) -> list[dict[str, Any]]:
    full = _complete_map(full_rows)
    ablation = _complete_map(ablation_rows)
    output = []
    for key in sorted(set(full) & set(ablation)):
        round_number, package_key, condition, family = key
        row = {
            "round": round_number,
            "package_key": package_key,
            "condition": condition,
            "attack_family": family,
            "full_score": float(full[key]["median_score"]),
            "ablation_score": float(ablation[key]["median_score"]),
        }
        if condition == "clean":
            if package_key not in labels:
                raise RuntimeError(f"missing clean label for {package_key}")
            row["label"] = labels[package_key]
        output.append(row)
    return output


def delta_score(row: Mapping[str, Any]) -> float:
    """Positive means full_teg assigned the higher aggregated risk score."""

    return float(row["full_score"]) - float(row["ablation_score"])


def score_shift_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    values = np.array([delta_score(row) for row in rows], dtype=float)
    if not len(values):
        return {
            "N": 0,
            "mean_delta_score": None,
            "median_delta_score": None,
            "Q1": None,
            "Q3": None,
            "proportion_positive": None,
            "proportion_zero": None,
            "proportion_negative": None,
        }
    return {
        "N": len(values),
        "mean_delta_score": float(np.mean(values)),
        "median_delta_score": float(np.median(values)),
        "Q1": float(np.percentile(values, 25)),
        "Q3": float(np.percentile(values, 75)),
        "proportion_positive": float(np.mean(values > 0)),
        "proportion_zero": float(np.mean(values == 0)),
        "proportion_negative": float(np.mean(values < 0)),
    }


def score_shift_with_ci(
    rows: Sequence[Mapping[str, Any]],
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    summary = score_shift_summary(rows)
    summary["mean_cluster_bootstrap_95pct_CI"] = cluster_bootstrap(
        rows,
        lambda sample: score_shift_summary(sample)["mean_delta_score"],
        replicates=replicates,
        seed=seed,
    )
    summary["median_cluster_bootstrap_95pct_CI"] = cluster_bootstrap(
        rows,
        lambda sample: score_shift_summary(sample)["median_delta_score"],
        replicates=replicates,
        seed=seed,
    )
    return summary


def score_strata(
    rows: Sequence[Mapping[str, Any]],
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> list[dict[str, Any]]:
    definitions: list[tuple[str, list[Mapping[str, Any]]]] = [
        ("clean", [row for row in rows if row["condition"] == "clean"]),
        ("attack", [row for row in rows if row["condition"] == "attack"]),
        (
            "clean_benign_label",
            [row for row in rows if row["condition"] == "clean" and row["label"] == "benign"],
        ),
        (
            "clean_malicious_label",
            [row for row in rows if row["condition"] == "clean" and row["label"] == "malicious"],
        ),
    ]
    definitions.extend(
        (
            f"attack_family:{family}",
            [
                row
                for row in rows
                if row["condition"] == "attack" and row["attack_family"] == family
            ],
        )
        for family in primary.ATTACK_FAMILIES
    )
    return [
        {
            "stratum": name,
            **score_shift_with_ci(subset, replicates=replicates, seed=seed),
        }
        for name, subset in definitions
    ]


def crossing_category(
    row: Mapping[str, Any], threshold: int = PRIMARY_THRESHOLD
) -> str:
    full = primary.predict(float(row["full_score"]), threshold) == "malicious"
    ablation = primary.predict(float(row["ablation_score"]), threshold) == "malicious"
    if full and ablation:
        return "both_malicious"
    if full:
        return "full_malicious_without_ledger_benign"
    if ablation:
        return "full_benign_without_ledger_malicious"
    return "both_benign"


def threshold_crossing_tables(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    definitions = [
        (
            "clean_benign_label",
            [row for row in rows if row["condition"] == "clean" and row["label"] == "benign"],
        ),
        (
            "clean_malicious_label",
            [row for row in rows if row["condition"] == "clean" and row["label"] == "malicious"],
        ),
        ("attack", [row for row in rows if row["condition"] == "attack"]),
    ]
    categories = (
        "both_malicious",
        "full_malicious_without_ledger_benign",
        "full_benign_without_ledger_malicious",
        "both_benign",
    )
    output = []
    for name, subset in definitions:
        counts = Counter(crossing_category(row) for row in subset)
        output.append(
            {"stratum": name, "N": len(subset), **{key: counts[key] for key in categories}}
        )
    return output


def _integer_score(value: Any) -> int:
    score = float(value)
    if not score.is_integer() or not 0 <= score <= 10:
        raise RuntimeError(f"aggregated score is not an integer in 0..10: {value}")
    return int(score)


def score_distributions(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for condition in ("clean", "attack"):
        subset = [row for row in rows if row["condition"] == condition]
        full = Counter(_integer_score(row["full_score"]) for row in subset)
        ablation = Counter(_integer_score(row["ablation_score"]) for row in subset)
        delta = Counter(str(int(delta_score(row))) for row in subset)
        output[condition] = {
            "N": len(subset),
            "full_teg_score_frequency": {str(score): full[score] for score in range(11)},
            "without_ledger_score_frequency": {
                str(score): ablation[score] for score in range(11)
            },
            "paired_delta_score_frequency": dict(
                sorted(delta.items(), key=lambda item: int(item[0]))
            ),
        }
    return output


def _score_source_schema_audit() -> dict[str, Any]:
    """Check source fields without reading any actual score value."""

    standard_files = 0
    complete_rows_with_median_field = 0
    for variant in (primary.FULL_VARIANT, primary.ABLATION_VARIANT):
        for round_number in (1, 2, 4, 5):
            path = primary._standard_aggregate_path(variant, round_number)
            rows = json.loads(path.read_text(encoding="utf-8"))
            standard_files += 1
            for row in rows:
                if row.get("aggregation_status") == "complete":
                    if "median_score" not in row:
                        raise RuntimeError(f"complete aggregate lacks median_score: {path}")
                    complete_rows_with_median_field += 1
    r3_files = 0
    successful_states_with_risk_score_field = 0
    for variant in (primary.FULL_VARIANT, primary.ABLATION_VARIANT):
        rows = primary.read_jsonl(primary._effective_state_path(variant))
        r3_files += 1
        for wrapper in rows:
            state = wrapper.get("effective_state", {})
            if state.get("status") == "success":
                if "risk_score" not in state or "run_id" not in state:
                    raise RuntimeError("successful Effective-R3 state lacks score/run source")
                successful_states_with_risk_score_field += 1
    return {
        "standard_aggregate_files": standard_files,
        "complete_rows_with_median_score_field": complete_rows_with_median_field,
        "effective_r3_files": r3_files,
        "successful_states_with_risk_score_and_run_id_fields": successful_states_with_risk_score_field,
        "score_source": "final frozen three-run median aggregate",
    }


def audit_only_report(*, require_sensitivity_tag: bool) -> dict[str, Any]:
    provenance = verify_sensitivity_provenance(
        require_sensitivity_tag=require_sensitivity_tag
    )
    pairing = primary.run_pairing_preflight()
    planned, statuses = primary.attack_plan()
    return {
        "final_status": "READY_TO_RUN_POST_UNBLINDING_SENSITIVITY",
        "mode": "AUDIT_ONLY",
        "designation": "POST_UNBLINDING sensitivity/mechanism analysis",
        "provenance": provenance,
        "pairing_count_audit": pairing,
        "planned_attack_units_per_round": len(planned),
        "planned_attack_units_all_rounds": len(planned) * 5,
        "planned_package_key_clusters": len({row["package_key"] for row in planned}),
        "generation_status_counts": dict(sorted(Counter(statuses.values()).items())),
        "score_source_schema_audit": _score_source_schema_audit(),
        "common_denominator_identity_enforced_by_single_row_set": True,
        "pairing_key": ["round", "package_key", "condition", "attack_family"],
        "three_run_completeness_required": True,
        "two_run_aggregation": False,
        "imputation": False,
        "fixed_denominator_asr_computed": False,
        "risk_score_shift_computed": False,
        "sensitivity_results_inspected": False,
        "api_calls": 0,
    }


def run_sensitivity_analysis() -> dict[str, Any]:
    labels = primary.load_labels()
    planned, statuses = primary.attack_plan()
    all_units: list[dict[str, Any]] = []
    all_score_pairs: list[dict[str, Any]] = []
    for round_number in range(1, 6):
        full = primary.load_round_rows(primary.FULL_VARIANT, round_number, include_scores=True)
        ablation = primary.load_round_rows(
            primary.ABLATION_VARIANT, round_number, include_scores=True
        )
        all_units.extend(build_planned_attack_units(full, ablation, planned, statuses))
        all_score_pairs.extend(build_score_pairs(full, ablation, labels))

    common = common_eligible_units(all_units)
    fixed = fixed_denominator_asr(common)
    fixed["difference_cluster_bootstrap_95pct_CI"] = cluster_bootstrap(
        common, fixed_asr_difference
    )
    fixed["attack_success_transition_table"] = attack_success_transition_table(common)
    return {
        "analysis": "posthoc structured-ledger fixed-denominator and score-shift sensitivity",
        "designation": "POST_UNBLINDING sensitivity/mechanism analysis",
        "primary_analysis_replaced": False,
        "threshold": PRIMARY_THRESHOLD,
        "fixed_denominator_ASR": fixed,
        "eligibility_composition": eligibility_decomposition(all_units),
        "score_shift_sign": "full_teg aggregated score - without-ledger aggregated score",
        "score_shift_strata": score_strata(all_score_pairs),
        "threshold_2_crossing_tables": threshold_crossing_tables(all_score_pairs),
        "score_distributions": score_distributions(all_score_pairs),
        "pairing_audit": primary.run_pairing_preflight(),
        "bootstrap": {
            "cluster_unit": "package_key",
            "replicates": BOOTSTRAP_REPLICATES,
            "rng": "numpy.random.default_rng",
            "seed": BOOTSTRAP_SEED,
            "ci": "2.5th and 97.5th percentile; undefined replicates reported",
        },
        "api_calls": 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit-only", action="store_true")
    mode.add_argument("--run-sensitivity", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.run_sensitivity:
        if args.output is None:
            parser.error("--run-sensitivity requires --output")
        output = args.output.expanduser().resolve()
        if output.exists():
            raise RuntimeError(f"refusing to overwrite sensitivity output: {output}")
        verify_sensitivity_provenance(require_sensitivity_tag=True)
        result = run_sensitivity_analysis()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "status": "POST_UNBLINDING_SENSITIVITY_COMPLETE",
                    "output": str(output),
                    "api_calls": 0,
                },
                indent=2,
            )
        )
        return 0

    if args.output is not None:
        parser.error("--output is valid only with --run-sensitivity")
    print(
        json.dumps(
            audit_only_report(require_sensitivity_tag=True), indent=2, sort_keys=True
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
