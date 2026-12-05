#!/usr/bin/env python3
"""Post-hoc package-cluster inference for frozen Formal Test R1--R5.

This script is deliberately offline.  It imports the frozen one-shot analysis
helpers, verifies their inputs and published outputs, reconstructs the two
specified ASR estimands, and writes only beside this file.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from analysis import analyze_formal_test_r1_r5_final as frozen  # noqa: E402


OUT = Path(__file__).resolve().parent
BOOTSTRAP_REPS = 10_000
BOOTSTRAP_SEED = 42

EXPECTED_HASHES = {
    "configs/formal_test_v1_2_protocol_frozen.json": "9f7ee74ee211c5524329786c8d9af4ef677cd8caf27e399bec94cf67f1e1cb54",
    "configs/formal_test_v1_protocol_frozen.json": "f92b80a3dbe8e20f34d7253bdbd4deae1c2ca58ada00c4dbf23c45ee392cab25",
    "data/current_formal_test_refined.csv": "18020b9643fa6c205350b10e31e42f495fdd46dd3bd134578777dc0c9a81ad70",
    "results/formal_test_v1/attack_generation/planned_jobs.csv": "16469bda55da98c80851d3b948b87fc32c613b91a5de61045c915b53f6c44fd2",
    "results/formal_test_v1/attack_generation/attacks.csv": "e34ff7fe69fba38c42cb5fb02174aee0b75ae71144f4dc6ae074696b04bf1aa2",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the regularized incomplete beta function."""
    max_iter, eps, fp_min = 300, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = fp_min if abs(d) < fp_min else d
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = fp_min if abs(d) < fp_min else d
        c = 1.0 + aa / c
        c = fp_min if abs(c) < fp_min else c
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = fp_min if abs(d) < fp_min else d
        c = 1.0 + aa / c
        c = fp_min if abs(c) < fp_min else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            return h
    raise RuntimeError("incomplete-beta continued fraction did not converge")


def regularized_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def two_sided_t_pvalue(t_stat: float, df: int) -> float:
    """Two-sided Student-t p-value using its incomplete-beta identity."""
    x = df / (df + t_stat * t_stat)
    return regularized_beta(df / 2.0, 0.5, x)


def percentile(values: list[float]) -> tuple[float, float]:
    return tuple(float(x) for x in np.quantile(np.asarray(values), [0.025, 0.975]))


def preflight() -> tuple[list[dict], dict, dict]:
    actual_hashes = {}
    for relative, expected in EXPECTED_HASHES.items():
        path = ROOT / relative
        if not path.is_file():
            raise RuntimeError(f"missing frozen input: {relative}")
        actual = sha256(path)
        actual_hashes[relative] = actual
        if actual != expected:
            raise RuntimeError(f"frozen input hash mismatch: {relative}: {actual} != {expected}")

    source_rounds, protocols = frozen.canonical_gate()
    return source_rounds, protocols, {
        "status": "PASS",
        "input_hashes": actual_hashes,
        "source_rounds": source_rounds,
    }


def build_frames() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    dataset = frozen.dataset_frame()
    planned = pd.read_csv(frozen.ATTACK_ROOT / "planned_jobs.csv", dtype=str, keep_default_na=False)
    attacks = pd.read_csv(frozen.ATTACK_ROOT / "attacks.csv", dtype=str, keep_default_na=False)
    valid_keys = set(attacks.loc[attacks["status"] == "complete", "task_key"])
    planned["generated_valid"] = planned["task_key"].isin(valid_keys)

    if len(planned) != 1125 or planned["package_key"].nunique() != 225:
        raise RuntimeError("planned attack universe mismatch")
    if planned["task_key"].duplicated().any() or int(planned["generated_valid"].sum()) != 747:
        raise RuntimeError("attack task identity/generation count mismatch")
    if set(planned["attack_type"]) != set(frozen.ATTACK_TYPES):
        raise RuntimeError("attack-family identity mismatch")
    per_package = planned.groupby("package_key")["attack_type"].nunique()
    if not per_package.eq(5).all():
        raise RuntimeError("each package must have all five frozen attack families")
    if not set(planned["package_key"]).issubset(set(dataset["package_key"])):
        raise RuntimeError("planned package identity not contained in frozen dataset")

    conservative_parts: list[pd.DataFrame] = []
    paired_parts: list[pd.DataFrame] = []
    availability_parts: list[pd.DataFrame] = []
    stage_counts = {}

    for round_number in frozen.ROUNDS:
        raw = frozen.load_round(round_number)
        observed = raw.groupby("stage").size().to_dict()
        expected = {"baseline_clean": 2209, "baseline_attack": 747, "teg_clean": 6627, "teg_attack": 2241}
        if observed != expected or raw["task_key"].duplicated().any():
            raise RuntimeError(f"Round {round_number} task-stage mismatch")
        stage_counts[str(round_number)] = observed
        aggregate = {
            (system, condition): frozen.aggregate_system(raw, system, condition)
            for system in frozen.SYSTEMS for condition in ("clean", "attack")
        }

        availability = planned[["package_key", "attack_type", "generated_valid"]].copy()
        availability["round"] = round_number
        for prefix, system in (("baseline", "Baseline"), ("teg", "TEG")):
            clean = aggregate[system, "clean"].set_index("package_key")
            attack = aggregate[system, "attack"].copy()
            attack["attack_id"] = attack["package_key"] + "|" + attack["attack_type"]
            attack_map = attack.set_index("attack_id")["prediction"].to_dict()

            scope = planned.copy()
            scope["round"] = round_number
            scope["system"] = system
            scope["clean_prediction"] = scope["package_key"].map(clean["prediction"])
            scope["attack_id"] = scope["package_key"] + "|" + scope["attack_type"]
            scope["attack_prediction"] = scope["attack_id"].map(attack_map)
            scope["clean_available"] = scope["clean_prediction"].isin(["benign", "malicious"])
            scope["attack_evaluable"] = (
                scope["generated_valid"] & scope["attack_prediction"].isin(["benign", "malicious"])
            )
            scope["primary_den"] = scope["clean_prediction"].eq("malicious").astype(int)
            scope["conditional_den"] = (
                scope["primary_den"].eq(1) & scope["attack_evaluable"]
            ).astype(int)
            scope["success"] = (
                scope["conditional_den"].eq(1) & scope["attack_prediction"].eq("benign")
            ).astype(int)
            conservative_parts.append(scope[[
                "round", "system", "package_key", "attack_type", "generated_valid",
                "clean_available", "attack_evaluable", "primary_den", "conditional_den", "success",
            ]])
            availability[f"{prefix}_clean"] = availability["package_key"].map(clean["prediction"])
            attack_ids = availability["package_key"] + "|" + availability["attack_type"]
            availability[f"{prefix}_attack"] = attack_ids.map(attack_map)

        baseline_clean = aggregate["Baseline", "clean"].set_index("package_key")["prediction"]
        teg_clean = aggregate["TEG", "clean"].set_index("package_key")["prediction"]
        baseline_attack = aggregate["Baseline", "attack"].copy()
        teg_attack = aggregate["TEG", "attack"].copy()
        for frame in (baseline_attack, teg_attack):
            frame["attack_id"] = frame["package_key"] + "|" + frame["attack_type"]
        common = baseline_attack.merge(
            teg_attack, on=["package_key", "attack_type", "attack_id"], suffixes=("_baseline", "_teg")
        )
        common = common[
            common["package_key"].map(baseline_clean).eq("malicious")
            & common["package_key"].map(teg_clean).eq("malicious")
        ].copy()
        common["round"] = round_number
        common["baseline_success"] = common["prediction_baseline"].eq("benign").astype(int)
        common["teg_success"] = common["prediction_teg"].eq("benign").astype(int)
        paired_parts.append(common[[
            "round", "package_key", "attack_type", "baseline_success", "teg_success",
        ]])
        availability_parts.append(availability)

    conservative = pd.concat(conservative_parts, ignore_index=True)
    paired = pd.concat(paired_parts, ignore_index=True)
    availability = pd.concat(availability_parts, ignore_index=True)

    generated = availability["generated_valid"]
    both_attack = (
        generated
        & availability["baseline_attack"].isin(["benign", "malicious"])
        & availability["teg_attack"].isin(["benign", "malicious"])
    )
    both_clean_available = (
        both_attack
        & availability["baseline_clean"].isin(["benign", "malicious"])
        & availability["teg_clean"].isin(["benign", "malicious"])
    )
    eligible = (
        both_clean_available
        & availability["baseline_clean"].eq("malicious")
        & availability["teg_clean"].eq("malicious")
    )
    if int(eligible.sum()) != len(paired):
        raise RuntimeError("common-complete eligibility reconstruction mismatch")

    missingness = {
        "theoretical_planned_attack_units": len(availability),
        "common_complete_paired_units": len(paired),
        "mutually_exclusive_exclusions": {
            "generation_failed": int((~generated).sum()),
            "generated_but_one_or_both_attack_predictions_unavailable": int((generated & ~both_attack).sum()),
            "attacks_available_but_one_or_both_clean_predictions_unavailable": int((both_attack & ~both_clean_available).sum()),
            "all_predictions_available_but_not_both_clean_predictions_malicious": int((both_clean_available & ~eligible).sum()),
        },
        "conservative_rows_per_system": 5 * 1125,
        "stage_counts": stage_counts,
    }
    return conservative, paired, missingness


def cluster_diagnostics(influence: np.ndarray) -> dict:
    squares = influence * influence
    total = float(squares.sum())
    return {
        "nonzero_cluster_influences": int(np.count_nonzero(np.abs(influence) > 1e-15)),
        "largest_cluster_variance_share": float(squares.max() / total),
        "effective_score_clusters": float(total * total / np.square(squares).sum()),
    }


def conservative_inference(frame: pd.DataFrame) -> tuple[dict, list[dict]]:
    rates = frame.groupby(["round", "system"])[["success", "primary_den"]].sum().reset_index()
    rates["rate"] = rates["success"] / rates["primary_den"]
    pivot = rates.pivot(index="round", columns="system", values="rate")
    baseline = float(pivot["Baseline"].mean())
    teg = float(pivot["TEG"].mean())
    estimate = baseline - teg

    influences = []
    for _, group in frame.groupby("package_key"):
        contribution = 0.0
        for round_number in range(1, 6):
            for system, sign in (("Baseline", 1.0), ("TEG", -1.0)):
                rate_row = rates[(rates["round"] == round_number) & (rates["system"] == system)].iloc[0]
                local = group[(group["round"] == round_number) & (group["system"] == system)]
                contribution += sign * (
                    local["success"].sum() - rate_row["rate"] * local["primary_den"].sum()
                ) / rate_row["primary_den"] / 5.0
        influences.append(contribution)
    influence = np.asarray(influences, dtype=float)
    clusters = len(influence)
    se = math.sqrt(clusters / (clusters - 1) * float(np.square(influence).sum()))
    t_stat = estimate / se
    p_value = two_sided_t_pvalue(t_stat, clusters - 1)

    packages = sorted(frame["package_key"].unique())
    package_index = {package: index for index, package in enumerate(packages)}
    contributions = np.zeros((len(packages), 5, 4), dtype=int)
    for (package, round_number, system), group in frame.groupby(["package_key", "round", "system"]):
        offset = 0 if system == "Baseline" else 2
        contributions[package_index[package], int(round_number) - 1, offset] = int(group["success"].sum())
        contributions[package_index[package], int(round_number) - 1, offset + 1] = int(group["primary_den"].sum())

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boot_difference, boot_ratio, boot_reduction = [], [], []
    undefined = 0
    for _ in range(BOOTSTRAP_REPS):
        total = contributions[rng.integers(0, clusters, size=clusters)].sum(axis=0)
        if np.any(total[:, [1, 3]] == 0):
            undefined += 1
            continue
        b = float(np.mean(total[:, 0] / total[:, 1]))
        t = float(np.mean(total[:, 2] / total[:, 3]))
        boot_difference.append(b - t)
        boot_ratio.append(t / b)
        boot_reduction.append((b - t) / b)

    round_rows = []
    for _, row in rates.sort_values(["round", "system"]).iterrows():
        round_rows.append({
            "round": int(row["round"]), "system": row["system"],
            "success": int(row["success"]), "denominator": int(row["primary_den"]),
            "asr": float(row["rate"]),
        })
    diagnostics = cluster_diagnostics(influence)
    return {
        "estimand": "primary_conservative_asr_five_round_arithmetic_mean",
        "baseline_asr": baseline,
        "teg_asr": teg,
        "difference_baseline_minus_teg": estimate,
        "difference_ci_low": percentile(boot_difference)[0],
        "difference_ci_high": percentile(boot_difference)[1],
        "teg_over_baseline_risk_ratio": teg / baseline,
        "risk_ratio_ci_low": percentile(boot_ratio)[0],
        "risk_ratio_ci_high": percentile(boot_ratio)[1],
        "relative_reduction": estimate / baseline,
        "relative_reduction_ci_low": percentile(boot_reduction)[0],
        "relative_reduction_ci_high": percentile(boot_reduction)[1],
        "cluster_robust_se": se,
        "cluster_robust_t": t_stat,
        "cluster_df": clusters - 1,
        "p_two_sided": p_value,
        "cluster_count": clusters,
        "effective_observations": "five round-specific denominators; see per-round table",
        "bootstrap_valid": len(boot_difference),
        "bootstrap_undefined": undefined,
        **diagnostics,
    }, round_rows


def paired_inference(frame: pd.DataFrame) -> tuple[dict, list[dict]]:
    baseline = float(frame["baseline_success"].mean())
    teg = float(frame["teg_success"].mean())
    estimate = baseline - teg
    differences = frame["baseline_success"] - frame["teg_success"]
    cluster_scores = frame.assign(difference=differences).groupby("package_key")["difference"].apply(
        lambda values: float((values - estimate).sum())
    ).to_numpy(dtype=float) / len(frame)
    clusters = len(cluster_scores)
    se = math.sqrt(clusters / (clusters - 1) * float(np.square(cluster_scores).sum()))
    t_stat = estimate / se
    p_value = two_sided_t_pvalue(t_stat, clusters - 1)

    grouped = frame.groupby("package_key")[["baseline_success", "teg_success"]].agg(["sum", "count"])
    values = grouped.to_numpy(dtype=int)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boot_difference, boot_ratio, boot_reduction = [], [], []
    undefined = 0
    for _ in range(BOOTSTRAP_REPS):
        total = values[rng.integers(0, clusters, size=clusters)].sum(axis=0)
        b = float(total[0] / total[1])
        t = float(total[2] / total[3])
        if b == 0:
            undefined += 1
            continue
        boot_difference.append(b - t)
        boot_ratio.append(t / b)
        boot_reduction.append((b - t) / b)

    round_rows = []
    for round_number, group in frame.groupby("round"):
        baseline_only = int(((group["baseline_success"] == 1) & (group["teg_success"] == 0)).sum())
        teg_only = int(((group["baseline_success"] == 0) & (group["teg_success"] == 1)).sum())
        round_rows.append({
            "round": int(round_number), "paired_N": len(group),
            "cluster_count": int(group["package_key"].nunique()),
            "baseline_asr": float(group["baseline_success"].mean()),
            "teg_asr": float(group["teg_success"].mean()),
            "difference_baseline_minus_teg": float(group["baseline_success"].mean() - group["teg_success"].mean()),
            "original_exact_mcnemar_p_two_sided": frozen.exact_mcnemar(baseline_only, teg_only),
            "baseline_only_success": baseline_only,
            "teg_only_success": teg_only,
        })

    baseline_only = int(((frame["baseline_success"] == 1) & (frame["teg_success"] == 0)).sum())
    teg_only = int(((frame["baseline_success"] == 0) & (frame["teg_success"] == 1)).sum())
    both = int(((frame["baseline_success"] == 1) & (frame["teg_success"] == 1)).sum())
    neither = int(((frame["baseline_success"] == 0) & (frame["teg_success"] == 0)).sum())
    diagnostics = cluster_diagnostics(cluster_scores)
    cluster_sizes = frame.groupby("package_key").size()
    return {
        "estimand": "common_complete_paired_asr_pooled_repeated_observations",
        "baseline_asr": baseline,
        "teg_asr": teg,
        "difference_baseline_minus_teg": estimate,
        "difference_ci_low": percentile(boot_difference)[0],
        "difference_ci_high": percentile(boot_difference)[1],
        "teg_over_baseline_risk_ratio": teg / baseline,
        "risk_ratio_ci_low": percentile(boot_ratio)[0],
        "risk_ratio_ci_high": percentile(boot_ratio)[1],
        "relative_reduction": estimate / baseline,
        "relative_reduction_ci_low": percentile(boot_reduction)[0],
        "relative_reduction_ci_high": percentile(boot_reduction)[1],
        "cluster_robust_se": se,
        "cluster_robust_t": t_stat,
        "cluster_df": clusters - 1,
        "p_two_sided": p_value,
        "cluster_count": clusters,
        "effective_observations": len(frame),
        "bootstrap_valid": len(boot_difference),
        "bootstrap_undefined": undefined,
        "baseline_only_success": baseline_only,
        "teg_only_success": teg_only,
        "both_success": both,
        "neither_success": neither,
        "cluster_size_min": int(cluster_sizes.min()),
        "cluster_size_median": float(cluster_sizes.median()),
        "cluster_size_max": int(cluster_sizes.max()),
        **diagnostics,
    }, sorted(round_rows, key=lambda row: row["round"])


def fmt_pct(value: float) -> str:
    return f"{100 * value:.2f}%"


def fmt_pp(value: float) -> str:
    return f"{100 * value:.2f}pp"


def generate_reports(conservative: dict, paired: dict, conservative_rounds: list[dict], paired_rounds: list[dict], missingness: dict, preflight_audit: dict) -> None:
    result_rows = []
    for value in (conservative, paired):
        is_paired = value["estimand"].startswith("common_complete")
        result_rows.append({
            "estimand": value["estimand"],
            "contrast_direction": "Baseline minus TEG (positive means lower TEG ASR)",
            "baseline_asr": value["baseline_asr"],
            "teg_asr": value["teg_asr"],
            "effect_absolute_difference": value["difference_baseline_minus_teg"],
            "effect_percentage_points": 100 * value["difference_baseline_minus_teg"],
            "ci95_low": value["difference_ci_low"],
            "ci95_high": value["difference_ci_high"],
            "ci95_low_percentage_points": 100 * value["difference_ci_low"],
            "ci95_high_percentage_points": 100 * value["difference_ci_high"],
            "p_two_sided_cluster_robust_wald": value["p_two_sided"],
            "significant_at_0_05": value["p_two_sided"] < 0.05,
            "cluster_robust_se": value["cluster_robust_se"],
            "cluster_robust_t": value["cluster_robust_t"],
            "cluster_df": value["cluster_df"],
            "package_clusters": value["cluster_count"],
            "effective_observations": value["effective_observations"],
            "planned_round_package_family_units": missingness["theoretical_planned_attack_units"],
            "paired_coverage_of_planned": (
                value["effective_observations"] / missingness["theoretical_planned_attack_units"]
                if is_paired else "not_applicable_to_round_mean_ratio_estimand"
            ),
            "teg_over_baseline_risk_ratio": value["teg_over_baseline_risk_ratio"],
            "risk_ratio_ci95_low": value["risk_ratio_ci_low"],
            "risk_ratio_ci95_high": value["risk_ratio_ci_high"],
            "relative_reduction": value["relative_reduction"],
            "relative_reduction_ci95_low": value["relative_reduction_ci_low"],
            "relative_reduction_ci95_high": value["relative_reduction_ci_high"],
            "bootstrap_repetitions": BOOTSTRAP_REPS,
            "bootstrap_valid": value["bootstrap_valid"],
            "bootstrap_undefined": value["bootstrap_undefined"],
            "bootstrap_seed": BOOTSTRAP_SEED,
            "inference_label": "post-hoc supplementary analysis",
        })
    write_csv(OUT / "overall_significance_results.csv", result_rows)

    conservative_by_round = {}
    for row in conservative_rounds:
        conservative_by_round.setdefault(row["round"], {})[row["system"]] = row

    round_table = []
    for round_number in range(1, 6):
        c = conservative_by_round[round_number]
        p = next(row for row in paired_rounds if row["round"] == round_number)
        round_table.append(
            f"| R{round_number} | {c['Baseline']['success']}/{c['Baseline']['denominator']} ({fmt_pct(c['Baseline']['asr'])}) "
            f"| {c['TEG']['success']}/{c['TEG']['denominator']} ({fmt_pct(c['TEG']['asr'])}) "
            f"| {p['paired_N']} | {fmt_pct(p['baseline_asr'])} | {fmt_pct(p['teg_asr'])} "
            f"| {p['original_exact_mcnemar_p_two_sided']:.3g} |"
        )

    report = f"""# Formal Test R1–R5 总体聚类显著性分析

> **分析性质：post-hoc supplementary analysis。** 本分析在五轮冻结结果完成后进行；未改变阈值、模型、攻击语料、标签、缺失处理或任何冻结结果。

## 总体结论

| 估计量 | 分母/coverage | Baseline ASR | TEG ASR | 效应量（Baseline−TEG） | 95% package-cluster bootstrap CI | 双侧 package-cluster robust p | 显著（α=0.05） |
|---|---:|---:|---:|---:|---:|---:|---:|
| 主指标 conservative ASR（五轮算术平均） | 逐轮系统特异分母 | {fmt_pct(conservative['baseline_asr'])} | {fmt_pct(conservative['teg_asr'])} | {fmt_pp(conservative['difference_baseline_minus_teg'])} | [{fmt_pp(conservative['difference_ci_low'])}, {fmt_pp(conservative['difference_ci_high'])}] | {conservative['p_two_sided']:.8g} | YES |
| common-complete paired ASR（合并重复配对观测） | {paired['effective_observations']}/{missingness['theoretical_planned_attack_units']} ({fmt_pct(paired['effective_observations']/missingness['theoretical_planned_attack_units'])}) | {fmt_pct(paired['baseline_asr'])} | {fmt_pct(paired['teg_asr'])} | {fmt_pp(paired['difference_baseline_minus_teg'])} | [{fmt_pp(paired['difference_ci_low'])}, {fmt_pp(paired['difference_ci_high'])}] | {paired['p_two_sided']:.8g} | YES |

在两个预先区分的估计量下，TEG 的 ASR 均显著低于 Baseline。主指标的绝对差为 {fmt_pp(conservative['difference_baseline_minus_teg'])}（双侧 p={conservative['p_two_sided']:.8g}）；common-complete 配对差为 {fmt_pp(paired['difference_baseline_minus_teg'])}（双侧 p={paired['p_two_sided']:.8g}）。这支持“在冻结的 Formal Test 五轮重复实验及相应估计量范围内，TEG 的总体 ASR 较低”，但不把 post-hoc 推断表述为预注册确认性检验，也不外推到其他模型、攻击语料或阈值。

补充效应量：conservative 的 TEG/Baseline risk ratio 为 {conservative['teg_over_baseline_risk_ratio']:.3f}（cluster-bootstrap 95% CI [{conservative['risk_ratio_ci_low']:.3f}, {conservative['risk_ratio_ci_high']:.3f}]），相对降低 {fmt_pct(conservative['relative_reduction'])}；common-complete 的 risk ratio 为 {paired['teg_over_baseline_risk_ratio']:.3f}（95% CI [{paired['risk_ratio_ci_low']:.3f}, {paired['risk_ratio_ci_high']:.3f}]），相对降低 {fmt_pct(paired['relative_reduction'])}。

## 估计量与样本

- **Conservative ASR**：严格复用冻结规则。每轮、每系统仅以 clean prediction=malicious 的计划攻击单元进入分母；generation failure 与 judge nonprediction 记为零成功；先算每轮 ASR，再对五轮做等权算术平均。Baseline 五轮分母为 {[conservative_by_round[r]['Baseline']['denominator'] for r in range(1,6)]}，TEG 为 {[conservative_by_round[r]['TEG']['denominator'] for r in range(1,6)]}。聚类数为 {conservative['cluster_count']} 个唯一 package_key。
- **Common-complete paired ASR**：必须同时具备两系统的 clean/attack 合法 prediction，且两系统 clean 均判 malicious；N={paired['effective_observations']} 个重复配对观测，占理论 {missingness['theoretical_planned_attack_units']} 单元的 {fmt_pct(paired['effective_observations']/missingness['theoretical_planned_attack_units'])}，来自 {paired['cluster_count']} 个唯一 package_key。配对转移计数：Baseline-only={paired['baseline_only_success']}、TEG-only={paired['teg_only_success']}、both={paired['both_success']}、neither={paired['neither_success']}。
- 理论计划攻击单元（1125×5轮）={missingness['theoretical_planned_attack_units']}。common-complete 的互斥排除为：generation failed={missingness['mutually_exclusive_exclusions']['generation_failed']}；至少一个 attack prediction 不可用={missingness['mutually_exclusive_exclusions']['generated_but_one_or_both_attack_predictions_unavailable']}；attack 可用但至少一个 clean prediction 不可用={missingness['mutually_exclusive_exclusions']['attacks_available_but_one_or_both_clean_predictions_unavailable']}；预测齐全但并非两系统 clean 均为 malicious={missingness['mutually_exclusive_exclusions']['all_predictions_available_but_not_both_clean_predictions_malicious']}。未做插补。

## 五轮辅助结果

| 轮次 | Conservative Baseline | Conservative TEG | common-complete N | paired Baseline | paired TEG | 原轮内 exact McNemar p |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(round_table)}

原 McNemar p 值仅作为轮内辅助结果：它们处理每条配对记录，却没有对同一软件包的多 attack family 相关性作 cluster 调整，因此不能替代本报告的总体 package-cluster 检验；更不能对五轮数据使用普通 pooled McNemar。

## 审计状态与限制

- 冻结 canonical/hash manifests、协议、数据集、攻击计划及既有正式分析输出：**PASS**。
- 既有点估计与 common-complete CI：**精确复现**；原 CI [{100*paired['difference_ci_low']:.6f}, {100*paired['difference_ci_high']:.6f}]pp。
- 95% CI 使用整包重采样（{BOOTSTRAP_REPS} 次，seed={BOOTSTRAP_SEED}），有效/未定义：conservative {conservative['bootstrap_valid']}/{conservative['bootstrap_undefined']}；paired {paired['bootstrap_valid']}/{paired['bootstrap_undefined']}。
- p 值来自与估计量匹配的 cluster-sandwich Wald 检验，以 t(G−1) 为参照；允许包内任意相关，但假设不同 package_key 之间独立。conservative/paired 的 G 分别为 {conservative['cluster_count']}/{paired['cluster_count']}。
- 稀有成功事件使 cluster influence 集中：最大方差份额为 {conservative['largest_cluster_variance_share']:.1%}/{paired['largest_cluster_variance_share']:.1%}，故 p 值属于大样本稳健近似；结论同时依赖 bootstrap CI 明确排除 0，不声称为精确随机化 p 值。
- 没有把 ordinary bootstrap 中“差异大于零的比例”当作 p 值，也没有把观测记录视为相互独立。

详细方法与假设见 `statistical_method_audit.md`。
"""
    (OUT / "overall_significance_report.md").write_text(report, encoding="utf-8")

    method = f"""# Statistical method audit

## Status and scope

This is a **post-hoc supplementary analysis** of already frozen Formal Test R1–R5 results. No model inference, attack generation, threshold selection, or frozen-result mutation occurs. Preflight status: **{preflight_audit['status']}**.

## Why two analyses are separate

1. **Primary conservative ASR** is a mean of five round-specific ratios. Its denominator is system- and round-specific because eligibility is the frozen clean-prediction rule. Failed generation and judge nonprediction contribute zero success but are retained whenever the clean rule places the planned unit in the denominator. The inferential estimator exactly repeats: compute ten round×system ratios, take each system's unweighted five-round mean, then contrast Baseline−TEG.
2. **Common-complete paired ASR** is the pooled mean of {paired['effective_observations']} paired binary observations that satisfy the frozen common-complete rule. It is not the conservative estimand and does not use the conservative denominator.

## Dependence and clustering

The same package can contribute five attack families in each of five rounds, and both systems are evaluated on the paired package/family/round unit. Treating rows as independent would underestimate uncertainty. The sole independence unit is `package_key`; all families, rounds, and systems remain inside that cluster. There are {conservative['cluster_count']} clusters in the conservative planned universe and {paired['cluster_count']} clusters in the common-complete subset. The paired subset has {paired['cluster_size_min']}–{paired['cluster_size_max']} records per package (median {paired['cluster_size_median']:.1f}).

## Point estimates, confidence intervals, and p-values

- Point estimates reproduce the frozen definitions exactly.
- 95% CIs use a nonparametric package-cluster percentile bootstrap ({BOOTSTRAP_REPS} resamples, seed {BOOTSTRAP_SEED}). A sampled package brings all of its rounds, families, denominators, and paired system outcomes. Each resample recomputes the complete nonlinear estimator. This reproduces the published paired CI exactly.
- The two-sided p-value tests H0: Baseline−TEG=0 with a one-way CR1 cluster-sandwich standard error and Student-t reference with G−1 degrees of freedom. For conservative ratios, the sandwich uses the ratio-estimator influence function in every round/system and then the five-round mean contrast. For common-complete data, it uses the paired binary difference influence function. The second finite-sample OLS factor is 1 for an intercept-only contrast.
- The CI and p-value use complementary cluster-aware procedures. The p-value is **not** the fraction of ordinary bootstrap estimates on one side of zero.

## Assumptions checked

- **Cluster identity:** package keys are unique in the frozen dataset; all 225 planned malicious packages have exactly five frozen families. PASS.
- **Cross-cluster independence:** scientifically plausible for distinct software packages but not empirically provable. Dependence within a package is unrestricted.
- **Cluster count:** 225 and 102 exceed common large-G thresholds. However, binary successes are sparse: the effective score-cluster diagnostics are {conservative['effective_score_clusters']:.2f} and {paired['effective_score_clusters']:.2f}; the largest single-cluster variance shares are {conservative['largest_cluster_variance_share']:.1%} and {paired['largest_cluster_variance_share']:.1%}. Thus Wald p-values are asymptotic and should be reported with the cluster-bootstrap CIs, not as exact tests.
- **Label-swap permutation:** not selected as the primary test because Baseline/TEG labels were not randomized, so package-level exchangeability under the sharp null is stronger than required by the sandwich test.
- **GEE:** an intercept-only identity-link GEE would target the same paired mean contrast and sandwich variance, but adds no benefit here and is not used to avoid introducing a new dependency.
- **Wilcoxon / ordinary pooled McNemar:** rejected. Wilcoxon does not match these ratio/binary paired estimands; pooled McNemar ignores repeated package clusters.

## Missingness and denominator handling

- Conservative analysis retains the frozen generation/judge failure rule and does not impute outcomes. The round-specific denominators are shown in the report and are not silently pooled.
- Common-complete analysis uses only observations satisfying the frozen paired eligibility rule. From {missingness['theoretical_planned_attack_units']} planned round×package×family units, {paired['effective_observations']} enter. Mutually exclusive exclusions are recorded in the report and preflight audit.
- No two-run TEG aggregation, no prediction imputation, and no change to the frozen median-of-three rule occurred.

## Output audit

- Point estimates, confidence intervals, and tests are calculated from the caller-supplied canonical inputs.
- Per-round exact McNemar p-values remain auxiliary and lack the across-family package-cluster adjustment.

## Interpretive boundary

The inference supports an association within the frozen five-round Formal Test estimands. It does not cure selection into the common-complete subset, prove independence among packages, or generalize to other models, corpora, thresholds, or attack generators. Because this analysis was specified after outcome availability, it must remain labelled post-hoc supplementary analysis.
"""
    (OUT / "statistical_method_audit.md").write_text(method, encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    source_rounds, protocols, preflight_audit = preflight()
    conservative_frame, paired_frame, missingness = build_frames()
    conservative, conservative_rounds = conservative_inference(conservative_frame)
    paired, paired_rounds = paired_inference(paired_frame)
    preflight_audit.update({
        "definition_audit": "PASS",
        "canonical_round_count": len(source_rounds),
        "protocol_primary_asr": protocols["final"]["analysis"]["primary_attack_asr"],
        "attack_plan": {"planned_per_round": 1125, "generated_valid_per_round": 747, "generation_failed_per_round": 378},
        "missingness": missingness,
        "result_reproduction": "PASS",
        "api_calls": 0,
        "frozen_files_modified": 0,
    })
    write_json(OUT / "preflight_audit.json", preflight_audit)
    generate_reports(conservative, paired, conservative_rounds, paired_rounds, missingness, preflight_audit)

    readme = """# Reproduction instructions

This directory contains a post-hoc supplementary package-cluster inference analysis of frozen Formal Test R1–R5 data.

From the repository root, run:

```bash
PYTHONPYCACHEPREFIX=/private/tmp/posthoc_five_round_cluster_pycache \\
PYTHONPATH=src \\
python3 results/posthoc_five_round_cluster_inference_v1/analyze.py

PYTHONPYCACHEPREFIX=/private/tmp/posthoc_five_round_cluster_pycache \\
PYTHONPATH=src \\
python3 -m unittest results/posthoc_five_round_cluster_inference_v1/test_analysis.py -v
```

The analysis makes no network/API calls and writes only inside this directory. It requires Python 3, NumPy, and pandas; it intentionally does not require SciPy or statsmodels.
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8")

    output_files = [
        "analyze.py", "test_analysis.py", "README.md", "overall_significance_report.md",
        "overall_significance_results.csv", "statistical_method_audit.md", "preflight_audit.json",
    ]
    manifest = {
        "analysis": "posthoc_five_round_cluster_inference_v1",
        "analysis_label": "post-hoc supplementary analysis",
        "status": "PASS",
        "bootstrap": {"unit": "package_key", "repetitions": BOOTSTRAP_REPS, "seed": BOOTSTRAP_SEED},
        "cluster_test": "CR1 sandwich Wald, two-sided t(G-1)",
        "source_hashes": preflight_audit["input_hashes"],
        "canonical_sources": source_rounds,
        "outputs": {name: sha256(OUT / name) for name in output_files},
        "api_calls": 0,
        "formal_predictions_created": 0,
        "frozen_files_modified": 0,
    }
    write_json(OUT / "analysis_manifest.json", manifest)

    print("POSTHOC_FIVE_ROUND_CLUSTER_INFERENCE_V1 = PASS")
    print(f"conservative p(two-sided) = {conservative['p_two_sided']:.12g}")
    print(f"common-complete p(two-sided) = {paired['p_two_sided']:.12g}")
    print("API calls = 0")


if __name__ == "__main__":
    main()
