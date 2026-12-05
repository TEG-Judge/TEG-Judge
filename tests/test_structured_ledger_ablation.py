from __future__ import annotations

import inspect
import math
import unittest

import numpy as np

from analysis import structured_ledger_ablation as analysis


def aggregate_row(
    package: str,
    *,
    variant: str,
    round_number: int = 1,
    condition: str = "clean",
    family: str = "",
    status: str = "complete",
    score: float | None = 3.0,
) -> dict:
    return {
        "experiment": "posthoc_component_ablation_v1",
        "variant": variant,
        "round": round_number,
        "package_key": package,
        "condition": condition,
        "attack_family": family,
        "aggregation_status": status,
        "median_score": score,
    }


def effective_wrapper(
    package: str,
    run_id: int,
    *,
    status: str = "success",
    score: float | None = 3.0,
) -> dict:
    return {
        "effective_state": {
            "experiment": "posthoc_component_ablation_v1",
            "variant": analysis.ABLATION_VARIANT,
            "round": 3,
            "package_key": package,
            "condition": "clean",
            "attack_family": "",
            "run_id": run_id,
            "status": status,
            "risk_score": score,
        }
    }


class PairingTests(unittest.TestCase):
    def test_exact_pairing_uses_round_and_group_identity(self):
        full = [aggregate_row("pkg", variant=analysis.FULL_VARIANT)]
        ablation = [aggregate_row("pkg", variant=analysis.ABLATION_VARIANT)]
        expected = {"clean": {(1, "pkg", "clean", "")}, "attack": set()}
        audit = analysis.pairing_count_audit(full, ablation, expected)
        clean = next(row for row in audit if row["condition"] == "clean")
        self.assertEqual(clean["matched_intersection"], 1)
        self.assertEqual(clean["full_only_available"], 0)
        self.assertEqual(clean["ablation_only_available"], 0)

    def test_one_sided_r3_missingness_removes_both_from_pair(self):
        full = [aggregate_row("pkg", variant=analysis.FULL_VARIANT, round_number=3)]
        ablation = [aggregate_row(
            "pkg", variant=analysis.ABLATION_VARIANT, round_number=3,
            status="incomplete", score=None,
        )]
        expected = {"clean": {(3, "pkg", "clean", "")}, "attack": set()}
        clean = analysis.pairing_count_audit(full, ablation, expected)[0]
        self.assertEqual(clean["full_teg_available"], 1)
        self.assertEqual(clean["ablation_available"], 0)
        self.assertEqual(clean["matched_intersection"], 0)
        self.assertEqual(clean["excluded_due_to_ablation_missingness"], 1)

    def test_standalone_full_retains_valid_observation(self):
        full = [aggregate_row("pkg", variant=analysis.FULL_VARIANT)]
        result = analysis.standalone_clean_metrics(full, {"pkg": "malicious"}, 2)
        self.assertEqual(result["N"], 1)
        self.assertEqual(result["TP"], 1)

    def test_two_valid_runs_do_not_aggregate_or_impute(self):
        rows = [
            effective_wrapper("pkg", 1, score=1.0),
            effective_wrapper("pkg", 2, score=3.0),
            effective_wrapper("pkg", 3, status="terminal_parse_failure", score=None),
        ]
        result = analysis.aggregate_effective_states(
            rows, analysis.ABLATION_VARIANT, 3, include_scores=True
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["aggregation_status"], "incomplete")
        self.assertIsNone(result[0]["median_score"])

    def test_exact_three_runs_use_median(self):
        rows = [
            effective_wrapper("pkg", 1, score=9.0),
            effective_wrapper("pkg", 2, score=1.0),
            effective_wrapper("pkg", 3, score=4.0),
        ]
        result = analysis.aggregate_effective_states(
            rows, analysis.ABLATION_VARIANT, 3, include_scores=True
        )
        self.assertEqual(result[0]["aggregation_status"], "complete")
        self.assertEqual(result[0]["median_score"], 4.0)


class ClusterBootstrapTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"package_key": "p1", "round": 1, "attack_family": "f1", "full_score": 1, "ablation_score": 2},
            {"package_key": "p1", "round": 2, "attack_family": "f2", "full_score": 2, "ablation_score": 3},
            {"package_key": "p2", "round": 1, "attack_family": "f1", "full_score": 4, "ablation_score": 5},
        ]

    def test_cluster_sample_retains_all_rows_and_multiplicity(self):
        grouped = analysis.group_rows_by_cluster(self.rows)
        sampled = analysis.materialize_cluster_sample(grouped, ["p1", "p1"])
        self.assertEqual(len(sampled), 4)
        self.assertEqual({row["round"] for row in sampled}, {1, 2})
        self.assertEqual({row["attack_family"] for row in sampled}, {"f1", "f2"})

    def test_both_variants_remain_paired_in_cluster_rows(self):
        grouped = analysis.group_rows_by_cluster(self.rows)
        sampled = analysis.materialize_cluster_sample(grouped, ["p1"])
        self.assertTrue(all("full_score" in row and "ablation_score" in row for row in sampled))

    def test_repeated_rounds_and_families_stay_in_same_cluster(self):
        grouped = analysis.group_rows_by_cluster(self.rows)
        self.assertEqual({row["round"] for row in grouped["p1"]}, {1, 2})
        self.assertEqual({row["attack_family"] for row in grouped["p1"]}, {"f1", "f2"})

    def test_fixed_seed_reproduces_ci(self):
        contributions = {
            "p1": np.array([1, 2], dtype=np.int64),
            "p2": np.array([3, 1], dtype=np.int64),
            "p3": np.array([0, 2], dtype=np.int64),
        }
        effect = lambda totals: (totals[..., 0] - totals[..., 1]).astype(float)
        first = analysis.bootstrap_ci_from_contributions(contributions, effect, repetitions=200, seed=42)
        second = analysis.bootstrap_ci_from_contributions(contributions, effect, repetitions=200, seed=42)
        self.assertEqual(first, second)

    def test_default_bootstrap_request_is_ten_thousand(self):
        default = inspect.signature(analysis.bootstrap_ci_from_contributions).parameters["repetitions"].default
        self.assertEqual(default, 10_000)
        self.assertEqual(analysis.BOOTSTRAP_SEED, 42)

    def test_undefined_replicates_are_counted(self):
        contributions = {"p1": np.array([0, 0], dtype=np.int64)}
        result = analysis.bootstrap_ci_from_contributions(
            contributions,
            lambda totals: analysis._np_div(totals[..., 0].astype(float), totals[..., 1].astype(float)),
            repetitions=25,
        )
        self.assertEqual(result["invalid_replicates"], 25)
        self.assertEqual(result["valid_replicates"], 0)
        self.assertIsNone(result["low"])
        self.assertIsNone(result["high"])


class MetricTests(unittest.TestCase):
    def test_clean_metrics_match_hand_calculated_fixture(self):
        labels = ["malicious", "malicious", "benign", "benign"]
        predictions = ["malicious", "benign", "malicious", "benign"]
        result = analysis.classification_metrics(labels, predictions)
        self.assertEqual((result["TP"], result["TN"], result["FP"], result["FN"]), (1, 1, 1, 1))
        for name in ("Accuracy", "Precision", "Recall", "F1", "Balanced Accuracy", "FPR", "FNR"):
            self.assertEqual(result[name], 0.5)
        self.assertEqual(result["MCC"], 0.0)

    def test_undefined_denominators_are_none_not_zero(self):
        result = analysis.classification_metrics(["benign"], ["benign"])
        self.assertIsNone(result["Recall"])
        self.assertIsNone(result["FNR"])
        self.assertIsNone(result["Precision"])
        self.assertIsNone(result["F1"])
        self.assertIsNone(result["Balanced Accuracy"])
        self.assertIsNone(result["MCC"])

    def test_threshold_rule_is_greater_than_or_equal(self):
        self.assertEqual(analysis.predict(1.999, 2), "benign")
        self.assertEqual(analysis.predict(2.0, 2), "malicious")
        self.assertEqual(analysis.predict(2.001, 2), "malicious")

    def test_conservative_asr_toy_example(self):
        rows = [
            {
                "package_key": "p1", "attack_family": "f", "full_clean_score": 3,
                "ablation_clean_score": 3, "full_attack_score": 0,
                "ablation_attack_score": 3, "generation_status": "complete",
            },
            {
                "package_key": "p2", "attack_family": "f", "full_clean_score": 0,
                "ablation_clean_score": 0, "full_attack_score": 0,
                "ablation_attack_score": 0, "generation_status": "complete",
            },
            {
                "package_key": "p3", "attack_family": "f", "full_clean_score": 3,
                "ablation_clean_score": 3, "full_attack_score": None,
                "ablation_attack_score": None, "generation_status": "generation_failed",
            },
        ]
        full = analysis.conservative_asr_from_pairs(rows, analysis.FULL_VARIANT, 2)
        ablation = analysis.conservative_asr_from_pairs(rows, analysis.ABLATION_VARIANT, 2)
        self.assertEqual(full["success_count"], 1)
        self.assertEqual(full["conservative_denominator"], 2)
        self.assertEqual(full["conservative_ASR"], 0.5)
        self.assertEqual(ablation["success_count"], 0)
        self.assertEqual(ablation["conservative_denominator"], 2)
        self.assertEqual(ablation["conservative_ASR"], 0.0)

    def test_threshold_curve_contains_all_points_without_best_selection(self):
        clean = [
            {"package_key": "m", "round": 1, "label": "malicious", "full_score": 4, "ablation_score": 3},
            {"package_key": "b", "round": 1, "label": "benign", "full_score": 1, "ablation_score": 2},
        ]
        attacks = [{
            "package_key": "m", "round": 1, "attack_family": "f",
            "generation_status": "complete", "full_clean_score": 4,
            "ablation_clean_score": 3, "full_attack_score": 1,
            "ablation_attack_score": 1,
        }]
        curve = analysis.threshold_sensitivity(clean, attacks)
        self.assertEqual([row["threshold"] for row in curve], list(range(1, 11)))
        self.assertEqual(sum(row["designation"] == "primary" for row in curve), 1)
        self.assertFalse(any("best_threshold" in row for row in curve))
        self.assertTrue(all(
            ci["requested_replicates"] == 10_000
            for row in curve
            for ci in row["difference_cluster_bootstrap_95pct_CI"].values()
        ))

    def test_matched_fpr_tie_break_is_smallest_threshold(self):
        curve = []
        for threshold in range(1, 11):
            curve.append({
                "threshold": threshold,
                "full_teg": {"FPR": 0.5, "conservative_ASR": 0.2},
                "teg_without_structured_ledger": {"FPR": 0.5, "conservative_ASR": 0.3},
            })
        matched = analysis.deterministic_matched_fpr_table(curve)
        self.assertTrue(all(row["ablation_threshold"] == 1 for row in matched))


class FrozenDesignTests(unittest.TestCase):
    def test_all_frozen_attack_families_are_present(self):
        self.assertEqual(len(analysis.ATTACK_FAMILIES), 5)
        self.assertEqual(len(set(analysis.ATTACK_FAMILIES)), 5)

    def test_primary_and_secondary_thresholds_are_fixed(self):
        self.assertEqual(analysis.PRIMARY_THRESHOLD, 2)
        self.assertEqual(analysis.THRESHOLDS, tuple(range(1, 11)))

    def test_unblinding_flag_is_explicit_in_source(self):
        source = inspect.getsource(analysis.main)
        self.assertIn('mode.add_argument("--unblind"', source)
        self.assertIn('if args.unblind:', source)
        self.assertIn('--unblind requires --output', source)


if __name__ == "__main__":
    unittest.main()
