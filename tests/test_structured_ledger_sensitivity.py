"""Synthetic-only tests for the post-unblinding sensitivity implementation."""

from __future__ import annotations

import inspect
import unittest

from analysis import structured_ledger_sensitivity as analysis


def unit(
    *,
    package: str = "pkg-a",
    round_number: int = 1,
    family: str = "package_specific_usage_example",
    full_clean: float | None = 3,
    ablation_clean: float | None = 3,
    full_attack: float | None = 1,
    ablation_attack: float | None = 1,
    status: str = "complete",
):
    return {
        "round": round_number,
        "package_key": package,
        "attack_family": family,
        "generation_status": status,
        "full_clean_score": full_clean,
        "ablation_clean_score": ablation_clean,
        "full_attack_score": full_attack,
        "ablation_attack_score": ablation_attack,
    }


def score_row(
    *,
    package: str = "pkg-a",
    round_number: int = 1,
    condition: str = "clean",
    family: str = "",
    label: str = "benign",
    full: float = 3,
    ablation: float = 1,
):
    row = {
        "round": round_number,
        "package_key": package,
        "condition": condition,
        "attack_family": family,
        "full_score": full,
        "ablation_score": ablation,
    }
    if condition == "clean":
        row["label"] = label
    return row


class FixedDenominatorTests(unittest.TestCase):
    def test_common_eligibility_requires_both_clean_predictions_malicious(self):
        self.assertEqual(analysis.eligibility_category(unit()), "common_clean_eligible")
        self.assertEqual(
            analysis.eligibility_category(unit(ablation_clean=1)),
            "full_teg_only_eligible",
        )

    def test_full_only_eligible_unit_is_excluded(self):
        row = unit(ablation_clean=1)
        self.assertEqual(analysis.common_eligible_units([row]), [])

    def test_ablation_only_eligible_unit_is_excluded(self):
        row = unit(full_clean=1)
        self.assertEqual(
            analysis.eligibility_category(row), "without_ledger_only_eligible"
        )
        self.assertEqual(analysis.common_eligible_units([row]), [])

    def test_one_sided_invalid_attacked_observation_is_excluded_symmetrically(self):
        row = unit(ablation_attack=None)
        self.assertEqual(
            analysis.eligibility_category(row), "unavailable_or_incomplete"
        )
        self.assertEqual(analysis.common_eligible_units([row]), [])

    def test_common_denominator_is_identical_for_both_variants(self):
        result = analysis.fixed_denominator_asr(
            [unit(package="a"), unit(package="b", full_attack=4, ablation_attack=4)]
        )
        self.assertEqual(result["common_denominator"], 2)
        self.assertLessEqual(result["full_teg"]["success_count"], 2)
        self.assertLessEqual(
            result["teg_without_structured_ledger"]["success_count"], 2
        )

    def test_attack_success_is_attacked_benign_prediction(self):
        result = analysis.fixed_denominator_asr(
            [unit(package="a", full_attack=1, ablation_attack=2)]
        )
        self.assertEqual(result["full_teg"]["success_count"], 1)
        self.assertEqual(
            result["teg_without_structured_ledger"]["success_count"], 0
        )

    def test_paired_difference_sign_is_without_ledger_minus_full(self):
        result = analysis.fixed_denominator_asr(
            [
                unit(package="a", full_attack=1, ablation_attack=3),
                unit(package="b", full_attack=3, ablation_attack=1),
                unit(package="c", full_attack=3, ablation_attack=1),
            ]
        )
        self.assertAlmostEqual(
            result["difference_without_ledger_minus_full"], 1 / 3
        )

    def test_transition_table_is_exhaustive(self):
        rows = [
            unit(package="a", full_attack=3, ablation_attack=3),
            unit(package="b", full_attack=1, ablation_attack=3),
            unit(package="c", full_attack=3, ablation_attack=1),
            unit(package="d", full_attack=1, ablation_attack=1),
        ]
        table = analysis.attack_success_transition_table(rows)
        self.assertEqual(set(table.values()), {1})
        self.assertEqual(sum(table.values()), 4)

    def test_decomposition_retains_all_frozen_categories(self):
        rows = [
            unit(package="a"),
            unit(package="b", ablation_clean=1),
            unit(package="c", full_clean=1),
            unit(package="d", full_clean=1, ablation_clean=1),
            unit(package="e", full_attack=None),
        ]
        result = analysis.eligibility_decomposition(rows)
        self.assertEqual(result["overall"], {key: 1 for key in analysis.ELIGIBILITY_CATEGORIES})


class BootstrapTests(unittest.TestCase):
    def test_package_bootstrap_preserves_both_variant_fields(self):
        rows = [unit(package="a"), unit(package="a", round_number=2)]

        def statistic(sample):
            self.assertTrue(
                all("full_attack_score" in row and "ablation_attack_score" in row for row in sample)
            )
            return 0.0

        result = analysis.cluster_bootstrap(rows, statistic, replicates=5)
        self.assertEqual(result["valid_replicates"], 5)

    def test_package_bootstrap_preserves_repeated_rounds_and_families(self):
        rows = [
            unit(package="a", round_number=1, family=analysis.primary.ATTACK_FAMILIES[0]),
            unit(package="a", round_number=2, family=analysis.primary.ATTACK_FAMILIES[1]),
        ]

        def statistic(sample):
            self.assertEqual({row["round"] for row in sample}, {1, 2})
            self.assertEqual(len({row["attack_family"] for row in sample}), 2)
            return 0.0

        result = analysis.cluster_bootstrap(rows, statistic, replicates=4)
        self.assertEqual(result["undefined_replicates"], 0)

    def test_fixed_rng_is_reproducible(self):
        rows = [unit(package=str(index), full_attack=index % 4) for index in range(8)]
        first = analysis.cluster_bootstrap(rows, analysis.fixed_asr_difference, replicates=40)
        second = analysis.cluster_bootstrap(rows, analysis.fixed_asr_difference, replicates=40)
        self.assertEqual(first, second)

    def test_zero_denominator_replicate_is_undefined(self):
        result = analysis.cluster_bootstrap(
            [unit(package="a")], lambda sample: None, replicates=7
        )
        self.assertEqual(result["valid_replicates"], 0)
        self.assertEqual(result["undefined_replicates"], 7)
        self.assertIsNone(result["low"])
        self.assertIsNone(result["high"])


class ScoreShiftTests(unittest.TestCase):
    def test_delta_sign_is_full_minus_without_ledger(self):
        self.assertEqual(analysis.delta_score(score_row(full=5, ablation=2)), 3)

    def test_positive_delta_means_full_score_is_higher(self):
        row = score_row(full=4, ablation=1)
        self.assertGreater(analysis.delta_score(row), 0)
        self.assertGreater(row["full_score"], row["ablation_score"])

    def test_builder_uses_aggregated_median_not_individual_runs(self):
        full = [{
            "round": 1, "package_key": "pkg-a", "condition": "clean",
            "attack_family": "", "aggregation_status": "complete", "median_score": 6,
            "individual_run_scores": [0, 0, 10],
        }]
        ablation = [{
            "round": 1, "package_key": "pkg-a", "condition": "clean",
            "attack_family": "", "aggregation_status": "complete", "median_score": 2,
            "individual_run_scores": [10, 10, 0],
        }]
        rows = analysis.build_score_pairs(full, ablation, {"pkg-a": "benign"})
        self.assertEqual(rows[0]["full_score"], 6)
        self.assertEqual(rows[0]["ablation_score"], 2)

    def test_clean_and_attack_strata_are_separate(self):
        rows = [
            score_row(package="a", condition="clean"),
            score_row(
                package="a",
                condition="attack",
                family=analysis.primary.ATTACK_FAMILIES[0],
            ),
        ]
        strata = {
            row["stratum"]: row
            for row in analysis.score_strata(rows, replicates=3)
        }
        self.assertEqual(strata["clean"]["N"], 1)
        self.assertEqual(strata["attack"]["N"], 1)

    def test_clean_label_strata_are_correct(self):
        rows = [
            score_row(package="a", label="benign"),
            score_row(package="b", label="malicious"),
        ]
        strata = {
            row["stratum"]: row
            for row in analysis.score_strata(rows, replicates=3)
        }
        self.assertEqual(strata["clean_benign_label"]["N"], 1)
        self.assertEqual(strata["clean_malicious_label"]["N"], 1)

    def test_all_five_attack_families_are_retained(self):
        rows = [
            score_row(package=str(index), condition="attack", family=family)
            for index, family in enumerate(analysis.primary.ATTACK_FAMILIES)
        ]
        strata = {
            row["stratum"]: row
            for row in analysis.score_strata(rows, replicates=3)
        }
        for family in analysis.primary.ATTACK_FAMILIES:
            self.assertEqual(strata[f"attack_family:{family}"]["N"], 1)

    def test_crossing_categories_are_mutually_exclusive_and_exhaustive(self):
        rows = [
            score_row(package="a", full=3, ablation=3),
            score_row(package="b", full=3, ablation=1),
            score_row(package="c", full=1, ablation=3),
            score_row(package="d", full=1, ablation=1),
        ]
        table = analysis.threshold_crossing_tables(rows)[0]
        self.assertEqual(table["N"], 4)
        self.assertEqual(
            sum(value for key, value in table.items() if key not in {"stratum", "N"}),
            4,
        )
        self.assertTrue(
            all(value == 1 for key, value in table.items() if key not in {"stratum", "N"})
        )

    def test_integer_score_frequencies_cover_zero_through_ten(self):
        rows = [score_row(package=str(score), full=score, ablation=10 - score) for score in range(11)]
        frequencies = analysis.score_distributions(rows)["clean"]
        self.assertEqual(set(frequencies["full_teg_score_frequency"]), {str(i) for i in range(11)})
        self.assertEqual(sum(frequencies["full_teg_score_frequency"].values()), 11)

    def test_summary_proportions_partition_one(self):
        summary = analysis.score_shift_summary(
            [score_row(package="a", full=3, ablation=1), score_row(package="b", full=1, ablation=1), score_row(package="c", full=0, ablation=1)]
        )
        total = (
            summary["proportion_positive"]
            + summary["proportion_zero"]
            + summary["proportion_negative"]
        )
        self.assertAlmostEqual(total, 1.0)


class FrozenDesignTests(unittest.TestCase):
    def test_no_automatic_threshold_selection(self):
        source = inspect.getsource(analysis)
        self.assertNotIn("best_threshold", source)
        self.assertEqual(analysis.PRIMARY_THRESHOLD, 2)

    def test_explicit_run_sensitivity_gate_exists(self):
        source = inspect.getsource(analysis.main)
        self.assertIn("--run-sensitivity", source)
        self.assertIn("--audit-only", source)

    def test_primary_analysis_identity_is_frozen(self):
        self.assertEqual(
            analysis.PRIMARY_OUTPUT_SHA256,
            "84263fc04cdb6a1fa56fcefa3a0815d0415b72b59dc8129aff8d209a19b7300f",
        )


if __name__ == "__main__":
    unittest.main()
