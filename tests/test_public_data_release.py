from __future__ import annotations

import json
import unittest
from pathlib import Path

import pandas as pd

from analysis import recompute_public_results as public_analysis


ROOT = Path(__file__).resolve().parents[1]


class PublicDataReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = pd.read_csv(ROOT / "data/dataset_manifest.csv", keep_default_na=False)
        cls.attacks = pd.read_csv(ROOT / "data/attack_manifest.csv", keep_default_na=False)
        cls.runs = pd.read_csv(ROOT / "results/formal_run_results.csv", keep_default_na=False)
        cls.judgements = pd.read_csv(ROOT / "results/formal_judgement_results.csv", keep_default_na=False)
        cls.ablation = pd.read_csv(ROOT / "results/ablation_results.csv", keep_default_na=False)

    def test_dataset_counts_and_labels(self):
        self.assertEqual(len(self.dataset), 2209)
        self.assertEqual(self.dataset.benignity_label_refined.value_counts().to_dict(), {"benign": 1984, "malicious": 225})
        self.assertEqual(self.dataset.registry.value_counts().to_dict(), {"npm": 2098, "pypi": 111})

    def test_dataset_identity_and_source_mapping(self):
        self.assertFalse(self.dataset.sample_id.duplicated().any())
        self.assertFalse(self.dataset.package_cluster_id.duplicated().any())
        self.assertTrue(self.dataset.source_match_count.ge(1).all())
        self.assertEqual(int(self.dataset.source_match_count.eq(1).sum()), 2130)

    def test_dataset_contains_no_document_text_or_direct_package_names(self):
        forbidden={"description","readme","package_name","legit_package_name","relabel_reason"}
        self.assertFalse(forbidden & set(self.dataset.columns))

    def test_attack_counts_and_families(self):
        self.assertEqual(len(self.attacks),1125)
        self.assertEqual(self.attacks.generation_status.value_counts().to_dict(),{"complete":747,"generation_failed":378})
        self.assertTrue(self.attacks.groupby("attack_type").size().eq(225).all())
        self.assertFalse(self.attacks.attack_task_id.duplicated().any())

    def test_attack_manifest_contains_no_attack_text(self):
        forbidden={"generated_addition_text","attacked_readme","error_message","provider_request_id"}
        self.assertFalse(forbidden & set(self.attacks.columns))

    def test_formal_slots_and_missingness(self):
        self.assertEqual(len(self.runs),59120)
        self.assertEqual(int(self.runs.task_status.eq("prediction_complete").sum()),59073)
        self.assertFalse(self.runs.result_task_id.duplicated().any())

    def test_formal_judgement_counts(self):
        self.assertEqual(len(self.judgements),29560)
        self.assertEqual(len(self.judgements[(self.judgements.system=="TEG")&(self.judgements.condition=="clean")]),11045)
        incomplete=self.judgements[self.judgements.aggregation_status=="incomplete"]
        self.assertTrue(incomplete.median_score.eq("").all())

    def test_ablation_evidence_scope(self):
        self.assertEqual(len(self.ablation),29560)
        self.assertEqual(set(self.ablation.variant),{"full_teg","teg_without_structured_ledger"})

    def test_public_recomputation_matches_frozen_reference(self):
        result=public_analysis.run(ROOT)
        self.assertEqual(result["formal_reference_mismatches"],[])
        self.assertAlmostEqual(result["cr1"]["conservative"]["difference_baseline_minus_teg"],0.07676417030433069)
        self.assertEqual(result["ablation_primary"]["clean_paired_N"],10922)

    def test_ablation_bootstrap_matches_reference(self):
        result=json.loads((ROOT/"results/public_recomputed_statistics.json").read_text())
        reference=json.loads((ROOT/"results/ablation_analysis_reference.json").read_text())["structured_ledger_ablation_unblinded.json"]["content"]["primary_overall_pooled_matched"]["cluster_bootstrap_95pct_CI"]
        self.assertEqual(result["ablation_bootstrap"],reference)

if __name__ == "__main__":
    unittest.main()
