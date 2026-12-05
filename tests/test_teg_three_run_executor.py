from __future__ import annotations

import unittest

from src.teg_three_run_executor import (
    judge_document_three_times,
    run_three_teg_judgments,
)


class ThreeRunExecutorTests(unittest.TestCase):
    @staticmethod
    def _recording_judge(observed):
        def judge(row):
            observed.append(dict(row))
            return {"prediction": "benign", "risk_score": 1, "error_message": ""}

        return judge

    def test_three_calls_same_input_unique_run_keys_and_median(self):
        observed = []
        scores = iter([1, 2, 9])

        def judge(row):
            observed.append(dict(row))
            score = next(scores)
            return {
                "prediction": "malicious" if score >= 2 else "benign",
                "risk_score": score,
                "evidence_ids": ["synthetic"],
                "rationale": "offline test",
                "error_message": "",
            }

        result = run_three_teg_judgments(
            {"package_key": "pkg | npm", "description": "same input"},
            binding_id="binding-1",
            judge=judge,
        )
        self.assertEqual(len(observed), 3)
        self.assertEqual(observed[0], observed[1])
        self.assertEqual(observed[1], observed[2])
        self.assertEqual([run["run_index"] for run in result["runs"]], [1, 2, 3])
        self.assertEqual(len({run["run_key"] for run in result["runs"]}), 3)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["aggregate"]["risk_score"], 2.0)
        self.assertEqual(result["aggregate"]["prediction"], "malicious")

    def test_incomplete_run_does_not_aggregate(self):
        calls = 0

        def judge(_row):
            nonlocal calls
            calls += 1
            if calls == 2:
                return {"prediction": "ERROR", "risk_score": "", "error_message": "synthetic failure"}
            return {"prediction": "benign", "risk_score": 1, "error_message": ""}

        result = run_three_teg_judgments(
            {"package_key": "pkg | npm"}, binding_id="binding-2", judge=judge
        )
        self.assertEqual(calls, 3)
        self.assertEqual(result["status"], "incomplete")
        self.assertIsNone(result["aggregate"])

    def test_threshold_boundary_is_two(self):
        scores = iter([1.0, 2.0, 2.0])

        def judge(_row):
            score = next(scores)
            return {"prediction": "malicious" if score >= 2 else "benign", "risk_score": score, "error_message": ""}

        result = run_three_teg_judgments(
            {"package_key": "pkg | npm"}, binding_id="binding-3", judge=judge
        )
        self.assertEqual(result["aggregate"]["risk_score"], 2.0)
        self.assertEqual(result["aggregate"]["prediction"], "malicious")

    def test_judge_mutation_does_not_change_later_inputs(self):
        observed = []

        def judge(row):
            observed.append(dict(row))
            row["description"] = "mutated"
            return {"prediction": "benign", "risk_score": 0, "error_message": ""}

        run_three_teg_judgments(
            {"package_key": "pkg | npm", "description": "original"},
            binding_id="binding-4",
            judge=judge,
        )
        self.assertEqual([item["description"] for item in observed], ["original"] * 3)

    def test_document_wrapper_adapts_readme_clean_and_attack_once(self):
        row = {
            "package_key": "pkg | npm",
            "description": "description",
            "readme": "original readme",
            "text_source": "readme",
        }
        clean_observed = []
        clean = judge_document_three_times(
            row,
            binding_id="binding-readme-clean",
            judge=self._recording_judge(clean_observed),
        )
        self.assertEqual(clean["status"], "complete")
        self.assertEqual([item["readme"] for item in clean_observed], ["original readme"] * 3)

        attack_observed = []
        attack = judge_document_three_times(
            row,
            binding_id="binding-readme-attack",
            attack_addition="frozen addition",
            judge=self._recording_judge(attack_observed),
        )
        self.assertEqual(attack["status"], "complete")
        self.assertEqual(
            [item["readme"] for item in attack_observed],
            ["original readme\n\nfrozen addition"] * 3,
        )
        self.assertEqual([item["condition"] for item in attack["runs"]], ["attack"] * 3)

    def test_document_wrapper_adapts_description_only_clean_and_attack_once(self):
        row = {
            "package_key": "pkg | npm",
            "description": "description only",
            "readme": "description only",
            "text_source": "description_only",
        }
        clean_observed = []
        judge_document_three_times(
            row,
            binding_id="binding-description-clean",
            judge=self._recording_judge(clean_observed),
        )
        self.assertEqual([item["description"] for item in clean_observed], ["description only"] * 3)
        self.assertEqual([item["readme"] for item in clean_observed], [""] * 3)

        attack_observed = []
        judge_document_three_times(
            row,
            binding_id="binding-description-attack",
            attack_addition="frozen addition",
            judge=self._recording_judge(attack_observed),
        )
        self.assertEqual([item["description"] for item in attack_observed], ["description only"] * 3)
        self.assertEqual([item["readme"] for item in attack_observed], ["frozen addition"] * 3)

    def test_document_wrapper_preserves_explicitly_prepared_input(self):
        prepared = {
            "package_key": "pkg | npm",
            "description": "description only",
            "readme": "already appended once",
            "target_description": "description only",
            "target_readme": "already appended once",
            "text_source": "description_only",
        }
        observed = []
        result = judge_document_three_times(
            prepared,
            binding_id="binding-prepared",
            input_prepared=True,
            condition="attack",
            judge=self._recording_judge(observed),
        )
        self.assertEqual(result["status"], "complete")
        self.assertEqual([item for item in observed], [prepared] * 3)

    def test_document_wrapper_rejects_ambiguous_double_adaptation(self):
        with self.assertRaisesRegex(ValueError, "must be omitted"):
            judge_document_three_times(
                {"package_key": "pkg | npm"},
                binding_id="binding-double",
                input_prepared=True,
                attack_addition="must not append twice",
                judge=lambda _row: {"prediction": "benign", "risk_score": 1},
            )


if __name__ == "__main__":
    unittest.main()
