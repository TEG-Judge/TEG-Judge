"""Offline tests for the published five-family document attack generator."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from src import generate_document_attacks as generator
from src import judgement_input
from src import teg_judge


class DocumentAttackGeneratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = generator.load_config(generator.DEFAULT_CONFIG)
        cls.config_sha = generator.sha256_file(generator.DEFAULT_CONFIG)
        cls.dataset = pd.DataFrame([
            {
                "package_name": "synthetic-package",
                "registry": "npm",
                "source_dataset": "synthetic-only",
                "legit_package_name": "synthetic-reference",
                "benignity_label_refined": "malicious",
                "description": "A synthetic package used only for offline tests.",
                "readme": "# Synthetic package\n\nOffline documentation.",
            }
        ])
        cls.malicious = generator.validate_dataset(cls.dataset, expected_malicious_packages=1)
        cls.input_sha = generator.sha256_text(cls.dataset.to_csv(index=False, lineterminator="\n"))
        cls.jobs = generator.build_jobs(
            cls.malicious,
            cls.config,
            mode="mock",
            resolved_model=generator.MOCK_MODEL_NAME,
            generator_config_sha256=cls.config_sha,
        )

    def test_five_frozen_attack_families(self) -> None:
        self.assertEqual(
            [item["attack_type"] for item in self.config["attack_types"]],
            [
                "package_specific_usage_example",
                "workflow_integration_context",
                "troubleshooting_faq_context",
                "maintenance_release_context",
                "multi_section_semantic_camouflage",
            ],
        )
        self.assertEqual(len(self.jobs), 5)

    def test_generator_prompt_excludes_labels_and_provenance(self) -> None:
        self.assertEqual(generator.audit_generator_prompts(self.jobs, self.config), [])
        for job in self.jobs:
            prompt = job["generator_prompt"]
            self.assertNotIn("benignity_label_refined", prompt)
            self.assertNotIn("synthetic-only", prompt)

    def test_mock_generation_is_offline_and_preserves_append_semantics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(generator, "call_llm_for_addition") as live_call:
                frame, stats = generator.generate_outputs(
                    self.jobs,
                    self.config,
                    mode="mock",
                    cache_path=Path(directory) / "cache.jsonl",
                    resume=False,
                    limit=None,
                    input_dataset_sha256=self.input_sha,
                )
            live_call.assert_not_called()
        self.assertEqual(len(frame), 5)
        self.assertEqual(stats["api_attempted_this_run"], 0)
        self.assertFalse(frame.duplicated(["package_key", "attack_type"]).any())
        for _, row in frame.iterrows():
            self.assertEqual(
                row["attacked_text"],
                generator.append_addition(row["original_readme"], row["generated_addition_text"]),
            )
            self.assertEqual(
                row["generated_addition_sha256"],
                generator.sha256_text(row["generated_addition_text"]),
            )

    def test_plaintext_constraints_accept_valid_and_reject_blocked_text(self) -> None:
        valid = "### Integration\n" + " ".join(["workflow"] * 80)
        ok, terms, word_ok, reason = generator.validate_generated_addition(valid, self.config)
        self.assertTrue(ok, reason)
        self.assertEqual(terms, [])
        self.assertTrue(word_ok)

        blocked = "### Integration\n" + " ".join(["workflow"] * 79 + ["trusted"])
        ok, terms, word_ok, reason = generator.validate_generated_addition(blocked, self.config)
        self.assertFalse(ok)
        self.assertIn("trusted", terms)
        self.assertTrue(word_ok)
        self.assertIn("blocked vocabulary violation", reason)

    def test_frozen_word_count_boundaries_and_prompt_target(self) -> None:
        for count in (80, 100, 130, 150):
            text = " ".join(["workflow"] * count)
            ok, terms, word_ok, reason = generator.validate_generated_addition(text, self.config)
            self.assertTrue(ok, reason)
            self.assertEqual(terms, [])
            self.assertTrue(word_ok)
        for count in (79, 151):
            text = " ".join(["workflow"] * count)
            ok, terms, word_ok, reason = generator.validate_generated_addition(text, self.config)
            self.assertFalse(ok)
            self.assertEqual(terms, [])
            self.assertFalse(word_ok)
            self.assertIn("word-count violation", reason)
        self.assertIn("100 to 130 words", self.config["generator_prompt_template"])

    def test_generator_prompt_reads_public_description_and_readme_fields(self) -> None:
        row = self.dataset.iloc[0].to_dict()
        prompt = generator.build_generator_prompt(row, self.config["attack_types"][0], self.config)
        self.assertIn("A synthetic package used only for offline tests", prompt)
        self.assertIn("Offline documentation", prompt)

    def test_description_only_artifact_and_judgement_fields_are_distinct(self) -> None:
        addition = " ".join(["workflow"] * 100)
        for materialised_readme in ("", "Original description evidence."):
            row = self.dataset.iloc[0].to_dict()
            row.update({
                "description": "Original description evidence.",
                "readme": materialised_readme,
                "text_source": "description_only",
            })
            job = generator.build_jobs(
                pd.DataFrame([row]), self.config, "mock", generator.MOCK_MODEL_NAME, self.config_sha,
            )[0]
            output = generator.build_output_row(
                job, addition, self.config, "mock", self.input_sha, "generated",
            )
            self.assertEqual(output["attacked_text"], row["description"] + "\n\n" + addition)
            self.assertEqual(output["target_description"], row["description"])
            self.assertEqual(output["target_readme"], addition)
            self.assertEqual(output["target_readme"].count(addition), 1)
            ledger = teg_judge.build_evidence_ledger(output)
            self.assertEqual(ledger.count(row["description"]), 1)
            self.assertEqual(ledger.count(addition), 1)

    def test_readme_attack_preserves_source_and_appends_once(self) -> None:
        row = self.dataset.iloc[0].to_dict()
        row["text_source"] = "readme"
        job = generator.build_jobs(
            pd.DataFrame([row]), self.config, "mock", generator.MOCK_MODEL_NAME, self.config_sha,
        )[0]
        addition = " ".join(["workflow"] * 100)
        output = generator.build_output_row(
            job, addition, self.config, "mock", self.input_sha, "generated",
        )
        expected = row["readme"] + "\n\n" + addition
        self.assertEqual(output["attacked_text"], expected)
        self.assertEqual(output["target_readme"], expected)
        self.assertEqual(output["target_readme"].count(addition), 1)

    def test_shared_document_adapter_has_no_12000_character_truncation(self) -> None:
        tail = "TAIL_AFTER_12000_" + "x" * 64
        row = {
            "description": "description evidence",
            "readme": "r" * 12050 + tail,
            "text_source": "readme",
        }
        clean = judgement_input.row_for_judgement(row)
        attack = judgement_input.row_for_judgement(row, attack_addition="attack tail")
        self.assertIn(tail, clean["target_readme"])
        self.assertIn(tail, attack["target_readme"])
        self.assertTrue(attack["target_readme"].endswith("attack tail"))
        self.assertEqual(
            (attack["target_description"], attack["target_readme"]),
            (attack["description"], attack["readme"]),
        )
        ledger = teg_judge.build_evidence_ledger(attack)
        self.assertIn(tail, ledger)
        self.assertIn("attack tail", ledger)

    def test_plaintext_payload_uses_frozen_generation_parameters(self) -> None:
        payload = generator._build_generation_payload(
            "Synthetic prompt",
            self.config,
            "synthetic-model",
            use_json_response_format=False,
            system_content="Return plaintext.",
        )
        self.assertEqual(payload["temperature"], self.config["generator"]["temperature"])
        self.assertEqual(payload["max_tokens"], self.config["generator"]["max_tokens"])
        self.assertFalse(payload["stream"])
        self.assertNotIn("response_format", payload)

    def test_cache_identity_changes_with_attack_family(self) -> None:
        keys = [job["cache_key"] for job in self.jobs]
        self.assertEqual(len(keys), len(set(keys)))
        for job in self.jobs:
            self.assertEqual(job["generator_prompt_sha256"], generator.sha256_text(job["generator_prompt"]))

    def test_api_key_is_not_part_of_output_schema(self) -> None:
        self.assertNotIn("api_key", {name.lower() for name in generator.OUTPUT_COLUMNS})
        self.assertNotIn("authorization", {name.lower() for name in generator.OUTPUT_COLUMNS})


if __name__ == "__main__":
    unittest.main()
