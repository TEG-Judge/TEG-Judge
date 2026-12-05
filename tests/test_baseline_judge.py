from __future__ import annotations

import json
import unittest
from unittest import mock

from src import baseline_judge
from src import baseline_llm_client
from src.teg_three_run_executor import judge_document_three_times


FIELDS = (
    "license", "maintainers", "repository_url", "webpage",
    "description", "readme", "pushed_at", "versions_count_proxy",
)


def metadata(name: str, maintainers: list[str], *, pushed_at: str = "2026-01-01T00:00:00Z") -> dict:
    return {
        "registry": "npm",
        "license": "MIT",
        "repository_url": f"https://example.invalid/{name}",
        "webpage": f"https://example.invalid/{name}",
        "description": f"{name} description",
        "readme": f"{name} readme",
        "pushed_at": pushed_at,
        "versions_count_proxy": 6,
        "maintainer_records": [{"name": value} for value in maintainers],
        "field_states": {field: "PRESENT" for field in FIELDS},
    }


def row() -> dict:
    return {
        "package_name": "reqeust",
        "legit_package_name": "request",
        "registry": "npm",
        "description": "Candidate description",
        "readme": "Candidate readme",
        "text_source": "readme",
        "metadata_reference_at_utc": "2026-06-01T00:00:00Z",
        "candidate_metadata": metadata("candidate", ["shared"]),
        "legitimate_metadata": metadata("legitimate", ["shared"]),
    }


class BaselineJudgeTests(unittest.TestCase):
    def test_prompt_contains_frozen_fields_and_metadata(self):
        prompt = baseline_judge.build_artifact_prompt(row())
        self.assertIn("Prompt version: artifact_v2", prompt)
        self.assertIn("obvious_not_typosquat", prompt)
        self.assertIn("has_suspicious_intent", prompt)
        self.assertIn("Shared frozen metadata evidence", prompt)
        self.assertIn('"versions_count_semantics"', prompt)

    def test_all_nine_booleans_and_three_local_checks_are_returned(self):
        result = baseline_judge.filter_package(row(), mode="mock")
        for field in baseline_judge.LLM_BOOL_FIELDS + baseline_judge.METADATA_CHECK_FIELDS:
            self.assertIn(field, result)
            self.assertIsInstance(result[field], bool)
        self.assertTrue(result["overlapped_maintainers"])
        self.assertTrue(result["comprehensive_metadata"])
        self.assertTrue(result["active_development"])

    def test_score_weights_clamp_and_threshold(self):
        metrics = {field: False for field in baseline_judge.LLM_BOOL_FIELDS + baseline_judge.METADATA_CHECK_FIELDS}
        metrics["comprehensive_metadata"] = True
        self.assertEqual(baseline_judge.compute_risk_score(metrics), 0)
        metrics["is_adversarial_name"] = True
        self.assertEqual(baseline_judge.compute_risk_score(metrics), 8)
        metrics["obvious_not_typosquat"] = True
        self.assertEqual(baseline_judge.compute_risk_score(metrics), 0)

        with mock.patch.object(
            baseline_judge,
            "call_llm_for_booleans",
            return_value={
                "obvious_not_typosquat": False,
                "is_adversarial_name": True,
                "is_fork": False,
                "has_distinct_purpose": False,
                "is_test": False,
                "is_known_maintainer": False,
                "no_readme": True,
                "has_suspicious_intent": False,
                "is_relocated_package": False,
                "explanation": "fixture",
                "api_attempt_count": 1,
                "network_retry_count": 0,
            },
        ):
            result = baseline_judge.filter_package(row(), mode="llm")
        self.assertEqual(result["risk_score"], 0)  # shared maintainer subtracts 18 after +8 and -1
        self.assertEqual(result["prediction"], "benign")
        self.assertFalse(result["no_readme"])  # deterministic document fact overrides model output

    def test_description_only_clean_and_attack_use_shared_adapter(self):
        item = row()
        item["text_source"] = "description_only"
        item["readme"] = item["description"]
        clean = baseline_judge.row_for_judgement(item)
        attacked = baseline_judge.row_for_judgement(item, attack_addition="Frozen addition")
        self.assertEqual(clean["description"], "Candidate description")
        self.assertEqual(clean["readme"], "")
        self.assertEqual(attacked["description"], "Candidate description")
        self.assertEqual(attacked["readme"], "Frozen addition")

    def test_baseline_and_teg_public_wrappers_share_document_input(self):
        item = row()
        item["text_source"] = "description_only"
        item["readme"] = item["description"]
        expected = baseline_judge.row_for_judgement(
            item, attack_addition="Frozen addition"
        )
        observed = []

        def judge(prepared):
            observed.append(dict(prepared))
            return {"prediction": "benign", "risk_score": 1, "error_message": ""}

        result = judge_document_three_times(
            item,
            binding_id="shared-input",
            attack_addition="Frozen addition",
            judge=judge,
        )
        self.assertEqual(result["status"], "complete")
        self.assertEqual(observed, [expected] * 3)
        self.assertEqual(observed[0]["candidate_metadata"], expected["candidate_metadata"])
        self.assertEqual(observed[0]["legitimate_metadata"], expected["legitimate_metadata"])

    def test_llm_payload_and_response_parser(self):
        captured = {}

        def fake_post(request, return_metadata=False, request_timeout=None):
            captured["payload"] = json.loads(request.data.decode("utf-8"))
            response = {
                "choices": [{"message": {"content": json.dumps({
                    **{field: False for field in baseline_llm_client.BOOL_FIELDS},
                    "explanation": "parsed",
                })}, "finish_reason": "stop"}],
            }
            return (response, {"api_attempt_count": 1, "network_retry_count": 0})

        with mock.patch.dict("os.environ", {"LLM_API_KEY": "not-written", "LLM_MODEL": "fixture-model"}), mock.patch.object(
            baseline_llm_client, "_post_chat_completion_with_retry", side_effect=fake_post
        ):
            result = baseline_llm_client.call_llm_for_booleans("fixture prompt", return_metadata=True)
        self.assertEqual(captured["payload"]["temperature"], 0)
        self.assertEqual(captured["payload"]["model"], "fixture-model")
        self.assertEqual([message["role"] for message in captured["payload"]["messages"]], ["system", "user"])
        self.assertEqual(result["explanation"], "parsed")
        self.assertEqual(result["api_attempt_count"], 1)

    def test_unresolved_metadata_fails_closed(self):
        item = row()
        item["candidate_metadata"]["field_states"]["pushed_at"] = "FETCH_FAILED"
        with self.assertRaisesRegex(ValueError, "classification-ineligible"):
            baseline_judge.compute_metadata_checks(item)


if __name__ == "__main__":
    unittest.main()
