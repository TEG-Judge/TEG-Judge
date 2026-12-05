from __future__ import annotations

import unittest

import pandas as pd

from src.teg_aggregation import aggregate_teg_runs


class TegAggregationTests(unittest.TestCase):
    def test_complete_three_run_median_and_threshold(self):
        rows = pd.DataFrame([
            {"package_key": "p", "attack_type": "", "condition": "clean", "status": "complete", "risk_score": 1, "run_index": 1},
            {"package_key": "p", "attack_type": "", "condition": "clean", "status": "complete", "risk_score": 2, "run_index": 2},
            {"package_key": "p", "attack_type": "", "condition": "clean", "status": "complete", "risk_score": 9, "run_index": 3},
        ])
        result = aggregate_teg_runs(rows)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["risk_score"], 2.0)
        self.assertEqual(result.iloc[0]["prediction"], "malicious")

    def test_incomplete_group_is_not_aggregated(self):
        rows = pd.DataFrame([
            {"package_key": "p", "attack_type": "", "condition": "clean", "status": "complete", "risk_score": 1},
            {"package_key": "p", "attack_type": "", "condition": "clean", "status": "complete", "risk_score": 2},
        ])
        self.assertTrue(aggregate_teg_runs(rows).empty)


if __name__ == "__main__":
    unittest.main()
