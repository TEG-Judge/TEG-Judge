from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from analysis import analyze_formal_test_r1_r5_final as analysis


class FormalPackageKeyTests(unittest.TestCase):
    def test_dataset_key_uses_frozen_lowercase_semantics(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "dataset.csv"
            pd.DataFrame([
                {
                    "package_name": "MixedCase-Package",
                    "registry": "NPM",
                    "source_dataset": "ConfuDB",
                    "legit_package_name": "Legitimate-Package",
                    "benignity_label_refined": "malicious",
                },
                {
                    "package_name": "Other",
                    "registry": "PyPI",
                    "source_dataset": "Benign",
                    "legit_package_name": "Other",
                    "benignity_label_refined": "benign",
                },
            ]).to_csv(dataset, index=False)
            with mock.patch.object(analysis, "DATASET", dataset):
                frame = analysis.dataset_frame()
        self.assertEqual(
            frame.iloc[0]["package_key"],
            "mixedcase-package | npm | confudb | legitimate-package",
        )


if __name__ == "__main__":
    unittest.main()
