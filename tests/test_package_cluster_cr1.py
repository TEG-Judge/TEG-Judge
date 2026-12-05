from __future__ import annotations

import math
import unittest

from analysis import package_cluster_cr1 as analysis


class ClusterInferenceTests(unittest.TestCase):
    def test_student_t_two_sided_reference_values(self):
        self.assertEqual(analysis.two_sided_t_pvalue(0.0, 10), 1.0)
        self.assertTrue(math.isclose(analysis.two_sided_t_pvalue(1.0, 1), 0.5, abs_tol=1e-13))
        self.assertTrue(math.isclose(analysis.two_sided_t_pvalue(2.2281388519649385, 10), 0.05, abs_tol=2e-12))

    def test_percentile(self):
        low, high = analysis.percentile(list(range(1, 101)))
        self.assertLess(low, high)
        self.assertGreaterEqual(low, 1)
        self.assertLessEqual(high, 100)


if __name__ == "__main__":
    unittest.main()
