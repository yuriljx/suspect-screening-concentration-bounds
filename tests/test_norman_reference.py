"""Tests for paired reference concentrations and held-out example predictions."""

import unittest

import numpy as np
import pandas as pd

from src.norman_reference import cluster_percentiles, encode_inputs, pinball_log90, summarize_reference


class NormanReferenceTest(unittest.TestCase):
    def test_assessment_reference_changes_tail_membership(self):
        rows = pd.DataFrame({
            "Workflow_ID": ["A"] * 4, "Compound": ["x", "x", "y", "y"],
            "Sample": ["S1a", "S1b"] * 2, "murcko_scaffold": ["s1","s1","s2","s2"],
            "eval_conc_M": np.array([2., .3, 1.2, .4])*1e-6,
            "design_conc_M": np.array([.9, .3, 1.2, .4])*1e-6,
            "cqr8_S8c": np.array([1., .4, 1.2, 2.])*1e-6,
        })
        published = summarize_reference(rows, "S8c", "S8c", "cqr8")
        alternative = summarize_reference(rows, "S8c", "S2a", "cqr8")
        self.assertEqual(published["n_tail"], 2)
        self.assertEqual(published["n_tail_cleared"], 1)
        self.assertEqual(published["tail_false_clearance"], .5)
        self.assertEqual(alternative["n_tail"], 1)
        self.assertEqual(alternative["tail_false_clearance"], 0)
        self.assertEqual(published["n_dilution_pairs"], 2)

    def test_pinball_sign_and_cluster_weights(self):
        np.testing.assert_allclose(pinball_log90(np.array([10.,1.,1.]),np.array([1.,10.,1.])), [.9,.1,0.])
        rows = pd.DataFrame({"Workflow_ID": ["A","A","B","B"],"murcko_scaffold":["s","t","s","t"]})
        report = cluster_percentiles(rows,{"constant":np.full(4,.25)},seed=10,n_boot=50)
        self.assertEqual(set(report.cluster_axes), {"workflow","workflow+scaffold"})
        np.testing.assert_allclose(report[["point","p025","p975"]],.25)

    def test_example_uses_only_observable_features(self):
        rows = pd.DataFrame({"RandFor-IE":[1e-7], "matrix":["tap"], "logP":[1.1],
                             "bpKa":[np.nan], "apKa":[np.nan], "mz":[100.], "tpsa":[20.]})
        encoded = encode_inputs(rows)
        np.testing.assert_allclose(encoded[["log_rf","is_tap","is_surface","bpKa_phys","apKa_phys"]],[[-7.,1.,0.,-4.,16.]])
        with self.assertRaises(ValueError):
            encode_inputs(rows.assign(matrix="blood"))
        with self.assertRaises(ValueError):
            encode_inputs(rows.assign(**{"RandFor-IE":0.}))


if __name__ == "__main__":
    unittest.main()
