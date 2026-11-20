"""Regression checks for matched archive-response calibration and anchor projection."""

import unittest

import numpy as np
import pandas as pd

from src.conformal_risk import LocationScaleAnchorCP, conformal_quantile


class TestResponseCalibration(unittest.TestCase):
    def test_unadjusted_comparator_uses_exact_source_draws(self):
        rng = np.random.default_rng(4)
        source = pd.DataFrame({
            "study": np.repeat(["a", "b"], [140, 16]),
            "compound": np.r_[np.repeat(np.arange(35), 4), np.arange(16)],
            "pred": np.arange(156) / 20,
            "observed": np.r_[rng.normal(7, .2, 140), rng.normal(35, 2, 16)],
        })
        cp = LocationScaleAnchorCP(n_mc_draws=4, seed=71)
        cp.calibrate_from_source_labs(source, "study", "observed", "pred", [3], "compound")
        draws = np.random.default_rng(71)
        pooled = []
        for _, group in source.groupby("study"):
            ids = sorted(group.compound.unique())
            for _ in range(4):
                selected = draws.choice(ids, size=3, replace=False)
                remaining = group[~group.compound.isin(selected)]
                pick = draws.permutation(len(remaining))[:25]
                pooled.extend((remaining.observed - remaining.pred).abs().to_numpy()[pick])
        actual = cp.predict_matched(np.array([0.]), 3)
        self.assertEqual(actual.upper[0], conformal_quantile(pooled, .10))
        self.assertNotEqual(actual.upper[0], cp.predict_naive(np.array([0.])).upper[0])

    def test_affine_handles_a_variable_or_constant_molecular_predictor(self):
        p = np.array([-1., 0., 2., 4.])
        y = 3.5 - .8 * p
        intercept, slope = LocationScaleAnchorCP.affine_parameters(y, p)
        self.assertAlmostEqual(intercept, 3.5)
        self.assertAlmostEqual(slope, -.8)
        intercept, slope = LocationScaleAnchorCP.affine_parameters(y, np.ones(len(y)))
        self.assertAlmostEqual(intercept, y.mean())
        self.assertEqual(slope, 0.)
