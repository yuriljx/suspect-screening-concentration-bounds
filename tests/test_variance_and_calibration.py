"""Unit tests for variance decomposition, attenuation shrinkage, and Beta calibrant sample-size laws."""

from __future__ import annotations

import unittest
import numpy as np
import pandas as pd

from src.variance_and_calibration import (
    attenuation_shrinkage_metrics,
    exact_beta_calibrant_law,
    orthogonal_two_way_variance_decomposition,
    workload_matched_multiplier_contrast,
)


class TestVarianceAndCalibration(unittest.TestCase):
    def test_balanced_orthogonal_decomposition_sums_to_100(self) -> None:
        rng = np.random.default_rng(12345)
        rows = []
        wf_eff = {"W1": -0.4, "W2": 0.0, "W3": 0.4}
        comp_eff = {"C1": -0.6, "C2": -0.2, "C3": 0.2, "C4": 0.6}
        for w, ew in wf_eff.items():
            for c, ec in comp_eff.items():
                inter = 0.5 if (w == "W1" and c == "C4") or (w == "W3" and c == "C1") else -0.1
                for rep, conc in [(1, 1e-7), (2, 1e-6)]:
                    noise = float(rng.normal(0.0, 0.05))
                    rows.append({"wf": w, "comp": c, "conc": conc, "err": ew + ec + inter + noise})
        df = pd.DataFrame(rows)
        res = orthogonal_two_way_variance_decomposition(df, "err", "wf", "comp", "conc", n_boot=50, seed=1)
        total_pct = res["additive_pct"] + res["interaction_pct"] + res["within_pct"]
        self.assertAlmostEqual(total_pct, 100.0, places=5)
        df_scaled = df.assign(conc=df["conc"] * 250_000.0)
        res_scaled = orthogonal_two_way_variance_decomposition(df_scaled, "err", "wf", "comp", "conc", n_boot=0)
        self.assertAlmostEqual(res["marginal_conc_r2_pct"], res_scaled["marginal_conc_r2_pct"], places=9)

    def test_errors_in_variables_attenuation_identity(self) -> None:
        rng = np.random.default_rng(2026)
        y_true = rng.normal(-6.5, 0.6, size=20_000)
        delta = rng.normal(0.0, 0.8, size=20_000)
        y_pred = y_true + delta
        m = attenuation_shrinkage_metrics(y_true, y_pred)
        expected_gamma = (0.6 ** 2) / (0.6 ** 2 + 0.8 ** 2)
        self.assertAlmostEqual(m["empirical_gamma"], expected_gamma, delta=0.015)
        self.assertAlmostEqual(m["empirical_gamma"], m["theoretical_indep_gamma"], delta=0.015)

    def test_exact_beta_calibrant_law_wilks_formula(self) -> None:
        tbl = exact_beta_calibrant_law(target_cov=0.90, conf_levels=(0.90, 0.95), max_order_offset=2)
        m_max_90 = int(tbl[(tbl["order_offset_from_max"] == 0) & (tbl["batch_confidence_level"] == 0.90)]["min_calibrants_m"].iloc[0])
        m_max_95 = int(tbl[(tbl["order_offset_from_max"] == 0) & (tbl["batch_confidence_level"] == 0.95)]["min_calibrants_m"].iloc[0])
        m_int1_90 = int(tbl[(tbl["order_offset_from_max"] == 1) & (tbl["batch_confidence_level"] == 0.90)]["min_calibrants_m"].iloc[0])
        self.assertEqual(m_max_90, 22)
        self.assertEqual(m_max_95, 29)
        self.assertEqual(m_int1_90, 38)

    def test_workload_matched_multiplier_identity_on_proportional_bound(self) -> None:
        rng = np.random.default_rng(99)
        c_pt = 10.0 ** rng.uniform(-7.5, -5.2, size=400)
        c_ref = c_pt * (10.0 ** rng.normal(0.0, 0.5, size=400))
        df = pd.DataFrame({
            "Workflow_ID": [f"L{i % 10}" for i in range(400)],
            "murcko_scaffold": [f"S{i % 8}" for i in range(400)],
            "pt": c_pt,
            "ref": c_ref,
            "prop_bound": 7.5 * c_pt,
        })
        res = workload_matched_multiplier_contrast(df, "prop_bound", "pt", "ref", threshold_M=1.2e-6, n_boot=100)
        self.assertAlmostEqual(res["fcr_diff_cand_minus_mult_pp"], 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
