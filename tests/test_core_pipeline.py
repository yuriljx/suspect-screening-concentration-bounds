"""Tests for data curation, conformal quantiles, predictor eligibility, and candidate ranking."""

from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ["LOKY_MAX_CPU_COUNT"] = "4"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from src.blindspot_model import summarize_ranking_panels, top_k_recall_per_sample
from src.conformal_risk import (
    BifactorCrossFitCQR,
    LocationScaleAnchorCP,
    assert_observable_qnta_features,
    conformal_quantile,
)
from src.data_curation import build_master_eligibility_grid, compile_motifs, compute_molecular_table, sha256_of_file, verify_raw_files


class TestCorePipeline(unittest.TestCase):
    def test_raw_verification_rejects_changed_input_without_updating_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            source = directory / "input.csv"
            manifest = directory / "manifest.csv"
            source.write_bytes(b"123")
            pd.DataFrame([dict(filename=source.name, size_bytes=3, sha256=sha256_of_file(source))]).to_csv(manifest, index=False)
            frozen = manifest.read_bytes()
            verify_raw_files(manifest, directory, {source.name})
            source.write_bytes(b"321")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                verify_raw_files(manifest, directory, {source.name})
            self.assertEqual(frozen, manifest.read_bytes())

    def test_smarts_detect_distinct_chemical_sites(self) -> None:
        cases = {
            "phenol_or_enol": {"Oc1ccccc1": 1, "C=C(O)C": 1, "CCO": 0, "O=C(O)C": 0},
            "carbonyl_ester_ether": {"CC(=O)C": 1, "CC(=O)OC": 1, "COC": 1, "CCO": 0},
            "triazine_or_azole": {"c1ncncn1": 1, "c1ncc[nH]1": 1, "c1n[nH]nn1": 1, "n1ccccc1": 0},
        }
        for name, molecules in cases.items():
            values = compute_molecular_table(list(molecules)).set_index("raw_smiles")[f"fg_{name}"]
            for smiles, n_sites in molecules.items():
                with self.subTest(motif=name, smiles=smiles):
                    self.assertEqual(values.loc[smiles], n_sites)
        with self.assertRaisesRegex(ValueError, "broken"):
            compile_motifs({"broken": ("[",)})

    def test_fragment_selection_retains_input_formal_charge(self) -> None:
        d = compute_molecular_table(["CCN", "CC[NH3+].[Cl-]", "C[N+](C)(C)C.[Cl-]"]).set_index("raw_smiles")
        self.assertEqual(d.loc["CCN", "formal_charge"], 0)
        self.assertEqual(d.loc["CC[NH3+].[Cl-]", "formal_charge"], 1)
        self.assertEqual(d.loc["C[N+](C)(C)C.[Cl-]", "formal_charge"], 1)

    def test_summary_preserves_literal_ranking_budgets(self) -> None:
        panel = dict(n_candidates=7, partition=0, fold=0, method="window", n_runs_total=2,
                     n_runs_with_unreported=1, ap=0.4, roc_auc=0.5)
        rows = []
        for split, ks in (("watchlist", (3, 5, 10)), ("unseen", (2, 3, 5))):
            row = dict(split=split, **panel)
            for k in ks:
                row[f"recall_at_{k}"] = k / 10
                row[f"precision_at_{k}"] = 1 / k
            rows.append(row)
        s = summarize_ranking_panels(pd.DataFrame(rows)).set_index("split")
        self.assertAlmostEqual(s.loc["unseen", "precision_at_5_all_runs"], 0.2)
        self.assertAlmostEqual(s.loc["unseen", "recall_at_2"], 0.2)
        self.assertTrue(pd.isna(s.loc["unseen", "recall_at_10"]))
        self.assertTrue(pd.isna(s.loc["watchlist", "recall_at_2"]))

    def test_salt_stripping_and_ik14_identity(self) -> None:
        df = compute_molecular_table(["CCN=C1N=C(Cl)NC(=NC(C)C)N1", "CCN=C1N=C(Cl)NC(=NC(C)C)N1.Cl"], n_fp_bits=32)
        self.assertEqual(len(df), 2)
        self.assertEqual(df.loc[0, "ik14"], df.loc[1, "ik14"])
        self.assertEqual(df.loc[0, "murcko_scaffold"], df.loc[1, "murcko_scaffold"])
        self.assertGreater(df.loc[0, "mw"], 200.0)

    def test_conformal_quantile_exact_order_statistic_boundaries(self) -> None:
        scores_20 = np.arange(1.0, 21.0)
        self.assertEqual(conformal_quantile(scores_20, alpha=0.10), 19.0)

        scores_8 = np.arange(1.0, 9.0)
        self.assertTrue(math.isinf(conformal_quantile(scores_8, alpha=0.10)))

        with self.assertRaises(ValueError):
            conformal_quantile(np.array([]), alpha=0.10)

    def test_forbidden_oracle_features_rejected(self) -> None:
        assert_observable_qnta_features(["log_rf", "is_tap", "is_surface", "logP", "mz"])
        for bad_col in ["is_low_conc", "spiked_M", "design_conc_M", "eval_conc_M", "target_underest"]:
            with self.assertRaises(ValueError):
                assert_observable_qnta_features(["log_rf", bad_col])

    def test_eligibility_grid_distinguishes_untested_emptyrun_and_missing_cell(self) -> None:
        q_df = pd.DataFrame(
            [
                {"Laboratory": "L1", "Sample": "S1a", "Compound": "C1", "Quantification approach": "RandFor-IE", "pred_M": 1e-7},
                {"Laboratory": "L1", "Sample": "S1a", "Compound": "C2", "Quantification approach": "Close eluting", "pred_M": 2e-7},
            ]
        )
        grid = build_master_eligibility_grid(
            all_candidate_workflows=["L1", "L2", "L3"],
            all_samples=["S1a"],
            stable_suspects=["C1", "C2", "C3"],
            confirmed_active_runs={("L1", "S1a"), ("L2", "S1a")},
            quant_rows_df=q_df,
            design_conc_map={("S1a", "C1"): 1e-7, ("S1a", "C2"): 1e-7, ("S1a", "C3"): 1e-7},
            eval_conc_map={("S1a", "C1"): 1.1e-7, ("S1a", "C2"): 1.1e-7, ("S1a", "C3"): 1.1e-7},
        ).set_index(["Workflow_ID", "Compound"])

        self.assertEqual(grid.loc[("L1", "C1"), "cell_status"], "ELIGIBLE_REPORTED_RF")
        self.assertEqual(grid.loc[("L1", "C2"), "cell_status"], "ELIGIBLE_REPORTED_ABSTAINED_NO_RF")
        self.assertEqual(grid.loc[("L1", "C3"), "cell_status"], "ELIGIBLE_UNREPORTED")
        self.assertEqual(grid.loc[("L2", "C1"), "cell_status"], "ACTIVE_RUN_ZERO_REPORTED")
        self.assertEqual(grid.loc[("L3", "C1"), "cell_status"], "WORKFLOW_OR_RUN_INELIGIBLE")
        self.assertTrue(np.isnan(grid.loc[("L3", "C1"), "unreported"]))

    def test_duplicate_quant_rows_rejected(self) -> None:
        q_dup = pd.DataFrame(
            [
                {"Laboratory": "L1", "Sample": "S1a", "Compound": "C1", "Quantification approach": "RandFor-IE", "pred_M": 1e-7},
                {"Laboratory": "L1", "Sample": "S1a", "Compound": "C1", "Quantification approach": "RandFor-IE", "pred_M": 5e-7},
            ]
        )
        with self.assertRaises(ValueError):
            build_master_eligibility_grid(["L1"], ["S1a"], ["C1"], {("L1", "S1a")}, q_dup, {}, {})

    def test_zero_unreported_runs_counted_in_precision_not_recall(self) -> None:
        df = pd.DataFrame(
            {
                "Workflow_ID": ["L1"] * 4 + ["L2"] * 4,
                "Sample": ["S1a"] * 8,
                "unreported": [1, 1, 0, 0, 0, 0, 0, 0],
                "score": [0.9, 0.8, 0.2, 0.1, 0.9, 0.8, 0.2, 0.1],
            }
        )
        m = top_k_recall_per_sample(df, "score", missed_col="unreported", group_cols=("Workflow_ID", "Sample"), ks=(2,))
        self.assertAlmostEqual(m["recall_at_2"], 1.0)
        self.assertAlmostEqual(m["precision_at_2"], 0.5)
        self.assertAlmostEqual(m["zero_unreported_run_frac"], 0.5)

    def test_compound_grouped_location_scale_anchor_cp(self) -> None:
        rng = np.random.default_rng(2026)
        rows = []
        for lab_i in range(12):
            loc = rng.normal(0.0, 1.5)
            sc = rng.uniform(0.6, 2.2)
            for c_i in range(30):
                y_pred = rng.uniform(0.0, 4.0)
                y_true = y_pred + loc + rng.normal(0.0, sc)
                rows.append({"lab": f"src_{lab_i}", "ik14": f"IK_{c_i:03d}", "y_true": y_true, "y_pred": y_pred})
        cal_df = pd.DataFrame(rows)
        cp = LocationScaleAnchorCP(alpha=0.10, prior_df=5.0, n_mc_draws=10, seed=42)
        cp.calibrate_from_source_labs(cal_df, "lab", "y_true", "y_pred", [0, 10], compound_col="ik14")

        p_t = rng.uniform(0.0, 4.0, size=500)
        y_t = p_t + 3.0 + rng.normal(0.0, 2.5, size=500)
        naive_res = cp.predict_naive(p_t[10:])
        naive_cov = float(np.mean((y_t[10:] >= naive_res.lower) & (y_t[10:] <= naive_res.upper)))

        lsa_res = cp.predict_location_scale(p_t[10:], y_t[:10], p_t[:10])
        lsa_cov = float(np.mean((y_t[10:] >= lsa_res.lower) & (y_t[10:] <= lsa_res.upper)))
        self.assertLess(naive_cov, 0.70)
        self.assertGreater(lsa_cov, 0.82)

    def test_bifactor_cqr_rejects_oracle_by_default(self) -> None:
        df = pd.DataFrame(
            {
                "Laboratory": ["L1"] * 20 + ["L2"] * 20,
                "Compound": [f"C{i%10}" for i in range(40)],
                "murcko_scaffold": [f"S{i%8}" for i in range(40)],
                "log_rf": np.linspace(-8, -5, 40),
                "is_low_conc": [0.0, 1.0] * 20,
                "y": np.zeros(40),
            }
        )
        mod = BifactorCrossFitCQR(alpha=0.10)
        with self.assertRaises(ValueError):
            mod.fit(df.iloc[:20], df.iloc[20:], ["log_rf", "is_low_conc"], "y")

    def test_deterministic_group_folding_invariant_to_row_and_label_order(self) -> None:
        g1 = pd.DataFrame(
            {
                "number": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                "group_key": ["z_scaf", "z_scaf", "a_scaf", "b_scaf", "c_scaf", "d_scaf", "e_scaf", "f_scaf", "g_scaf", "h_scaf"],
            }
        )
        g2 = pd.DataFrame(
            {
                "number": [10, 9, 8, 7, 6, 5, 4, 3, 2, 1],
                "group_key": ["H_ALT", "G_ALT", "F_ALT", "E_ALT", "D_ALT", "C_ALT", "B_ALT", "A_ALT", "A_BENZ", "A_BENZ"],
            }
        )

        def _fold_map(df_in: pd.DataFrame) -> dict[int, int]:
            st = df_in.groupby("group_key", as_index=False).agg(cnt=("number", "count"), min_num=("number", "min"))
            st = st.sort_values(by=["cnt", "min_num"], ascending=[False, True], kind="mergesort")
            loads = [0] * 5
            g2f: dict[str, int] = {}
            for _, r in st.iterrows():
                bf = min(range(5), key=lambda f: (loads[f], f))
                loads[bf] += int(r["cnt"])
                g2f[str(r["group_key"])] = bf
            return {int(n): g2f[str(k)] for n, k in zip(df_in["number"], df_in["group_key"])}

        self.assertEqual(_fold_map(g1), _fold_map(g2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
