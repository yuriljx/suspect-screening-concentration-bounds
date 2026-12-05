"""Unit tests for sibling-grouped network compound residual sharing, schedule deconfounding,
Wilks single-batch bounds, and summed-concentration bias."""

from __future__ import annotations

import unittest
import numpy as np
import pandas as pd

from src.network_transfer_and_bounds import (
    _missed_fraction_at_budget,
    _prepare_norman_cohort,
    _presorted_cluster_bootstrap_missed,
    compute_pfas_equal_coverage_audit,
    compute_summed_concentration_bias,
    compute_wilks_and_split_conformal_table,
    conformal_upper_order_stat,
    run_counter_schedule_and_pfas_quota_audit,
    run_matched_patroon_pipeline_comparison,
    run_norman_voi_and_sharing_table,
    run_pfas_matrix_qc_audit,
    run_schedule_deconfounding_and_pfas_sharing,
)


class TestNetworkTransferAndBounds(unittest.TestCase):
    def test_presorted_bootstrap_matches_explicit_expansion_with_ties(self) -> None:
        rng = np.random.default_rng(123)
        scores = np.round(rng.uniform(-2.0, 2.0, size=120), 1)
        positives = rng.random(120) < 0.35
        comp_ids = rng.integers(0, 12, size=120)
        W = np.zeros((12, 25), dtype=float)
        draws = []
        for b in range(25):
            sampled = rng.integers(0, 12, size=12)
            draws.append(sampled)
            W[:, b] = np.bincount(sampled, minlength=12)
        budgets = rng.integers(15, 85, size=25)
        fast = _presorted_cluster_bootstrap_missed(scores, positives, comp_ids, 12, W, budgets)
        for b in range(25):
            ii = np.concatenate([np.where(comp_ids == c)[0] for c in draws[b]])
            exact = _missed_fraction_at_budget(scores[ii], positives[ii], int(budgets[b]))
            self.assertAlmostEqual(float(fast[b]), float(exact), places=13)
    def test_wilks_1941_exact_thresholds(self) -> None:
        df_w = compute_wilks_and_split_conformal_table(m_values=(5, 10, 21, 22, 29, 38, 45, 59))
        by_m = df_w.set_index("m_calibrants")
        self.assertEqual(int(by_m.loc[21, "wilks_90_90_smallest_k"]), -1)
        self.assertEqual(int(by_m.loc[22, "wilks_90_90_smallest_k"]), 22)
        self.assertGreaterEqual(float(by_m.loc[22, "max_rule_prob_batch_ge90_pct"]), 90.0)
        self.assertGreaterEqual(float(by_m.loc[45, "max_rule_prob_batch_ge95_pct"]), 90.0)
        self.assertEqual(int(by_m.loc[5, "split_conformal_rank_k"]), -1)
        self.assertTrue(np.isinf(conformal_upper_order_stat(np.arange(5, dtype=float), alpha=0.10)))

    def test_norman_hygiene_l39_dilution_and_l41_dedup(self) -> None:
        rows = []
        for w_id, mult in [("L23", 1.0), ("L39", 0.1), ("L30", 1.0), ("L41", 1.0), ("L1", 1.0)]:
            for idx in range(45):
                rows.append(
                    {
                        "Workflow_ID": w_id,
                        "Compound": f"C{idx:02d}",
                        "Sample": "S1a",
                        "eval_conc_M": 1e-6,
                        "RandFor-IE": 1e-6 * mult,
                        "MLR-IE": 1e-6 * mult * (1.1 if w_id == "L41" else 1.0),
                    }
                )
        df = pd.DataFrame(rows)
        clean_rf = _prepare_norman_cohort(df, "RandFor-IE", clean_hygiene=True)
        self.assertNotIn("L41", set(clean_rf["Workflow_ID"]))
        self.assertTrue(np.allclose(clean_rf.loc[clean_rf["Workflow_ID"] == "L39", "est"], 1e-6))
        clean_mlr = _prepare_norman_cohort(df, "MLR-IE", clean_hygiene=True)
        self.assertIn("L41", set(clean_mlr["Workflow_ID"]))

    def test_sibling_grouped_network_sharing_and_orthogonal_pfas_deconfounding(self) -> None:
        rng = np.random.default_rng(42)
        labs = ["L22", "L40", "W01", "W02", "W03", "W04", "W05", "W06"]
        comps = [f"C{j:02d}" for j in range(24)]
        samples = ["S1a", "S1b", "S2a", "S2b", "S3a", "S3b"]
        comp_bias = rng.normal(0.0, 0.70, size=len(comps))
        lab_bias = rng.normal(0.0, 0.28, size=len(labs))
        rows = []
        for li, w in enumerate(labs):
            for cj, c in enumerate(comps):
                base_c = 10.0 ** (-6.5 + 0.06 * cj)
                for s in samples:
                    true_c = base_c * (1.0 if s.endswith("a") else 0.1)
                    noise = rng.normal(0.0, 0.07)
                    est_c = true_c / (10.0 ** (comp_bias[cj] + lab_bias[li] + noise))
                    rows.append(
                        {
                            "Workflow_ID": w,
                            "Compound": c,
                            "Sample": s,
                            "eval_conc_M": true_c,
                            "RandFor-IE": est_c,
                            "MLR-IE": est_c * 0.9,
                            "Structural similarity": est_c * 1.1,
                            "Close eluting": est_c * 0.8,
                            "logP": float(cj) * 0.2,
                            "mw": 200.0 + 8.0 * cj,
                            "tpsa": 40.0 + 1.5 * cj,
                            "bpKa": 5.0,
                        }
                    )
        df_syn = pd.DataFrame(rows)
        s1, _ = run_norman_voi_and_sharing_table(df_syn, n_qc_draws=3, n_boot=200, seed=11, boot_seed=22)
        s2, _ = run_norman_voi_and_sharing_table(df_syn, n_qc_draws=3, n_boot=200, seed=11, boot_seed=22)
        pd.testing.assert_frame_equal(s1, s2)
        by_id = s1.set_index("scenario_id")
        self.assertLess(float(by_id.loc["shared_all_cross", "fold_factor_around_corrected"]), float(by_id.loc["no_info_fixed", "fold_factor_around_corrected"]))
        self.assertGreater(float(by_id.loc["shared_plus_10qc", "worst_workflow_coverage_pct"]), float(by_id.loc["shared_all_cross", "worst_workflow_coverage_pct"]))

        pfas_rows = []
        p_bias = rng.normal(0.0, 0.35, size=10)
        for m in ("Solvent", "DW", "Sludge"):
            for rep in (1, 2):
                for cj in range(10):
                    for lvl in (1.0, 5.0, 15.0, 40.0, 100.0):
                        ns = rng.normal(0.0, 0.04)
                        est_p = lvl / (10.0 ** (p_bias[cj] + ns))
                        pfas_rows.append(
                            {
                                "Matrix": m,
                                "Replicate": rep,
                                "Chemical": f"P{cj:02d}",
                                "True_ng_g": lvl,
                                "IEreg_Best_ng_g": est_p,
                                "BRFglob_Best_ng_g": est_p,
                                "BRFexp_Best_ng_g": est_p,
                            }
                        )
        df_pfas_syn = pd.DataFrame(pfas_rows)
        dec = run_schedule_deconfounding_and_pfas_sharing(
            df_syn, df_pfas_syn, n_boot=200, n_sched_perms=30, boot_per_perm=5, seed=7
        )
        p_sub = dec[dec["regime_id"] == "pfas_orthogonal_ladder"]
        self.assertTrue(np.allclose(p_sub["schedule_r2"], 0.0, atol=1e-12))
        self.assertTrue((p_sub["donor_conc_negctrl_fcr_pct"] > 20.0).all())
        n_perm_sub = dec[dec["regime_id"] == "norman_uncoupled_schedules"]
        self.assertTrue((n_perm_sub["schedule_r2"] > 0.05).all())
        cs_sub = dec[dec["regime_id"] == "norman_counter_scheduled_wetlab"]
        self.assertTrue(cs_sub["fold_factor_shared_90"].isna().all())
        self.assertTrue((cs_sub["schedule_r2"] > 0.50).all())

        q_scan = run_counter_schedule_and_pfas_quota_audit(df_syn, df_pfas_syn, n_syn_mix=20, seed=19)
        self.assertGreater(len(q_scan), 30)

    def test_strict_outer_matrix_isolation_zero_leakage(self) -> None:
        """Perturbing all donor workflows' S1 residuals must have exact 0.0 effect on W01's S1 bounds & coverage."""
        rng = np.random.default_rng(101)
        labs = ["W01", "W02", "W03", "W04", "W05", "W06", "W07", "W08"]
        comps = [f"C{j:02d}" for j in range(25)]
        samples = ["S1a", "S1b", "S2a", "S2b", "S3a", "S3b"]
        c_bias = rng.normal(0.0, 0.55, size=len(comps))
        l_bias = rng.normal(0.0, 0.25, size=len(labs))
        rows = []
        for li, w in enumerate(labs):
            for cj, c in enumerate(comps):
                base_c = 10.0 ** (-6.4 + 0.05 * cj)
                for s in samples:
                    tc = base_c * (1.0 if s.endswith("a") else 0.1)
                    ec = tc / (10.0 ** (c_bias[cj] + l_bias[li] + rng.normal(0.0, 0.08)))
                    rows.append(
                        {
                            "Workflow_ID": w,
                            "Compound": c,
                            "Sample": s,
                            "eval_conc_M": tc,
                            "RandFor-IE": ec,
                            "logP": 0.15 * cj,
                            "mw": 210.0 + 7.0 * cj,
                            "tpsa": 35.0 + cj,
                            "bpKa": 6.0,
                        }
                    )
        df_base = pd.DataFrame(rows)
        df_pert = df_base.copy()
        donor_s1 = (df_pert["Workflow_ID"] != "W01") & df_pert["Sample"].str.startswith("S1")
        df_pert.loc[donor_s1, "RandFor-IE"] *= 0.01

        keep_mask = (df_base["Workflow_ID"] != "W01") | df_base["Sample"].str.startswith("S1")
        df_b_w01_s1 = df_base[keep_mask].reset_index(drop=True)
        df_p_w01_s1 = df_pert[keep_mask].reset_index(drop=True)

        _, pl_b = run_norman_voi_and_sharing_table(
            df_b_w01_s1, estimator="RandFor-IE", strict_matrix_centering=True, n_qc_draws=4, n_boot=200, seed=5, boot_seed=9
        )
        _, pl_p = run_norman_voi_and_sharing_table(
            df_p_w01_s1, estimator="RandFor-IE", strict_matrix_centering=True, n_qc_draws=4, n_boot=200, seed=5, boot_seed=9
        )
        w01_b = pl_b[pl_b["Workflow_ID"] == "W01"].set_index("scenario_id")["workflow_coverage_pct"]
        w01_p = pl_p[pl_p["Workflow_ID"] == "W01"].set_index("scenario_id")["workflow_coverage_pct"]
        for sc in ("no_info_fixed", "shared_all_cross", "shared_plus_5qc", "shared_plus_10qc"):
            self.assertAlmostEqual(float(w01_b.loc[sc]), float(w01_p.loc[sc]), places=12)

        df_mm_b = df_base.copy()
        w01_s1 = (df_mm_b["Workflow_ID"] == "W01") & df_mm_b["Sample"].str.startswith("S1")
        w01_s23 = (df_mm_b["Workflow_ID"] == "W01") & (~df_mm_b["Sample"].str.startswith("S1"))
        s1_idx = df_mm_b.index[w01_s1]
        grid_shifts = np.linspace(-0.35, 0.35, len(s1_idx))
        df_mm_b.loc[s1_idx, "RandFor-IE"] = df_mm_b.loc[s1_idx, "RandFor-IE"].to_numpy(float) * (10.0 ** grid_shifts)
        df_mm_b.loc[w01_s23, "RandFor-IE"] *= 1000.0
        df_mm_p = df_mm_b.copy()
        df_mm_p.loc[(df_mm_p["Workflow_ID"] != "W01") & df_mm_p["Sample"].str.startswith("S1"), "RandFor-IE"] *= 0.01

        _, pl_mm_b = run_norman_voi_and_sharing_table(
            df_mm_b, estimator="RandFor-IE", strict_matrix_centering=True, n_qc_draws=6, n_boot=200, seed=5, boot_seed=9
        )
        _, pl_mm_p = run_norman_voi_and_sharing_table(
            df_mm_p, estimator="RandFor-IE", strict_matrix_centering=True, n_qc_draws=6, n_boot=200, seed=5, boot_seed=9
        )
        mm_b = pl_mm_b[pl_mm_b["Workflow_ID"] == "W01"].set_index("scenario_id")["workflow_coverage_pct"]
        mm_p = pl_mm_p[pl_mm_p["Workflow_ID"] == "W01"].set_index("scenario_id")["workflow_coverage_pct"]
        for sc in ("shared_plus_5qc", "shared_plus_10qc", "shared_plus_20qc", "shared_pos_10qc", "shared_plus_oracle"):
            self.assertAlmostEqual(float(mm_b.loc[sc]), float(mm_p.loc[sc]), places=12)

    def test_level2_90_90_perturbation_invariance_sibling_and_target_matrix(self) -> None:
        """Level-2 90/90 bounds on L1 (S1-only) must be invariant to sibling L38 perturbations and donor S1 perturbations."""
        rng = np.random.default_rng(303)
        labs = ["L1", "L38", "W02", "W03", "W04", "W05", "W06", "W07", "W08", "W09", "W10", "W11"]
        comps = [f"C{j:02d}" for j in range(22)]
        samples = ["S1a", "S1b", "S2a", "S2b", "S3a", "S3b"]
        c_bias = rng.normal(0.0, 0.50, size=len(comps))
        l_bias = rng.normal(0.0, 0.25, size=len(labs))
        rows = []
        for li_k, w in enumerate(labs):
            for cj, c in enumerate(comps):
                base_c = 10.0 ** (-6.3 + 0.05 * cj)
                for s in samples:
                    if w == "L1" and not s.startswith("S1"):
                        continue
                    tc = base_c * (1.0 if s.endswith("a") else 0.1)
                    ec = tc / (10.0 ** (c_bias[cj] + l_bias[li_k] + rng.normal(0.0, 0.06)))
                    rows.append(
                        {
                            "Workflow_ID": w,
                            "Compound": c,
                            "Sample": s,
                            "eval_conc_M": tc,
                            "RandFor-IE": ec,
                            "logP": 0.15 * cj,
                            "mw": 200.0 + 7.0 * cj,
                            "tpsa": 40.0 + cj,
                            "bpKa": 6.0,
                        }
                    )
        df0 = pd.DataFrame(rows)
        s0, pl0 = run_norman_voi_and_sharing_table(df0, strict_matrix_centering=True, n_qc_draws=3, n_boot=100, seed=7, boot_seed=11)

        df1 = df0.copy()
        df1.loc[df1["Workflow_ID"] == "L38", "RandFor-IE"] *= 0.001
        df1.loc[(~df1["Workflow_ID"].isin(["L1", "L38"])) & df1["Sample"].str.startswith("S1"), "RandFor-IE"] *= 0.001
        l1_0 = pl0[pl0["Workflow_ID"] == "L1"].set_index("scenario_id")
        _, pl1 = run_norman_voi_and_sharing_table(df1, strict_matrix_centering=True, n_qc_draws=3, n_boot=100, seed=7, boot_seed=11)
        l1_1 = pl1[pl1["Workflow_ID"] == "L1"].set_index("scenario_id")
        for sc in ("no_info_fixed", "shared_all_cross", "shared_plus_5qc", "shared_pos_5qc"):
            self.assertAlmostEqual(float(l1_0.loc[sc, "workflow_coverage_pct"]), float(l1_1.loc[sc, "workflow_coverage_pct"]), places=12)
            self.assertAlmostEqual(float(l1_0.loc[sc, "workflow_90_90_coverage_pct"]), float(l1_1.loc[sc, "workflow_90_90_coverage_pct"]), places=12)
            self.assertAlmostEqual(float(l1_0.loc[sc, "workflow_median_u9090_over_raw"]), float(l1_1.loc[sc, "workflow_median_u9090_over_raw"]), places=12)
        df2 = df0.copy()
        l1_mask = df2["Workflow_ID"] == "L1"
        alt_mult = np.where(np.arange(int(l1_mask.sum())) % 2 == 0, 100.0, 0.01)
        df2.loc[l1_mask, "RandFor-IE"] = df2.loc[l1_mask, "RandFor-IE"].to_numpy(float) * alt_mult
        _, pl2 = run_norman_voi_and_sharing_table(df2, strict_matrix_centering=True, n_qc_draws=3, n_boot=100, seed=7, boot_seed=11)
        l1_2 = pl2[pl2["Workflow_ID"] == "L1"].set_index("scenario_id")
        for sc in ("no_info_fixed", "shared_all_cross"):
            self.assertAlmostEqual(float(l1_0.loc[sc, "workflow_median_u9090_over_raw"]), float(l1_2.loc[sc, "workflow_median_u9090_over_raw"]), places=12)
        by0 = s0.set_index("scenario_id")
        self.assertLess(float(by0.loc["shared_all_cross", "bound_over_raw_90_90_lowo"]), float(by0.loc["no_info_fixed", "bound_over_raw_90_90_lowo"]))

    def test_workflow_90_90_assurance_and_pfas_matrix_qc(self) -> None:
        rng = np.random.default_rng(77)
        pfas_rows = []
        p_bias = rng.normal(0.0, 0.30, size=10)
        for m, sd_m in [("Solvent", 0.05), ("Drinking water", 0.18), ("Sewage sludge", 0.06)]:
            for rep in (1, 2):
                for cj in range(10):
                    for lvl in (2.0, 12.0, 60.0):
                        est_p = lvl / (10.0 ** (p_bias[cj] + rng.normal(0.0, sd_m)))
                        pfas_rows.append(
                            {
                                "Matrix": m,
                                "Replicate": rep,
                                "Chemical": f"PF{cj:02d}",
                                "True_ng_g": lvl,
                                "IEreg_Best_ng_g": est_p,
                                "BRFglob_Best_ng_g": est_p * 0.95,
                                "BRFexp_Best_ng_g": est_p * 1.05,
                            }
                        )
        df_p = pd.DataFrame(pfas_rows)
        mqc = run_pfas_matrix_qc_audit(df_p, qc_counts=(0, 3, 5), n_draws=20, seed=13)
        self.assertIn("oracle_loco_all_other", set(mqc["qc_mode"]))
        self.assertIn("studentized_qc_5", set(mqc["qc_mode"]))
        ie_dw_sd = float(mqc.loc[mqc["estimator"] == "Kruve IEreg", "dw_corr_res_sd_log10"].iloc[0])
        ie_sl_sd = float(mqc.loc[mqc["estimator"] == "Kruve IEreg", "sludge_corr_res_sd_log10"].iloc[0])
        self.assertGreater(ie_dw_sd, ie_sl_sd)
        ie_add5 = float(mqc.loc[(mqc["estimator"] == "Kruve IEreg") & (mqc["qc_mode"] == "qc_5"), "cov_DW_mean_pct"].iloc[0])
        ie_stu5 = float(mqc.loc[(mqc["estimator"] == "Kruve IEreg") & (mqc["qc_mode"] == "studentized_qc_5"), "cov_DW_mean_pct"].iloc[0])
        self.assertGreater(ie_stu5, ie_add5)

    def test_l39_dilution_scope_and_matched_patroon_intersection(self) -> None:
        """L39 x10 applies only to non-IS-normalized reported estimators, never to reported MLR-IE or patRoon."""
        rows = []
        for pipe in ("Reported", "Reprocessed"):
            for w in ("L39", "W02", "W03", "W04", "W05"):
                for j in range(10):
                    for s in ("S1a", "S1b", "S2a", "S2b", "S3a"):
                        rows.append(
                            {
                                "Workflow_ID": w,
                                "Compound": f"C{j:02d}",
                                "Sample": s,
                                "Result_set": pipe,
                                "eval_conc_M": 2.0e-6 if s.endswith("a") else 2.0e-7,
                                "RandFor-IE": 1.0e-6,
                                "MLR-IE": 1.0e-6,
                                "Structural similarity": 1.0e-6,
                                "Close eluting": 1.0e-6,
                            }
                        )
        df_all = pd.DataFrame(rows)
        df_rep = df_all[df_all["Result_set"] == "Reported"].reset_index(drop=True)
        df_pat = df_all[df_all["Result_set"] == "Reprocessed"].reset_index(drop=True)

        for est_scaled in ("RandFor-IE", "Structural similarity", "Close eluting"):
            c_s = _prepare_norman_cohort(df_rep, estimator=est_scaled, clean_hygiene=True)
            self.assertAlmostEqual(float(c_s.loc[c_s["Workflow_ID"] == "L39", "est"].iloc[0]), 1.0e-5, places=15)
        c_mlr = _prepare_norman_cohort(df_rep, estimator="MLR-IE", clean_hygiene=True)
        self.assertAlmostEqual(float(c_mlr.loc[c_mlr["Workflow_ID"] == "L39", "est"].iloc[0]), 1.0e-6, places=15)
        for est_p in ("RandFor-IE", "MLR-IE"):
            c_pat = _prepare_norman_cohort(df_pat, estimator=est_p, clean_hygiene=True)
            self.assertAlmostEqual(float(c_pat.loc[c_pat["Workflow_ID"] == "L39", "est"].iloc[0]), 1.0e-6, places=15)

        mp = run_matched_patroon_pipeline_comparison(df_rep, df_pat)
        self.assertEqual(len(mp), 8)

    def test_wilks_m22_strict_outer_matrix_isolation_and_recal_ucl(self) -> None:
        """Table 5 m=22 hybrid margin on S1-only target must be invariant to donor S1 perturbations, and D1 recalibrated UCL restores coverage."""
        rng = np.random.default_rng(909)
        labs = ["L1", "L38", "W02", "W03", "W04", "W05", "W06", "W07"]
        comps = [f"C{j:02d}" for j in range(38)]
        samples = ["S1a", "S1b", "S2a", "S2b", "S3a", "S3b"]
        c_bias = rng.normal(0.0, 0.55, size=len(comps))
        l_bias = rng.normal(0.0, 0.22, size=len(labs))
        rows = []
        for li_k, w in enumerate(labs):
            for cj, c in enumerate(comps):
                base_c = 10.0 ** (-6.4 + 0.04 * cj)
                for s in samples:
                    if w not in ("W02", "W03") and cj >= 34:
                        if s.endswith("b") and cj >= 34:
                            pass
                    tc = base_c * (1.0 if s.endswith("a") else 0.1)
                    ec = tc / (10.0 ** (c_bias[cj] + l_bias[li_k] + rng.normal(0.0, 0.05)))
                    rows.append(
                        {
                            "Workflow_ID": w,
                            "Compound": c,
                            "Sample": s,
                            "eval_conc_M": tc,
                            "RandFor-IE": ec,
                            "MLR-IE": ec * 0.9,
                            "Structural similarity": ec * 1.1,
                            "Close eluting": ec * 0.85,
                        }
                    )
        df_base = pd.DataFrame(rows)
        df_b1 = df_base[
            ~((df_base["Workflow_ID"] != "W02") & (df_base["Compound"].isin(["C34", "C35", "C36", "C37"])))
            & ~((df_base["Workflow_ID"] == "W02") & (~df_base["Sample"].str.startswith("S1")))
        ].reset_index(drop=True)
        df_p1 = df_b1.copy()
        df_p1.loc[(df_p1["Workflow_ID"] != "W02") & df_p1["Sample"].str.startswith("S1"), "RandFor-IE"] *= 0.001
        w_b = compute_wilks_and_split_conformal_table(m_values=(22,), df_norman=df_b1, seed=77).set_index("m_calibrants").loc[22]
        w_p = compute_wilks_and_split_conformal_table(m_values=(22,), df_norman=df_p1, seed=77).set_index("m_calibrants").loc[22]
        self.assertEqual(int(w_b["paired_m22_rf_n_workflows"]), 1)
        self.assertAlmostEqual(float(w_b["paired_m22_rf_shared_mult"]), float(w_p["paired_m22_rf_shared_mult"]), places=12)
        self.assertAlmostEqual(float(w_b["paired_m22_rf_rec_att_shared_pct"]), float(w_p["paired_m22_rf_rec_att_shared_pct"]), places=12)
        p_rows = []
        chem_spread = np.linspace(0.05, 0.55, 18)
        for m in ("Solvent", "DW", "Sludge"):
            for rep in (1, 2):
                for cj in range(18):
                    for lvl in (2.0, 20.0, 80.0):
                        err_p = rng.normal(0.15, chem_spread[cj])
                        est_p = lvl / (10.0 ** err_p)
                        p_rows.append(
                            {
                                "Matrix": m,
                                "Replicate": rep,
                                "Chemical": f"PF{cj:02d}",
                                "True_ng_g": lvl,
                                "IEreg_Best_ng_g": est_p,
                                "IEreg_Upper_ng_g": est_p * 3.0,
                                "BRFglob_Best_ng_g": est_p,
                                "BRFglob_Upper_ng_g": est_p * 3.0,
                                "BRFexp_Best_ng_g": est_p,
                                "BRFexp_Upper_ng_g": est_p * (10.0 ** (1.6 * chem_spread[cj])),
                            }
                        )
        df_pf = pd.DataFrame(p_rows)
        eq_df = compute_pfas_equal_coverage_audit(df_pf, seed=11, boot_seed=3, n_boot=100)
        brf_975 = eq_df[(eq_df["estimator"] == "BRFexpert") & (eq_df["nominal_level_pct"] == 97.5)].iloc[0]
        self.assertGreater(float(brf_975["recal_pub_ucl_cov_pct"]), float(brf_975["published_ucl_cov_pct"]))
        self.assertLess(float(brf_975["recal_vs_point_dood_rel_diff_pct"]), 0.0)

        sb_df = compute_summed_concentration_bias(df_base, df_pf, seed=3)
        self.assertIn("full_panel_sum_median_est_over_true", sb_df.columns)


if __name__ == "__main__":
    unittest.main()
