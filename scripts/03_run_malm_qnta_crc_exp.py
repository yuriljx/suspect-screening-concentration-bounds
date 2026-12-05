"""Evaluate upper concentration bounds, dilution response, and threshold decisions across water workflows and scaffolds."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import argparse
import os
import sys
from pathlib import Path

os.environ["LOKY_MAX_CPU_COUNT"] = "4"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from src.conformal_risk import (
    BifactorCrossFitCQR,
    assert_observable_qnta_features,
    conformal_quantile,
)
from src.norman_reference import blocks_for_workflow, eligible_workflows, prediction_example, run_reference_analysis
from src.partition_decisions import partition_statistics, refresh_decision_rows


def prepare_observable_qnta_df(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str], dict]:
    total_reported_rows = int(len(df))
    rf = pd.to_numeric(df["RandFor-IE"], errors="coerce")
    ref = pd.to_numeric(df["eval_conc_M"], errors="coerce")
    valid_rf = np.isfinite(rf) & rf.gt(0)
    valid_mask = valid_rf & np.isfinite(ref) & ref.gt(0)
    n_abstained_no_rf = int((~valid_rf).sum())

    d = df[valid_mask].copy().reset_index(drop=True)
    d["Workflow_ID"] = d["Laboratory"].astype(str)

    for m_col, short in [
        ("RandFor-IE", "rf"),
        ("MLR-IE", "mlr"),
        ("Structural similarity", "ss"),
        ("Close eluting", "ce"),
    ]:
        vals = pd.to_numeric(d[m_col], errors="coerce")
        positive = np.isfinite(vals) & vals.gt(0)
        d[f"has_{short}"] = positive.astype(float)
        d[f"log_{short}"] = np.log10(vals.where(positive))

    d["n_avail_est"] = d["has_rf"] + d["has_mlr"] + d["has_ss"] + d["has_ce"]
    d["log_true"] = np.log10(d["eval_conc_M"].astype(float))
    d["target_underest"] = d["log_true"] - d["log_rf"]

    d["disagree_ce_rf"] = (d["log_ce"] - d["log_rf"]).fillna(0.0)
    d["disagree_ss_rf"] = (d["log_ss"] - d["log_rf"]).fillna(0.0)
    d["disagree_mlr_rf"] = (d["log_mlr"] - d["log_rf"]).fillna(0.0)

    est_mat = d[["log_rf", "log_mlr", "log_ss", "log_ce"]].to_numpy(dtype=float)
    row_means = np.nanmean(est_mat, axis=1, keepdims=True)
    d["estimator_std"] = np.sqrt(np.nanmean((est_mat - row_means) ** 2, axis=1))

    d["bpKa_phys"] = pd.to_numeric(d["bpKa"], errors="coerce").fillna(-4.0)
    d["apKa_phys"] = pd.to_numeric(d["apKa"], errors="coerce").fillna(16.0)

    obs_single_cols = ["log_rf", "is_tap", "is_surface", "logP", "bpKa_phys", "apKa_phys", "mz", "tpsa"]
    obs_multi_cols = obs_single_cols + [
        "has_mlr",
        "has_ss",
        "has_ce",
        "n_avail_est",
        "disagree_mlr_rf",
        "disagree_ss_rf",
        "disagree_ce_rf",
        "estimator_std",
    ]
    assert_observable_qnta_features(obs_single_cols)
    assert_observable_qnta_features(obs_multi_cols)

    wf_counts = d["Workflow_ID"].value_counts()
    elig_wfs = sorted([w for w, c in wf_counts.items() if c >= 40])
    sparse_wfs = {w: int(c) for w, c in wf_counts.items() if c < 40}
    d_elig = d[d["Workflow_ID"].isin(elig_wfs)]

    meta = {
        "total_reported_any_rows": total_reported_rows,
        "reportable_RandFor_IE_rows": int(len(d_elig)),
        "abstained_missing_RandFor_IE_rows": n_abstained_no_rf,
        "abstention_rate_pct": round(n_abstained_no_rf / max(total_reported_rows, 1) * 100.0, 2),
        "eligible_workflows_ge40": len(elig_wfs),
        "excluded_sparse_workflows_lt40": sparse_wfs,
        "evaluable_compounds_with_rf": int(d_elig["Compound"].nunique()),
        "evaluable_scaffold_labels_with_rf": int(d_elig["murcko_scaffold"].nunique()),
        "evaluable_compound_sample_ref_cells": int(len(d_elig[["Compound", "Sample"]].drop_duplicates())),
    }
    return d, obs_single_cols, obs_multi_cols, meta


def evaluate_double_ood_qnta(
    d: pd.DataFrame,
    obs_single_cols: list[str],
    obs_multi_cols: list[str],
    alpha: float = 0.10,
    n_anchor_seeds: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    workflows = eligible_workflows(d)
    d_use = d[d["Workflow_ID"].isin(workflows)].copy().reset_index(drop=True)

    zero_chunks = []
    z95_chunks = []
    anc_chunks = []
    oof_action_chunks = []
    fold_audit_rows = []
    verified_outer_folds = 0
    grid_c = np.linspace(-0.2, 2.5, 2701)

    for w_idx, held_wf in enumerate(workflows):
        for f_idx, te_eval, te_anc_pool, src_clean, fit_df, cal_df in blocks_for_workflow(d_use, workflows, w_idx):
            t_set = set(te_eval["murcko_scaffold"])
            eval_ik = set(te_eval["ik14"].unique())

            assert len(set(src_clean["ik14"]) & eval_ik) == 0
            assert len(set(src_clean["murcko_scaffold"]) & t_set) == 0
            assert len(set(te_anc_pool["ik14"]) & eval_ik) == 0
            assert len(set(te_anc_pool["murcko_scaffold"]) & t_set) == 0
            verified_outer_folds += 1

            inner_seed = 20000 + w_idx * 10 + f_idx

            q_neg90_M = conformal_quantile(cal_df["eval_conc_M"].to_numpy(dtype=float), alpha)
            q_neg95_M = conformal_quantile(cal_df["eval_conc_M"].to_numpy(dtype=float), 0.05)

            q_homo = conformal_quantile(cal_df["target_underest"].to_numpy(dtype=float), alpha)

            m_1d_tree = BifactorCrossFitCQR(alpha=alpha, learner="Tree", mode="1D_Full", base_quantile=0.82, seed=inner_seed).fit(
                fit_df, cal_df, obs_multi_cols, "target_underest", "Workflow_ID", "Compound", "murcko_scaffold", [0]
            )
            m_1d_single = BifactorCrossFitCQR(alpha=alpha, learner="Linear", mode="1D_Full", base_quantile=0.82, seed=inner_seed).fit(
                fit_df, cal_df, obs_single_cols, "target_underest", "Workflow_ID", "Compound", "murcko_scaffold", [0]
            )
            m_1d_lin = BifactorCrossFitCQR(alpha=alpha, learner="Linear", mode="1D_Full", base_quantile=0.82, seed=inner_seed).fit(
                fit_df, cal_df, obs_multi_cols, "target_underest", "Workflow_ID", "Compound", "murcko_scaffold", [0]
            )
            m_1d_ens = BifactorCrossFitCQR(alpha=alpha, learner="Linear", mode="1D_RandomFoldEnsemble", base_quantile=0.82, seed=inner_seed).fit(
                fit_df, cal_df, obs_multi_cols, "target_underest", "Workflow_ID", "Compound", "murcko_scaffold", [0]
            )
            m_2d_single = BifactorCrossFitCQR(alpha=alpha, learner="Linear", mode="2D_ScaffoldCrossFit", base_quantile=0.82, seed=inner_seed).fit(
                fit_df, cal_df, obs_single_cols, "target_underest", "Workflow_ID", "Compound", "murcko_scaffold", [0]
            )
            m_2d_multi = BifactorCrossFitCQR(alpha=alpha, learner="Linear", mode="2D_ScaffoldCrossFit", base_quantile=0.82, seed=inner_seed).fit(
                fit_df, cal_df, obs_multi_cols, "target_underest", "Workflow_ID", "Compound", "murcko_scaffold", [0, 6, 10]
            )
            m_2d_single_95 = BifactorCrossFitCQR(alpha=0.05, learner="Linear", mode="2D_ScaffoldCrossFit", base_quantile=0.92, seed=inner_seed).fit(
                fit_df, cal_df, obs_single_cols, "target_underest", "Workflow_ID", "Compound", "murcko_scaffold", [0]
            )
            m_2d_multi_95 = BifactorCrossFitCQR(alpha=0.05, learner="Linear", mode="2D_ScaffoldCrossFit", base_quantile=0.92, seed=inner_seed).fit(
                fit_df, cal_df, obs_multi_cols, "target_underest", "Workflow_ID", "Compound", "murcko_scaffold", [0]
            )

            cal_2d_s = m_2d_single.predict_zero_anchor(cal_df, obs_single_cols)
            target_cal_macro = float(cal_df.assign(_c=(cal_df["target_underest"] <= cal_2d_s)).groupby("Workflow_ID")["_c"].mean().mean())
            wf_c_src = [((g["target_underest"].to_numpy(float)[:, None] <= grid_c[None, :]).mean(axis=0)) for _, g in src_clean.groupby("Workflow_ID")]
            q_covmatched = float(grid_c[min(int(np.searchsorted(np.mean(np.vstack(wf_c_src), axis=0), target_cal_macro)), len(grid_c) - 1)])

            cal_true_M = cal_df["eval_conc_M"].to_numpy(dtype=float)
            cal_lrf = cal_df["log_rf"].to_numpy(dtype=float)
            cal_u90_s = 10.0 ** (cal_lrf + cal_2d_s)
            cal_u95_s = 10.0 ** (cal_lrf + m_2d_single_95.predict_zero_anchor(cal_df, obs_single_cols))
            cal_ex = cal_true_M >= 1.2e-6
            for tag_9x, cal_u_ref in [("90", cal_u90_s), ("95", cal_u95_s)]:
                cal_rev_target = float(np.mean(cal_u_ref >= 1.2e-6))
                rev_curve_src = ((src_clean["log_rf"].to_numpy(float)[:, None] + grid_c[None, :]) >= np.log10(1.2e-6)).mean(axis=0)
                q_bud_oof = float(grid_c[int(np.argmin(np.abs(rev_curve_src - cal_rev_target)))])
                if cal_ex.sum() >= 5:
                    cal_fcr_target = float(np.mean(cal_u_ref[cal_ex] < 1.2e-6))
                    src_ex = src_clean["eval_conc_M"].to_numpy(float) >= 1.2e-6
                    fcr_curve_src = ((src_clean["log_rf"].to_numpy(float)[src_ex, None] + grid_c[None, :]) < np.log10(1.2e-6)).mean(axis=0)
                    idx_ok = np.where(fcr_curve_src <= cal_fcr_target + 1e-9)[0]
                    q_risk_oof = float(grid_c[idx_ok[0]]) if len(idx_ok) > 0 else q_covmatched
                else:
                    q_risk_oof = q_covmatched
                for act_lbl, q_act in [(f"SourceCal_RiskMatched_Static_{tag_9x}", q_risk_oof), (f"SourceCal_BudgetMatched_Static_{tag_9x}", q_bud_oof)]:
                    u_act_M = 10.0 ** (te_eval["log_rf"].to_numpy(float) + q_act)
                    oof_action_chunks.append(
                        pd.DataFrame(
                            {
                                "Workflow_ID": held_wf,
                                "Sample": te_eval["Sample"],
                                "Compound": te_eval["Compound"],
                                "murcko_scaffold": te_eval["murcko_scaffold"],
                                "method": act_lbl,
                                "true_M": te_eval["eval_conc_M"].to_numpy(float),
                                "ucl_M": u_act_M,
                                "covered": (te_eval["eval_conc_M"].to_numpy(float) <= u_act_M).astype(int),
                                "ucl_over_true": u_act_M / te_eval["eval_conc_M"].to_numpy(float),
                            }
                        )
                    )

            log_rf = te_eval["log_rf"].to_numpy(dtype=float)
            true_M = te_eval["eval_conc_M"].to_numpy(dtype=float)
            y_u = te_eval["target_underest"].to_numpy(dtype=float)

            ucl_zero_map_M = {
                "CalPanel_NegControl": np.full(len(te_eval), q_neg90_M),
                "Static_5x": 5.0 * (10.0 ** log_rf),
                "Static_10x": 10.0 * (10.0 ** log_rf),
                "Homoscedastic_CP": 10.0 ** (log_rf + q_homo),
                "CovMatched_Static": 10.0 ** (log_rf + q_covmatched),
                "1D_Tree_MultiEst": 10.0 ** (log_rf + m_1d_tree.predict_zero_anchor(te_eval, obs_multi_cols)),
                "1D_Linear_SingleEst": 10.0 ** (log_rf + m_1d_single.predict_zero_anchor(te_eval, obs_single_cols)),
                "1D_Linear_MultiEst": 10.0 ** (log_rf + m_1d_lin.predict_zero_anchor(te_eval, obs_multi_cols)),
                "1D_RandomFoldEnsemble_Linear": 10.0 ** (log_rf + m_1d_ens.predict_zero_anchor(te_eval, obs_multi_cols)),
                "2D_Linear_SingleEst_m0": 10.0 ** (log_rf + m_2d_single.predict_zero_anchor(te_eval, obs_single_cols)),
                "2D_Linear_MultiEst_m0": 10.0 ** (log_rf + m_2d_multi.predict_zero_anchor(te_eval, obs_multi_cols)),
            }

            for m95_name, u95_M in [
                ("CalPanel_NegControl_95UCL", np.full(len(te_eval), q_neg95_M)),
                ("2D_Linear_SingleEst_m0_95UCL", 10.0 ** (log_rf + m_2d_single_95.predict_zero_anchor(te_eval, obs_single_cols))),
                ("2D_Linear_MultiEst_m0_95UCL", 10.0 ** (log_rf + m_2d_multi_95.predict_zero_anchor(te_eval, obs_multi_cols))),
            ]:
                z95_chunks.append(
                    pd.DataFrame(
                        {
                            "Workflow_ID": held_wf,
                            "Sample": te_eval["Sample"],
                            "Compound": te_eval["Compound"],
                            "murcko_scaffold": te_eval["murcko_scaffold"],
                            "method": m95_name,
                            "anchor_m": 0,
                            "panel_seed": 0,
                            "covered": (true_M <= u95_M).astype(int),
                            "mult_vs_RF": u95_M / (10.0 ** log_rf),
                            "ucl_over_true": u95_M / true_M,
                            "true_M": true_M,
                            "ucl_M": u95_M,
                            "log_rf": log_rf,
                        }
                    )
                )

            u_2d_s0 = ucl_zero_map_M["2D_Linear_SingleEst_m0"]
            fold_audit_rows.append(
                {
                    "held_workflow": held_wf,
                    "outer_scaffold_fold": int(f_idx),
                    "n_fit_workflows": int(fit_df["Workflow_ID"].nunique()),
                    "n_cal_workflows": int(cal_df["Workflow_ID"].nunique()),
                    "n_inner_scaf_folds": 4,
                    "base_quantile": 0.82,
                    "n_fit_rows": int(len(fit_df)),
                    "n_cal_rows": int(len(cal_df)),
                    "n_test_rows": int(len(te_eval)),
                    "n_test_scaffolds": int(te_eval["murcko_scaffold"].nunique()),
                    "zero_anchor_pad_90_single": round(float(m_2d_single.zero_anchor_pad_), 5),
                    "zero_anchor_pad_90_multi": round(float(m_2d_multi.zero_anchor_pad_), 5),
                    "zero_anchor_pad_95_single": round(float(m_2d_single_95.zero_anchor_pad_), 5),
                    "block_coverage_2d_single_m0": round(float(np.mean(true_M <= u_2d_s0)), 5),
                    "block_median_ucl_over_true_2d_single_m0": round(float(np.median(u_2d_s0 / true_M)), 4),
                }
            )

            for m_name, ucl_M in ucl_zero_map_M.items():
                zero_chunks.append(
                    pd.DataFrame(
                        {
                            "Workflow_ID": held_wf,
                            "Sample": te_eval["Sample"],
                            "Compound": te_eval["Compound"],
                            "murcko_scaffold": te_eval["murcko_scaffold"],
                            "method": m_name,
                            "anchor_m": 0,
                            "panel_seed": 0,
                            "covered": (true_M <= ucl_M).astype(int),
                            "mult_vs_RF": ucl_M / (10.0 ** log_rf),
                            "ucl_over_true": ucl_M / true_M,
                            "true_M": true_M,
                            "ucl_M": ucl_M,
                            "log_rf": log_rf,
                        }
                    )
                )

            uniq_anc_c = sorted(te_anc_pool["Compound"].unique())
            for m_anc in [6, 10]:
                if len(uniq_anc_c) < m_anc:
                    continue
                for s_r in range(n_anchor_seeds):
                    rng_p = np.random.default_rng(30000 + s_r * 1000 + w_idx * 10 + f_idx)
                    chosen_c = set(rng_p.choice(uniq_anc_c, size=m_anc, replace=False))
                    anc_df = te_anc_pool[te_anc_pool["Compound"].isin(chosen_c)]
                    assert len(set(anc_df["ik14"]) & eval_ik) == 0
                    b_anc = m_2d_multi.predict_single_panel_anchored(
                        te_eval, anc_df, obs_multi_cols, "target_underest", m_anc, "Compound", "murcko_scaffold"
                    )
                    ucl_M = 10.0 ** (log_rf + b_anc)
                    anc_chunks.append(
                        pd.DataFrame(
                            {
                                "Workflow_ID": held_wf,
                                "Sample": te_eval["Sample"],
                                "Compound": te_eval["Compound"],
                                "murcko_scaffold": te_eval["murcko_scaffold"],
                                "method": f"2D_SinglePanel_Anchor_m{m_anc}",
                                "anchor_m": m_anc,
                                "panel_seed": s_r,
                                "covered": (y_u <= b_anc).astype(int),
                                "mult_vs_RF": 10.0 ** b_anc,
                                "ucl_over_true": ucl_M / true_M,
                                "true_M": true_M,
                                "ucl_M": ucl_M,
                                "log_rf": log_rf,
                            }
                        )
                    )

    z_df = pd.concat(zero_chunks, ignore_index=True)
    a_df = pd.concat(anc_chunks, ignore_index=True)
    oof_act_df = pd.concat(oof_action_chunks, ignore_index=True)

    per_wf_z = z_df.groupby(["method", "anchor_m", "Workflow_ID"], as_index=False).agg(
        n_obs=("covered", "count"),
        coverage=("covered", "mean"),
        median_mult_vs_RF=("mult_vs_RF", "median"),
        median_UCL_over_True=("ucl_over_true", "median"),
        p90_UCL_over_True=("ucl_over_true", lambda s: float(np.quantile(s, 0.90))),
    )
    per_wf_a_by_seed = a_df.groupby(["method", "anchor_m", "panel_seed", "Workflow_ID"], as_index=False).agg(
        n_obs=("covered", "count"),
        coverage=("covered", "mean"),
        median_mult_vs_RF=("mult_vs_RF", "median"),
        median_UCL_over_True=("ucl_over_true", "median"),
        p90_UCL_over_True=("ucl_over_true", lambda s: float(np.quantile(s, 0.90))),
    )
    per_wf_a_mean = per_wf_a_by_seed.groupby(["method", "anchor_m", "Workflow_ID"], as_index=False).agg(
        n_obs=("n_obs", "first"),
        coverage=("coverage", "mean"),
        median_mult_vs_RF=("median_mult_vs_RF", "mean"),
        median_UCL_over_True=("median_UCL_over_True", "mean"),
        p90_UCL_over_True=("p90_UCL_over_True", "mean"),
    )
    per_wf_all = pd.concat([per_wf_z, per_wf_a_mean], ignore_index=True)

    sum_rows = []
    for (m_name, m_anc), g in per_wf_z.groupby(["method", "anchor_m"]):
        micro_cov = float(z_df[z_df["method"] == m_name]["covered"].mean())
        sum_rows.append(
            {
                "method": m_name,
                "anchor_m": int(m_anc),
                "n_workflows": int(g["Workflow_ID"].nunique()),
                "macro_coverage": float(g["coverage"].mean()),
                "macro_coverage_seed_sd": 0.0,
                "micro_coverage": micro_cov,
                "median_coverage": float(g["coverage"].median()),
                "p10_workflow_coverage": float(np.quantile(g["coverage"], 0.10)),
                "worst_workflow_coverage": float(g["coverage"].min()),
                "worst_coverage_seed_sd": 0.0,
                "frac_workflows_ge_85pct": float(np.mean(g["coverage"] >= 0.85)),
                "median_mult_vs_RF": float(g["median_mult_vs_RF"].median()),
                "median_UCL_over_True": float(g["median_UCL_over_True"].median()),
                "median_UCL_seed_sd": 0.0,
                "p90_UCL_over_True": float(g["p90_UCL_over_True"].median()),
            }
        )

    for (m_name, m_anc), g_all in per_wf_a_by_seed.groupby(["method", "anchor_m"]):
        seed_metrics = []
        for s_r, gs in g_all.groupby("panel_seed"):
            micro_s = float(a_df[(a_df["method"] == m_name) & (a_df["panel_seed"] == s_r)]["covered"].mean())
            seed_metrics.append(
                {
                    "macro": float(gs["coverage"].mean()),
                    "micro": micro_s,
                    "med_c": float(gs["coverage"].median()),
                    "p10_c": float(np.quantile(gs["coverage"], 0.10)),
                    "worst_c": float(gs["coverage"].min()),
                    "ge85": float(np.mean(gs["coverage"] >= 0.85)),
                    "mult": float(gs["median_mult_vs_RF"].median()),
                    "med_u": float(gs["median_UCL_over_True"].median()),
                    "p90_u": float(gs["p90_UCL_over_True"].median()),
                }
            )
        sm_df = pd.DataFrame(seed_metrics)
        sum_rows.append(
            {
                "method": m_name,
                "anchor_m": int(m_anc),
                "n_workflows": int(g_all["Workflow_ID"].nunique()),
                "macro_coverage": float(sm_df["macro"].mean()),
                "macro_coverage_seed_sd": float(sm_df["macro"].std(ddof=0)),
                "micro_coverage": float(sm_df["micro"].mean()),
                "median_coverage": float(sm_df["med_c"].mean()),
                "p10_workflow_coverage": float(sm_df["p10_c"].mean()),
                "worst_workflow_coverage": float(sm_df["worst_c"].mean()),
                "worst_coverage_seed_sd": float(sm_df["worst_c"].std(ddof=0)),
                "frac_workflows_ge_85pct": float(sm_df["ge85"].mean()),
                "median_mult_vs_RF": float(sm_df["mult"].mean()),
                "median_UCL_over_True": float(sm_df["med_u"].mean()),
                "median_UCL_seed_sd": float(sm_df["med_u"].std(ddof=0)),
                "p90_UCL_over_True": float(sm_df["p90_u"].mean()),
            }
        )

    summary_df = pd.DataFrame(sum_rows).sort_values("median_UCL_over_True").reset_index(drop=True)
    screen_input = pd.concat([z_df, a_df[a_df["panel_seed"] == 0]], ignore_index=True)
    z95_df = pd.concat(z95_chunks, ignore_index=True)
    fold_audit_df = pd.DataFrame(fold_audit_rows)
    return summary_df, per_wf_all, screen_input, z95_df, oof_act_df, fold_audit_df, {"zero_leakage_verified_outer_folds": verified_outer_folds}


def compute_tail_action_matched_and_loso(
    screen_preds: pd.DataFrame, z95_df: pd.DataFrame, oof_act_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute action-matched (OOF source-calibrated & empirical reference) static comparisons + 5-scaffold LOSO sensitivity at 1.20 uM."""
    comb = pd.concat([screen_preds[screen_preds["anchor_m"] == 0], z95_df], ignore_index=True)
    th = 1.2e-6
    act_rows = []

    def _summarize_pred_slice(g: pd.DataFrame, label: str, provenance: str) -> dict:
        t_arr = g["true_M"].to_numpy(dtype=float)
        u_arr = g["ucl_M"].to_numpy(dtype=float)
        ex = t_arr >= th
        lo = t_arr < th
        pw = g.groupby("Workflow_ID").agg(cov=("covered", "mean"), med_r=("ucl_over_true", "median"))
        return {
            "method": label,
            "calibration_provenance": provenance,
            "threshold_uM": 1.20,
            "n_exceedances": int(ex.sum()),
            "n_below_threshold": int(lo.sum()),
            "exceedance_fcr_pct": float(np.mean(u_arr[ex] < th) * 100.0),
            "below_threshold_cleared_pct": float(np.mean(u_arr[lo] < th) * 100.0),
            "flagged_for_review_pct": float(np.mean(u_arr >= th) * 100.0),
            "macro_coverage_pct": float(pw["cov"].mean() * 100.0),
            "worst_workflow_coverage_pct": float(pw["cov"].min() * 100.0),
            "median_UCL_over_True": float(pw["med_r"].median()),
        }

    for m_key, prov in [
        ("CalPanel_NegControl", "Source calibration-panel 90% concentration quantile (no signal)"),
        ("CalPanel_NegControl_95UCL", "Source calibration-panel 95% concentration quantile (no signal)"),
        ("2D_Linear_SingleEst_m0", "Primary 2D workflow-by-scaffold CQR (Single-Est., 90% UCL)"),
        ("2D_Linear_MultiEst_m0", "Auxiliary 2D workflow-by-scaffold CQR (Multi-Est., 90% UCL)"),
        ("CovMatched_Static", "Outer-test-independent source-calibrated macro-coverage-matched static (target on 8 cal WFs; fitted on 38 source WFs)"),
        ("Homoscedastic_CP", "Source-calibrated 90% homoscedastic split-CP multiplier (8 cal WFs)"),
        ("Static_5x", "Fixed 5x * C_RF multiplier"),
        ("Static_10x", "Fixed 10x * C_RF multiplier"),
        ("2D_Linear_SingleEst_m0_95UCL", "Primary 2D workflow-by-scaffold CQR (Single-Est., 95% UCL)"),
        ("2D_Linear_MultiEst_m0_95UCL", "Auxiliary 2D workflow-by-scaffold CQR (Multi-Est., 95% UCL)"),
    ]:
        g = comb[comb["method"] == m_key]
        act_rows.append(_summarize_pred_slice(g, m_key, prov))

    for oof_key, prov in [
        ("SourceCal_RiskMatched_Static_90", "Outer-test-independent source-calibrated FCR-matched static (target on 8 cal WFs; fitted on 38 source WFs, 90% ref)"),
        ("SourceCal_BudgetMatched_Static_90", "Outer-test-independent source-calibrated budget-matched static (target on 8 cal WFs; fitted on 38 source WFs, 90% ref)"),
        ("SourceCal_RiskMatched_Static_95", "Outer-test-independent source-calibrated FCR-matched static (target on 8 cal WFs; fitted on 38 source WFs, 95% ref)"),
        ("SourceCal_BudgetMatched_Static_95", "Outer-test-independent source-calibrated budget-matched static (target on 8 cal WFs; fitted on 38 source WFs, 95% ref)"),
    ]:
        g = oof_act_df[oof_act_df["method"] == oof_key]
        act_rows.append(_summarize_pred_slice(g, oof_key, prov))

    base_g = comb[comb["method"] == "2D_Linear_SingleEst_m0"].reset_index(drop=True)
    c_rf_arr = 10.0 ** base_g["log_rf"].to_numpy(dtype=float)
    t_arr = base_g["true_M"].to_numpy(dtype=float)
    ex_m = t_arr >= th
    mult_grid = np.linspace(0.5, 25.0, 24501)
    fcr_curve = np.array([np.mean((m * c_rf_arr[ex_m]) < th) for m in mult_grid])
    rev_curve = np.array([np.mean((m * c_rf_arr) >= th) for m in mult_grid])

    for ref_m, tag in [("2D_Linear_SingleEst_m0", "90"), ("2D_Linear_SingleEst_m0_95UCL", "95")]:
        gr = comb[comb["method"] == ref_m]
        fcr_t = float(np.mean(gr.loc[gr["true_M"] >= th, "ucl_M"] < th))
        rev_t = float(np.mean(gr["ucl_M"] >= th))
        m_rm = float(mult_grid[np.where(fcr_curve <= fcr_t + 1e-9)[0][0]])
        m_bm = float(mult_grid[int(np.argmin(np.abs(rev_curve - rev_t)))])
        for m_val, lbl_s, p_s in [
            (m_rm, f"Empirical_RiskMatched_Static_{tag} ({m_rm:.2f}x)", f"Exact test-FCR-matched static {m_rm:.2f}x * C_RF (oracle benchmark)"),
            (m_bm, f"Empirical_BudgetMatched_Static_{tag} ({m_bm:.2f}x)", f"Exact test-budget-matched static {m_bm:.2f}x * C_RF (oracle benchmark)"),
        ]:
            u_s = m_val * c_rf_arr
            tmp = base_g[["Workflow_ID", "true_M"]].copy()
            tmp["ucl_M"] = u_s
            tmp["covered"] = (t_arr <= u_s).astype(int)
            tmp["ucl_over_true"] = u_s / t_arr
            act_rows.append(_summarize_pred_slice(tmp, lbl_s, p_s))

    loso_methods = [
        "CalPanel_NegControl",
        "CovMatched_Static",
        "Static_10x",
        "2D_Linear_SingleEst_m0",
        "2D_Linear_MultiEst_m0",
        "2D_Linear_SingleEst_m0_95UCL",
    ]
    ex_base = base_g[base_g["true_M"] >= th]
    tail_scafs = sorted(ex_base["murcko_scaffold"].unique())
    loso_rows = []
    for sc in tail_scafs:
        sub_sc = ex_base[ex_base["murcko_scaffold"] == sc]
        comps_sc = ", ".join(sorted(sub_sc["Compound"].unique()))
        n_rows_sc = int(len(sub_sc))
        n_ref_cells_sc = int(len(sub_sc[["Compound", "Sample"]].drop_duplicates()))
        rec_l: dict[str, object] = {
            "scaffold_label": sc,
            "compounds_in_tail": comps_sc,
            "n_exceedance_rows": n_rows_sc,
            "n_compound_sample_cells": n_ref_cells_sc,
        }
        for mk in loso_methods:
            g_ex = comb[(comb["method"] == mk) & (comb["true_M"] >= th)]
            rec_l[f"within_{mk}_fcr_pct"] = float((g_ex[g_ex["murcko_scaffold"] == sc]["ucl_M"] < th).mean() * 100.0)
            rec_l[f"loso_excl_{mk}_fcr_pct"] = float((g_ex[g_ex["murcko_scaffold"] != sc]["ucl_M"] < th).mean() * 100.0)
        loso_rows.append(rec_l)

    return pd.DataFrame(act_rows), pd.DataFrame(loso_rows)


def compute_perturbation_and_malm2026_sensitivity(
    df_rep_raw: pd.DataFrame, screen_preds: pd.DataFrame, z95_df: pd.DataFrame, obs_single_cols: list[str], obs_multi_cols: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute (1) two-tier Sa/Sb ~10.1x concentration perturbation consistency and (2) Malm et al. (2026) L39 dilution sensitivity."""
    comb = pd.concat([screen_preds[screen_preds["anchor_m"] == 0], z95_df], ignore_index=True)
    pert_rows = []
    for mk in [
        "CalPanel_NegControl",
        "Static_5x",
        "Static_10x",
        "Homoscedastic_CP",
        "CovMatched_Static",
        "1D_Tree_MultiEst",
        "1D_Linear_SingleEst",
        "1D_Linear_MultiEst",
        "2D_Linear_SingleEst_m0",
        "2D_Linear_MultiEst_m0",
        "2D_Linear_SingleEst_m0_95UCL",
    ]:
        g = comb[comb["method"] == mk].copy()
        g["mat"] = g["Sample"].str[:2]
        g["tier"] = g["Sample"].str[2:]
        piv = g.pivot_table(index=["Workflow_ID", "mat", "Compound"], columns="tier", values="ucl_M", aggfunc="first").dropna()
        sa_sb_ratio = piv["a"] / piv["b"]
        pert_rows.append(
            {
                "method": mk,
                "n_matched_Sa_Sb_pairs": int(len(piv)),
                "median_UCL_Sa_over_Sb": float(sa_sb_ratio.median()),
                "iqr_low_Sa_over_Sb": float(sa_sb_ratio.quantile(0.25)),
                "iqr_high_Sa_over_Sb": float(sa_sb_ratio.quantile(0.75)),
                "monotonic_Sa_gt_Sb_pct": float((piv["a"] > piv["b"]).mean() * 100.0),
                "median_UCL_over_True_Sa_high": float(g[g["tier"] == "a"]["ucl_over_true"].median()),
                "median_UCL_over_True_Sb_low": float(g[g["tier"] == "b"]["ucl_over_true"].median()),
            }
        )

    ver_methods = ["Homoscedastic_CP", "1D_Linear_SingleEst", "1D_Linear_MultiEst", "2D_Linear_SingleEst_m0", "2D_Linear_MultiEst_m0"]
    sibling_pairs = {
        "L22": "L40",
        "L40": "L22",
        "L23": "L39",
        "L39": "L23",
        "L1": "L38",
        "L38": "L1",
        "L10": "L14",
        "L14": "L10",
    }
    ver_rows = []
    for m_chk in ver_methods:
        g0 = comb[comb["method"] == m_chk]
        pw0 = g0.groupby("Workflow_ID").agg(cov=("covered", "mean"), med_r=("ucl_over_true", "median"))
        ex0 = g0[g0["true_M"] >= 1.2e-6]
        ver_rows.append(
            {
                "source_version_variant": "Malm2024_Original_S8c_39Wfs",
                "method": m_chk,
                "n_workflows": int(len(pw0)),
                "macro_coverage_pct": float(pw0["cov"].mean() * 100.0),
                "worst_workflow_coverage_pct": float(pw0["cov"].min() * 100.0),
                "workflows_ge_85pct": float((pw0["cov"] >= 0.85).mean() * 100.0),
                "median_UCL_over_True": float(pw0["med_r"].median()),
                "exceedance_fcr_1p2uM_pct": float((ex0["ucl_M"] < 1.2e-6).mean() * 100.0),
            }
        )
        g8_std = g0[g0["Workflow_ID"].isin(sibling_pairs)]
        pw8_std = g8_std.groupby("Workflow_ID").agg(cov=("covered", "mean"), med_r=("ucl_over_true", "median"))
        ex8_std = g8_std[g8_std["true_M"] >= 1.2e-6]
        ver_rows.append(
            {
                "source_version_variant": "Malm2026_8PairedWfs_StandardHoldout",
                "method": m_chk,
                "n_workflows": int(len(pw8_std)),
                "macro_coverage_pct": float(pw8_std["cov"].mean() * 100.0),
                "worst_workflow_coverage_pct": float(pw8_std["cov"].min() * 100.0),
                "workflows_ge_85pct": float((pw8_std["cov"] >= 0.85).mean() * 100.0),
                "median_UCL_over_True": float(pw8_std["med_r"].median()),
                "exceedance_fcr_1p2uM_pct": float((ex8_std["ucl_M"] < 1.2e-6).mean() * 100.0),
            }
        )

    dv0, _, _, _ = prepare_observable_qnta_df(df_rep_raw)
    wfs_0 = sorted([w for w, cnt in dv0["Workflow_ID"].value_counts().items() if cnt >= 40])
    dv0 = dv0[dv0["Workflow_ID"].isin(wfs_0)].copy().reset_index(drop=True)
    outer_0 = np.array_split(np.random.default_rng(20261118).permutation(sorted(dv0["murcko_scaffold"].unique())), 5)
    sib_collect = {k: [] for k in ver_methods}
    for w_idx, held_wf in enumerate(wfs_0):
        if held_wf not in sibling_pairs:
            continue
        sib_wf = sibling_pairs[held_wf]
        rng_cal = np.random.default_rng(10000 + w_idx)
        src_all = dv0[~dv0["Workflow_ID"].isin({held_wf, sib_wf})]
        te_wf = dv0[dv0["Workflow_ID"] == held_wf].reset_index(drop=True)
        cal_wfs = set(rng_cal.choice(sorted(src_all["Workflow_ID"].unique()), size=8, replace=False))
        for f_idx, test_scafs in enumerate(outer_0):
            t_set = set(test_scafs)
            te_eval = te_wf[te_wf["murcko_scaffold"].isin(t_set)].reset_index(drop=True)
            if len(te_eval) == 0:
                continue
            eval_ik = set(te_eval["ik14"].unique())
            src_clean = src_all[(~src_all["murcko_scaffold"].isin(t_set)) & (~src_all["ik14"].isin(eval_ik))]
            fit_df = src_clean[~src_clean["Workflow_ID"].isin(cal_wfs)].reset_index(drop=True)
            cal_df = src_clean[src_clean["Workflow_ID"].isin(cal_wfs)].reset_index(drop=True)
            inner_seed = 20000 + w_idx * 10 + f_idx

            q_h = conformal_quantile(cal_df["target_underest"].to_numpy(float), 0.10)
            m1s = BifactorCrossFitCQR(alpha=0.10, learner="Linear", mode="1D_Full", base_quantile=0.82, seed=inner_seed).fit(
                fit_df, cal_df, obs_single_cols, "target_underest", "Workflow_ID", "Compound", "murcko_scaffold", [0]
            )
            m1m = BifactorCrossFitCQR(alpha=0.10, learner="Linear", mode="1D_Full", base_quantile=0.82, seed=inner_seed).fit(
                fit_df, cal_df, obs_multi_cols, "target_underest", "Workflow_ID", "Compound", "murcko_scaffold", [0]
            )
            m2s = BifactorCrossFitCQR(alpha=0.10, learner="Linear", mode="2D_ScaffoldCrossFit", base_quantile=0.82, seed=inner_seed).fit(
                fit_df, cal_df, obs_single_cols, "target_underest", "Workflow_ID", "Compound", "murcko_scaffold", [0]
            )
            m2m = BifactorCrossFitCQR(alpha=0.10, learner="Linear", mode="2D_ScaffoldCrossFit", base_quantile=0.82, seed=inner_seed).fit(
                fit_df, cal_df, obs_multi_cols, "target_underest", "Workflow_ID", "Compound", "murcko_scaffold", [0]
            )
            lrf = te_eval["log_rf"].to_numpy(float)
            trM = te_eval["eval_conc_M"].to_numpy(float)
            for mk, b_arr in [
                ("Homoscedastic_CP", np.full(len(te_eval), q_h)),
                ("1D_Linear_SingleEst", m1s.predict_zero_anchor(te_eval, obs_single_cols)),
                ("1D_Linear_MultiEst", m1m.predict_zero_anchor(te_eval, obs_multi_cols)),
                ("2D_Linear_SingleEst_m0", m2s.predict_zero_anchor(te_eval, obs_single_cols)),
                ("2D_Linear_MultiEst_m0", m2m.predict_zero_anchor(te_eval, obs_multi_cols)),
            ]:
                uM = 10.0 ** (lrf + b_arr)
                sib_collect[mk].append(
                    pd.DataFrame({"Workflow_ID": held_wf, "true_M": trM, "ucl_M": uM, "covered": (trM <= uM).astype(int), "ucl_over_true": uM / trM})
                )

    for m_chk in ver_methods:
        g8_sib = pd.concat(sib_collect[m_chk], ignore_index=True)
        pw8_sib = g8_sib.groupby("Workflow_ID").agg(cov=("covered", "mean"), med_r=("ucl_over_true", "median"))
        ex8_sib = g8_sib[g8_sib["true_M"] >= 1.2e-6]
        ver_rows.append(
            {
                "source_version_variant": "Malm2026_8PairedWfs_SiblingExcluded",
                "method": m_chk,
                "n_workflows": int(len(pw8_sib)),
                "macro_coverage_pct": float(pw8_sib["cov"].mean() * 100.0),
                "worst_workflow_coverage_pct": float(pw8_sib["cov"].min() * 100.0),
                "workflows_ge_85pct": float((pw8_sib["cov"] >= 0.85).mean() * 100.0),
                "median_UCL_over_True": float(pw8_sib["med_r"].median()),
                "exceedance_fcr_1p2uM_pct": float((ex8_sib["ucl_M"] < 1.2e-6).mean() * 100.0),
            }
        )
        g_non = comb[(comb["method"] == m_chk) & (~comb["Workflow_ID"].isin(sibling_pairs))][["Workflow_ID", "true_M", "ucl_M", "covered", "ucl_over_true"]]
        g39_sib = pd.concat([g_non, g8_sib], ignore_index=True)
        pw39_sib = g39_sib.groupby("Workflow_ID").agg(cov=("covered", "mean"), med_r=("ucl_over_true", "median"))
        ex39_sib = g39_sib[g39_sib["true_M"] >= 1.2e-6]
        ver_rows.append(
            {
                "source_version_variant": "Malm2026_SiblingGroupedHoldout_39Wfs",
                "method": m_chk,
                "n_workflows": int(len(pw39_sib)),
                "macro_coverage_pct": float(pw39_sib["cov"].mean() * 100.0),
                "worst_workflow_coverage_pct": float(pw39_sib["cov"].min() * 100.0),
                "workflows_ge_85pct": float((pw39_sib["cov"] >= 0.85).mean() * 100.0),
                "median_UCL_over_True": float(pw39_sib["med_r"].median()),
                "exceedance_fcr_1p2uM_pct": float((ex39_sib["ucl_M"] < 1.2e-6).mean() * 100.0),
            }
        )

    rep_corr = df_rep_raw.copy()
    for mcol in ["RandFor-IE", "Structural similarity", "Close eluting", "Parent - TP"]:
        if mcol in rep_corr.columns:
            mask39 = rep_corr["Laboratory"] == "L39"
            rep_corr.loc[mask39, mcol] = pd.to_numeric(rep_corr.loc[mask39, mcol], errors="coerce") * 10.0

    for var_lbl, df_in in [
        ("Malm2026_L39_10xDilutionCorrected_39Wfs", rep_corr),
        ("Malm2026_L39_Excluded_38Wfs", df_rep_raw[df_rep_raw["Laboratory"] != "L39"].copy()),
    ]:
        ver_rows.extend(_evaluate_malm2026_variant(var_lbl, df_in, obs_single_cols, obs_multi_cols, ver_methods, jobs=4))
    return pd.DataFrame(pert_rows), pd.DataFrame(ver_rows)


def _eval_malm2026_variant_wf(task: tuple) -> dict[str, list[pd.DataFrame]]:
    w_idx, held_wf, dv, outer_v, obs_single_cols, obs_multi_cols, ver_methods = task
    rng_cal = np.random.default_rng(10000 + w_idx)
    src_all = dv[dv["Workflow_ID"] != held_wf]
    te_wf = dv[dv["Workflow_ID"] == held_wf].reset_index(drop=True)
    cal_wfs = set(rng_cal.choice(sorted(src_all["Workflow_ID"].unique()), size=8, replace=False))
    local_collect: dict[str, list[pd.DataFrame]] = {k: [] for k in ver_methods}
    for f_idx, test_scafs in enumerate(outer_v):
        t_set = set(test_scafs)
        te_eval = te_wf[te_wf["murcko_scaffold"].isin(t_set)].reset_index(drop=True)
        if len(te_eval) == 0:
            continue
        eval_ik = set(te_eval["ik14"].unique())
        src_clean = src_all[(~src_all["murcko_scaffold"].isin(t_set)) & (~src_all["ik14"].isin(eval_ik))]
        fit_df = src_clean[~src_clean["Workflow_ID"].isin(cal_wfs)].reset_index(drop=True)
        cal_df = src_clean[src_clean["Workflow_ID"].isin(cal_wfs)].reset_index(drop=True)
        inner_seed = 20000 + w_idx * 10 + f_idx

        q_h = conformal_quantile(cal_df["target_underest"].to_numpy(float), 0.10)
        m1s = BifactorCrossFitCQR(alpha=0.10, learner="Linear", mode="1D_Full", base_quantile=0.82, seed=inner_seed).fit(
            fit_df, cal_df, obs_single_cols, "target_underest", "Workflow_ID", "Compound", "murcko_scaffold", [0]
        )
        m1 = BifactorCrossFitCQR(alpha=0.10, learner="Linear", mode="1D_Full", base_quantile=0.82, seed=inner_seed).fit(
            fit_df, cal_df, obs_multi_cols, "target_underest", "Workflow_ID", "Compound", "murcko_scaffold", [0]
        )
        m2s = BifactorCrossFitCQR(alpha=0.10, learner="Linear", mode="2D_ScaffoldCrossFit", base_quantile=0.82, seed=inner_seed).fit(
            fit_df, cal_df, obs_single_cols, "target_underest", "Workflow_ID", "Compound", "murcko_scaffold", [0]
        )
        m2m = BifactorCrossFitCQR(alpha=0.10, learner="Linear", mode="2D_ScaffoldCrossFit", base_quantile=0.82, seed=inner_seed).fit(
            fit_df, cal_df, obs_multi_cols, "target_underest", "Workflow_ID", "Compound", "murcko_scaffold", [0]
        )
        lrf = te_eval["log_rf"].to_numpy(float)
        trM = te_eval["eval_conc_M"].to_numpy(float)
        for mk, b_arr in [
            ("Homoscedastic_CP", np.full(len(te_eval), q_h)),
            ("1D_Linear_SingleEst", m1s.predict_zero_anchor(te_eval, obs_single_cols)),
            ("1D_Linear_MultiEst", m1.predict_zero_anchor(te_eval, obs_multi_cols)),
            ("2D_Linear_SingleEst_m0", m2s.predict_zero_anchor(te_eval, obs_single_cols)),
            ("2D_Linear_MultiEst_m0", m2m.predict_zero_anchor(te_eval, obs_multi_cols)),
        ]:
            uM = 10.0 ** (lrf + b_arr)
            local_collect[mk].append(
                pd.DataFrame({"Workflow_ID": held_wf, "true_M": trM, "ucl_M": uM, "covered": (trM <= uM).astype(int), "rat": uM / trM})
            )
    return local_collect


def _evaluate_malm2026_variant(
    var_lbl: str,
    df_in: pd.DataFrame,
    obs_single_cols: list[str],
    obs_multi_cols: list[str],
    ver_methods: list[str],
    jobs: int = 4,
) -> list[dict]:
    dv, _, _, _ = prepare_observable_qnta_df(df_in)
    wfs_v = sorted([w for w, cnt in dv["Workflow_ID"].value_counts().items() if cnt >= 40])
    dv = dv[dv["Workflow_ID"].isin(wfs_v)].copy().reset_index(drop=True)
    scafs_v = sorted(dv["murcko_scaffold"].unique())
    outer_v = np.array_split(np.random.default_rng(20261118).permutation(scafs_v), 5)
    tasks = [(w_idx, held_wf, dv, outer_v, obs_single_cols, obs_multi_cols, ver_methods) for w_idx, held_wf in enumerate(wfs_v)]
    v_collect: dict[str, list[pd.DataFrame]] = {k: [] for k in ver_methods}
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            results = list(ex.map(_eval_malm2026_variant_wf, tasks))
    else:
        results = [_eval_malm2026_variant_wf(t) for t in tasks]
    for res_wf in results:
        for mk in ver_methods:
            v_collect[mk].extend(res_wf[mk])
    out_rows = []
    for mk, lst in v_collect.items():
        gv = pd.concat(lst, ignore_index=True)
        pwv = gv.groupby("Workflow_ID").agg(cov=("covered", "mean"), med_r=("rat", "median"))
        exv = gv[gv["true_M"] >= 1.2e-6]
        out_rows.append(
            {
                "source_version_variant": var_lbl,
                "method": mk,
                "n_workflows": int(len(pwv)),
                "macro_coverage_pct": float(pwv["cov"].mean() * 100.0),
                "worst_workflow_coverage_pct": float(pwv["cov"].min() * 100.0),
                "workflows_ge_85pct": float((pwv["cov"] >= 0.85).mean() * 100.0),
                "median_UCL_over_True": float(pwv["med_r"].median()),
                "exceedance_fcr_1p2uM_pct": float((exv["ucl_M"] < 1.2e-6).mean() * 100.0),
            }
        )
    return out_rows


def evaluate_watchlist_lolo(d: pd.DataFrame, obs_single_cols: list[str], obs_multi_cols: list[str], alpha: float = 0.10) -> pd.DataFrame:
    workflows = sorted([w for w, cnt in d["Workflow_ID"].value_counts().items() if cnt >= 40])
    z_rows, a_rows = [], []
    for w_idx, held_wf in enumerate(workflows):
        rng_cal = np.random.default_rng(40000 + w_idx)
        src = d[d["Workflow_ID"] != held_wf]
        te = d[d["Workflow_ID"] == held_wf].reset_index(drop=True)
        cal_wfs = set(rng_cal.choice(sorted(src["Workflow_ID"].unique()), size=8, replace=False))
        fit_df = src[~src["Workflow_ID"].isin(cal_wfs)].reset_index(drop=True)
        cal_df = src[src["Workflow_ID"].isin(cal_wfs)].reset_index(drop=True)

        q_homo = conformal_quantile(cal_df["target_underest"].to_numpy(dtype=float), alpha)
        cqr_lin_s = BifactorCrossFitCQR(alpha=alpha, learner="Linear", mode="1D_Full", base_quantile=0.82, seed=42).fit(
            fit_df, cal_df, obs_single_cols, "target_underest", "Workflow_ID", "Compound", "murcko_scaffold", [0]
        )
        cqr_lin = BifactorCrossFitCQR(alpha=alpha, learner="Linear", mode="1D_Full", base_quantile=0.82, seed=42).fit(
            fit_df, cal_df, obs_multi_cols, "target_underest", "Workflow_ID", "Compound", "murcko_scaffold", [0, 6, 10]
        )
        cqr_tree = BifactorCrossFitCQR(alpha=alpha, learner="Tree", mode="1D_Full", base_quantile=0.82, seed=42).fit(
            fit_df, cal_df, obs_multi_cols, "target_underest", "Workflow_ID", "Compound", "murcko_scaffold", [0, 6, 10]
        )

        y_u = te["target_underest"].to_numpy(dtype=float)
        log_rf = te["log_rf"].to_numpy(dtype=float)
        true_M = te["eval_conc_M"].to_numpy(dtype=float)

        for m_name, b_log in [
            ("Homoscedastic_CP", np.full(len(te), q_homo)),
            ("Watchlist_Linear_SingleEst_m0", cqr_lin_s.predict_zero_anchor(te, obs_single_cols)),
            ("Watchlist_Linear_MultiEst_m0", cqr_lin.predict_zero_anchor(te, obs_multi_cols)),
            ("Watchlist_Tree_MultiEst_m0", cqr_tree.predict_zero_anchor(te, obs_multi_cols)),
        ]:
            ucl_M = 10.0 ** (log_rf + b_log)
            z_rows.append(
                {
                    "Workflow_ID": held_wf,
                    "method": m_name,
                    "anchor_m": 0,
                    "coverage": float(np.mean(y_u <= b_log)),
                    "median_UCL_over_True": float(np.median(ucl_M / true_M)),
                }
            )

        uniq_c = sorted(te["Compound"].unique())
        for m_anc in [6, 10]:
            for s_r in range(5):
                rng_p = np.random.default_rng(60000 + s_r * 100 + w_idx)
                anc_c = set(rng_p.choice(uniq_c, size=m_anc, replace=False))
                te_anc, te_ev = te[te["Compound"].isin(anc_c)], te[~te["Compound"].isin(anc_c)]
                b_log = cqr_tree.predict_single_panel_anchored(te_ev, te_anc, obs_multi_cols, "target_underest", m_anc)
                ucl_M = 10.0 ** (te_ev["log_rf"].to_numpy(float) + b_log)
                a_rows.append(
                    {
                        "Workflow_ID": held_wf,
                        "panel_seed": s_r,
                        "method": f"Watchlist_SinglePanel_Anchor_m{m_anc}",
                        "anchor_m": m_anc,
                        "coverage": float(np.mean(te_ev["target_underest"].to_numpy(float) <= b_log)),
                        "median_UCL_over_True": float(np.median(ucl_M / te_ev["eval_conc_M"].to_numpy(float))),
                    }
                )

    z_df = pd.DataFrame(z_rows)
    a_df = pd.DataFrame(a_rows)
    out = []
    for (m_name, m_anc), g in z_df.groupby(["method", "anchor_m"]):
        out.append(
            {
                "method": m_name,
                "anchor_m": int(m_anc),
                "n_workflows": int(g["Workflow_ID"].nunique()),
                "macro_coverage": float(g["coverage"].mean()),
                "worst_workflow_coverage": float(g["coverage"].min()),
                "frac_workflows_ge_85pct": float(np.mean(g["coverage"] >= 0.85)),
                "median_UCL_over_True": float(g["median_UCL_over_True"].median()),
            }
        )
    for (m_name, m_anc), g in a_df.groupby(["method", "anchor_m"]):
        by_s = g.groupby("panel_seed").agg(
            macro=("coverage", "mean"),
            worst=("coverage", "min"),
            ge85=("coverage", lambda s: float(np.mean(s >= 0.85))),
            med_u=("median_UCL_over_True", "median"),
        )
        out.append(
            {
                "method": m_name,
                "anchor_m": int(m_anc),
                "n_workflows": int(g["Workflow_ID"].nunique()),
                "macro_coverage": float(by_s["macro"].mean()),
                "worst_workflow_coverage": float(by_s["worst"].mean()),
                "frac_workflows_ge_85pct": float(by_s["ge85"].mean()),
                "median_UCL_over_True": float(by_s["med_u"].mean()),
            }
        )
    return pd.DataFrame(out).sort_values("median_UCL_over_True").reset_index(drop=True)


def evaluate_retrospective_threshold_screening(pred_df: pd.DataFrame, n_boot: int = 200) -> pd.DataFrame:
    """Retrospective empirical evaluation across illustrative molar thresholds with workflow-cluster bootstrap CIs."""
    thresholds = np.geomspace(5e-8, 1.2e-6, 12)
    rng = np.random.default_rng(20261118)
    rows = []
    for m_name, g in pred_df.groupby("method"):
        wfs = sorted(g["Workflow_ID"].unique())
        wf_groups = {w: gw for w, gw in g.groupby("Workflow_ID")}
        t_true = g["true_M"].to_numpy(dtype=float)
        t_ucl = g["ucl_M"].to_numpy(dtype=float)

        for th in thresholds:
            exceed = t_true >= th
            compliant = t_true < th
            if exceed.sum() < 40 or compliant.sum() < 40:
                continue
            cleared = t_ucl < th
            fcr = float(np.mean(cleared[exceed]))
            cfp = float(np.mean(cleared[compliant]) * 100.0)

            boot_fcr = []
            for _ in range(n_boot):
                sampled_wfs = rng.choice(wfs, size=len(wfs), replace=True)
                b_ex_num, b_ex_den = 0, 0
                for sw in sampled_wfs:
                    gw = wf_groups[sw]
                    gt = gw["true_M"].to_numpy(dtype=float)
                    gu = gw["ucl_M"].to_numpy(dtype=float)
                    ex_m = gt >= th
                    b_ex_den += int(ex_m.sum())
                    b_ex_num += int((gu[ex_m] < th).sum())
                if b_ex_den > 0:
                    boot_fcr.append(b_ex_num / b_ex_den)

            rows.append(
                {
                    "method": m_name,
                    "threshold_M": float(th),
                    "n_true_exceedances": int(exceed.sum()),
                    "n_true_compliant": int(compliant.sum()),
                    "empirical_false_clearance_rate": fcr,
                    "fcr_cluster_ci95_low": float(np.quantile(boot_fcr, 0.025)) if boot_fcr else fcr,
                    "fcr_cluster_ci95_high": float(np.quantile(boot_fcr, 0.975)) if boot_fcr else fcr,
                    "compliant_screening_filtering_pct": cfp,
                }
            )
    return pd.DataFrame(rows)


def compute_norman_paired_bootstrap(screen_preds: pd.DataFrame, n_boot: int = 2000, seed: int = 20261119) -> pd.DataFrame:
    """Compute paired two-way (39 workflows x 22 evaluable scaffold labels) pigeonhole bootstrap 95% CIs."""
    rng = np.random.default_rng(seed)
    z = screen_preds[screen_preds["anchor_m"] == 0].copy()
    wfs = sorted(z["Workflow_ID"].unique())
    scafs = sorted(z["murcko_scaffold"].unique())
    wf_to_i = {w: i for i, w in enumerate(wfs)}
    sc_to_j = {s: j for j, s in enumerate(scafs)}
    n_w, n_s = len(wfs), len(scafs)

    all_methods = [
        "2D_Linear_SingleEst_m0",
        "2D_Linear_MultiEst_m0",
        "1D_Linear_SingleEst",
        "1D_Linear_MultiEst",
        "1D_Tree_MultiEst",
        "CalPanel_NegControl",
        "CovMatched_Static",
        "Homoscedastic_CP",
        "Static_10x",
    ]

    z_sorted = z[z["method"].isin(all_methods)].sort_values(["method", "Workflow_ID", "Sample", "Compound"])
    base_sub = z_sorted[z_sorted["method"] == "2D_Linear_SingleEst_m0"].reset_index(drop=True)
    wf_idx = base_sub["Workflow_ID"].map(wf_to_i).to_numpy(dtype=int)
    sc_idx = base_sub["murcko_scaffold"].map(sc_to_j).to_numpy(dtype=int)

    cov_mat: dict[str, np.ndarray] = {}
    rat_mat: dict[str, np.ndarray] = {}
    pt_macro: dict[str, float] = {}
    pt_med_rat: dict[str, float] = {}
    for m in all_methods:
        sub = z_sorted[z_sorted["method"] == m].reset_index(drop=True)
        cov_mat[m] = sub["covered"].to_numpy(dtype=float)
        rat_mat[m] = sub["ucl_over_true"].to_numpy(dtype=float)
        g_wf = sub.groupby("Workflow_ID")
        pt_macro[m] = float(g_wf["covered"].mean().mean() * 100.0)
        pt_med_rat[m] = float(g_wf["ucl_over_true"].median().median())

    def _weighted_wf_stats(c_arr: np.ndarray, r_arr: np.ndarray, obs_w: np.ndarray, wf_mult: np.ndarray) -> tuple[float, float]:
        wf_covs = []
        wf_meds = []
        for wi in range(n_w):
            if wf_mult[wi] <= 0:
                continue
            mask = wf_idx == wi
            w_sub = obs_w[mask]
            w_sum = w_sub.sum()
            if w_sum <= 0:
                continue
            c_sub = c_arr[mask]
            r_sub = r_arr[mask]
            cov_w = float(np.dot(w_sub, c_sub) / w_sum)
            order = np.argsort(r_sub)
            r_ord = r_sub[order]
            cw = np.cumsum(w_sub[order]) / w_sum
            med_w = float(r_ord[min(int(np.searchsorted(cw, 0.5)), len(r_ord) - 1)])
            for _ in range(int(wf_mult[wi])):
                wf_covs.append(cov_w)
                wf_meds.append(med_w)
        return float(np.mean(wf_covs) * 100.0), float(np.median(wf_meds))

    b_macro: dict[str, list[float]] = {m: [] for m in all_methods}
    b_rat: dict[str, list[float]] = {m: [] for m in all_methods}
    for _ in range(n_boot):
        wf_mult = np.bincount(rng.integers(0, n_w, size=n_w), minlength=n_w)
        sc_mult = np.bincount(rng.integers(0, n_s, size=n_s), minlength=n_s).astype(float)
        obs_w = sc_mult[sc_idx]
        if obs_w.sum() <= 0:
            continue
        for m in all_methods:
            mc, mr = _weighted_wf_stats(cov_mat[m], rat_mat[m], obs_w, wf_mult)
            b_macro[m].append(mc)
            b_rat[m].append(mr)

    out_rows = []
    for focal in ["2D_Linear_SingleEst_m0", "2D_Linear_MultiEst_m0"]:
        f_c = np.asarray(b_macro[focal])
        f_r = np.asarray(b_rat[focal])
        out_rows.append(
            {
                "comparison_type": "Marginal_TwoWay_Cluster_CI",
                "focal_method": focal,
                "reference_method": "None",
                "focal_macro_cov_pct": pt_macro[focal],
                "ref_macro_cov_pct": np.nan,
                "delta_or_level_cov_pct": pt_macro[focal],
                "cov_ci95_low": float(np.quantile(f_c, 0.025)),
                "cov_ci95_high": float(np.quantile(f_c, 0.975)),
                "focal_median_UCL_over_True": pt_med_rat[focal],
                "ref_median_UCL_over_True": np.nan,
                "delta_or_level_UCL_over_True": pt_med_rat[focal],
                "ucl_ratio_ci95_low": float(np.quantile(f_r, 0.025)),
                "ucl_ratio_ci95_high": float(np.quantile(f_r, 0.975)),
            }
        )

    contrasts = [
        ("2D_Linear_SingleEst_m0", "1D_Linear_SingleEst"),
        ("2D_Linear_SingleEst_m0", "1D_Linear_MultiEst"),
        ("2D_Linear_SingleEst_m0", "1D_Tree_MultiEst"),
        ("2D_Linear_SingleEst_m0", "CalPanel_NegControl"),
        ("2D_Linear_SingleEst_m0", "CovMatched_Static"),
        ("2D_Linear_SingleEst_m0", "Homoscedastic_CP"),
        ("2D_Linear_SingleEst_m0", "Static_10x"),
        ("2D_Linear_MultiEst_m0", "2D_Linear_SingleEst_m0"),
        ("2D_Linear_MultiEst_m0", "1D_Linear_MultiEst"),
    ]
    for focal, ref in contrasts:
        f_c, f_r = np.asarray(b_macro[focal]), np.asarray(b_rat[focal])
        r_c, r_r = np.asarray(b_macro[ref]), np.asarray(b_rat[ref])
        dc = f_c - r_c
        dr = f_r - r_r
        out_rows.append(
            {
                "comparison_type": "Paired_TwoWay_Cluster_Diff",
                "focal_method": focal,
                "reference_method": ref,
                "focal_macro_cov_pct": pt_macro[focal],
                "ref_macro_cov_pct": pt_macro[ref],
                "delta_or_level_cov_pct": pt_macro[focal] - pt_macro[ref],
                "cov_ci95_low": float(np.quantile(dc, 0.025)),
                "cov_ci95_high": float(np.quantile(dc, 0.975)),
                "focal_median_UCL_over_True": pt_med_rat[focal],
                "ref_median_UCL_over_True": pt_med_rat[ref],
                "delta_or_level_UCL_over_True": pt_med_rat[focal] - pt_med_rat[ref],
                "ucl_ratio_ci95_low": float(np.quantile(dr, 0.025)),
                "ucl_ratio_ci95_high": float(np.quantile(dr, 0.975)),
            }
        )
    return pd.DataFrame(out_rows)


def write_model_and_split_crosswalk(aud_dir: Path) -> None:
    crosswalk = [
        ("NORMAN Double-OOD", "CalPanel_NegControl", "Calibration-Panel Quantile Negative Control", "39 workflows x 5 outer scaffold folds (22 scaffolds)", "8 cal workflows (scaffold-excluded; panel prior only)", "Exact (1-alpha) quantile of cal_df eval_conc_M (zero peak/RF/features)", "Exact k-th order statistic", "Constant molar panel quantile"),
        ("NORMAN reference concentrations", "cqr1", "Point-estimate-only upper bound", "Same 39 workflows x five scaffold folds as cqr8", "30 fit workflows x four inner scaffold folds + 8 cal workflows", "One predictor: log10(RandFor-IE); standardized L1 quantile regression (beta=.82, alpha=.02)", "Source residuals against S8c or S2a, matching the stated fit reference", "Four-model mean + finite-sample upper residual quantile"),
        ("NORMAN Double-OOD", "CovMatched_Static", "Source Coverage-Matched Static Multiplier", "39 workflows x 5 outer scaffold folds (22 scaffolds)", "Target evaluated on 8 cal workflows; multiplier fitted across 38 source workflows (outer test WF & scaffolds excluded)", "Constant multiplier matched to 2D Single-Est cal-workflow macro-coverage", "Two-step source calibration (outer-test-independent)", "M_cm x C_RF"),
        ("NORMAN Double-OOD", "1D_Tree_MultiEst", "1D Tree CQR (Multi-Est.)", "39 workflows x 5 outer scaffold folds (22 scaffolds)", "30 fit + 8 cal workflows (shared source scaffolds)", "HistGradientBoosting quantile (beta=0.82)", "Single model", "Single model + pad"),
        ("NORMAN Double-OOD", "1D_Linear_SingleEst", "1D Linear CQR (Single-Est.)", "39 workflows x 5 outer scaffold folds (22 scaffolds)", "30 fit + 8 cal workflows (shared source scaffolds)", "L1-penalized QuantileRegressor (beta=0.82, alpha=0.02)", "Single model", "Single model + pad"),
        ("NORMAN Double-OOD", "1D_Linear_MultiEst", "1D Linear CQR (Multi-Est.)", "39 workflows x 5 outer scaffold folds (22 scaffolds)", "30 fit + 8 cal workflows (shared source scaffolds)", "L1-penalized QuantileRegressor (beta=0.82, alpha=0.02)", "Single model", "Single model + pad"),
        ("NORMAN Double-OOD", "1D_RandomFoldEnsemble_Linear", "1D 4-Fold Random-Subset Linear CQR", "39 workflows x 5 outer scaffold folds (22 scaffolds)", "4 random 75% row subsets on 30 fit workflows + 8 cal workflows", "L1-penalized QuantileRegressor (beta=0.82)", "4-model arithmetic mean", "4-model arithmetic mean + pad"),
        ("NORMAN Double-OOD", "Static_5x", "Static 5x Multiplier", "39 workflows x 5 outer scaffold folds (22 scaffolds)", "None (heuristic factor)", "None", "None", "5 x C_RF"),
        ("NORMAN Double-OOD", "Static_10x", "Static 10x Multiplier", "39 workflows x 5 outer scaffold folds (22 scaffolds)", "None (heuristic factor)", "None", "None", "10 x C_RF"),
        ("NORMAN Double-OOD", "Homoscedastic_CP", "Homoscedastic Split-CP", "39 workflows x 5 outer scaffold folds (22 scaffolds)", "8 cal workflows (scaffold-excluded)", "Constant zero base", "Exact k-th order statistic", "Constant pad"),
        ("NORMAN Double-OOD", "2D_Linear_SingleEst_m0", "2D Linear Single-Est. CQR (Primary)", "39 workflows x 5 outer scaffold folds (22 scaffolds)", "30 fit workflows x 4 inner scaffold folds + 8 cal workflows", "L1-penalized QuantileRegressor (beta=0.82)", "Held-out scaffold fold model", "4-model arithmetic mean + pad"),
        ("NORMAN Double-OOD", "2D_Linear_MultiEst_m0", "2D Linear Multi-Est. CQR (Auxiliary)", "39 workflows x 5 outer scaffold folds (22 scaffolds)", "30 fit workflows x 4 inner scaffold folds + 8 cal workflows", "L1-penalized QuantileRegressor (beta=0.82)", "Held-out scaffold fold model", "4-model arithmetic mean + pad"),
        ("NORMAN Double-OOD", "2D_ScaffoldCrossFit_SingleFoldTest", "2D Linear Single-Fold Test Diagnostic", "39 workflows x 5 outer scaffold folds (22 scaffolds)", "30 fit workflows x 4 inner scaffold folds + 8 cal workflows", "L1-penalized QuantileRegressor (beta=0.82)", "Held-out scaffold fold model", "Fold-0 model only + pad"),
        ("NORMAN Double-OOD", "2D_SinglePanel_Anchor_m6", "2D Fold-Anchor CQR (m = 6, exploratory)", "39 workflows x 5 outer scaffold folds x 5 seeds", "Compound-median anchor residuals per outer fold", "L1-penalized QuantileRegressor (beta=0.82) + EB studentization (kappa0=6, nu0=12)", "12 pseudo-anchor draws per cal workflow", "4-model mean + shrunk loc + stud_q * scale"),
        ("NORMAN Double-OOD", "2D_SinglePanel_Anchor_m10", "2D Fold-Anchor CQR (m = 10, exploratory)", "39 workflows x 5 outer scaffold folds x 5 seeds", "Compound-median anchor residuals per outer fold", "L1-penalized QuantileRegressor (beta=0.82) + EB studentization (kappa0=6, nu0=12)", "12 pseudo-anchor draws per cal workflow", "4-model mean + shrunk loc + stud_q * scale"),
        ("NORMAN Screening", "2D_Linear_SingleEst_m0_95UCL", "2D Linear Single-Est. CQR (95% UCL)", "39 workflows x 5 outer scaffold folds (22 scaffolds)", "30 fit workflows x 4 inner scaffold folds + 8 cal workflows", "L1-penalized QuantileRegressor (beta=0.92, alpha_target=0.05)", "Held-out scaffold fold model", "4-model arithmetic mean + 95% pad"),
        ("NORMAN Screening", "2D_Linear_MultiEst_m0_95UCL", "2D Linear Multi-Est. CQR (95% UCL)", "39 workflows x 5 outer scaffold folds (22 scaffolds)", "30 fit workflows x 4 inner scaffold folds + 8 cal workflows", "L1-penalized QuantileRegressor (beta=0.92, alpha_target=0.05)", "Held-out scaffold fold model", "4-model arithmetic mean + 95% pad"),
        ("Kruve reported log response", "Naive_Split_CP_PairedSubset", "Unanchored Split-CP (Paired Non-Anchor Subset)", "N=11 LOLO / N=8 Study x Scaffold OOD", "5 source calibration studies", "HistGradientBoostingRegressor (depth=6, trees=180)", "Pooled |r| exact quantile", "y_hat +/- q_naive on identical non-anchor set"),
        ("Kruve reported log response", "Location_Anchor_CP", "Location-Only Anchor CP", "N=11 LOLO / N=8 Study x Scaffold OOD", "m unique InChIKey14 compounds per study", "HistGradientBoostingRegressor + median offset", "12 pseudo-anchor draws per cal study", "y_hat + median(r_anc) +/- q_loc"),
        ("Kruve reported log response", "Location_Scale_Anchor_CP", "Location-Scale Anchor CP (LSA-CP)", "N=11 LOLO / N=8 Study x Scaffold OOD", "m unique InChIKey14 compounds per study", "HistGradientBoostingRegressor + median loc & hybrid MAD/RMS EB scale (nu0=5)", "12 pseudo-anchor draws per cal study", "y_hat + median(r_anc) +/- q_stud * psi_hat"),
        ("Kruve reported log response", "Draw_Matched_No_Anchor", "Draw-matched unadjusted prediction interval", "Same target rows and selected panel for each paired method", "Same source evaluation draws and study weighting as adjusted methods", "HistGradientBoostingRegressor, unadjusted target point prediction", "Finite-sample absolute residual quantile with matched sampling", "Predicted reported log response +/- matched quantile"),
        ("Kruve reported log response", "Affine_Anchor_CP", "Affine-adjusted prediction interval", "Same target rows and selected panel for each paired method", "m distinct compounds; one archived row per compound", "HistGradientBoostingRegressor plus OLS intercept and slope from target anchors", "Absolute residual quantile from matched source draws", "Affine-adjusted prediction +/- quantile in reported log-response units"),
        ("Kruve reported log response", "Cross_Study_TargetInstrumentPolarity_Sensitivity", "Target instrument and polarity sensitivity", "Target publication held out; restrict its target rows to one instrument/polarity group", "Ten distinct anchors in eligible groups with at least fourteen compounds", "Same transfer model; remaining experimental conditions can vary", "Source calibration as in paired publication transfer", "Evaluate non-anchor rows in the same target instrument/polarity group"),
        ("Table-Absence Ranking", "Polarity_Mass_Rule", "Polarity/Mass Heuristic Rule", "NORMAN (40 WFs / 25 unstratified scaffold panels) & Wong (E1 / E2)", "Parameter-free rule", "Weighted low logP + low MW + acid/weak-base rule", "None", "Within-run mergesort rank"),
        ("Table-Absence Ranking", "Window_KruveResponse_NoQC", "Shared-list ranking without QC", "40 NORMAN held-out workflows; three symmetric six-compound QC panels", "Fit on remaining workflows; remove six QC compounds at training and evaluation", "HistGradientBoostingClassifier (100 iterations, depth=4, min leaf=25, L2=2, seed=42)", "None", "Quantitative-table absence probability"),
        ("Table-Absence Ranking", "RPLC_Window_Only", "RPLC-MS Window Model", "Five NORMAN scaffold partitions x five folds; Wong E2 three held-out labs x five scaffold folds", "Target scaffold excluded from fitting", "Standardized L2 logistic regression (C=0.30, max_iter=500) on window descriptors", "None", "Table absence probability"),
        ("Table-Absence Ranking", "Window_plus_KruveResponse_NonOracle", "Window and fixed-condition response ranking", "Five NORMAN scaffold partitions x five folds", "Target scaffold and connectivity excluded from response prediction", "Standardized L2 logistic regression (C=0.30, max_iter=500) plus Liigand predicted response (ESI+, XCT, 80% MeCN, pH 2.70)", "None", "Quantitative-table absence probability"),
        ("Table-Absence Ranking", "NORMAN_ZeroShot_Window_KruveResponse", "Transferred window and response model", "NORMAN aqueous suspects to 778 disjoint Wong entries", "Fit on NORMAN reported table; no Wong labels", "Standardized L2 logistic regression (C=0.30, max_iter=500) plus fixed-condition Liigand response", "None", "Wong closed-list detection-absence ranking"),
    ]
    pd.DataFrame(
        crosswalk,
        columns=["benchmark_family", "csv_internal_key", "publication_name", "outer_split", "inner_or_calibration_split", "learner_and_hyperparameters", "calibration_scoring", "test_prediction_rule"],
    ).to_csv(aud_dir / "model_and_split_crosswalk.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references-only", action="store_true", help="Recompute only the paired table-reference analysis.")
    parser.add_argument("--partition-decisions-only", action="store_true",
                        help="Recompute five threshold-decision partitions for the three main comparison rules.")
    parser.add_argument("--malm2026-l39-only", action="store_true",
                        help="Recompute Malm2026_L39_10xDilutionCorrected_39Wfs rows in exp2_malm2026_version_sensitivity.csv.")
    parser.add_argument("--jobs", type=int, choices=range(1,9),
                        help="Parallel workers for the reference and partition fits (1 through 8; defaults to 1 and 4, respectively).")
    parser.add_argument("--example", action="store_true", help="Refit one S8c benchmark fold and print one held-out example as CSV.")
    parser.add_argument("--example-input", type=Path, help="Predict a CSV with RandFor-IE (M), matrix (HPLC/tap/surface), logP, bpKa, apKa, mz, tpsa and murcko_scaffold.")
    parser.add_argument("--workflow", default="L1", help="Held-out workflow for the prediction example.")
    parser.add_argument("--fold", type=int, choices=range(5), default=0, help="Held-out scaffold fold for the prediction example.")
    args = parser.parse_args()
    proc_dir = ROOT / "data" / "processed"
    tab_dir = ROOT / "results" / "tables"
    aud_dir = ROOT / "results" / "audits"
    tab_dir.mkdir(parents=True, exist_ok=True)
    aud_dir.mkdir(parents=True, exist_ok=True)

    df_rep = pd.read_csv(proc_dir / "malm2024_qnta_reported.csv", low_memory=False)
    d, obs_single_cols, obs_multi_cols, qnta_meta = prepare_observable_qnta_df(df_rep)
    if args.example or args.example_input is not None:
        print(prediction_example(d, obs_single_cols, args.workflow, args.fold, args.example_input).to_csv(index=False), end="")
        return
    if args.malm2026_l39_only:
        ver_methods = ["Homoscedastic_CP", "1D_Linear_SingleEst", "1D_Linear_MultiEst", "2D_Linear_SingleEst_m0", "2D_Linear_MultiEst_m0"]
        rep_corr = df_rep.copy()
        for mcol in ["RandFor-IE", "Structural similarity", "Close eluting", "Parent - TP"]:
            if mcol in rep_corr.columns:
                mask39 = rep_corr["Laboratory"] == "L39"
                rep_corr.loc[mask39, mcol] = pd.to_numeric(rep_corr.loc[mask39, mcol], errors="coerce") * 10.0
        upd_rows = pd.DataFrame(
            _evaluate_malm2026_variant("Malm2026_L39_10xDilutionCorrected_39Wfs", rep_corr, obs_single_cols, obs_multi_cols, ver_methods, jobs=args.jobs or 8)
        )
        ver_path = tab_dir / "exp2_malm2026_version_sensitivity.csv"
        existing = pd.read_csv(ver_path)
        out_list = []
        replaced = False
        for _, r in existing.iterrows():
            if r["source_version_variant"] == "Malm2026_L39_10xDilutionCorrected_39Wfs":
                if not replaced:
                    out_list.append(upd_rows)
                    replaced = True
            else:
                out_list.append(pd.DataFrame([r]))
        merged = pd.concat(out_list, ignore_index=True)
        merged.to_csv(ver_path, index=False)
        print(upd_rows.to_string(index=False))
        return
    partition_file = tab_dir / "exp2_partition_stability_seeds.csv"
    if args.partition_decisions_only:
        focused = partition_statistics(d, obs_single_cols, obs_multi_cols, args.jobs or 4)
        if partition_file.exists():
            full = refresh_decision_rows(pd.read_csv(partition_file), focused)
            full.to_csv(partition_file, index=False)
        focused.to_csv(tab_dir / "exp2_partition_decisions.csv", index=False)
        print(focused.to_string(index=False))
        return
    run_reference_analysis(d, obs_single_cols, ROOT / "data" / "raw", tab_dir, aud_dir, args.jobs or 1)
    if args.references_only:
        return

    dood_summary, dood_per_wf, screen_preds, z95_df, oof_act_df, fold_audit_df, fold_audit = evaluate_double_ood_qnta(
        d, obs_single_cols, obs_multi_cols, alpha=0.10, n_anchor_seeds=5
    )
    dood_summary.to_csv(tab_dir / "exp2_double_ood_summary.csv", index=False)
    dood_per_wf.to_csv(tab_dir / "exp2_double_ood_per_lab.csv", index=False)
    fold_audit_df.to_csv(tab_dir / "exp2_double_ood_fold_audit.csv", index=False)

    reg_df = evaluate_retrospective_threshold_screening(screen_preds, n_boot=200)
    reg95_df = evaluate_retrospective_threshold_screening(z95_df, n_boot=200)
    reg_all = pd.concat([reg_df, reg95_df], ignore_index=True)
    reg_all.to_csv(tab_dir / "exp2_regulatory_screening_curve.csv", index=False)

    act_df, loso_df = compute_tail_action_matched_and_loso(screen_preds, z95_df, oof_act_df)
    act_df.to_csv(tab_dir / "exp2_tail_and_action_matched_audit.csv", index=False)
    loso_df.to_csv(tab_dir / "exp2_tail_scaffold_loso.csv", index=False)

    pert_df, ver_df = compute_perturbation_and_malm2026_sensitivity(df_rep, screen_preds, z95_df, obs_single_cols, obs_multi_cols)
    pert_df.to_csv(tab_dir / "exp2_perturbation_consistency.csv", index=False)
    ver_df.to_csv(tab_dir / "exp2_malm2026_version_sensitivity.csv", index=False)

    watch_summary = evaluate_watchlist_lolo(d, obs_single_cols, obs_multi_cols, alpha=0.10)
    watch_summary.to_csv(tab_dir / "exp2_watchlist_lolo_summary.csv", index=False)

    paired_ci_df = compute_norman_paired_bootstrap(screen_preds, n_boot=2000, seed=20261119)
    paired_ci_df.to_csv(tab_dir / "exp2_paired_uncertainty_intervals.csv", index=False)

    part_stab_df = partition_statistics(d, obs_single_cols, obs_multi_cols, jobs=args.jobs or 4, primary_predictions=screen_preds)
    part_stab_df.to_csv(partition_file, index=False)

    write_model_and_split_crosswalk(aud_dir)
    audit_out = {**qnta_meta, **fold_audit, "observable_features_only": True, "oracle_is_low_conc_used": False}
    (aud_dir / "exp2_qnta_audit.json").write_text(json.dumps(audit_out, indent=2), encoding="utf-8")

    print("Concentration bounds for held-out workflows and scaffolds")
    print(dood_summary.to_string(index=False))


if __name__ == "__main__":
    main()
