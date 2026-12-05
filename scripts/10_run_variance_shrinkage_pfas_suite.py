"""Stage 10: Run comprehensive multi-paradigm variance decomposition, shrinkage attenuation audit, finite-calibrant guarantee curves, negative-mode PFAS validation, and full-grid fallback routing."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import os
import sys
from pathlib import Path

os.environ["LOKY_MAX_CPU_COUNT"] = "4"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor
from sklearn.preprocessing import StandardScaler

from src.conformal_risk import BifactorCrossFitCQR, conformal_quantile
from src.norman_reference import blocks_for_workflow, eligible_workflows
from src.variance_and_calibration import (
    attenuation_shrinkage_metrics,
    empirical_batch_calibrant_curve,
    exact_beta_calibrant_law,
    orthogonal_two_way_variance_decomposition,
    workload_matched_multiplier_contrast,
)


def run_seven_paradigm_variance_decomposition(root: Path) -> pd.DataFrame:
    """Sequential orthogonal two-way variance decomposition across all 4 NORMAN ESI+ estimators and all 3 EPA-Kruve ESI- PFAS estimators."""
    rows = []
    for rset_label, fname in [("NORMAN_Reported_ESI+", "malm2024_qnta_reported.csv"), ("NORMAN_Reprocessed_ESI+", "malm2024_qnta_reprocessed.csv")]:
        df_n = pd.read_csv(root / "data" / "processed" / fname, low_memory=False)
        df_n["tier"] = df_n["Sample"].astype(str).str[-1]
        for est in ["RandFor-IE", "Structural similarity", "Close eluting", "MLR-IE"]:
            vals = pd.to_numeric(df_n[est], errors="coerce").copy()
            if "Reported" in rset_label and est in ("RandFor-IE", "Structural similarity", "Close eluting", "Parent - TP"):
                vals.loc[df_n["Workflow_ID"] == "L39"] *= 10.0
            mask = vals.notna() & (vals > 0) & df_n["eval_conc_M"].notna() & (df_n["eval_conc_M"] > 0)
            if "Reported" in rset_label and est == "RandFor-IE":
                mask = mask & (df_n["Workflow_ID"] != "L41")
            sub = df_n[mask].copy()
            sub["err"] = np.log10(sub["eval_conc_M"].astype(float)) - np.log10(vals.loc[sub.index].astype(float))
            res = orthogonal_two_way_variance_decomposition(
                sub, "err", "Workflow_ID", "Compound", "eval_conc_M",
                tier_col="tier", n_boot=400 if "Reported" in rset_label else 200, seed=20261203
            )
            res["group_b_seq_pct"] = float(res["additive_pct"] - res["group_a_marg_pct"])
            res["cohort"] = rset_label
            res["estimator"] = est
            res["axis_a_name"] = "Workflow"
            res["axis_b_name"] = "Compound"
            rows.append(res)

    pfas = pd.read_csv(root / "data" / "processed" / "pu2025_pfas_matrix_qnta.csv", low_memory=False)
    for col, est_name in [
        ("IEreg_Best_ng_g", "Kruve IEreg (ESI-)"),
        ("BRFglob_Best_ng_g", "EPA BRFglobal (ESI-)"),
        ("BRFexp_Best_ng_g", "EPA BRFexpert (ESI-)"),
    ]:
        vals = pd.to_numeric(pfas[col], errors="coerce")
        sub = pfas[vals.notna() & (vals > 0) & pfas["True_ng_g"].notna() & (pfas["True_ng_g"] > 0)].copy()
        sub["err"] = np.log10(sub["True_ng_g"].astype(float)) - np.log10(vals.loc[sub.index].astype(float))
        res = orthogonal_two_way_variance_decomposition(
            sub, "err", "Matrix", "Native_ID", "True_ng_g", tier_col=None, n_boot=400, seed=20261204
        )
        res["group_b_seq_pct"] = float(res["additive_pct"] - res["group_a_marg_pct"])
        res["cohort"] = "EPA_Kruve_PFAS_ESI-"
        res["estimator"] = est_name
        res["axis_a_name"] = "Matrix"
        res["axis_b_name"] = "PFAS"
        rows.append(res)

    out_df = pd.DataFrame(rows)
    cols_order = [
        "cohort", "estimator", "n_rows", "n_group_a", "n_group_b", "axis_a_name", "axis_b_name",
        "sd_log10", "p90_abs_fold", "p90_underest_fold",
        "group_a_marg_pct", "group_b_seq_pct", "group_b_marg_pct", "additive_pct", "interaction_pct",
        "within_pct", "within_tier_pct", "marginal_conc_r2_pct",
        "interaction_pct_ci_low", "interaction_pct_ci_high",
        "group_b_pct_ci_low", "group_b_pct_ci_high",
        "conc_r2_ci_low", "conc_r2_ci_high",
    ]
    out_df = out_df[cols_order]
    out_df.to_csv(root / "results" / "tables" / "exp5a_variance_decomposition_7paradigms.csv", index=False)
    return out_df


def _eval_one_est_shrinkage(args: tuple[Path, str]) -> dict:
    root, est = args
    df_n = pd.read_csv(root / "data" / "processed" / "malm2024_qnta_reported.csv", low_memory=False)
    vals = pd.to_numeric(df_n[est], errors="coerce")
    sub = df_n[vals.notna() & (vals > 0) & df_n["eval_conc_M"].notna() & (df_n["eval_conc_M"] > 0)].copy()
    wf_cnts = sub["Workflow_ID"].value_counts()
    wfs = sorted(wf_cnts[wf_cnts >= 40].index.tolist())
    sub = sub[sub["Workflow_ID"].isin(wfs)].reset_index(drop=True)
    sub["log_est"] = np.log10(pd.to_numeric(sub[est], errors="coerce").astype(float))
    sub["log_ref"] = np.log10(sub["eval_conc_M"].astype(float))

    global_att = attenuation_shrinkage_metrics(sub["log_ref"].to_numpy(), sub["log_est"].to_numpy())
    pred_chunks = []
    gammas_fold = []
    for wi in range(len(wfs)):
        for _, test, _, _, fit, cal in blocks_for_workflow(sub, wfs, wi):
            if len(fit) < 50 or len(cal) < 20:
                continue
            lf = fit["log_est"].to_numpy()
            ef = (fit["log_ref"] - fit["log_est"]).to_numpy()
            lc = cal["log_est"].to_numpy()
            ec = (cal["log_ref"] - cal["log_est"]).to_numpy()
            lt = test["log_est"].to_numpy()

            sc = StandardScaler().fit(lf[:, None])
            qr = QuantileRegressor(quantile=0.82, alpha=0.02, solver="highs").fit(sc.transform(lf[:, None]), ef)
            q_slope = float(qr.coef_[0] / sc.scale_[0])
            gammas_fold.append(1.0 + q_slope)

            pad_sh = conformal_quantile(ec - qr.predict(sc.transform(lc[:, None])), 0.10)
            pad_se = conformal_quantile(ec, 0.10)

            r = test[["Workflow_ID", "Sample", "Compound", "murcko_scaffold", "eval_conc_M", "log_est"]].copy()
            r["u_shrink"] = 10.0 ** (lt + qr.predict(sc.transform(lt[:, None])) + pad_sh)
            r["u_se_mult"] = 10.0 ** (lt + pad_se)
            pred_chunks.append(r)

    p_est = pd.concat(pred_chunks, ignore_index=True)
    sa = p_est["Sample"].str.endswith("a")
    sb = p_est["Sample"].str.endswith("b")
    ref = p_est["eval_conc_M"]

    def _dil_med(col_name: str) -> float:
        piv = p_est.assign(tier=p_est["Sample"].str[-1], mat=p_est["Sample"].str[:-1], v=p_est[col_name]).pivot(
            index=["Workflow_ID", "Compound", "mat"], columns="tier", values="v"
        ).dropna()
        return float((piv["a"] / piv["b"]).median())

    return {
        "estimator": est,
        "n_rows": int(len(p_est)),
        "n_workflows": int(len(wfs)),
        "theoretical_indep_gamma": round(global_att["theoretical_indep_gamma"], 3),
        "ols_empirical_gamma": round(global_att["empirical_gamma"], 3),
        "qr_fold_median_gamma": round(float(np.median(gammas_fold)), 3),
        "shrinkage_cov_all_pct": round(float((p_est["u_shrink"] >= ref).groupby(p_est["Workflow_ID"]).mean().mean() * 100.0), 2),
        "shrinkage_cov_high_Sa_pct": round(float((p_est.loc[sa, "u_shrink"] >= ref[sa]).groupby(p_est.loc[sa, "Workflow_ID"]).mean().mean() * 100.0), 2),
        "shrinkage_cov_low_Sb_pct": round(float((p_est.loc[sb, "u_shrink"] >= ref[sb]).groupby(p_est.loc[sb, "Workflow_ID"]).mean().mean() * 100.0), 2),
        "shrinkage_med_u_over_ref": round(float((p_est["u_shrink"] / ref).groupby(p_est["Workflow_ID"]).median().median()), 2),
        "shrinkage_dilution_Sa_Sb": round(_dil_med("u_shrink"), 2),
        "scale_equiv_cov_all_pct": round(float((p_est["u_se_mult"] >= ref).groupby(p_est["Workflow_ID"]).mean().mean() * 100.0), 2),
        "scale_equiv_cov_high_Sa_pct": round(float((p_est.loc[sa, "u_se_mult"] >= ref[sa]).groupby(p_est.loc[sa, "Workflow_ID"]).mean().mean() * 100.0), 2),
        "scale_equiv_cov_low_Sb_pct": round(float((p_est.loc[sb, "u_se_mult"] >= ref[sb]).groupby(p_est.loc[sb, "Workflow_ID"]).mean().mean() * 100.0), 2),
        "scale_equiv_med_u_over_ref": round(float((p_est["u_se_mult"] / ref).groupby(p_est["Workflow_ID"]).median().median()), 2),
        "scale_equiv_dilution_Sa_Sb": round(_dil_med("u_se_mult"), 2),
    }


def run_shrinkage_attenuation_and_equal_workload_audit(root: Path, skip_shrinkage_refit: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Quantify errors-in-variables shrinkage across all 4 NORMAN estimators and exact equal-workload / equal-budget contrasts."""
    df_n = pd.read_csv(root / "data" / "processed" / "malm2024_qnta_reported.csv", low_memory=False)

    sh_path = root / "results" / "tables" / "exp5b_shrinkage_attenuation_law.csv"
    if skip_shrinkage_refit and sh_path.exists():
        sh_df = pd.read_csv(sh_path)
    else:
        ests_list = ["RandFor-IE", "Structural similarity", "Close eluting", "MLR-IE"]
        with ProcessPoolExecutor(max_workers=4) as ex:
            sh_rows = list(ex.map(_eval_one_est_shrinkage, [(root, e) for e in ests_list]))
        sh_df = pd.DataFrame(sh_rows)
        sh_df.to_csv(sh_path, index=False)

    pred_arc = pd.read_csv(root / "results" / "audits" / "norman_reference_predictions.csv.gz")
    rf_sub = df_n[df_n["RandFor-IE"].notna() & (df_n["RandFor-IE"] > 0) & df_n["eval_conc_M"].notna() & (df_n["eval_conc_M"] > 0)].copy()
    wfs_rf = eligible_workflows(rf_sub)
    rf_sub = rf_sub[rf_sub["Workflow_ID"].isin(wfs_rf)].copy()
    extra_rf_cols = [c for c in ["murcko_scaffold", "RandFor-IE", "mw"] if c not in pred_arc.columns]
    pred_m = pred_arc.merge(
        rf_sub[["Workflow_ID", "Sample", "Compound"] + extra_rf_cols],
        on=["Workflow_ID", "Sample", "Compound"],
        how="inner",
        validate="one_to_one",
    )
    se_map = {}
    rf_sub["err_rf"] = np.log10(rf_sub["eval_conc_M"].astype(float)) - np.log10(rf_sub["RandFor-IE"].astype(float))
    for wi in range(len(wfs_rf)):
        for fi, test, _, _, _, cal in blocks_for_workflow(rf_sub, wfs_rf, wi):
            pad_se = conformal_quantile(cal["err_rf"].to_numpy(), 0.10)
            for row_t in test.itertuples():
                se_map[(row_t.Workflow_ID, row_t.Sample, row_t.Compound)] = float(getattr(row_t, "_5") if False else row_t._asdict().get("RandFor_IE", 0.0))
    se_chunks = []
    for wi in range(len(wfs_rf)):
        for fi, test, _, _, _, cal in blocks_for_workflow(rf_sub, wfs_rf, wi):
            pad_se = conformal_quantile(cal["err_rf"].to_numpy(), 0.10)
            tc = test[["Workflow_ID", "Sample", "Compound"]].copy()
            tc["se_mult_S8c"] = test["RandFor-IE"].to_numpy(dtype=float) * (10.0 ** pad_se)
            se_chunks.append(tc)
    pred_m = pred_m.merge(pd.concat(se_chunks, ignore_index=True), on=["Workflow_ID", "Sample", "Compound"], how="inner", validate="one_to_one")

    wm_rows = []
    for col, label in [
        ("panel_S8c", "Panel quantile (signal-free)"),
        ("cqr1_S8c", "One-input shrinkage CQR (log C_RF)"),
        ("cqr8_S8c", "Eight-input shrinkage CQR (log C_RF + matrix + physchem)"),
        ("se_mult_S8c", "Source-calibrated scale-equivariant multiplier"),
        ("static5", "Fixed 5x multiplier"),
        ("static10", "Fixed 10x multiplier"),
    ]:
        res_wm = workload_matched_multiplier_contrast(
            pred_m, col, "RandFor-IE", "eval_conc_M",
            workflow_col="Workflow_ID", scaffold_col="murcko_scaffold",
            threshold_M=1.20e-6, n_boot=2000, seed=20261203
        )
        res_wm["method_id"] = col
        res_wm["method_label"] = label
        wm_rows.append(res_wm)
    wm_df = pd.DataFrame(wm_rows)
    wm_df.to_csv(root / "results" / "tables" / "exp5c_workload_matched_contrasts.csv", index=False)

    eb_rows = []
    tot_ex = int((pred_m["eval_conc_M"] >= 1.20e-6).sum())
    for frac in [0.25, 0.4837, 0.50, 0.75]:
        for col, label in [
            ("RandFor-IE", "Raw RandFor-IE point estimate (or any constant multiplier)"),
            ("cqr8_S8c", "Eight-input shrinkage CQR"),
            ("cqr1_S8c", "One-input shrinkage CQR"),
            ("se_mult_S8c", "Source-calibrated scale-equivariant multiplier"),
            ("panel_S8c", "Panel quantile (tie-ordered)"),
        ]:
            missed = 0
            reviewed = 0
            for _, g in pred_m.groupby("Workflow_ID", sort=True):
                k_rev = int(round(frac * len(g)))
                reviewed += k_rev
                ord_i = np.argsort(-g[col].to_numpy(dtype=float), kind="mergesort")
                missed += int((g.iloc[ord_i[k_rev:]]["eval_conc_M"] >= 1.20e-6).sum())
            eb_rows.append(
                {
                    "workflow_budget_fraction": round(frac, 4),
                    "total_reviewed_records": reviewed,
                    "ranking_score": label,
                    "n_total_exceedances": tot_ex,
                    "missed_exceedances": missed,
                    "missed_exceedance_pct": round(missed / tot_ex * 100.0, 2),
                }
            )
    eb_df = pd.DataFrame(eb_rows)
    eb_df.to_csv(root / "results" / "tables" / "exp5c_equal_budget_triage.csv", index=False)
    return sh_df, wm_df, eb_df


def run_calibrant_sample_size_laws(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute exact theoretical Beta calibrant requirements and empirical 39-workflow Monte Carlo batch-coverage distributions."""
    beta_df = exact_beta_calibrant_law(target_cov=0.90, conf_levels=(0.80, 0.90, 0.95), max_order_offset=3)
    beta_df.to_csv(root / "results" / "tables" / "exp5d_exact_beta_calibrant_law.csv", index=False)

    df_n = pd.read_csv(root / "data" / "processed" / "malm2024_qnta_reported.csv", low_memory=False)
    rf_sub = df_n[df_n["RandFor-IE"].notna() & (df_n["RandFor-IE"] > 0) & df_n["eval_conc_M"].notna() & (df_n["eval_conc_M"] > 0)].copy()
    wfs = eligible_workflows(rf_sub)
    rf_sub = rf_sub[rf_sub["Workflow_ID"].isin(wfs)].copy()
    rf_sub["err_rf"] = np.log10(rf_sub["eval_conc_M"].astype(float)) - np.log10(rf_sub["RandFor-IE"].astype(float))
    wc_piv = rf_sub.pivot_table(index="Workflow_ID", columns="Compound", values="err_rf", aggfunc="mean")

    emp_df = empirical_batch_calibrant_curve(wc_piv, m_values=(3, 5, 8, 10, 15, 20, 25, 30, 35), alpha=0.10, n_mc_per_wf=400, seed=20261203)
    emp_df.to_csv(root / "results" / "tables" / "exp5d_empirical_calibrant_curve.csv", index=False)
    return beta_df, emp_df


def run_pfas_double_ood_and_regime_shift(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate negative-mode PFAS bounds under Leave-One-Matrix-Out x Leave-One-PFAS-Out and bidirectional concentration-regime shifts (native ng/g units)."""
    pfas = pd.read_csv(root / "data" / "processed" / "pu2025_pfas_matrix_qnta.csv", low_memory=False)
    dp = pfas[
        pfas["True_ng_g"].notna() & (pfas["True_ng_g"] > 0)
        & pfas["BRFexp_Best_ng_g"].notna() & (pfas["BRFexp_Best_ng_g"] > 0)
        & pfas["BRFglob_Best_ng_g"].notna() & (pfas["BRFglob_Best_ng_g"] > 0)
        & pfas["IEreg_Best_ng_g"].notna() & (pfas["IEreg_Best_ng_g"] > 0)
    ].copy().reset_index(drop=True)

    matrices = sorted(dp["Matrix"].unique())
    pfas_ids = sorted(dp["Native_ID"].unique())

    dp["log_true"] = np.log10(dp["True_ng_g"].astype(float))
    dp["log_ie"] = np.log10(dp["IEreg_Best_ng_g"].astype(float))
    dp["log_glob"] = np.log10(dp["BRFglob_Best_ng_g"].astype(float))
    dp["log_exp"] = np.log10(dp["BRFexp_Best_ng_g"].astype(float))

    oof_chunks = []
    for mat in matrices:
        for cid in pfas_ids:
            te = dp[(dp["Matrix"] == mat) & (dp["Native_ID"] == cid)].copy()
            src = dp[(dp["Matrix"] != mat) & (dp["Native_ID"] != cid)].copy()
            if te.empty:
                continue
            src_cids = sorted(src["Native_ID"].unique())
            rng = np.random.default_rng(20261203 + matrices.index(mat) * 100 + pfas_ids.index(cid))
            cal_cids = set(rng.choice(src_cids, size=max(5, len(src_cids) // 3), replace=False))
            fit_s = src[~src["Native_ID"].isin(cal_cids)]
            cal_s = src[src["Native_ID"].isin(cal_cids)]

            Xf = fit_s[["log_ie", "MW", "Chain_length"]].to_numpy(dtype=float)
            yf = (fit_s["log_true"] - fit_s["log_ie"]).to_numpy(dtype=float)
            sc = StandardScaler().fit(Xf)
            qr95 = QuantileRegressor(quantile=0.90, alpha=0.02, solver="highs").fit(sc.transform(Xf), yf)
            qr90 = QuantileRegressor(quantile=0.82, alpha=0.02, solver="highs").fit(sc.transform(Xf), yf)

            pad_sh975 = conformal_quantile((cal_s["log_true"] - cal_s["log_ie"]).to_numpy() - qr95.predict(sc.transform(cal_s[["log_ie", "MW", "Chain_length"]].to_numpy(dtype=float))), 0.025)
            pad_sh90 = conformal_quantile((cal_s["log_true"] - cal_s["log_ie"]).to_numpy() - qr90.predict(sc.transform(cal_s[["log_ie", "MW", "Chain_length"]].to_numpy(dtype=float))), 0.10)

            te["Shrinkage_IEreg_975"] = 10.0 ** (te["log_ie"] + qr95.predict(sc.transform(te[["log_ie", "MW", "Chain_length"]].to_numpy(dtype=float))) + pad_sh975)
            te["Shrinkage_IEreg_90"] = 10.0 ** (te["log_ie"] + qr90.predict(sc.transform(te[["log_ie", "MW", "Chain_length"]].to_numpy(dtype=float))) + pad_sh90)

            for short, col_l in [("IEreg", "log_ie"), ("BRFglob", "log_glob"), ("BRFexp", "log_exp")]:
                s_err = (src["log_true"] - src[col_l]).to_numpy(dtype=float)
                te[f"SE_{short}_975"] = 10.0 ** (te[col_l] + conformal_quantile(s_err, 0.025))
                te[f"SE_{short}_90"] = 10.0 ** (te[col_l] + conformal_quantile(s_err, 0.10))
            oof_chunks.append(te)

    p_all = pd.concat(oof_chunks, ignore_index=True)
    env_mask = p_all["Matrix"].isin(["DW", "Sludge"])
    high_mask = p_all["True_ng_g"] >= 20.0
    low_mask = p_all["True_ng_g"] <= 2.5

    fair_rows = []
    for col, nom_alpha, family, label in [
        ("BRFexp_Upper_ng_g", 0.025, "Published parametric/bootstrap (97.5%)", "EPA BRFexpert published UCL"),
        ("BRFglob_Upper_ng_g", 0.025, "Published parametric/bootstrap (97.5%)", "EPA BRFglobal published UCL"),
        ("IEreg_Upper_ng_g", 0.025, "Published parametric/bootstrap (97.5%)", "Kruve/EPA IEreg published UCL"),
        ("SE_BRFexp_975", 0.025, "Double-OOD scale-equivariant conformal (97.5%)", "SE-Conformal multiplier on BRFexpert (97.5%)"),
        ("SE_BRFglob_975", 0.025, "Double-OOD scale-equivariant conformal (97.5%)", "SE-Conformal multiplier on BRFglobal (97.5%)"),
        ("SE_IEreg_975", 0.025, "Double-OOD scale-equivariant conformal (97.5%)", "SE-Conformal multiplier on IEreg (97.5%)"),
        ("Shrinkage_IEreg_975", 0.025, "Double-OOD shrinkage CQR (97.5%)", "Shrinkage CQR on IEreg (97.5%)"),
        ("SE_IEreg_90", 0.10, "Double-OOD scale-equivariant conformal (90%)", "SE-Conformal multiplier on IEreg (90%)"),
        ("SE_BRFglob_90", 0.10, "Double-OOD scale-equivariant conformal (90%)", "SE-Conformal multiplier on BRFglobal (90%)"),
        ("Shrinkage_IEreg_90", 0.10, "Double-OOD shrinkage CQR (90%)", "Shrinkage CQR on IEreg (90%)"),
    ]:
        u = p_all[col].to_numpy(dtype=float)
        y = p_all["True_ng_g"].to_numpy(dtype=float)
        fair_rows.append(
            {
                "method_id": col,
                "family": family,
                "method_label": label,
                "nominal_upper_pct": round((1.0 - nom_alpha) * 100.0, 1),
                "n_rows": int(len(p_all)),
                "cov_all_pct": round(float(np.mean(u >= y)) * 100.0, 2),
                "cov_dw_sludge_pct": round(float(np.mean(u[env_mask] >= y[env_mask])) * 100.0, 2),
                "cov_high_ge20_pct": round(float(np.mean(u[high_mask] >= y[high_mask])) * 100.0, 2),
                "cov_low_le2p5_pct": round(float(np.mean(u[low_mask] >= y[low_mask])) * 100.0, 2),
                "median_bound_over_true": round(float(np.median(u / y)), 2),
                "median_bound_over_true_env": round(float(np.median(u[env_mask] / y[env_mask])), 2),
            }
        )
    fair_df = pd.DataFrame(fair_rows)
    fair_df.to_csv(root / "results" / "tables" / "exp5e_pfas_double_ood_summary.csv", index=False)

    shift_rows = []
    for scen_id, scen_label, src_cond, te_cond in [
        ("LowCal_to_HighTest", "Calibrated <=10 ng/g -> Tested >=45 ng/g", dp["True_ng_g"] <= 10.0, dp["True_ng_g"] >= 45.0),
        ("HighCal_to_LowTest", "Calibrated >=20 ng/g -> Tested <=5 ng/g", dp["True_ng_g"] >= 20.0, dp["True_ng_g"] <= 5.0),
    ]:
        chunks = []
        for mi, mat in enumerate(matrices):
            for ci, cid in enumerate(pfas_ids):
                src_b = dp[(dp["Matrix"] != mat) & (dp["Native_ID"] != cid) & src_cond]
                te_b = dp[(dp["Matrix"] == mat) & (dp["Native_ID"] == cid) & te_cond].copy()
                if te_b.empty or len(src_b) < 30:
                    continue
                src_cids = sorted(src_b["Native_ID"].unique())
                rng = np.random.default_rng(90000 + mi * 100 + ci + (0 if "LowCal" in scen_id else 5000))
                cal_c = set(rng.choice(src_cids, size=max(4, len(src_cids) // 3), replace=False))
                fit_s = src_b[~src_b["Native_ID"].isin(cal_c)]
                cal_s = src_b[src_b["Native_ID"].isin(cal_c)]

                Xf = fit_s[["log_ie", "MW", "Chain_length"]].to_numpy(dtype=float)
                yf = (fit_s["log_true"] - fit_s["log_ie"]).to_numpy(dtype=float)
                sc = StandardScaler().fit(Xf)
                qr = QuantileRegressor(quantile=0.82, alpha=0.02, solver="highs").fit(sc.transform(Xf), yf)
                pad_old = conformal_quantile(
                    (cal_s["log_true"] - cal_s["log_ie"]).to_numpy()
                    - qr.predict(sc.transform(cal_s[["log_ie", "MW", "Chain_length"]].to_numpy(dtype=float))),
                    0.10,
                )
                pad_se_ie = conformal_quantile((src_b["log_true"] - src_b["log_ie"]).to_numpy(dtype=float), 0.10)
                pad_se_glob = conformal_quantile((src_b["log_true"] - src_b["log_glob"]).to_numpy(dtype=float), 0.10)

                te_b["Panel_90"] = conformal_quantile(src_b["True_ng_g"].to_numpy(dtype=float), 0.10)
                te_b["Shrinkage_CQR_90"] = 10.0 ** (te_b["log_ie"] + qr.predict(sc.transform(te_b[["log_ie", "MW", "Chain_length"]].to_numpy(dtype=float))) + pad_old)
                te_b["SE_IEreg_90"] = 10.0 ** (te_b["log_ie"] + pad_se_ie)
                te_b["SE_BRFglob_90"] = 10.0 ** (te_b["log_glob"] + pad_se_glob)
                chunks.append(te_b)

        res_s = pd.concat(chunks, ignore_index=True)
        for col, mlabel in [
            ("Panel_90", "Signal-free calibration panel quantile (90%)"),
            ("Shrinkage_CQR_90", "Shrinkage CQR (includes log C_IEreg, 90%)"),
            ("SE_IEreg_90", "Scale-equivariant conformal multiplier on IEreg (90%)"),
            ("SE_BRFglob_90", "Scale-equivariant conformal multiplier on BRFglobal (90%)"),
            ("IEreg_Upper_ng_g", "Published parametric IEreg UCL (nominal 97.5%)"),
        ]:
            u = res_s[col].to_numpy(dtype=float)
            y = res_s["True_ng_g"].to_numpy(dtype=float)
            shift_rows.append(
                {
                    "scenario_id": scen_id,
                    "scenario_label": scen_label,
                    "method_id": col,
                    "method_label": mlabel,
                    "n_test_rows": int(len(res_s)),
                    "coverage_pct": round(float(np.mean(u >= y)) * 100.0, 2),
                    "median_bound_over_true": round(float(np.median(u / y)), 2),
                    "p90_bound_over_true": round(float(np.quantile(u / y, 0.90)), 2),
                }
            )
    shift_df = pd.DataFrame(shift_rows)
    shift_df.to_csv(root / "results" / "tables" / "exp5e_pfas_regime_shift.csv", index=False)
    return fair_df, shift_df


def run_norman_full_grid_fallback_routing(root: Path) -> pd.DataFrame:
    """Evaluate paradigm-specific scale-equivariant conformal fallback routing across the 501 non-RandFor-IE NORMAN cells under strict Leave-Workflow-Out x Leave-Scaffold-Out."""
    df_n = pd.read_csv(root / "data" / "processed" / "malm2024_qnta_reported.csv", low_memory=False)
    grid = pd.read_csv(root / "data" / "processed" / "malm2024_spiked_grid_reported.csv", low_memory=False)

    rf_pos = pd.to_numeric(df_n["RandFor-IE"], errors="coerce")
    has_rf = rf_pos.notna() & (rf_pos > 0)
    non_rf = df_n[~has_rf & df_n["eval_conc_M"].notna() & (df_n["eval_conc_M"] > 0)].copy().reset_index(drop=True)

    all_scafs = sorted(df_n["murcko_scaffold"].dropna().unique().tolist())
    scaf_folds = np.array_split(np.random.default_rng(20261118).permutation(all_scafs), 5)

    fallback_order = ["Structural similarity", "Close eluting", "MLR-IE", "Parent - TP"]

    routed_records = []
    all_wfs_nonrf = sorted(non_rf["Workflow_ID"].unique().tolist())
    for held_wf in all_wfs_nonrf:
        for scaf_arr in scaf_folds:
            sc_set = set(scaf_arr.tolist())
            te = non_rf[(non_rf["Workflow_ID"] == held_wf) & (non_rf["murcko_scaffold"].isin(sc_set))].copy()
            if te.empty:
                continue
            te_iks = set(te["ik14"].unique())
            src = df_n[
                (df_n["Workflow_ID"] != held_wf)
                & (~df_n["murcko_scaffold"].isin(sc_set))
                & (~df_n["ik14"].isin(te_iks))
                & df_n["eval_conc_M"].notna()
                & (df_n["eval_conc_M"] > 0)
            ].copy()

            src_rf = pd.to_numeric(src["RandFor-IE"], errors="coerce")
            m_rf = src_rf.notna() & (src_rf > 0)
            pad_rf_naive = conformal_quantile(
                np.log10(src.loc[m_rf, "eval_conc_M"].to_numpy(float)) - np.log10(src_rf[m_rf].to_numpy(float)),
                0.10,
            )

            pads_by_est = {}
            for est_c in fallback_order:
                if est_c not in src.columns:
                    continue
                sv = pd.to_numeric(src[est_c], errors="coerce")
                ok = sv.notna() & (sv > 0)
                if ok.sum() >= 25:
                    pads_by_est[est_c] = conformal_quantile(
                        np.log10(src.loc[ok, "eval_conc_M"].to_numpy(float)) - np.log10(sv[ok].to_numpy(float)),
                        0.10,
                    )

            for row in te.to_dict(orient="records"):
                chosen_est = None
                chosen_pt = np.nan
                for est_c in fallback_order:
                    val = pd.to_numeric(row.get(est_c, np.nan), errors="coerce")
                    if pd.notna(val) and float(val) > 0 and est_c in pads_by_est:
                        chosen_est = est_c
                        chosen_pt = float(val)
                        break
                routed_records.append(
                    {
                        "Workflow_ID": row["Workflow_ID"],
                        "Sample": row["Sample"],
                        "Compound": row["Compound"],
                        "murcko_scaffold": row["murcko_scaffold"],
                        "eval_conc_M": float(row["eval_conc_M"]),
                        "mw": float(row["mw"]),
                        "fallback_estimator": chosen_est if chosen_est is not None else "NONE",
                        "point_est_M": chosen_pt,
                        "naive_rf_mult_bound_M": chosen_pt * (10.0 ** pad_rf_naive) if np.isfinite(chosen_pt) else np.nan,
                        "paradigm_calibrated_bound_M": chosen_pt * (10.0 ** pads_by_est[chosen_est]) if chosen_est is not None else np.nan,
                    }
                )

    r_df = pd.DataFrame(routed_records)
    r_df.to_csv(root / "results" / "audits" / "norman_non_rf_fallback_predictions.csv", index=False)

    summary_rows = []
    valid_r = r_df[r_df["fallback_estimator"] != "NONE"].copy()
    for grp_name, g in [("All rescued non-RandFor-IE records", valid_r)] + [
        (f"Fallback via {est}", valid_r[valid_r["fallback_estimator"] == est])
        for est in fallback_order
        if (valid_r["fallback_estimator"] == est).any()
    ]:
        ref = g["eval_conc_M"].to_numpy(float)
        u_naive = g["naive_rf_mult_bound_M"].to_numpy(float)
        u_cal = g["paradigm_calibrated_bound_M"].to_numpy(float)
        high = ref >= 1.20e-6
        summary_rows.append(
            {
                "stratum": grp_name,
                "n_records": int(len(g)),
                "n_compounds": int(g["Compound"].nunique()),
                "n_exceedances_1p20uM": int(np.sum(high)),
                "naive_rf_mult_cov_pct": round(float(np.mean(u_naive >= ref)) * 100.0, 2),
                "paradigm_cal_cov_pct": round(float(np.mean(u_cal >= ref)) * 100.0, 2),
                "naive_rf_mult_med_ratio": round(float(np.median(u_naive / ref)), 2),
                "paradigm_cal_med_ratio": round(float(np.median(u_cal / ref)), 2),
                "naive_rf_missed_1p20uM": int(np.sum(high & (u_naive < 1.20e-6))),
                "paradigm_cal_missed_1p20uM": int(np.sum(high & (u_cal < 1.20e-6))),
            }
        )

    summary_rows.append(
        {
            "stratum": "Unrescued quantified (Parent-TP <25 source or none)",
            "n_records": int((r_df["fallback_estimator"] == "NONE").sum()),
            "n_compounds": int(r_df.loc[r_df["fallback_estimator"] == "NONE", "Compound"].nunique()) if (r_df["fallback_estimator"] == "NONE").any() else 0,
            "n_exceedances_1p20uM": int((r_df.loc[r_df["fallback_estimator"] == "NONE", "eval_conc_M"] >= 1.20e-6).sum()),
            "naive_rf_mult_cov_pct": np.nan,
            "paradigm_cal_cov_pct": np.nan,
            "naive_rf_mult_med_ratio": np.nan,
            "paradigm_cal_med_ratio": np.nan,
            "naive_rf_missed_1p20uM": np.nan,
            "paradigm_cal_missed_1p20uM": np.nan,
        }
    )
    out_sum = pd.DataFrame(summary_rows)
    out_sum.to_csv(root / "results" / "tables" / "exp5f_norman_full_grid_fallback_routing.csv", index=False)
    return out_sum


def main() -> None:
    print("[Stage 10] 1/4 Running 7-paradigm variance decomposition (NORMAN ESI+ & EPA-Kruve PFAS ESI-)...")
    vd = run_seven_paradigm_variance_decomposition(ROOT)
    print(vd[["cohort", "estimator", "n_rows", "sd_log10", "group_a_marg_pct", "group_b_marg_pct", "interaction_pct", "marginal_conc_r2_pct"]].to_string(index=False))

    print("\n[Stage 10] 2/4 Running attenuation shrinkage & workload/budget-matched contrasts...")
    sh_df, wm_df, eb_df = run_shrinkage_attenuation_and_equal_workload_audit(ROOT)
    print(sh_df.to_string(index=False))
    print(wm_df[["method_label", "retained_pct", "equivalent_multiplier_k", "candidate_fcr_pct", "multiplier_fcr_pct", "fcr_diff_cand_minus_mult_pp", "wf_boot_ci_low_pp", "wf_boot_ci_high_pp", "two_axis_boot_ci_low_pp", "two_axis_boot_ci_high_pp"]].to_string(index=False))

    print("\n[Stage 10] 3/4 Running exact Beta & empirical Monte Carlo calibrant sample-size laws...")
    beta_df, emp_df = run_calibrant_sample_size_laws(ROOT)
    print(beta_df.to_string(index=False))
    print(emp_df.to_string(index=False))

    print("\n[Stage 10] 4/4 Running negative-mode PFAS Double-OOD & full-grid fallback routing...")
    fair_df, shift_df = run_pfas_double_ood_and_regime_shift(ROOT)
    print(fair_df.to_string(index=False))
    print(shift_df.to_string(index=False))
    fb_df = run_norman_full_grid_fallback_routing(ROOT)
    print(fb_df.to_string(index=False))

    receipt = {
        "n_variance_paradigms": int(len(vd)),
        "cqr8_vs_matched_multiplier_diff_pp": float(wm_df.loc[wm_df["method_id"] == "cqr8_S8c", "fcr_diff_cand_minus_mult_pp"].iloc[0]),
        "min_m_max_90conf": int(beta_df[(beta_df["order_offset_from_max"] == 0) & (beta_df["batch_confidence_level"] == 0.90)]["min_calibrants_m"].iloc[0]),
        "min_m_interior1_90conf": int(beta_df[(beta_df["order_offset_from_max"] == 1) & (beta_df["batch_confidence_level"] == 0.90)]["min_calibrants_m"].iloc[0]),
        "pfas_iereg_published_ratio": float(fair_df.loc[fair_df["method_id"] == "IEreg_Upper_ng_g", "median_bound_over_true"].iloc[0]),
        "pfas_iereg_conformal975_ratio": float(fair_df.loc[fair_df["method_id"] == "SE_IEreg_975", "median_bound_over_true"].iloc[0]),
        "non_rf_rescued_records": int(fb_df.loc[fb_df["stratum"] == "All rescued non-RandFor-IE records", "n_records"].iloc[0]),
    }
    (ROOT / "results" / "audits" / "stage10_variance_pfas_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print("\n[Stage 10] Completed cleanly:", json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
