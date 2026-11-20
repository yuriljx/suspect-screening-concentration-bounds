"""Evaluate split design, feature subsets, anchor calibration, risk levels, and scaffold-ranking models."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

os.environ["LOKY_MAX_CPU_COUNT"] = "4"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.blindspot_model import top_k_recall_per_sample
from src.conformal_risk import (
    BifactorCrossFitCQR,
    LocationScaleAnchorCP,
    conformal_quantile,
)
from src.data_curation import RDKIT_PHYSCHEM_COLS


def _load_stage03_prepare():
    spec = importlib.util.spec_from_file_location("stage03", ROOT / "scripts" / "03_run_malm_qnta_crc_exp.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.prepare_observable_qnta_df


def run_ablation1_factorial(d: pd.DataFrame, obs_single_cols: list[str], obs_multi_cols: list[str], alpha: float = 0.10) -> pd.DataFrame:
    workflows = sorted([w for w, cnt in d["Workflow_ID"].value_counts().items() if cnt >= 40])
    scaffolds = sorted(d["murcko_scaffold"].unique())
    rng_folds = np.random.default_rng(20261118)
    outer_scaf_folds = np.array_split(rng_folds.permutation(scaffolds), 5)

    configs = [
        ("1D_Full", "Tree", "SingleEst", obs_single_cols, False),
        ("1D_Full", "Tree", "MultiEst", obs_multi_cols, False),
        ("1D_Full", "Linear", "SingleEst", obs_single_cols, False),
        ("1D_Full", "Linear", "MultiEst", obs_multi_cols, False),
        ("1D_RandomFoldEnsemble", "Linear", "MultiEst", obs_multi_cols, False),
        ("2D_ScaffoldCrossFit", "Tree", "SingleEst", obs_single_cols, False),
        ("2D_ScaffoldCrossFit", "Tree", "MultiEst", obs_multi_cols, False),
        ("2D_ScaffoldCrossFit", "Linear", "SingleEst", obs_single_cols, False),
        ("2D_ScaffoldCrossFit", "Linear", "MultiEst", obs_multi_cols, False),
        ("2D_ScaffoldCrossFit_SingleFoldTest", "Linear", "MultiEst", obs_multi_cols, True),
    ]

    records = []
    for w_idx, held_wf in enumerate(workflows):
        rng_cal = np.random.default_rng(10000 + w_idx)
        src_all = d[d["Workflow_ID"] != held_wf]
        te_wf = d[d["Workflow_ID"] == held_wf].reset_index(drop=True)
        cal_wfs = set(rng_cal.choice(sorted(src_all["Workflow_ID"].unique()), size=8, replace=False))

        for f_idx, test_scafs in enumerate(outer_scaf_folds):
            t_set = set(test_scafs)
            te_eval = te_wf[te_wf["murcko_scaffold"].isin(t_set)].reset_index(drop=True)
            if len(te_eval) == 0:
                continue
            eval_ik = set(te_eval["ik14"].unique())
            src_clean = src_all[(~src_all["murcko_scaffold"].isin(t_set)) & (~src_all["ik14"].isin(eval_ik))]
            fit_df = src_clean[~src_clean["Workflow_ID"].isin(cal_wfs)].reset_index(drop=True)
            cal_df = src_clean[src_clean["Workflow_ID"].isin(cal_wfs)].reset_index(drop=True)
            inner_seed = 20000 + w_idx * 10 + f_idx

            y_te = te_eval["target_underest"].to_numpy(dtype=float)
            log_rf_te = te_eval["log_rf"].to_numpy(dtype=float)
            true_te = te_eval["eval_conc_M"].to_numpy(dtype=float)

            for cal_geom, learner, fset_lbl, cols, single_fold_te in configs:
                base_mode = "2D_ScaffoldCrossFit" if cal_geom.startswith("2D_") else cal_geom
                mod = BifactorCrossFitCQR(
                    alpha=alpha, learner=learner, mode=base_mode, base_quantile=0.82, seed=inner_seed
                ).fit(fit_df, cal_df, cols, "target_underest", "Workflow_ID", "Compound", "murcko_scaffold", [0])
                b_te = mod.predict_zero_anchor(te_eval, cols, single_fold_for_test=single_fold_te)
                ucl_M = 10.0 ** (log_rf_te + b_te)
                for i in range(len(te_eval)):
                    records.append(
                        {
                            "cal_geometry": cal_geom,
                            "learner": learner,
                            "feature_set": fset_lbl,
                            "Workflow_ID": held_wf,
                            "covered": int(y_te[i] <= b_te[i]),
                            "ucl_over_true": float(ucl_M[i] / true_te[i]),
                        }
                    )

    rec_df = pd.DataFrame(records)
    per_wf = rec_df.groupby(["cal_geometry", "learner", "feature_set", "Workflow_ID"], as_index=False).agg(
        coverage=("covered", "mean"),
        median_UCL_over_True=("ucl_over_true", "median"),
    )
    return (
        per_wf.groupby(["cal_geometry", "learner", "feature_set"], as_index=False)
        .agg(
            n_workflows=("Workflow_ID", "nunique"),
            macro_coverage=("coverage", "mean"),
            p10_workflow_coverage=("coverage", lambda s: float(np.quantile(s, 0.10))),
            worst_workflow_coverage=("coverage", "min"),
            frac_workflows_ge_85pct=("coverage", lambda s: float(np.mean(s >= 0.85))),
            median_UCL_over_True=("median_UCL_over_True", "median"),
        )
        .sort_values(["cal_geometry", "learner", "feature_set"])
        .reset_index(drop=True)
    )


def run_ablation2_staircase(d: pd.DataFrame, obs_single_cols: list[str], obs_multi_cols: list[str], alpha: float = 0.10) -> pd.DataFrame:
    subsets = [
        ("0_Homoscedastic_NoCovariates", [], False),
        ("1_LogRF_Magnitude_Only", ["log_rf"], False),
        ("2_LogRF_plus_Matrix_PhysChem", obs_single_cols, False),
        ("3_plus_MLR_InSilico", obs_single_cols + ["has_mlr", "disagree_mlr_rf"], False),
        ("4_plus_CloseEluting_Local", obs_single_cols + ["has_ce", "disagree_ce_rf"], False),
        ("5_plus_StructSim_Local", obs_single_cols + ["has_ss", "disagree_ss_rf"], False),
        ("6_Full_Observable_All4_Primary", obs_multi_cols, False),
        ("7_Oracle_KnownSpikeTier_Sensitivity", obs_multi_cols + ["is_low_conc"], True),
    ]
    workflows = sorted([w for w, cnt in d["Workflow_ID"].value_counts().items() if cnt >= 40])
    scaffolds = sorted(d["murcko_scaffold"].unique())
    rng_folds = np.random.default_rng(20261118)
    outer_scaf_folds = np.array_split(rng_folds.permutation(scaffolds), 5)

    rows = []
    for sub_name, cols, is_oracle in subsets:
        wf_covs, wf_rats = [], []
        for w_idx, held_wf in enumerate(workflows):
            rng_cal = np.random.default_rng(10000 + w_idx)
            src_all = d[d["Workflow_ID"] != held_wf]
            te_wf = d[d["Workflow_ID"] == held_wf].reset_index(drop=True)
            cal_wfs = set(rng_cal.choice(sorted(src_all["Workflow_ID"].unique()), size=8, replace=False))
            c_hits, r_hits = [], []

            for f_idx, test_scafs in enumerate(outer_scaf_folds):
                t_set = set(test_scafs)
                te_eval = te_wf[te_wf["murcko_scaffold"].isin(t_set)].reset_index(drop=True)
                if len(te_eval) == 0:
                    continue
                eval_ik = set(te_eval["ik14"].unique())
                src_clean = src_all[(~src_all["murcko_scaffold"].isin(t_set)) & (~src_all["ik14"].isin(eval_ik))]
                fit_df = src_clean[~src_clean["Workflow_ID"].isin(cal_wfs)].reset_index(drop=True)
                cal_df = src_clean[src_clean["Workflow_ID"].isin(cal_wfs)].reset_index(drop=True)
                inner_seed = 20000 + w_idx * 10 + f_idx

                if len(cols) == 0:
                    q0 = conformal_quantile(cal_df["target_underest"].to_numpy(float), alpha)
                    b_te = np.full(len(te_eval), q0)
                else:
                    mod = BifactorCrossFitCQR(
                        alpha=alpha, learner="Linear", mode="2D_ScaffoldCrossFit", base_quantile=0.82,
                        allow_oracle_sensitivity=is_oracle, seed=inner_seed,
                    ).fit(fit_df, cal_df, cols, "target_underest", "Workflow_ID", "Compound", "murcko_scaffold", [0])
                    b_te = mod.predict_zero_anchor(te_eval, cols)

                ucl_M = 10.0 ** (te_eval["log_rf"].to_numpy(float) + b_te)
                c_hits.extend((te_eval["target_underest"].to_numpy(float) <= b_te).tolist())
                r_hits.extend((ucl_M / te_eval["eval_conc_M"].to_numpy(float)).tolist())
            wf_covs.append(float(np.mean(c_hits)))
            wf_rats.append(float(np.median(r_hits)))

        rows.append(
            {
                "regime": "Strict_Double_OOD",
                "learner": "Linear" if cols else "Constant",
                "surrogate_configuration": sub_name,
                "uses_oracle_tier": bool(is_oracle),
                "macro_coverage": float(np.mean(wf_covs)),
                "p10_workflow_coverage": float(np.quantile(wf_covs, 0.10)),
                "worst_workflow_coverage": float(np.min(wf_covs)),
                "frac_workflows_ge_85pct": float(np.mean(np.array(wf_covs) >= 0.85)),
                "median_UCL_over_True": float(np.median(wf_rats)),
            }
        )

    for sub_name, cols, is_oracle in subsets:
        wf_covs, wf_rats = [], []
        for w_idx, held_wf in enumerate(workflows):
            rng_cal = np.random.default_rng(40000 + w_idx)
            src = d[d["Workflow_ID"] != held_wf]
            te = d[d["Workflow_ID"] == held_wf].reset_index(drop=True)
            cal_wfs = set(rng_cal.choice(sorted(src["Workflow_ID"].unique()), size=8, replace=False))
            fit_df = src[~src["Workflow_ID"].isin(cal_wfs)].reset_index(drop=True)
            cal_df = src[src["Workflow_ID"].isin(cal_wfs)].reset_index(drop=True)

            if len(cols) == 0:
                q0 = conformal_quantile(cal_df["target_underest"].to_numpy(float), alpha)
                b_te = np.full(len(te), q0)
            else:
                mod = BifactorCrossFitCQR(
                    alpha=alpha, learner="Tree", mode="1D_Full", base_quantile=0.82,
                    allow_oracle_sensitivity=is_oracle, seed=42,
                ).fit(fit_df, cal_df, cols, "target_underest", "Workflow_ID", "Compound", "murcko_scaffold", [0])
                b_te = mod.predict_zero_anchor(te, cols)
            ucl_M = 10.0 ** (te["log_rf"].to_numpy(float) + b_te)
            wf_covs.append(float(np.mean(te["target_underest"].to_numpy(float) <= b_te)))
            wf_rats.append(float(np.median(ucl_M / te["eval_conc_M"].to_numpy(float))))

        rows.append(
            {
                "regime": "Shared_Watchlist_LOLO",
                "learner": "Tree" if cols else "Constant",
                "surrogate_configuration": sub_name,
                "uses_oracle_tier": bool(is_oracle),
                "macro_coverage": float(np.mean(wf_covs)),
                "p10_workflow_coverage": float(np.quantile(wf_covs, 0.10)),
                "worst_workflow_coverage": float(np.min(wf_covs)),
                "frac_workflows_ge_85pct": float(np.mean(np.array(wf_covs) >= 0.85)),
                "median_UCL_over_True": float(np.median(wf_rats)),
            }
        )
    return pd.DataFrame(rows)


def run_ablation3_kruve(kruve_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    eluent_cols = [
        "is_pos", "is_mecn", "is_meoh", "organic_pc", "viscosity",
        "surface_tension", "polarity_index", "pH.aq.", "NH4", "logP", "apKa1", "bpKa1",
    ]
    feat_cols = eluent_cols + RDKIT_PHYSCHEM_COLS + [f"mfp_{b}" for b in range(64)]
    pub_stats = kruve_df.groupby("publication").agg(n_rows=("reported_log_response", "count"), n_ik14=("ik14", "nunique"))
    ge40_pubs = sorted(pub_stats[pub_stats["n_rows"] >= 40].index.tolist())
    paired_pubs = sorted(pub_stats[(pub_stats["n_rows"] >= 40) & (pub_stats["n_ik14"] >= 25)].index.tolist())

    m_test = 5
    fold_cache = []
    for p_idx, held_pub in enumerate(ge40_pubs):
        if held_pub not in paired_pubs:
            continue
        rng_cal = np.random.default_rng(202601 + p_idx)
        te_full = kruve_df[kruve_df["publication"] == held_pub].copy().reset_index(drop=True)
        src_pool = kruve_df[kruve_df["publication"] != held_pub].copy()
        src_ik_counts = src_pool.groupby("publication")["ik14"].nunique()
        elig_cal = sorted([p for p, c in src_ik_counts.items() if c >= 20 and p != "Liigand"])
        cal_pubs = set(rng_cal.choice(elig_cal, size=min(5, len(elig_cal)), replace=False))
        fit_df = src_pool[~src_pool["publication"].isin(cal_pubs)].copy()
        cal_df = src_pool[src_pool["publication"].isin(cal_pubs)].copy()

        reg = HistGradientBoostingRegressor(
            max_iter=180, max_depth=6, min_samples_leaf=20, l2_regularization=1.5, random_state=42
        ).fit(fit_df[feat_cols], fit_df["reported_log_response"])
        cal_df["predicted_log_response"] = reg.predict(cal_df[feat_cols])
        te_full["predicted_log_response"] = reg.predict(te_full[feat_cols])

        uniq_ik = sorted(te_full["ik14"].unique())
        draws = []
        for s_i in range(10):
            rng_p = np.random.default_rng(50000 + p_idx * 100 + m_test * 10 + s_i)
            c_ik = set(rng_p.choice(uniq_ik, size=m_test, replace=False))
            anc = te_full[te_full["ik14"].isin(c_ik)].drop_duplicates("ik14")
            ev = te_full[~te_full["ik14"].isin(c_ik)]
            draws.append((anc, ev))
        fold_cache.append((held_pub, cal_df, te_full, draws))

    mechanisms = {
        "1_No_Anchor_m0": [], "2_Scale_Only_Anchor": [], "3_Location_Only_Anchor": [],
        "4_Unshrunk_Raw_LocScale_nu0": [], "5_EB_Shrinkage_LocScale_nu5": [],
    }
    weights = {nu: [] for nu in (0., 2., 4., 5., 8., 16., 32.)}
    for _, cal, _, draws in fold_cache:
        for nu, results in weights.items():
            cp = LocationScaleAnchorCP(alpha=.10, prior_df=nu, n_mc_draws=12, seed=42)
            cp.calibrate_from_source_labs(cal, "publication", "reported_log_response", "predicted_log_response",
                                          [0, 3, m_test], compound_col="ik14")
            per_panel = []
            for anc, ev in draws:
                y, p = ev["reported_log_response"].to_numpy(), ev["predicted_log_response"].to_numpy()
                ya, pa = anc["reported_log_response"].to_numpy(), anc["predicted_log_response"].to_numpy()
                corrected = cp.predict_location_scale(p, ya, pa)
                def metrics(interval):
                    return [np.mean((y >= interval.lower) & (y <= interval.upper)), np.mean(interval.upper - interval.lower)]
                record = {"location_scale": metrics(corrected)}
                if nu == 5:
                    record.update({
                        "1_No_Anchor_m0": metrics(cp.predict_matched(p, m_test)),
                        "2_Scale_Only_Anchor": metrics(cp.predict_scale_only(p, ya, pa)),
                        "3_Location_Only_Anchor": metrics(cp.predict_location_only(p, ya, pa)),
                    })
                per_panel.append(record)
            def study_mean(key):
                return np.mean([item[key] for item in per_panel], axis=0)
            study_lsa = study_mean("location_scale")
            results.append(study_lsa)
            if nu == 0:
                mechanisms["4_Unshrunk_Raw_LocScale_nu0"].append(study_lsa)
            if nu == 5:
                mechanisms["5_EB_Shrinkage_LocScale_nu5"].append(study_lsa)
                for key in ("1_No_Anchor_m0", "2_Scale_Only_Anchor", "3_Location_Only_Anchor"):
                    mechanisms[key].append(study_mean(key))

    def summarize(studies):
        coverage, width = np.asarray(studies).T
        return dict(n_studies=len(studies), mean_coverage=coverage.mean(), worst_study_coverage=coverage.min(),
                    frac_studies_below_80pct=np.mean(coverage < .8), median_width_log10=np.median(width))
    mech = [{"anchor_mechanism": label, "anchor_m": 0 if label.endswith("m0") else m_test,
             "source_draw_m": m_test, **summarize(studies)} for label, studies in mechanisms.items()]
    sensitivity = [{"prior_df_nu0": nu, **summarize(studies)} for nu, studies in weights.items()]
    return pd.DataFrame(mech), pd.DataFrame(sensitivity)


def run_ablation4_alpha_and_reprocessed(
    d_rep: pd.DataFrame, d_reproc: pd.DataFrame, obs_single_cols: list[str], obs_multi_cols: list[str]
) -> pd.DataFrame:
    # The paired-tier sensitivity follows Malm et al. (2026) and excludes workflow L2.
    dr_m26 = d_reproc[d_reproc["Workflow_ID"] != "L2"].copy()
    dr_m26["_mat"] = dr_m26["Sample"].str[:2]
    dr_m26["_tier"] = dr_m26["Sample"].str[2:]
    piv_r = dr_m26.pivot_table(index=["Workflow_ID", "_mat", "Compound"], columns="_tier", values="eval_conc_M", aggfunc="count").fillna(0)
    both_keys = set(piv_r[(piv_r.get("a", 0) > 0) & (piv_r.get("b", 0) > 0)].index)
    keep_both = [(w, m, c) in both_keys for w, m, c in zip(dr_m26["Workflow_ID"], dr_m26["_mat"], dr_m26["Compound"])]
    dr_m26 = dr_m26[keep_both].drop(columns=["_mat", "_tier"]).reset_index(drop=True)

    rows = []
    for ds_label, d, min_cnt in [
        ("Reported_39Wfs", d_rep, 40),
        ("Reprocessed_36Wfs", d_reproc, 35),
        ("Reprocessed_Malm2026_BothTiers", dr_m26, 35),
    ]:
        alphas = [0.20, 0.10, 0.05] if ds_label == "Reported_39Wfs" else [0.10]
        workflows = sorted([w for w, cnt in d["Workflow_ID"].value_counts().items() if cnt >= min_cnt])
        d_sub = d[d["Workflow_ID"].isin(workflows)].copy().reset_index(drop=True)
        scaffolds = sorted(d_sub["murcko_scaffold"].unique())

        for alpha in alphas:
            rng_folds = np.random.default_rng(20261118)
            outer_scaf_folds = np.array_split(rng_folds.permutation(scaffolds), 5)
            q_base = 0.82 if abs(alpha - 0.10) < 1e-6 else min(0.92, max(0.70, 1.0 - 1.5 * alpha))

            h_covs, h_rats, s_covs, s_rats, t_covs, t_rats = [], [], [], [], [], []
            for w_idx, held_wf in enumerate(workflows):
                rng_cal = np.random.default_rng(10000 + w_idx)
                src_all = d_sub[d_sub["Workflow_ID"] != held_wf]
                te_wf = d_sub[d_sub["Workflow_ID"] == held_wf].reset_index(drop=True)
                cal_wfs = set(rng_cal.choice(sorted(src_all["Workflow_ID"].unique()), size=min(8, len(workflows) // 4), replace=False))

                hc, hr, sc_l, sr_l, tc, tr = [], [], [], [], [], []
                for f_idx, test_scafs in enumerate(outer_scaf_folds):
                    t_set = set(test_scafs)
                    te_eval = te_wf[te_wf["murcko_scaffold"].isin(t_set)].reset_index(drop=True)
                    if len(te_eval) == 0:
                        continue
                    eval_ik = set(te_eval["ik14"].unique())
                    src_clean = src_all[(~src_all["murcko_scaffold"].isin(t_set)) & (~src_all["ik14"].isin(eval_ik))]
                    fit_df = src_clean[~src_clean["Workflow_ID"].isin(cal_wfs)].reset_index(drop=True)
                    cal_df = src_clean[src_clean["Workflow_ID"].isin(cal_wfs)].reset_index(drop=True)
                    inner_seed = 20000 + w_idx * 10 + f_idx

                    q_homo = conformal_quantile(cal_df["target_underest"].to_numpy(float), alpha)
                    mod_2ds = BifactorCrossFitCQR(
                        alpha=alpha, learner="Linear", mode="2D_ScaffoldCrossFit", base_quantile=q_base, seed=inner_seed
                    ).fit(fit_df, cal_df, obs_single_cols, "target_underest", "Workflow_ID", "Compound", "murcko_scaffold", [0])
                    mod_2d = BifactorCrossFitCQR(
                        alpha=alpha, learner="Linear", mode="2D_ScaffoldCrossFit", base_quantile=q_base, seed=inner_seed
                    ).fit(fit_df, cal_df, obs_multi_cols, "target_underest", "Workflow_ID", "Compound", "murcko_scaffold", [0])
                    b_2ds = mod_2ds.predict_zero_anchor(te_eval, obs_single_cols)
                    b_2d = mod_2d.predict_zero_anchor(te_eval, obs_multi_cols)

                    y_te = te_eval["target_underest"].to_numpy(float)
                    log_rf = te_eval["log_rf"].to_numpy(float)
                    true_M = te_eval["eval_conc_M"].to_numpy(float)

                    hc.extend((y_te <= q_homo).tolist())
                    hr.extend(((10.0 ** (log_rf + q_homo)) / true_M).tolist())
                    sc_l.extend((y_te <= b_2ds).tolist())
                    sr_l.extend(((10.0 ** (log_rf + b_2ds)) / true_M).tolist())
                    tc.extend((y_te <= b_2d).tolist())
                    tr.extend(((10.0 ** (log_rf + b_2d)) / true_M).tolist())

                if hc:
                    h_covs.append(float(np.mean(hc)))
                    h_rats.append(float(np.median(hr)))
                    s_covs.append(float(np.mean(sc_l)))
                    s_rats.append(float(np.median(sr_l)))
                    t_covs.append(float(np.mean(tc)))
                    t_rats.append(float(np.median(tr)))

            for m_lbl, c_l, r_l in [
                ("Homoscedastic_CP", h_covs, h_rats),
                ("2D_Linear_SingleEst_m0", s_covs, s_rats),
                ("2D_Linear_MultiEst_m0", t_covs, t_rats),
            ]:
                rows.append(
                    {
                        "dataset_workflow": ds_label,
                        "nominal_target_pct": (1.0 - alpha) * 100.0,
                        "alpha": alpha,
                        "n_workflows": len(c_l),
                        "method": m_lbl,
                        "macro_coverage_pct": float(np.mean(c_l) * 100.0),
                        "p10_workflow_coverage_pct": float(np.quantile(c_l, 0.10) * 100.0),
                        "worst_workflow_coverage_pct": float(np.min(c_l) * 100.0),
                        "median_UCL_over_True": float(np.median(r_l)),
                    }
                )
    return pd.DataFrame(rows)


def run_ablation5_blindspot_blocks(grid_df: pd.DataFrame) -> pd.DataFrame:
    d = grid_df.copy()
    d["Workflow_ID"] = d["Workflow_ID"].astype(str)
    d["unreported"] = d["missed"].astype(int)
    d["bpKa_phys"] = pd.to_numeric(d["bpKa"], errors="coerce").fillna(-4.0)
    d["apKa_phys"] = pd.to_numeric(d["apKa"], errors="coerce").fillna(16.0)
    d["low_mz_risk"] = np.clip(150.0 - pd.to_numeric(d["mz"], errors="coerce"), 0.0, None)
    d["rplc_logP_quad"] = (pd.to_numeric(d["logP"], errors="coerce") - 2.0) ** 2

    mono_cols = ["logP", "bpKa_phys", "apKa_phys", "mz", "tpsa", "hbd", "hba", "fsp3", "hetero_ratio"]
    win_cols = ["logP", "rplc_logP_quad", "low_mz_risk", "bpKa_phys", "apKa_phys", "mz", "tpsa"]
    fp_cols = [f"mfp_{b}" for b in range(32)]

    blocks = [
        ("B1_Monotone_PhysChem_QSAR", mono_cols, False),
        ("B2_RPLC_MS_Window_Only", win_cols, False),
        ("B3_Window_plus_MorganFP32_OverfitTest", win_cols + fp_cols, False),
        ("B4_Window_plus_KruveResponse_NonOracle", win_cols + ["kruve_pred_log_response_ood"], False),
        ("B5_Full_NonOracle_6QC_Interact", win_cols + ["kruve_pred_log_response_ood", "is_tap", "is_surface", "qc6_unrep_rate", "qc_x_response"], False),
        ("B6_Oracle_KnownTier_Sensitivity", win_cols + ["kruve_pred_log_response_ood", "is_low_conc", "tier_x_response_oracle", "is_tap", "is_surface", "qc6_unrep_rate"], True),
    ]

    scafs = sorted(d["murcko_scaffold"].unique())
    collect: dict[str, list[dict]] = {b[0]: [] for b in blocks}

    for rep_i in range(5):
        rng_rep = np.random.default_rng(20261118 + rep_i * 100)
        folds = np.array_split(rng_rep.permutation(scafs), 5)
        for f_idx, test_scafs in enumerate(folds):
            t_set = set(test_scafs)
            tr = d[~d["murcko_scaffold"].isin(t_set)].copy()
            te = d[d["murcko_scaffold"].isin(t_set)].copy()

            rng_q = np.random.default_rng(8000 + rep_i * 20 + f_idx)
            tr_c_list = sorted(tr["Compound"].unique())
            qc6 = set(rng_q.choice(tr_c_list, size=min(6, len(tr_c_list)), replace=False))
            qc_map = tr[tr["Compound"].isin(qc6)].groupby(["Workflow_ID", "Sample"])["unreported"].mean().to_dict()

            tr_fit = tr[~tr["Compound"].isin(qc6)].copy()
            for part_df in (tr_fit, te):
                part_df["qc6_unrep_rate"] = [qc_map.get((w, s), 0.10) for w, s in zip(part_df["Workflow_ID"], part_df["Sample"])]
                part_df["qc_x_response"] = part_df["qc6_unrep_rate"] * part_df["kruve_pred_log_response_ood"]
                part_df["tier_x_response_oracle"] = part_df["is_low_conc"] * part_df["kruve_pred_log_response_ood"]

            for b_name, cols_m, _ in blocks:
                pipe = make_pipeline(StandardScaler(), LogisticRegression(C=0.30, max_iter=500)).fit(tr_fit[cols_m], tr_fit["unreported"])
                te[b_name] = pipe.predict_proba(te[cols_m])[:, 1]
                met = top_k_recall_per_sample(te, b_name, missed_col="unreported", group_cols=("Workflow_ID", "Sample"), ks=(2, 3, 5))
                collect[b_name].append(met)

    out_rows = []
    for b_name, cols_m, is_ora in blocks:
        df_m = pd.DataFrame(collect[b_name])
        out_rows.append(
            {
                "feature_block": b_name,
                "uses_oracle_tier": bool(is_ora),
                "n_features": len(cols_m),
                "ood_roc_auc": float(df_m["roc_auc"].mean()),
                "ood_ap": float(df_m["ap"].mean()),
                "ood_recall_top2_of_8": float(df_m["recall_at_2"].mean()),
                "ood_recall_top3_of_8": float(df_m["recall_at_3"].mean()),
                "ood_recall_top5_of_8": float(df_m["recall_at_5"].mean()),
            }
        )
    return pd.DataFrame(out_rows)


def main() -> None:
    proc_dir = ROOT / "data" / "processed"
    tab_dir = ROOT / "results" / "tables"
    tab_dir.mkdir(parents=True, exist_ok=True)

    prep_fn = _load_stage03_prepare()
    d_rep, obs_single_cols, obs_multi_cols, _ = prep_fn(pd.read_csv(proc_dir / "malm2024_qnta_reported.csv", low_memory=False))
    d_reproc, _, _, _ = prep_fn(pd.read_csv(proc_dir / "malm2024_qnta_reprocessed.csv", low_memory=False))
    kruve_df = pd.read_csv(proc_dir / "kruve_reported_response.csv", low_memory=False)
    grid_bridged = pd.read_csv(proc_dir / "malm2024_spiked_grid_with_kruve_response.csv", low_memory=False)

    ab1 = run_ablation1_factorial(d_rep, obs_single_cols, obs_multi_cols, alpha=0.10)
    ab1.to_csv(tab_dir / "ablation1_2d_factorial.csv", index=False)
    print("Cross-fitting and ensemble controls")
    print(ab1.to_string(index=False))

    ab2 = run_ablation2_staircase(d_rep, obs_single_cols, obs_multi_cols, alpha=0.10)
    ab2.to_csv(tab_dir / "ablation2_surrogate_subsets.csv", index=False)
    print("\nObservable covariates and known-tier sensitivity")
    print(ab2.to_string(index=False))

    ab3_m, ab3_n = run_ablation3_kruve(kruve_df)
    ab3_m.to_csv(tab_dir / "ablation3a_anchor_mechanisms.csv", index=False)
    ab3_n.to_csv(tab_dir / "ablation3b_prior_df_sensitivity.csv", index=False)
    print("\nAnchor adjustments at five compounds per panel")
    print(ab3_m.to_string(index=False))
    print("\nSensitivity to prior degrees of freedom")
    print(ab3_n.to_string(index=False))

    ab4 = run_ablation4_alpha_and_reprocessed(d_rep, d_reproc, obs_single_cols, obs_multi_cols)
    ab4.to_csv(tab_dir / "ablation4_alpha_and_reprocessed.csv", index=False)
    print("\nNominal coverage and reprocessed workflows")
    print(ab4.to_string(index=False))

    ab5 = run_ablation5_blindspot_blocks(grid_bridged)
    ab5.to_csv(tab_dir / "ablation5_blindspot_feature_blocks.csv", index=False)
    print("\nFeature sets for ranking held-out scaffolds")
    print(ab5.to_string(index=False))


if __name__ == "__main__":
    main()
