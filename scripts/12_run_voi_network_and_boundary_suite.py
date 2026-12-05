"""Stage 12: Deterministic sibling-grouped network compound residual sharing, concentration-schedule deconfounding,
orthogonal multi-matrix PFAS sharing, matched non-QC incremental QC audit, degradation sensitivity,
multi-archive cross-study residual transferability boundaries, Wilks single-batch tolerance rules,
equal-coverage PFAS comparison, and summed-concentration upward bias suite."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.network_transfer_and_bounds import (
    build_four_level_transfer_gradient,
    compute_pfas_equal_coverage_audit,
    compute_summed_concentration_bias,
    compute_wilks_and_split_conformal_table,
    extract_degraded_norman_suspects,
    run_counter_schedule_and_pfas_quota_audit,
    run_deployment_and_calibration_source_audit,
    run_external_cross_study_boundary_checks,
    run_kruve_within_vs_cross_study_transfer,
    run_matched_non_qc_incremental_audit,
    run_matched_patroon_pipeline_comparison,
    run_norman_voi_and_sharing_table,
    run_paired_qc_rules_replication,
    run_pfas_matrix_qc_audit,
    run_schedule_deconfounding_and_pfas_sharing,
)


def main() -> None:
    proc_dir = ROOT / "data" / "processed"
    raw_dir = ROOT / "data" / "raw"
    tab_dir = ROOT / "results" / "tables"
    aud_dir = ROOT / "results" / "audits"
    tab_dir.mkdir(parents=True, exist_ok=True)
    aud_dir.mkdir(parents=True, exist_ok=True)

    df_norman = pd.read_csv(proc_dir / "malm2024_qnta_reported.csv", low_memory=False)
    df_reproc = pd.read_csv(proc_dir / "malm2024_qnta_reprocessed.csv", low_memory=False)
    df_norman_c = pd.read_csv(proc_dir / "malm2024_compounds_rdkit.csv", low_memory=False)
    df_pfas = pd.read_csv(proc_dir / "pu2025_pfas_matrix_qnta.csv", low_memory=False)
    df_pfas24 = pd.read_csv(proc_dir / "pu2024_native_pfas_qnta.csv", low_memory=False)
    df_swiss_gw = pd.read_csv(proc_dir / "kruve2021_swiss_groundwater_slim.csv", low_memory=False)
    df_kruve = pd.read_csv(proc_dir / "kruve_reported_response.csv", low_memory=False)

    print("[1/7] Running sibling-grouped NORMAN VOI & compound sharing across all 4 estimators (200 QC draws)...", flush=True)
    rf_main, rf_per_lab = run_norman_voi_and_sharing_table(
        df_norman, estimator="RandFor-IE", clean_hygiene=True, strict_matrix_centering=True,
        n_qc_draws=200, n_boot=10000, seed=31, boot_seed=99,
    )
    rf_main.to_csv(tab_dir / "exp6a_norman_voi_main_rf.csv", index=False)
    rf_per_lab.to_csv(tab_dir / "exp6b_norman_per_lab_coverage_rf.csv", index=False)

    est_rob_frames = [rf_main]
    for idx_e, est in enumerate(("MLR-IE", "Structural similarity", "Close eluting"), start=1):
        est_df, _ = run_norman_voi_and_sharing_table(
            df_norman, estimator=est, clean_hygiene=True, strict_matrix_centering=True,
            n_qc_draws=200, n_boot=10000, seed=31 + idx_e, boot_seed=99 + idx_e,
        )
        est_rob_frames.append(est_df)
    pd.concat(est_rob_frames, ignore_index=True).to_csv(tab_dir / "exp6c_norman_voi_4estimators.csv", index=False)

    print("[2/7] Running uncorrected-data sensitivity, S2a compound-by-tier reference, centralized patRoon reprocessing, and matched non-QC incremental QC audit...", flush=True)
    rf_uncorr, _ = run_norman_voi_and_sharing_table(
        df_norman, estimator="RandFor-IE", clean_hygiene=False, strict_matrix_centering=False,
        n_qc_draws=100, n_boot=5000, seed=31, boot_seed=99,
    )
    rf_uncorr.insert(0, "sensitivity_variant", "Uncorrected_L39_Ungrouped_S8c")
    rf_s2a, _ = run_norman_voi_and_sharing_table(
        df_norman, estimator="RandFor-IE", clean_hygiene=True, strict_matrix_centering=True,
        n_qc_draws=100, n_boot=5000, seed=31, boot_seed=99, ref_col="design_conc_M",
    )
    rf_s2a.insert(0, "sensitivity_variant", "Corrected_Grouped_Nominal_S2a")
    degraded_names = extract_degraded_norman_suspects(raw_dir / "malm2024_ac4c02902_si_001.xlsx")
    df_stable = df_norman[~df_norman["Compound"].isin(degraded_names)].copy().reset_index(drop=True)
    deg_frames = [rf_uncorr, rf_s2a]
    for idx_d, est in enumerate(("RandFor-IE", "MLR-IE"), start=1):
        d_df, _ = run_norman_voi_and_sharing_table(
            df_stable, estimator=est, clean_hygiene=True, strict_matrix_centering=True,
            n_qc_draws=100, n_boot=10000, seed=131 + idx_d, boot_seed=199 + idx_d,
        )
        d_df.insert(0, "sensitivity_variant", f"Corrected_Grouped_Excl_{len(set(df_norman['Compound']) & set(degraded_names))}_TableS6b_Degraded")
        deg_frames.append(d_df)
    for idx_r, est in enumerate(("RandFor-IE", "MLR-IE"), start=1):
        rep_df, _ = run_norman_voi_and_sharing_table(
            df_reproc, estimator=est, clean_hygiene=True, strict_matrix_centering=True,
            n_qc_draws=200, n_boot=10000, seed=231 + idx_r, boot_seed=299 + idx_r,
        )
        rep_df.insert(0, "sensitivity_variant", "Centralized_Reprocessed_patRoon_S8c")
        deg_frames.append(rep_df)
    pd.concat(deg_frames, ignore_index=True).to_csv(tab_dir / "exp6d_norman_voi_excl_degraded.csv", index=False)

    matched_pat_df = run_matched_patroon_pipeline_comparison(df_norman, df_reproc)
    matched_pat_df.to_csv(tab_dir / "exp6o_norman_matched_patroon_pipeline.csv", index=False)

    paired_qc_df = run_paired_qc_rules_replication(df_norman, df_reproc, qc_counts=(5, 10, 20), n_draws=200, seed=47)
    paired_qc_df.to_csv(tab_dir / "exp6p_paired_qc_rules_audit.csv", index=False)

    inc_qc_df = run_matched_non_qc_incremental_audit(df_norman, estimator="RandFor-IE", qc_counts=(5, 10, 20), n_qc_draws=200, n_boot=5000)
    inc_qc_df.to_csv(tab_dir / "exp6k_matched_non_qc_incremental_audit.csv", index=False)

    print("[3/7] Running concentration-schedule deconfounding, counter-scheduled grid & PFAS quota audit...")
    deconf_df = run_schedule_deconfounding_and_pfas_sharing(
        df_norman, df_pfas, n_boot=10000, n_sched_perms=500, boot_per_perm=20, seed=20261204
    )
    deconf_df.to_csv(tab_dir / "exp6i_schedule_deconfounding_and_pfas_sharing.csv", index=False)

    quota_scan_df = run_counter_schedule_and_pfas_quota_audit(df_norman, df_pfas, n_syn_mix=500, seed=20261208)
    quota_scan_df.to_csv(tab_dir / "exp6m_counter_schedule_and_pfas_quota_scan.csv", index=False)

    print("[4/7] Running Kruve 16-publication residual boundary + external Swiss groundwater & EPA 2024->2025 PFAS checks...")
    kruve_boundary_df, kruve_units_df = run_kruve_within_vs_cross_study_transfer(
        df_kruve, n_boot=5000, rf_seed=1, boot_seed=20261203
    )
    kruve_boundary_df.to_csv(tab_dir / "exp6e_kruve_residual_transfer_boundary.csv", index=False)
    kruve_units_df.to_csv(aud_dir / "kruve_condition_group_residuals.csv", index=False)

    ext_boundary_df = run_external_cross_study_boundary_checks(
        df_norman=df_norman,
        df_norman_compounds=df_norman_c,
        df_swiss_gw=df_swiss_gw,
        df_pfas25=df_pfas,
        df_pfas24=df_pfas24,
        n_boot=10000,
        seed=20261206,
    )
    ext_boundary_df.to_csv(tab_dir / "exp6j_external_cross_study_boundary.csv", index=False)

    grad_df = build_four_level_transfer_gradient(
        df_norman=df_norman,
        df_pfas=df_pfas,
        kruve_boundary_df=kruve_boundary_df,
        ext_boundary_df=ext_boundary_df,
    )
    grad_df.to_csv(tab_dir / "exp6l_transfer_gradient_summary.csv", index=False)

    print("[6/7] Computing Wilks single-batch tolerance table, summed-concentration bias, and PFAS equal-coverage audit...")
    wilks_df = compute_wilks_and_split_conformal_table(df_norman=df_norman, seed=20261204)
    wilks_df.to_csv(tab_dir / "exp6f_wilks_and_split_calibrant_rules.csv", index=False)

    sum_bias_df = compute_summed_concentration_bias(df_norman=df_norman, df_pfas=df_pfas, seed=3)
    sum_bias_df.to_csv(tab_dir / "exp6g_summed_concentration_bias.csv", index=False)

    pfas_eq_df = compute_pfas_equal_coverage_audit(df_pfas=df_pfas, seed=20261205)
    pfas_eq_df.to_csv(tab_dir / "exp6h_pfas_equal_coverage_audit.csv", index=False)

    pfas_mqc_df = run_pfas_matrix_qc_audit(df_pfas=df_pfas, qc_counts=(0, 3, 5), n_draws=200, seed=45)
    pfas_mqc_df.to_csv(tab_dir / "exp6n_pfas_matrix_qc_audit.csv", index=False)

    deploy_df = run_deployment_and_calibration_source_audit(
        df_norman=df_norman,
        pu2025_xlsx_path=raw_dir / "pu2025_216_2025_5796_MOESM2_ESM.xlsx",
    )
    deploy_df.to_csv(tab_dir / "exp6q_deployment_and_calibration_source_audit.csv", index=False)

    receipt = {
        "degraded_suspects_excluded_in_sensitivity": sorted(set(df_norman["Compound"]) & set(degraded_names)),
        "n_degraded_excluded": len(set(df_norman["Compound"]) & set(degraded_names)),
        "corrected_rf_n_workflows": int(rf_main["n_workflows"].iloc[0]),
        "corrected_rf_n_records": int(rf_main["n_records"].iloc[0]),
        "corrected_rf_fold_factor_raw_to_shared": [
            round(float(rf_main.loc[rf_main["scenario_id"] == "no_info_fixed", "fold_factor_around_corrected"].iloc[0]), 3),
            round(float(rf_main.loc[rf_main["scenario_id"] == "shared_all_cross", "fold_factor_around_corrected"].iloc[0]), 3),
        ],
        "corrected_rf_1p2uM_shared_cross_delta_fcr_pp": round(
            float(rf_main.loc[rf_main["scenario_id"] == "shared_all_cross", "delta_fcr_1p2uM_pp"].iloc[0]), 3
        ),
        "corrected_rf_worst_lab_cov_fixed_shared_5qc_10qc": [
            round(float(rf_main.loc[rf_main["scenario_id"] == s, "worst_workflow_coverage_pct"].iloc[0]), 2)
            for s in ("no_info_fixed", "shared_all_cross", "shared_plus_5qc", "shared_plus_10qc")
        ],
        "pfas_brfglobal_50ngg_delta_fcr_pp": round(
            float(
                deconf_df.loc[
                    (deconf_df["regime_id"] == "pfas_orthogonal_ladder")
                    & (deconf_df["estimator"] == "EPA BRFglobal")
                    & (deconf_df["threshold_label"] == "50 ng/g"),
                    "delta_fcr_pp",
                ].iloc[0]
            ),
            3,
        ),
        "kruve_within_vs_cross_pub_r": [
            round(float(kruve_boundary_df.loc[kruve_boundary_df["stratum_id"] == "same_pub_diff_cond", "residual_r"].iloc[0]), 3),
            round(float(kruve_boundary_df.loc[kruve_boundary_df["stratum_id"] == "diff_pub_all", "residual_r"].iloc[0]), 3),
        ],
        "kruve_common54_within_vs_cross_r": [
            round(float(kruve_boundary_df.loc[kruve_boundary_df["stratum_id"] == "same_pub_common54", "residual_r"].iloc[0]), 3),
            round(float(kruve_boundary_df.loc[kruve_boundary_df["stratum_id"] == "diff_pub_common54", "residual_r"].iloc[0]), 3),
        ],
    }
    (aud_dir / "stage12_voi_boundary_receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[7/7] Stage 12 complete:", json.dumps(receipt, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
