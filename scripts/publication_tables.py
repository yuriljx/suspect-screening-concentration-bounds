"""Build formatted manuscript and supplementary tables and the machine-readable Supporting_Data.zip archive from verified CSV outputs."""

from __future__ import annotations

import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
import pandas as pd


def markdown_table(headings: list[str], rows: list[list[object]]) -> str:
    def clean(x: object) -> str:
        return str(x).replace("|", "/")

    def line(row: list[object]) -> str:
        return "| " + " | ".join(clean(v) for v in row) + " |"

    return "\n".join([line(headings), line(["---"] * len(headings)), *(line(row) for row in rows)])


TABLE_CAPTIONS = {
    "VARIANCE": "Table 1.",
    "VOI_MAIN": "Table 2.",
    "DECONFOUNDING": "Table 3.",
    "KRUVE_BOUNDARY": "Table 4.",
    "DESIGN_RULES": "Table 5.",
    "S_ROBUST": "Table S1.",
    "S_PATROON_MATCHED": "Table S1b.",
    "S_PFAS_EQ": "Table S2.",
    "S_CQR_NEG": "Table S3.",
    "S_REF": "Table S4.",
    "S_KRUVE_ANCHOR": "Table S5.",
    "S_RANK": "Table S6.",
}


def publication_tables(root: Path) -> dict[str, str]:
    def read(name: str) -> pd.DataFrame:
        return pd.read_csv(root / "results" / "tables" / f"{name}.csv")

    def pct1(x: float) -> str:
        return "—" if pd.isna(x) else f"{100.0 * float(x):.1f}"

    def num2(x: float) -> str:
        return "—" if pd.isna(x) else f"{float(x):.2f}"

    tables: dict[str, str] = {}

    vd = read("exp5a_variance_decomposition_7paradigms")
    cohort_labels = {
        "NORMAN_Reported_ESI+": "NORMAN Reported (ESI+)",
        "NORMAN_Reprocessed_ESI+": "NORMAN Reprocessed (ESI+)",
        "EPA_Kruve_PFAS_ESI-": "EPA/Kruve PFAS (ESI−)",
    }
    keep_t1 = vd[
        (vd["cohort"] == "NORMAN_Reported_ESI+")
        | ((vd["cohort"] == "NORMAN_Reprocessed_ESI+") & (vd["estimator"].isin(["RandFor-IE", "MLR-IE"])))
        | (vd["cohort"] == "EPA_Kruve_PFAS_ESI-")
    ].copy()
    t1_rows = []
    for r in keep_t1.itertuples():
        comp_seq = float(r.group_b_seq_pct) if hasattr(r, "group_b_seq_pct") else float(r.additive_pct - r.group_a_marg_pct)
        t1_rows.append(
            [
                cohort_labels.get(r.cohort, r.cohort),
                r.estimator.replace(" (ESI-)", ""),
                f"{int(r.n_rows):,}",
                f"{r.sd_log10:.3f}",
                f"{r.group_a_marg_pct:.1f}",
                f"{comp_seq:.1f}",
                f"{r.interaction_pct:.1f} ({r.interaction_pct_ci_low:.1f}–{r.interaction_pct_ci_high:.1f})",
                f"{r.within_pct:.1f}",
                f"{r.marginal_conc_r2_pct:.2f}",
            ]
        )
    tables["VARIANCE"] = markdown_table(
        [
            "Cohort (mode)",
            "Semiquantitative strategy",
            "n",
            r"SD ($\log_{10}$)",
            "Workflow / matrix (%)",
            "Compound adj. (%)",
            "Interaction (%, 95% CI)",
            "Within-cell (%)",
            "Marg. conc. R² (%)",
        ],
        t1_rows,
    )

    voi = read("exp6a_norman_voi_main_rf").set_index("scenario_id")
    v4 = read("exp6c_norman_voi_4estimators")
    vd_deg = read("exp6d_norman_voi_excl_degraded")
    t2_order = [
        ("no_info_fixed", "RandFor-IE: No extra info (constant factor)"),
        ("lab_offset_oracle", "RandFor-IE: Workflow offset, all other compounds"),
        ("lab_offset_5qc", "RandFor-IE: Workflow offset, 5 in-run QC"),
        ("lab_offset_10qc", "RandFor-IE: Workflow offset, 10 in-run QC"),
        ("lab_offset_20qc", "RandFor-IE: Workflow offset, 20 in-run QC"),
        ("lab_ridge_struct", "RandFor-IE: Within-workflow descriptor ridge"),
        ("shared_all_cross", "RandFor-IE: Shared compound, all non-sibling labs"),
        ("shared_k10_cross", "RandFor-IE: Shared compound, 10 non-sibling labs"),
        ("shared_k3_cross", "RandFor-IE: Shared compound, 3 non-sibling labs"),
        ("shared_plus_5qc", "RandFor-IE: Shared compound + 5 symmetric QC"),
        ("shared_plus_10qc", "RandFor-IE: Shared compound + 10 symmetric QC"),
        ("shared_plus_20qc", "RandFor-IE: Shared compound + 20 symmetric QC"),
        ("shared_eb_10qc", "RandFor-IE: Shared compound + 10 EB-shrunk QC"),
        ("shared_plus_oracle", "RandFor-IE: Shared compound + full lab offset"),
    ]
    t2_rows = []
    for sid, lbl in t2_order:
        r = voi.loc[sid]
        if sid == "no_info_fixed":
            c06 = f"{r.delta_fcr_0p6uM_pp:+.1f} ({r.fcr_0p6uM_pct:.1f}% vs. {r.matched_const_fcr_0p6uM_pct:.1f}%)"
            c12 = f"{r.delta_fcr_1p2uM_pp:+.1f} ({r.fcr_1p2uM_pct:.1f}% vs. {r.matched_const_fcr_1p2uM_pct:.1f}%)"
            c24 = f"{r.delta_fcr_2p4uM_pp:+.1f} ({r.fcr_2p4uM_pct:.1f}% vs. {r.matched_const_fcr_2p4uM_pct:.1f}%)"
            fold_str = f"{r.fold_factor_around_corrected:.2f}× (—)"
        else:
            c06 = f"{r.delta_fcr_0p6uM_pp:+.1f} ({r.ci_low_0p6uM_pp:+.1f} to {r.ci_high_0p6uM_pp:+.1f})"
            c12 = f"{r.delta_fcr_1p2uM_pp:+.1f} ({r.ci_low_1p2uM_pp:+.1f} to {r.ci_high_1p2uM_pp:+.1f})"
            c24 = f"{r.delta_fcr_2p4uM_pp:+.1f} ({r.ci_low_2p4uM_pp:+.1f} to {r.ci_high_2p4uM_pp:+.1f})"
            fold_str = f"{r.fold_factor_around_corrected:.2f}× ({r.pct_records_bound_lowered:.0f}%)"
        t2_rows.append(
            [
                lbl,
                fold_str,
                f"{r.median_bound_over_raw_est:.2f}× / {r.bound_over_raw_90_90_lowo:.1f}×",
                f"{r.worst_workflow_coverage_pct:.1f} / {r.p10_workflow_coverage_pct:.1f}",
                c06,
                c12,
                c24,
            ]
        )
    for est_nm, short_nm in [
        ("MLR-IE", "MLR-IE"),
        ("Structural similarity", "Struct. sim."),
        ("Close eluting", "Close eluting"),
    ]:
        sub_e = v4[v4["estimator"] == est_nm].set_index("scenario_id")
        r0 = sub_e.loc["no_info_fixed"]
        rs = sub_e.loc["shared_all_cross"]
        t2_rows.append(
            [
                f"{short_nm}: Shared compound (raw {r0.fold_factor_around_corrected:.2f}×; 90/90 {r0.bound_over_raw_90_90_lowo:.1f}×)",
                f"{rs.fold_factor_around_corrected:.2f}× ({rs.pct_records_bound_lowered:.0f}%)",
                f"{rs.median_bound_over_raw_est:.2f}× / {rs.bound_over_raw_90_90_lowo:.1f}×",
                f"{rs.worst_workflow_coverage_pct:.1f} / {rs.p10_workflow_coverage_pct:.1f}",
                f"{rs.delta_fcr_0p6uM_pp:+.1f} ({rs.ci_low_0p6uM_pp:+.1f} to {rs.ci_high_0p6uM_pp:+.1f})",
                f"{rs.delta_fcr_1p2uM_pp:+.1f} ({rs.ci_low_1p2uM_pp:+.1f} to {rs.ci_high_1p2uM_pp:+.1f})",
                f"{rs.delta_fcr_2p4uM_pp:+.1f} ({rs.ci_low_2p4uM_pp:+.1f} to {rs.ci_high_2p4uM_pp:+.1f})",
            ]
        )
    rep_rf = vd_deg[(vd_deg["sensitivity_variant"] == "Centralized_Reprocessed_patRoon_S8c") & (vd_deg["estimator"] == "RandFor-IE")].set_index("scenario_id")
    if len(rep_rf) > 0:
        rr0 = rep_rf.loc["no_info_fixed"]
        rrs = rep_rf.loc["shared_all_cross"]
        t2_rows.append(
            [
                f"patRoon Reproc. RandFor-IE: Shared (different record set, n = {int(rrs.n_records):,}; raw {rr0.fold_factor_around_corrected:.2f}×; 90/90 {rr0.bound_over_raw_90_90_lowo:.1f}×)",
                f"{rrs.fold_factor_around_corrected:.2f}× ({rrs.pct_records_bound_lowered:.0f}%)",
                f"{rrs.median_bound_over_raw_est:.2f}× / {rrs.bound_over_raw_90_90_lowo:.1f}×",
                f"{rrs.worst_workflow_coverage_pct:.1f} / {rrs.p10_workflow_coverage_pct:.1f}",
                f"{rrs.delta_fcr_0p6uM_pp:+.1f} ({rrs.ci_low_0p6uM_pp:+.1f} to {rrs.ci_high_0p6uM_pp:+.1f})",
                f"{rrs.delta_fcr_1p2uM_pp:+.1f} ({rrs.ci_low_1p2uM_pp:+.1f} to {rrs.ci_high_1p2uM_pp:+.1f})",
                f"{rrs.delta_fcr_2p4uM_pp:+.1f} ({rrs.ci_low_2p4uM_pp:+.1f} to {rrs.ci_high_2p4uM_pp:+.1f})",
            ]
        )
    tables["VOI_MAIN"] = markdown_table(
        [
            "Strategy & information scenario (grouped LOWO)",
            "90% fold (% low.)",
            "Marg. / 90-90 LOWO",
            "Worst / P10 cov. (%)",
            "ΔFCR @ 0.6 µM (pp)",
            "ΔFCR @ 1.2 µM (pp)",
            "ΔFCR @ 2.4 µM (pp)",
        ],
        t2_rows,
    )

    dc = read("exp6i_schedule_deconfounding_and_pfas_sharing")
    t3_keep = [
        ("norman_shared_schedule", "RandFor-IE", "1.20 µM", "NORMAN shared (U ≥ T): RandFor-IE (1.20 µM)"),
        ("norman_shared_schedule", "MLR-IE", "1.20 µM", "NORMAN shared (U ≥ T): MLR-IE (1.20 µM)"),
        ("norman_shared_schedule", "Structural similarity", "1.20 µM", "NORMAN shared (U ≥ T): Struct. sim. (1.20 µM)"),
        ("norman_shared_schedule", "Close eluting", "1.20 µM", "NORMAN shared (U ≥ T): Close eluting (1.20 µM)"),
        ("norman_uncoupled_schedules", "RandFor-IE", "1.20 µM", "NORMAN decoupled (U ≥ T): RandFor-IE (1.20 µM)"),
        ("norman_uncoupled_schedules", "MLR-IE", "1.20 µM", "NORMAN decoupled (U ≥ T): MLR-IE (1.20 µM)"),
        ("norman_uncoupled_schedules", "Structural similarity", "1.20 µM", "NORMAN decoupled (U ≥ T): Struct. sim. (1.20 µM)"),
        ("norman_uncoupled_schedules", "Close eluting", "1.20 µM", "NORMAN decoupled (U ≥ T): Close eluting (1.20 µM)"),
        ("norman_counter_scheduled_wetlab", "RandFor-IE", "0.20 µM", "NORMAN counter-sched. (point rank, 55% quota): RandFor-IE (0.20 µM)"),
        ("norman_counter_scheduled_wetlab", "MLR-IE", "0.20 µM", "NORMAN counter-sched. (point rank, 55% quota): MLR-IE (0.20 µM)"),
        ("norman_counter_scheduled_wetlab", "Structural similarity", "0.20 µM", "NORMAN counter-sched. (point rank, 55% quota): Struct. sim. (0.20 µM)"),
        ("norman_counter_scheduled_wetlab", "Close eluting", "0.20 µM", "NORMAN counter-sched. (point rank, 55% quota): Close eluting (0.20 µM)"),
        ("pfas_orthogonal_ladder", "Kruve IEreg", "10 ng/g", "PFAS co-diluted (U ≥ T): Kruve IEreg (10 ng/g)"),
        ("pfas_orthogonal_ladder", "Kruve IEreg", "25 ng/g", "PFAS co-diluted (U ≥ T): Kruve IEreg (25 ng/g)"),
        ("pfas_orthogonal_ladder", "Kruve IEreg", "50 ng/g", "PFAS co-diluted (U ≥ T): Kruve IEreg (50 ng/g)"),
        ("pfas_orthogonal_ladder", "EPA BRFglobal", "10 ng/g", "PFAS co-diluted (U ≥ T): EPA BRFglobal (10 ng/g)"),
        ("pfas_orthogonal_ladder", "EPA BRFglobal", "25 ng/g", "PFAS co-diluted (U ≥ T): EPA BRFglobal (25 ng/g)"),
        ("pfas_orthogonal_ladder", "EPA BRFglobal", "50 ng/g", "PFAS co-diluted (U ≥ T): EPA BRFglobal (50 ng/g)"),
        ("pfas_orthogonal_ladder", "EPA BRFexpert", "10 ng/g", "PFAS co-diluted (U ≥ T): EPA BRFexpert (10 ng/g)"),
        ("pfas_orthogonal_ladder", "EPA BRFexpert", "25 ng/g", "PFAS co-diluted (U ≥ T): EPA BRFexpert (25 ng/g)"),
        ("pfas_orthogonal_ladder", "EPA BRFexpert", "50 ng/g", "PFAS co-diluted (U ≥ T): EPA BRFexpert (50 ng/g)"),
    ]
    t3_rows = []
    for rid, est_nm, thr_lbl, row_lbl in t3_keep:
        r = dc[(dc["regime_id"] == rid) & (dc["estimator"] == est_nm) & (dc["threshold_label"] == thr_lbl)].iloc[0]
        if pd.isna(r.fold_factor_shared_90):
            fold_col = "— (55% quota)"
        else:
            fold_col = f"{r.fold_factor_raw_90:.2f}× → {r.fold_factor_shared_90:.2f}×"
        if rid == "norman_uncoupled_schedules":
            sf_col = "0.0% (shared)"
        elif rid == "norman_counter_scheduled_wetlab":
            sf_col = f"{r.donor_conc_negctrl_fcr_pct:.1f}% ({r.same_tier_donor_negctrl_fcr_pct:.1f}% tier)"
        else:
            sf_col = f"{r.donor_conc_negctrl_fcr_pct:.1f}%"
        t3_rows.append(
            [
                row_lbl,
                f"{int(r.n_records):,} ({int(r.n_positives)})",
                f"{r.schedule_r2:.3f}",
                fold_col,
                sf_col,
                f"{r.raw_fcr_pct:.1f}% → {r.shared_fcr_pct:.1f}%",
                f"{r.delta_fcr_pp:+.1f} ({r.ci_low_pp:+.1f} to {r.ci_high_pp:+.1f})",
            ]
        )
    tables["DECONFOUNDING"] = markdown_table(
        [
            "Schedule regime, decision rule & estimator",
            "n (exceed.)",
            "Sched. R²",
            "90% fold (raw → shared)",
            "Signal-free FCR",
            "Raw → Shared FCR",
            "ΔFCR (pp, 95% interval)",
        ],
        t3_rows,
    )

    grad = read("exp6l_transfer_gradient_summary")
    kb = read("exp6e_kruve_residual_transfer_boundary")
    ext = read("exp6j_external_cross_study_boundary")
    t4_rows = []
    for est_p in ("Kruve IEreg", "EPA BRFglobal", "EPA BRFexpert"):
        rg = grad[(grad["transfer_level"] == 1) & (grad["estimator_or_stratum"] == est_p)].iloc[0]
        t4_rows.append(
            [
                f"Level 1 (within-study cross-matrix): PFAS {est_p.replace('Kruve ', '').replace('EPA ', '')}",
                f"{int(rg.n_eval):,} rows / {int(rg.n_compounds)}",
                f"{rg.residual_r:.2f}",
                f"{rg.rmse_baseline_centered_log10:.3f}",
                f"{rg.rmse_transferred_centered_log10:.3f} ({rg.rmse_pct_change:+.0f}%)",
                "—",
            ]
        )
    rg_rf = grad[(grad["transfer_level"] == 2) & (grad["estimator_or_stratum"] == "RandFor-IE")].iloc[0]
    rg_mlr = grad[(grad["transfer_level"] == 2) & (grad["estimator_or_stratum"] == "MLR-IE")].iloc[0]
    for rg, snm in [(rg_rf, "NORMAN RandFor-IE (38 WFs)"), (rg_mlr, "NORMAN MLR-IE (39 WFs)")]:
        t4_rows.append(
            [
                f"Level 2 (within-trial cross-lab): {snm}",
                f"{int(rg.n_eval):,} rows / {int(rg.n_compounds)}",
                f"{rg.residual_r:.2f}",
                f"{rg.rmse_baseline_centered_log10:.3f}",
                f"{rg.rmse_transferred_centered_log10:.3f} ({rg.rmse_pct_change:+.0f}%)",
                "—",
            ]
        )
    kb_keep = [
        ("same_pub_diff_cond", "Level 2 (same study, diff. condition): Kruve all"),
        ("same_pub_common54", "Level 2 (same study): 54-compound matched subset"),
        ("same_pub_source_balanced", "Level 2 (same study): source-pair balanced"),
        ("diff_pub_all", "Level 3 (diff. study): all condition pairs"),
        ("diff_pub_common54", "Level 3 (diff. study): 54-compound matched subset"),
        ("diff_pub_source_balanced", "Level 3 (diff. study): source-pair balanced"),
        ("diff_pub_same_scale_logrf", "Level 3 (diff. study): both reporting logRF (same scale)"),
        ("diff_pub_matched_eluent", "Level 3 (diff. study): matched pH + modifier + NH4"),
        ("diff_pub_slope_anchored", "Level 3 (diff. study): intercept + slope anchored"),
    ]
    kb_idx = kb.set_index("stratum_id")
    for sid, slbl in kb_keep:
        r = kb_idx.loc[sid]
        t4_rows.append(
            [
                slbl,
                f"{int(r.n_ordered_pairs):,} / {int(r.n_unique_compounds)}",
                f"{r.residual_r:.2f} ({r.ci_low_r:+.2f} to {r.ci_high_r:+.2f})",
                f"{r.rmse_uncorrected_log10:.3f}",
                f"{r.rmse_raw_transfer_log10:.3f} ({r.rmse_pct_change_raw_transfer:+.0f}%)",
                f"{r.rmse_eb_shrunk_log10:.3f} (w = {r.median_eb_weight:.2f})",
            ]
        )
    ext_idx = ext.set_index("bridge_id")
    ext_keep = [
        ("norman2024_to_swiss_gw2021_rf_unspiked", "Level 4 (ext.): NORMAN → Swiss GW (unspiked, 12 comp.)"),
        ("norman2024_to_swiss_gw2021_rf_pooled", "Level 4 (ext.): NORMAN → Swiss GW (pooled spiked + unspiked)"),
        ("epa_pu2024_native_to_pu2025_labeled_brfexp", "Level 4 (ext.): EPA 2024 native → 2025 PFAS (BRFexpert)"),
        ("epa_pu2024_native_to_pu2025_labeled_brfglob", "Level 4 (ext.): EPA 2024 native → 2025 PFAS (BRFglobal)"),
    ]
    for bid, blbl in ext_keep:
        rx = ext_idx.loc[bid]
        pct_dir = (float(rx.rmse_direct_transfer_log10) / float(rx.rmse_uncorrected_log10) - 1.0) * 100.0
        pct_eb = (float(rx.rmse_eb_shrunk_log10) / float(rx.rmse_uncorrected_log10) - 1.0) * 100.0
        t4_rows.append(
            [
                blbl,
                f"{int(rx.n_records):,} rows / {int(rx.n_shared_compounds)}",
                f"{rx.residual_r:.2f} ({rx.ci_low_r:+.2f} to {rx.ci_high_r:+.2f})",
                f"{rx.rmse_uncorrected_log10:.3f}",
                f"{rx.rmse_direct_transfer_log10:.3f} ({pct_dir:+.0f}%; {rx.rmse_offset_aligned_transfer_log10:.3f} align.)",
                f"{rx.rmse_eb_shrunk_log10:.3f} ({pct_eb:+.0f}%, oracle)",
            ]
        )
    tables["KRUVE_BOUNDARY"] = markdown_table(
        [
            "Operational distance level & comparison",
            "Pairs or rows / comp.",
            "Residual r (95% CI)",
            "Baseline RMSE",
            "Direct RMSE (Δ%; align.)",
            "EB-shrunk RMSE",
        ],
        t4_rows,
    )

    wk = read("exp6f_wilks_and_split_calibrant_rules").set_index("m_calibrants")
    sb = read("exp6g_summed_concentration_bias")
    t5_rows = []
    for m_v in (5, 10, 15, 22, 29, 45):
        rw = wk.loc[m_v]
        sc_str = "Split conformal: ∞" if int(rw.split_conformal_rank_k) < 0 else f"k={int(rw.split_conformal_rank_k)}: {rw.split_conformal_prob_batch_ge90_pct:.1f}% theory"
        if int(rw.wilks_90_90_smallest_k) < 0:
            wk_str = f"Max (k={m_v}): {rw.max_rule_prob_batch_ge90_pct:.1f}% (≥90%; <90% target)"
        else:
            wk_str = f"Max (k={m_v}): {rw.max_rule_prob_batch_ge90_pct:.1f}% (≥90%); {rw.max_rule_prob_batch_ge95_pct:.1f}% (≥95%)"
        mult_str = f"Max med.: {rw.norman_median_max_multiplier:.2f}×" if pd.notna(rw.norman_median_max_multiplier) else "95/90 met (m=45)"
        t5_rows.append([f"In-run calibrants: m = {m_v}", sc_str, wk_str, mult_str])
    rw22 = wk.loc[22]
    if hasattr(rw22, "paired_m22_rf_raw_mult") and pd.notna(rw22.paired_m22_rf_raw_mult):
        for tag_e, nm_e in [("rf", "RandFor-IE"), ("mlr", "MLR-IE"), ("struct", "Struct. sim."), ("close", "Close eluting")]:
            nw_e = int(getattr(rw22, f"paired_m22_{tag_e}_n_workflows"))
            rm_e = float(getattr(rw22, f"paired_m22_{tag_e}_raw_mult"))
            sm_e = float(getattr(rw22, f"paired_m22_{tag_e}_shared_mult"))
            lw_e = float(getattr(rw22, f"paired_m22_{tag_e}_pct_lowered"))
            ar_e = float(getattr(rw22, f"paired_m22_{tag_e}_comp_att_raw_pct"))
            as_e = float(getattr(rw22, f"paired_m22_{tag_e}_comp_att_shared_pct"))
            ao_e = float(getattr(rw22, f"paired_m22_{tag_e}_comp_att_within_outer_pct"))
            rr_e = float(getattr(rw22, f"paired_m22_{tag_e}_rec_att_raw_pct"))
            rs_e = float(getattr(rw22, f"paired_m22_{tag_e}_rec_att_shared_pct"))
            ms_e = float(getattr(rw22, f"paired_m22_{tag_e}_mean_rec_cov_shared_pct"))
            red_e = (sm_e / rm_e - 1.0) * 100.0
            t5_rows.append(
                [
                    f"Matched m = 22 + network ({nm_e}, {nw_e} WFs)",
                    f"Standalone: {rm_e:.2f}×; ≥90%-rec. panels {rr_e:.1f}%→{rs_e:.1f}%",
                    f"Comp. {ar_e:.1f}%→{as_e:.1f}% (outer-score {ao_e:.1f}%; mean rec. {ms_e:.1f}%)",
                    f"Hybrid: {sm_e:.2f}× ({red_e:+.0f}%; {lw_e:.0f}% low.)",
                ]
            )
    for rs in sb.itertuples():
        is_n = rs.cohort.startswith("NORMAN")
        lbl_dom = f"Quantified subtotal (NORMAN {rs.estimator})" if is_n else f"Quantified subtotal (PFAS {rs.estimator.replace('Kruve ', '').replace('EPA ', '')})"
        full_note = f"; full-42: {rs.full_panel_sum_median_est_over_true:.2f}×" if is_n else f"; full-19: {rs.full_panel_sum_median_est_over_true:.2f}×"
        t5_rows.append(
            [
                lbl_dom,
                f"Per-record med.: {rs.per_record_median_est_over_true:.2f}×",
                f"Subtotal med.: {rs.sample_sum_median_est_over_true:.2f}× (P5–P95: {rs.sample_sum_p5_ratio:.2f}–{rs.sample_sum_p95_ratio:.1f}×{full_note})",
                f"{rs.share_of_sums_overestimated_pct:.0f}% subtotals > true",
            ]
        )
    tables["DESIGN_RULES"] = markdown_table(
        [
            "Design rule / aggregation domain",
            "Split-conformal / per-record behavior",
            "Theoretical P(batch cov. ≥ 90%) or sum ratio",
            "NORMAN max factor / sum bias",
        ],
        t5_rows,
    )

    inc_qc = read("exp6k_matched_non_qc_incremental_audit")
    ts1_rows = []
    for est_nm in ("RandFor-IE", "MLR-IE", "Structural similarity", "Close eluting"):
        sub_e = v4[v4["estimator"] == est_nm].set_index("scenario_id")
        r0 = sub_e.loc["no_info_fixed"]
        rs = sub_e.loc["shared_all_cross"]
        rq5 = sub_e.loc["shared_plus_5qc"]
        rq10 = sub_e.loc["shared_plus_10qc"]
        rq20 = sub_e.loc["shared_plus_20qc"]
        ts1_rows.append(
            [
                f"{est_nm} (grouped, {int(rs.n_compounds)} suspects; sym. QC)",
                f"{r0.fold_factor_around_corrected:.2f}× → {rs.fold_factor_around_corrected:.2f}× ({rs.pct_records_bound_lowered:.0f}%)",
                f"{rs.delta_fcr_0p6uM_pp:+.1f} ({rs.ci_low_0p6uM_pp:+.1f} to {rs.ci_high_0p6uM_pp:+.1f})",
                f"{rs.delta_fcr_1p2uM_pp:+.1f} ({rs.ci_low_1p2uM_pp:+.1f} to {rs.ci_high_1p2uM_pp:+.1f})",
                f"{rq5.delta_fcr_1p2uM_pp:+.1f} / {rq10.delta_fcr_1p2uM_pp:+.1f} / {rq20.delta_fcr_1p2uM_pp:+.1f}",
                f"{rs.worst_workflow_coverage_pct:.1f}% → {rq5.worst_workflow_coverage_pct:.1f}% / {rq10.worst_workflow_coverage_pct:.1f}% / {rq20.worst_workflow_coverage_pct:.1f}%",
            ]
        )
    for est_nm in ("RandFor-IE", "MLR-IE"):
        sub_e = v4[v4["estimator"] == est_nm].set_index("scenario_id")
        r0 = sub_e.loc["no_info_fixed"]
        rs = sub_e.loc["shared_all_cross"]
        gp5 = sub_e.loc["shared_pos_5qc"]
        gp10 = sub_e.loc["shared_pos_10qc"]
        gp20 = sub_e.loc["shared_pos_20qc"]
        ts1_rows.append(
            [
                rf"{est_nm} (exploratory guardrail QC $\delta^{{+}} \ge 0$; 90/90: {rs.bound_over_raw_90_90_lowo:.1f}×→{gp10.bound_over_raw_90_90_lowo:.1f}×)",
                f"{r0.fold_factor_around_corrected:.2f}× → {gp10.fold_factor_around_corrected:.2f}× (+10 QC, {gp10.pct_records_bound_lowered:.0f}%)",
                f"+10 QC: {gp10.delta_fcr_0p6uM_pp:+.1f} ({gp10.ci_low_0p6uM_pp:+.1f} to {gp10.ci_high_0p6uM_pp:+.1f})",
                f"+10 QC: {gp10.delta_fcr_1p2uM_pp:+.1f} ({gp10.ci_low_1p2uM_pp:+.1f} to {gp10.ci_high_1p2uM_pp:+.1f})",
                f"{gp5.delta_fcr_1p2uM_pp:+.1f} / {gp10.delta_fcr_1p2uM_pp:+.1f} / {gp20.delta_fcr_1p2uM_pp:+.1f}",
                f"{rs.worst_workflow_coverage_pct:.1f}% → {gp5.worst_workflow_coverage_pct:.1f}% / {gp10.worst_workflow_coverage_pct:.1f}% / {gp20.worst_workflow_coverage_pct:.1f}%",
            ]
        )
        if "shared_eb_10qc" in sub_e.index:
            eb5 = sub_e.loc["shared_eb_5qc"]
            eb10 = sub_e.loc["shared_eb_10qc"]
            eb20 = sub_e.loc["shared_eb_20qc"]
            ts1_rows.append(
                [
                    f"{est_nm} (donor-estimated EB-shrunk QC; 90/90: {rs.bound_over_raw_90_90_lowo:.1f}×→{eb10.bound_over_raw_90_90_lowo:.1f}×)",
                    f"{r0.fold_factor_around_corrected:.2f}× → {eb10.fold_factor_around_corrected:.2f}× (+10 QC, {eb10.pct_records_bound_lowered:.0f}%)",
                    f"+10 QC: {eb10.delta_fcr_0p6uM_pp:+.1f} ({eb10.ci_low_0p6uM_pp:+.1f} to {eb10.ci_high_0p6uM_pp:+.1f})",
                    f"+10 QC: {eb10.delta_fcr_1p2uM_pp:+.1f} ({eb10.ci_low_1p2uM_pp:+.1f} to {eb10.ci_high_1p2uM_pp:+.1f})",
                    f"{eb5.delta_fcr_1p2uM_pp:+.1f} / {eb10.delta_fcr_1p2uM_pp:+.1f} / {eb20.delta_fcr_1p2uM_pp:+.1f}",
                    f"{rs.worst_workflow_coverage_pct:.1f}% → {eb5.worst_workflow_coverage_pct:.1f}% / {eb10.worst_workflow_coverage_pct:.1f}% / {eb20.worst_workflow_coverage_pct:.1f}%",
                ]
            )
    for var_id, est_nm, lbl_v in [
        ("Centralized_Reprocessed_patRoon_S8c", "RandFor-IE", "RandFor-IE (centralized patRoon reprocessed, 36 WFs; sym. QC)"),
        ("Centralized_Reprocessed_patRoon_S8c", "MLR-IE", "MLR-IE (centralized patRoon reprocessed, 33 WFs; sym. QC)"),
        ("Uncorrected_L39_Ungrouped_S8c", "RandFor-IE", "RandFor-IE (uncorrected L39/L41, ungrouped, n = 8,484)"),
        ("Corrected_Grouped_Nominal_S2a", "RandFor-IE", "RandFor-IE (compound-by-tier [1]-S2a reference, n = 8,283)"),
        ("Corrected_Grouped_Excl_15_TableS6b_Degraded", "RandFor-IE", "RandFor-IE (excl. 15 [1]-S6b suspects, 26 suspects)"),
        ("Corrected_Grouped_Excl_15_TableS6b_Degraded", "MLR-IE", "MLR-IE (excl. 15 [1]-S6b suspects, 27 suspects)"),
    ]:
        sub_d = vd_deg[(vd_deg["sensitivity_variant"] == var_id) & (vd_deg["estimator"] == est_nm)].set_index("scenario_id")
        r0 = sub_d.loc["no_info_fixed"]
        rs = sub_d.loc["shared_all_cross"]
        rq5 = sub_d.loc["shared_plus_5qc"]
        rq10 = sub_d.loc["shared_plus_10qc"]
        rq20 = sub_d.loc["shared_plus_20qc"]
        ts1_rows.append(
            [
                lbl_v,
                f"{r0.fold_factor_around_corrected:.2f}× → {rs.fold_factor_around_corrected:.2f}× ({rs.pct_records_bound_lowered:.0f}%)",
                f"{rs.delta_fcr_0p6uM_pp:+.1f} ({rs.ci_low_0p6uM_pp:+.1f} to {rs.ci_high_0p6uM_pp:+.1f})",
                f"{rs.delta_fcr_1p2uM_pp:+.1f} ({rs.ci_low_1p2uM_pp:+.1f} to {rs.ci_high_1p2uM_pp:+.1f})",
                f"{rq5.delta_fcr_1p2uM_pp:+.1f} / {rq10.delta_fcr_1p2uM_pp:+.1f} / {rq20.delta_fcr_1p2uM_pp:+.1f}",
                f"{rs.worst_workflow_coverage_pct:.1f}% → {rq5.worst_workflow_coverage_pct:.1f}% / {rq10.worst_workflow_coverage_pct:.1f}% / {rq20.worst_workflow_coverage_pct:.1f}%",
            ]
        )
        if var_id == "Centralized_Reprocessed_patRoon_S8c" and "shared_eb_10qc" in sub_d.index:
            eb5_d = sub_d.loc["shared_eb_5qc"]
            eb10_d = sub_d.loc["shared_eb_10qc"]
            eb20_d = sub_d.loc["shared_eb_20qc"]
            ts1_rows.append(
                [
                    f"{est_nm} (patRoon; donor-estimated EB-shrunk QC; 90/90: {rs.bound_over_raw_90_90_lowo:.1f}×→{eb10_d.bound_over_raw_90_90_lowo:.1f}×)",
                    f"{r0.fold_factor_around_corrected:.2f}× → {eb10_d.fold_factor_around_corrected:.2f}× (+10 QC, {eb10_d.pct_records_bound_lowered:.0f}%)",
                    f"+10 QC: {eb10_d.delta_fcr_0p6uM_pp:+.1f} ({eb10_d.ci_low_0p6uM_pp:+.1f} to {eb10_d.ci_high_0p6uM_pp:+.1f})",
                    f"+10 QC: {eb10_d.delta_fcr_1p2uM_pp:+.1f} ({eb10_d.ci_low_1p2uM_pp:+.1f} to {eb10_d.ci_high_1p2uM_pp:+.1f})",
                    f"{eb5_d.delta_fcr_1p2uM_pp:+.1f} / {eb10_d.delta_fcr_1p2uM_pp:+.1f} / {eb20_d.delta_fcr_1p2uM_pp:+.1f}",
                    f"{rs.worst_workflow_coverage_pct:.1f}% → {eb5_d.worst_workflow_coverage_pct:.1f}% / {eb10_d.worst_workflow_coverage_pct:.1f}% / {eb20_d.worst_workflow_coverage_pct:.1f}%",
                ]
            )
        if var_id == "Centralized_Reprocessed_patRoon_S8c" and "shared_pos_10qc" in sub_d.index:
            gp5_d = sub_d.loc["shared_pos_5qc"]
            gp10_d = sub_d.loc["shared_pos_10qc"]
            gp20_d = sub_d.loc["shared_pos_20qc"]
            ts1_rows.append(
                [
                    rf"{est_nm} (patRoon; exploratory guardrail QC $\delta^{{+}} \ge 0$; 90/90: {rs.bound_over_raw_90_90_lowo:.1f}×→{gp10_d.bound_over_raw_90_90_lowo:.1f}×)",
                    f"{r0.fold_factor_around_corrected:.2f}× → {gp10_d.fold_factor_around_corrected:.2f}× (+10 QC, {gp10_d.pct_records_bound_lowered:.0f}%)",
                    f"+10 QC: {gp10_d.delta_fcr_0p6uM_pp:+.1f} ({gp10_d.ci_low_0p6uM_pp:+.1f} to {gp10_d.ci_high_0p6uM_pp:+.1f})",
                    f"+10 QC: {gp10_d.delta_fcr_1p2uM_pp:+.1f} ({gp10_d.ci_low_1p2uM_pp:+.1f} to {gp10_d.ci_high_1p2uM_pp:+.1f})",
                    f"{gp5_d.delta_fcr_1p2uM_pp:+.1f} / {gp10_d.delta_fcr_1p2uM_pp:+.1f} / {gp20_d.delta_fcr_1p2uM_pp:+.1f}",
                    f"{rs.worst_workflow_coverage_pct:.1f}% → {gp5_d.worst_workflow_coverage_pct:.1f}% / {gp10_d.worst_workflow_coverage_pct:.1f}% / {gp20_d.worst_workflow_coverage_pct:.1f}%",
                ]
            )
    for ri in inc_qc.itertuples():
        ts1_rows.append(
            [
                f"Matched non-QC pool: Shared + {int(ri.qc_m)} QC vs. Shared only",
                "45.0% fixed budget",
                "—",
                f"{ri.incremental_qc_delta_fcr_pp:+.1f} ({ri.ci_low_pp:+.1f} to {ri.ci_high_pp:+.1f})",
                f"{ri.shared_only_fcr_pct:.1f}% → {ri.shared_plus_qc_fcr_pct:.1f}%",
                "Isolates pure QC triage increment",
            ]
        )
    tables["S_ROBUST"] = markdown_table(
        [
            "Sensitivity specification",
            "90% fold (raw → shared or +10 QC)",
            "Shared / +10 QC ΔFCR @ 0.6 µM",
            "Shared / +10 QC / incr. ΔFCR @ 1.2 µM",
            "+5 / +10 / +20 QC ΔFCR @ 1.2 µM",
            "Worst-lab cov. (shared → +5 / +10 / +20 QC)",
        ],
        ts1_rows,
    )

    mpat = read("exp6o_norman_matched_patroon_pipeline")
    ts1b_rows = []
    for rm in mpat.itertuples():
        ts1b_rows.append(
            [
                rm.label,
                f"{int(rm.n_records):,} / {int(rm.n_workflows)}",
                f"{rm.median_u_over_true:.2f}×",
                f"{rm.workload_1p2uM_pct:.1f}% / {rm.fcr_1p2uM_pct:.1f}%",
                f"{rm.misses_at_shared_patroon_quota:.0f}/{int(rm.n_exceed_1p2uM)} ({rm.fcr_at_shared_patroon_quota_pct:.1f}% @ {int(rm.shared_patroon_quota_1p2uM):,})",
                f"{rm.bound_over_raw_90_90_lowo:.2f}× ({rm.attain_90_90_pct:.1f}%)",
                f"{rm.mean_log10_est_over_true:+.2f}",
            ]
        )
    tables["S_PATROON_MATCHED"] = markdown_table(
        [
            "Estimator & pipeline",
            "Records / WFs",
            "Median U/true",
            "Workload / FCR @ 1.2 µM",
            "Misses @ matched quota",
            "90/90 bound/raw (attain.)",
            r"Mean $\log_{10}(\hat{C}/C)$",
        ],
        ts1b_rows,
    )

    pf_eq = read("exp6h_pfas_equal_coverage_audit")
    fb = read("exp5f_norman_full_grid_fallback_routing")
    qscan = read("exp6m_counter_schedule_and_pfas_quota_scan")
    pmqc = read("exp6n_pfas_matrix_qc_audit")
    dep_q = read("exp6q_deployment_and_calibration_source_audit")
    ts2_rows = []
    for r in pf_eq.itertuples():
        ts2_rows.append(
            [
                f"PFAS (ESI−) {r.estimator} (nominal {r.nominal_level_pct:.1f}%)",
                f"{int(r.n_records):,}",
                f"Pub. UCL: {r.published_ucl_cov_pct:.1f}% ({r.published_ucl_median_bound_over_true:.2f}×; matched {r.published_rescaled_to_matched_cov_median_ratio:.2f}×)",
                f"Point conf.: {r.dood_conformal_cov_pct:.1f}% ({r.dood_conformal_median_bound_over_true:.2f}×; {r.matched_cov_relative_diff_pct:+.1f}% vs. matched)",
                f"Recal. UCL: {r.recal_pub_ucl_cov_pct:.1f}% ({r.recal_pub_ucl_median_bound_over_true:.2f}×; {r.recal_vs_point_dood_rel_diff_pct:+.1f}% [{r.recal_vs_point_dood_ci_low_pct:+.1f} to {r.recal_vs_point_dood_ci_high_pct:+.1f}])",
                f"Min chem. cov.: {r.published_ucl_min_chem_cov_pct:.1f}% → {r.recal_pub_ucl_min_chem_cov_pct:.1f}%",
            ]
        )
    pfas_src = dep_q[dep_q["audit_block"] == "pfas_calibration_source_stress_test"]
    for est_s in ("BRFglobal", "BRFexpert", "IEreg"):
        rm_m = pfas_src[(pfas_src["estimator"] == est_s) & (pfas_src["condition_label"] == "matrix_matched")].iloc[0]
        rm_s = pfas_src[(pfas_src["estimator"] == est_s) & (pfas_src["condition_label"] == "solvent_only")].iloc[0]
        ts2_rows.append(
            [
                f"PFAS 50 ng/g calibration source: {est_s}",
                f"{int(rm_m.n_records):,}",
                f"Matrix-matched RF (quota {int(rm_m.confirmations)}): {int(rm_m.misses_point_same_quota)}→{int(rm_m.misses_upper)} misses",
                f"Solvent-only RF (quota {int(rm_s.confirmations)}): {int(rm_s.misses_point_same_quota)}→{int(rm_s.misses_upper)} misses",
                f"DW cov.: {rm_m.dw_cov_pct:.1f}% (matrix) vs. {rm_s.dw_cov_pct:.1f}% (solvent)",
                "Requires matrix-matched RFs",
            ]
        )
    for est_q in ("Kruve IEreg", "EPA BRFglobal", "EPA BRFexpert"):
        rq_ws = qscan[(qscan["scan_type"] == "pfas_quota_allocation_scope") & (qscan["estimator"] == est_q) & (qscan["threshold_label"] == "50 ng/g") & (qscan["quota_mode"] == "within_co_diluted_sample_quota_U_ge_T")].iloc[0]
        rq_sy = qscan[(qscan["scan_type"] == "pfas_quota_allocation_scope") & (qscan["estimator"] == est_q) & (qscan["threshold_label"] == "50 ng/g") & (qscan["quota_mode"] == "synthetic_independent_tier_within_sample_500")].iloc[0]
        ts2_rows.append(
            [
                f"PFAS 50 ng/g quota scope: {est_q.replace('Kruve ', '').replace('EPA ', '')}",
                f"{int(rq_ws.n_records):,}",
                f"Within co-diluted sample: {rq_ws.raw_fcr_pct:.1f}% → {rq_ws.shared_fcr_pct:.1f}% ({rq_ws.delta_fcr_pp:+.1f} pp)",
                f"500 resampled mixture panels: {rq_sy.raw_fcr_pct:.1f}% → {rq_sy.shared_fcr_pct:.1f}%",
                f"{rq_sy.delta_fcr_pp:+.1f} pp ({rq_sy.p2p5_delta_pp:+.1f} to {rq_sy.p97p5_delta_pp:+.1f})",
                "500×20 joint percentile range",
            ]
        )
    for est_q in ("Kruve IEreg", "EPA BRFglobal", "EPA BRFexpert"):
        rm0 = pmqc[(pmqc["estimator"] == est_q) & (pmqc["qc_mode"] == "qc_0")].iloc[0]
        rm5 = pmqc[(pmqc["estimator"] == est_q) & (pmqc["qc_mode"] == "qc_5")].iloc[0]
        rmo = pmqc[(pmqc["estimator"] == est_q) & (pmqc["qc_mode"] == "oracle_loco_all_other")].iloc[0]
        rms5 = pmqc[(pmqc["estimator"] == est_q) & (pmqc["qc_mode"] == "studentized_qc_5")].iloc[0]
        sd_lo = min(float(rm0.sludge_corr_res_sd_log10), float(rm0.solvent_corr_res_sd_log10))
        sd_hi = max(float(rm0.sludge_corr_res_sd_log10), float(rm0.solvent_corr_res_sd_log10))
        ts2_rows.append(
            [
                f"PFAS local matrix QC check: {est_q.replace('Kruve ', '').replace('EPA ', '')}",
                f"{int(rm0.n_records):,}",
                f"0 QC DW cov.: {rm0.cov_DW_mean_pct:.1f}% (all {rm0.overall_cov_pct:.1f}%; SD {rm0.dw_corr_res_sd_log10:.2f} vs. {sd_lo:.2f}–{sd_hi:.2f})",
                f"Add. 5 QC DW: {rm5.cov_DW_mean_pct:.1f}% (oracle {rmo.cov_DW_mean_pct:.1f}%); Stud. 5 QC DW: {rms5.cov_DW_mean_pct:.1f}% (all {rms5.overall_cov_pct:.1f}%)",
                f"50 ng/g ΔFCR (Add./Stud.): {rm5.delta_fcr_50ng_pp:+.1f} / {rms5.delta_fcr_50ng_pp:+.1f} pp",
                "Dispersion, not offset",
            ]
        )
    rx_ie_p = ext_idx.loc["epa_pu2024_native_to_pu2025_labeled_iereg_proxy"]
    ts2_rows.append(
        [
            "External SI proxy: EPA 2024 native → 2025 PFAS (reconstructed IEreg)",
            f"{int(rx_ie_p.n_records):,}",
            f"Uncorr. RMSE: {rx_ie_p.rmse_uncorrected_log10:.3f}",
            f"Direct RMSE: {rx_ie_p.rmse_direct_transfer_log10:.3f} ({rx_ie_p.rmse_offset_aligned_transfer_log10:.3f} align.)",
            f"r = {rx_ie_p.residual_r:.2f} ({rx_ie_p.ci_low_r:+.2f} to {rx_ie_p.ci_high_r:+.2f})",
            "Unaligned gradient proxy",
        ]
    )
    for r in fb[fb["naive_rf_mult_cov_pct"].notna()].itertuples():
        ts2_rows.append(
            [
                f"NORMAN {r.stratum}",
                f"{int(r.n_records):,}",
                f"Naive RF mult.: {r.naive_rf_mult_cov_pct:.1f}% ({r.naive_rf_mult_med_ratio:.2f}×)",
                f"Paradigm mult.: {r.paradigm_cal_cov_pct:.1f}% ({r.paradigm_cal_med_ratio:.2f}×)",
                "—",
                f"Missed ≥1.2 µM: {int(r.naive_rf_missed_1p20uM)} → {int(r.paradigm_cal_missed_1p20uM)}/{int(r.n_exceedances_1p20uM)}",
            ]
        )
    tables["S_PFAS_EQ"] = markdown_table(
        [
            "Dataset and evaluation stratum",
            "n",
            "Published / baseline metric",
            "Conformal / transferred metric",
            "Matched-cov. or synthetic Δ",
            "Diagnostic check",
        ],
        ts2_rows,
    )

    sh = read("exp5b_shrinkage_attenuation_law").set_index("estimator")
    wm = read("exp5c_workload_matched_contrasts").set_index("method_id")
    ts3_rows = []
    for mid, lbl in [
        ("panel_S8c", "Signal-free calibration-panel quantile"),
        ("cqr1_S8c", "One-input post-hoc CQR (RandFor-IE, γ = 0.450)"),
        ("cqr8_S8c", "Eight-input post-hoc CQR (RandFor-IE, γ = 0.450)"),
        ("se_mult_S8c", "Source-calibrated constant multiplier (RandFor-IE)"),
    ]:
        rw = wm.loc[mid]
        wf_ci = rw.wf_boot_ci_low_pp if hasattr(rw, "wf_boot_ci_low_pp") else rw.boot_ci_low_pp
        wf_hi = rw.wf_boot_ci_high_pp if hasattr(rw, "wf_boot_ci_high_pp") else rw.boot_ci_high_pp
        ts3_rows.append(
            [
                lbl,
                f"{rw.retained_pct:.1f}%",
                f"{rw.candidate_fcr_pct:.1f}%",
                f"{rw.multiplier_fcr_pct:.1f}% ({rw.equivalent_multiplier_k:.2f}×)",
                f"{rw.fcr_diff_cand_minus_mult_pp:+.2f} ({wf_ci:+.2f} to {wf_hi:+.2f})",
            ]
        )
    for est_nm in ("RandFor-IE", "Structural similarity", "Close eluting", "MLR-IE"):
        rs_h = sh.loc[est_nm]
        ts3_rows.append(
            [
                f"Regression dilution check: {est_nm} (OLS γ = {rs_h.ols_empirical_gamma:.3f})",
                "—",
                f"Sa cov.: {rs_h.shrinkage_cov_high_Sa_pct:.1f}%",
                f"Sb cov.: {rs_h.shrinkage_cov_low_Sb_pct:.1f}%",
                f"High/low bound ratio: {rs_h.shrinkage_dilution_Sa_Sb:.2f}× (vs. {rs_h.scale_equiv_dilution_Sa_Sb:.2f}×)",
            ]
        )
    tables["S_CQR_NEG"] = markdown_table(
        [
            "Negative-control model or dilution check",
            "Retained workload",
            "Model FCR / Sa cov.",
            "Matched mult. FCR / Sb cov.",
            "ΔFCR vs. matched mult. (pp, 95% CI) or dilution check",
        ],
        ts3_rows,
    )

    refs = read("exp2_reference_sensitivity").set_index(["fit_reference", "score_reference", "method"])
    models_ref = {"cqr8": "Eight-input CQR (negative control)", "panel": "Panel quantile", "static10": "Fixed 10× multiplier"}
    ts4_rows = []
    for fit, score in [("S8c", "S8c"), ("S8c", "S2a"), ("S2a", "S2a")]:
        for mid in (["cqr8", "panel", "static10"] if fit == score else ["cqr8"]):
            z = refs.loc[fit, score, mid]
            ts4_rows.append([f"[1]-{fit}", f"[1]-{score}", models_ref[mid], pct1(z.macro_coverage), f"{z.n_tail_cleared:.0f}/{z.n_tail:.0f}", pct1(z.tail_false_clearance)])
    tables["S_REF"] = markdown_table(["Fit ref.", "Score ref.", "Method", "Coverage (%)", "Cleared / tail", "False clearance (%)"], ts4_rows)

    methods_k = {
        "Draw_Matched_No_Anchor": "Matched unanchored",
        "Location_Anchor_CP": "Location shift",
        "Affine_Anchor_CP": "Affine projection",
        "Location_Scale_Anchor_CP": "Location–scale",
    }
    kd = read("exp1_kruve_summary")
    ts5_rows = []
    for regime, sub in kd[kd.anchor_m.eq(10)].groupby("regime"):
        for mid, mname in methods_k.items():
            z = sub[sub.method.eq(mid)].iloc[0]
            hold_lbl = f"Study (N = {int(z.n_studies)})" if regime.startswith("Cross") else f"Study + scaffold (N = {int(z.n_studies)})"
            ts5_rows.append([hold_lbl, mname, pct1(z.mean_coverage), pct1(z.worst_study_coverage), num2(z.median_width_log10)])
    tables["S_KRUVE_ANCHOR"] = markdown_table(["Holdout", "Adjustment (m = 10)", "Mean (%)", "Minimum (%)", r"Width ($\log_{10}$)"], ts5_rows)

    ranks = read("exp3b_blindspot_triage_summary")
    rank_names = {
        "Random_Baseline": "Random",
        "Polarity_Mass_Rule": "Polarity / mass",
        "Structure_Only_ML": "Structure-only ML",
        "Monotone_PhysChem_QSAR": "Physicochemical QSAR",
        "RPLC_Window_Only": "Chromatographic window",
        "Window_KruveResponse_NoQC": "Window + response",
        "Window_plus_KruveResponse_NonOracle": "Window + response",
        "Full_NonOracle_6QC": "Window + run QC",
        "Full_NonOracle_6QC_Interact": "Window + run QC",
    }
    ts6_rows = []
    for z in ranks.itertuples():
        if z.method in rank_names:
            ts6_rows.append(
                [
                    "Shared list" if z.split.startswith("Watchlist") else "Unseen scaffolds",
                    rank_names[z.method],
                    f"{z.ap:.3f}",
                    pct1(z.recall_at_2),
                    pct1(z.recall_at_3),
                    pct1(z.recall_at_5),
                    pct1(z.precision_at_5_all_runs),
                ]
            )
    tables["S_RANK"] = markdown_table(["Regime", "Prioritization rule", "AP", "R@2 (%)", "R@3 (%)", "R@5 (%)", "P@5 (%)"], ts6_rows)

    return tables


def replace_tables(text: str, tables: dict[str, str]) -> str:
    for name, table in tables.items():
        caption = TABLE_CAPTIONS[name]
        pattern = r"(?m)^(\*\*" + re.escape(caption) + r"[^\n]*\*\*\n\n)(?:TABLE_" + name + r"(?=\n)|(?:\|[^\n]*\n)+)"
        text = re.sub(pattern, lambda m, t=table: m.group(1) + t + "\n", text)
    return text


def build_supporting_data(root: Path) -> None:
    tables_dir = root / "results" / "tables"
    selections = {
        "Variance_decomposition_7paradigms.csv": ("exp5a_variance_decomposition_7paradigms.csv", "Sequential (Type I) weighted two-way sum-of-squares decomposition, cluster-bootstrap CIs, and marginal concentration R^2 across positive-ion NORMAN and negative-ion PFAS strategies."),
        "NORMAN_value_of_information_main.csv": ("exp6a_norman_voi_main_rf.csv", "Sibling-grouped LOWO value-of-information and cross-matrix compound residual sharing table on NORMAN RandFor-IE across 0.6, 1.2, and 2.4 uM."),
        "NORMAN_per_workflow_coverage.csv": ("exp6b_norman_per_lab_coverage_rf.csv", "Per-workflow empirical coverage and workflow log-offsets across baseline, shared compound correction, and shared + 5/10/20 QC standards."),
        "NORMAN_sharing_4estimators.csv": ("exp6c_norman_voi_4estimators.csv", "Multi-estimator robustness of cross-matrix compound residual sharing across RandFor-IE, MLR-IE, Structural similarity, and Close eluting."),
        "NORMAN_sharing_sensitivity_and_degraded.csv": ("exp6d_norman_voi_excl_degraded.csv", "Sensitivity analyses across centralized patRoon reprocessing, uncorrected L39/L41 data, the compound-by-tier Table S2a reference, and exclusion of all 15 Table S6b stability-flagged suspects."),
        "NORMAN_matched_patRoon_pipeline.csv": ("exp6o_norman_matched_patroon_pipeline.csv", "Identical-record comparison of participant-reported vs. centralized patRoon-reprocessed pipelines across constant and residual-sharing arms (Table S1b)."),
        "NORMAN_paired_QC_rules_replication.csv": ("exp6p_paired_qc_rules_audit.csv", "Paired 200-draw comparison of symmetric, exploratory one-sided guardrail, and donor-EB-shrunk QC offsets against same-non-QC-record pure-sharing baselines across participant-reported and centralized patRoon cohorts."),
        "Schedule_deconfounding_and_PFAS_sharing.csv": ("exp6i_schedule_deconfounding_and_pfas_sharing.csv", "NORMAN schedule and multi-matrix PFAS comparisons. Fixed-panel analyses give compound-cluster bootstrap confidence intervals. Pooled percentiles across schedule permutations and within-permutation compound draws give joint resampling ranges."),
        "Kruve_residual_transfer_boundary.csv": ("exp6e_kruve_residual_transfer_boundary.csv", "Within-publication vs. cross-publication correlation and RMSE of out-of-fold structure-model residuals across 16 ESI+ studies, including 54-compound matched, source-pair-balanced, and same-scale strata."),
        "External_cross_study_boundary.csv": ("exp6j_external_cross_study_boundary.csv", "Independent cross-study residual transfer checks from NORMAN to Swiss groundwater (unspiked, spiked, and pooled) and from EPA 2024 native PFAS to EPA 2025 mass-labeled PFAS (BRFglobal, BRFexpert, and SI IEreg proxy)."),
        "Transfer_gradient_4levels.csv": ("exp6l_transfer_gradient_summary.csv", "Residual transferability across four operational distance levels with unified direct, offset-aligned, and EB-shrunk RMSEs, compound main-effect SDs, and S8c-vs-S2a correlations."),
        "Counter_schedule_and_PFAS_quota_scan.csv": ("exp6m_counter_schedule_and_pfas_quota_scan.csv", "Confirmation quotas across 60 counter-scheduled NORMAN threshold/budget cells, frozen-bound diagnostics, and PFAS batch-wide, within-sample and resampled mixture panels. Joint percentile ranges pool 500 resampled mixture panels and 20 chemical-trajectory draws per panel. The syn_only columns give percentiles across the 500 panel estimates."),
        "PFAS_matrix_QC_dispersion_audit.csv": ("exp6n_pfas_matrix_qc_audit.csv", "Direct evaluation of additive and studentized local matrix QC (k = 0, 3, 5, 8 and oracle LOCO), donor calibration log10 margins, and per-matrix residual standard deviations under leave-one-matrix-out PFAS sharing."),
        "Matched_non_QC_incremental_audit.csv": ("exp6k_matched_non_qc_incremental_audit.csv", "Matched non-QC record-pool audit isolating the incremental triage effect of m = 5, 10, and 20 QC standards beyond shared compound residuals."),
        "Wilks_and_split_calibrant_rules.csv": ("exp6f_wilks_and_split_calibrant_rules.csv", "Single-batch tolerance rules (Wilks 1941) vs. split-conformal marginal ranks across m = 5 to 100 in-run standards, plus matched-panel m = 22 head-to-head comparisons across all four NORMAN strategies."),
        "Summed_concentration_bias.csv": ("exp6g_summed_concentration_bias.csv", "Per-record vs. sample-summed molar (NORMAN) and gravimetric (EPA/Kruve PFAS) estimation ratios."),
        "PFAS_equal_coverage_audit.csv": ("exp6h_pfas_equal_coverage_audit.csv", "Nominal, equal-coverage, and Double-OOD conformalized published UCL comparisons across negative-mode PFAS strategies in native ng/g units."),
        "Deployment_and_calibration_source_audit.csv": ("exp6q_deployment_and_calibration_source_audit.csv", "End-to-end K-donor network calibration, clean S1 reagent-water to S2/S3 environmental-water residual transfer, cross-schedule Sa<->Sb transfer, and PFAS matrix-matched vs. solvent-only RF stress test."),
        "PFAS_regime_shift_audit.csv": ("exp5e_pfas_regime_shift.csv", "Bidirectional concentration-regime shift stress tests on negative-mode PFAS across scale-equivariant multipliers and post-hoc CQR."),
        "NORMAN_non_RF_fallback_routing.csv": ("exp5f_norman_full_grid_fallback_routing.csv", "Paradigm-specific conformal fallback multipliers across 501 RandFor-IE-absent NORMAN records."),
        "CQR_regression_dilution_negcontrol.csv": ("exp5b_shrinkage_attenuation_law.csv", "Regression dilution reliability ratios (gamma) and high/low tier coverage skew across NORMAN estimators."),
        "Workload_matched_CQR_contrasts.csv": ("exp5c_workload_matched_contrasts.csv", "Equal-workload false-clearance contrasts for CQR negative controls vs. constant multipliers."),
        "Water_reference_comparison.csv": ("exp2_reference_sensitivity.csv", "Fit and score reference sensitivity across Tables S8c and S2a."),
        "Water_grouped_workflows.csv": ("exp2_malm2026_version_sensitivity.csv", "Same-instrument workflow grouping and Malm 2026 dilution-note sensitivity."),
        "Response_scales.csv": ("exp1_kruve_source_scales.csv", "Source fields, references, polarity, conditions, and publication identifiers for all 23 Kruve study groups."),
        "Response_methods.csv": ("exp1_kruve_summary.csv", "Publication-average and minimum coverages and log widths for m = 10 raw-response anchors."),
        "Reporting_eligibility.csv": ("exp3a_blindspot_workflow_decomp.csv", "Matched participant vs. centralized patRoon reporting states across 8,862 cells."),
        "Water_ranking.csv": ("exp3b_blindspot_triage_summary.csv", "Within-domain prioritization of unquantified fortified NORMAN entries."),
    }
    files: dict[str, bytes] = {}
    guide = [
        "Sharing Compound-Specific Residuals within a Coordinated Laboratory Network Narrows Upper Concentration Bounds in High-Resolution Mass Spectrometry Screening",
        "",
        "This archive contains 31 CSV tables of calculated summaries. The analysis code regenerates record-level intermediates locally from the six source files listed in data/FILE_MANIFEST.csv.",
        "The accompanying software license applies to original Python code. This archive assigns no separate license to the summary tables.",
        "Aqueous NORMAN and Swiss groundwater concentrations are expressed in mol/L (M). PFAS calculations use each experiment's native units. The tabulated Pu 2025 threshold is expressed in ng/g. Log-response errors use base 10.",
        "Table S2a supplies the compound-by-tier reference (design_conc_M, schedules Sa and Sb). Table S8c supplies the evaluation reference used in the published error calculations (eval_conc_M, source column Spiked concentration). The legacy identifier Corrected_Grouped_Nominal_S2a selects the S2a sensitivity analysis.",
        "NORMAN inputs (Malm et al.): https://doi.org/10.1021/acs.analchem.4c02902.s001 and https://doi.org/10.1021/acs.analchem.4c02902.s002 (CC BY-NC 4.0, https://creativecommons.org/licenses/by-nc/4.0/).",
        "PFAS inputs (Pu et al.): https://doi.org/10.23719/d-5dvh and https://doi.org/10.1007/s00216-023-05117-4. Swiss groundwater (Kruve et al.): https://doi.org/10.1007/s00216-020-03109-2. Literature response collection (Liigand et al.): https://doi.org/10.1016/j.aca.2020.11.049.",
        "",
    ]
    for target, (source, definition) in selections.items():
        files[target] = (tables_dir / source).read_bytes()
        guide.append(f"{target} — {definition}")

    predictions = pd.read_csv(root / "results/audits/norman_reference_predictions.csv.gz")
    by_workflow = predictions.groupby("Workflow_ID")
    workflow_summary = by_workflow.size().to_frame("n_records")
    for model in ("panel_S8c", "cqr8_S8c", "cqr1_S8c"):
        ratio = predictions[model] / predictions["eval_conc_M"]
        workflow_summary[model + "_coverage_pct"] = ratio.ge(1).groupby(predictions["Workflow_ID"]).mean() * 100
        workflow_summary[model + "_median_upper_over_reference"] = ratio.groupby(predictions["Workflow_ID"]).median()
    files["Water_prediction_summary.csv"] = workflow_summary.to_csv(lineterminator="\n").encode("utf-8")
    guide.append("Water_prediction_summary.csv — Held-out baseline and CQR coverage and median upper-bound/reference ratios by workflow for the 8,484-record negative-control cohort. The denominator is the Table S8c reference.")

    reference = pd.read_csv(tables_dir / "exp2_reference_cells.csv")
    ref_summary = reference.groupby("Sample").agg(
        n_compounds=("Compound", "nunique"),
        n_above_threshold_S8c=("exceeds_S8c", "sum"),
        n_above_threshold_S2a=("exceeds_S2a", "sum"),
        median_S8c_over_S2a=("ratio_S8c_over_S2a", "median"),
    )
    files["Water_reference_summary.csv"] = ref_summary.to_csv(lineterminator="\n").encode("utf-8")
    guide.append("Water_reference_summary.csv — Numbers of compounds meeting the 1.20 micromolar threshold and median reference ratios by sample for the 246 NORMAN compound/sample references.")

    residuals = pd.read_csv(root / "results/audits/kruve_condition_group_residuals.csv")
    residual_summary = residuals.groupby("pub").agg(
        n_compound_condition_groups=("r", "count"),
        n_compounds=("ik14", "nunique"),
        median_residual_log10=("r", "median"),
        residual_sd_log10=("r", "std"),
    )
    files["Kruve_residual_summary.csv"] = residual_summary.to_csv(lineterminator="\n").encode("utf-8")
    guide.append("Kruve_residual_summary.csv — Numbers of compounds and compound/condition groups, median out-of-fold residual, and sample standard deviation of residuals by source publication. These summaries cover 3,504 groups in 16 ESI+ publications.")

    files["File_guide.txt"] = ("\n".join(guide) + "\n").encode("utf-8")
    dest = root / "manuscript" / "Supporting_Data.zip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(dest, "w", ZIP_DEFLATED) as archive:
        for name, blob in sorted(files.items()):
            entry = ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            entry.create_system = 0
            entry.compress_type = ZIP_DEFLATED
            archive.writestr(entry, blob)
