"""Compare reporting across NORMAN workflows and rank fortified compounds absent from the quantitative tables."""

from __future__ import annotations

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
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.blindspot_model import heuristic_polarity_mass_score, predict_reference_response, summarize_ranking_panels, top_k_recall_per_sample
from src.data_curation import sha256_of_file


def decompose_nonreporting(grid_rep: pd.DataFrame, grid_reproc: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    g = grid_rep.copy()
    g["matrix"] = g["Sample"].str[:2].map({"S1": "HPLC_Water", "S2": "Tap_Water", "S3": "Surface_Water"})
    g["tier"] = g["Sample"].str[2:].map({"a": "High_Spike_Sa", "b": "Low_10x_Spike_Sb"})
    piv_tier = g.pivot_table(index=["Workflow_ID", "matrix", "Compound"], columns="tier", values="detected", aggfunc="first").dropna()
    piv_tier["category"] = np.select(
        [
            (piv_tier["High_Spike_Sa"] == 1) & (piv_tier["Low_10x_Spike_Sb"] == 1),
            (piv_tier["High_Spike_Sa"] == 1) & (piv_tier["Low_10x_Spike_Sb"] == 0),
            (piv_tier["High_Spike_Sa"] == 0) & (piv_tier["Low_10x_Spike_Sb"] == 0),
            (piv_tier["High_Spike_Sa"] == 0) & (piv_tier["Low_10x_Spike_Sb"] == 1),
        ],
        [
            "Reported_Both_Tiers",
            "Reported_High_Only_Unreported_Low",
            "Unreported_Both_Tiers",
            "Reported_Low_Only",
        ],
        default="Other",
    )
    tier_decomp = piv_tier.reset_index().groupby(["matrix", "category"], as_index=False).size().rename(columns={"size": "n_pairs"})
    tier_decomp["pct_within_matrix"] = tier_decomp.groupby("matrix")["n_pairs"].transform(lambda x: x / x.sum() * 100.0)

    merged_rr = grid_rep[["Workflow_ID", "Sample", "Compound", "detected"]].merge(
        grid_reproc[["Workflow_ID", "Sample", "Compound", "detected"]],
        on=["Workflow_ID", "Sample", "Compound"],
        suffixes=("_reported", "_reprocessed"),
    )
    merged_rr["workflow_state"] = np.select(
        [
            (merged_rr["detected_reported"] == 1) & (merged_rr["detected_reprocessed"] == 1),
            (merged_rr["detected_reported"] == 1) & (merged_rr["detected_reprocessed"] == 0),
            (merged_rr["detected_reported"] == 0) & (merged_rr["detected_reprocessed"] == 1),
            (merged_rr["detected_reported"] == 0) & (merged_rr["detected_reprocessed"] == 0),
        ],
        [
            "Both_Reported",
            "Reported_Only",
            "Reprocessed_Only",
            "Neither_Reported",
        ],
        default="Other",
    )
    wf_summary = merged_rr.groupby("workflow_state", as_index=False).size().rename(columns={"size": "n_cells"})
    wf_summary["pct_of_shared_cells"] = wf_summary["n_cells"] / len(merged_rr) * 100.0
    wf_summary["n_shared_runs"] = int(merged_rr[["Workflow_ID", "Sample"]].drop_duplicates().shape[0])
    wf_summary["n_shared_workflows"] = int(merged_rr["Workflow_ID"].nunique())
    return tier_decomp, wf_summary


def paired_tier_sensitivity(grid_rep: pd.DataFrame, grid_reproc: pd.DataFrame, published: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct the reported two-tier rule after L2 exclusion, keeping missing partner runs explicit."""
    reduced = grid_reproc.loc[grid_reproc.Workflow_ID != "L2"].copy()
    partner = reduced[["Workflow_ID", "Sample", "Compound", "detected"]].copy()
    partner["Sample"] = partner.Sample.str[:-1] + partner.Sample.str[-1].map({"a": "b", "b": "a"})
    paired = reduced.merge(partner.rename(columns={"detected": "partner_reported"}),
                           on=["Workflow_ID", "Sample", "Compound"], how="left", validate="one_to_one")
    positive = paired.detected.eq(1)
    observed_discordant = positive & paired.partner_reported.eq(0)
    partner_unobserved = positive & paired.partner_reported.isna()
    tiers = paired.Sample.str[-1]

    frames = [published.assign(reprocessed_version="Malm2024_Published_S8c_37Wfs",
                               high_only_positive_reclassified=0, sb_only_reprocessed_cells_reclassified=0,
                               unobserved_partner_positive_retained=0, unobserved_partner_positive_reclassified=0)]
    for version, remove_unobserved in (("Malm2026_BothTiers_L2Excl_36Wfs", False),
                                       ("L2Excl_RequireObservedPositiveAtBothTiers", True)):
        alternate = paired.copy()
        reclassify = observed_discordant | (partner_unobserved & remove_unobserved)
        alternate.loc[reclassify, "detected"] = 0
        _, counts = decompose_nonreporting(grid_rep, alternate)
        frames.append(counts.assign(
            reprocessed_version=version,
            high_only_positive_reclassified=int((observed_discordant & tiers.eq("a")).sum()),
            sb_only_reprocessed_cells_reclassified=int((observed_discordant & tiers.eq("b")).sum()),
            unobserved_partner_positive_retained=int(partner_unobserved.sum()) if not remove_unobserved else 0,
            unobserved_partner_positive_reclassified=int(partner_unobserved.sum()) if remove_unobserved else 0))
    return pd.concat(frames, ignore_index=True)


def attach_reference_response(grid: pd.DataFrame, archive: pd.DataFrame, table_dir: Path) -> pd.DataFrame:
    compounds = grid.drop_duplicates("Compound").set_index("Compound", verify_integrity=True)
    predictions = predict_reference_response(compounds, archive)
    predictions.to_csv(table_dir / "exp3_source_response_predictions.csv", index_label="Compound")
    return grid.join(predictions[["kruve_pred_log_response_ood"]], on="Compound", validate="many_to_one")


def add_nonoracle_blindspot_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construct observable analyte and matrix features for ranking without fortification levels."""
    d = df.copy()
    d["Workflow_ID"] = d["Workflow_ID"].astype(str)
    d["unreported"] = d["missed"].astype(int)
    d["bpKa_phys"] = pd.to_numeric(d["bpKa"], errors="coerce").fillna(-4.0)
    d["apKa_phys"] = pd.to_numeric(d["apKa"], errors="coerce").fillna(16.0)
    d["low_mz_risk"] = np.clip(150.0 - pd.to_numeric(d["mz"], errors="coerce"), 0.0, None)
    d["rplc_logP_quad"] = (pd.to_numeric(d["logP"], errors="coerce") - 2.0) ** 2
    return d


def evaluate_prioritization(grid_rep: pd.DataFrame, table_dir: Path, prediction_dir: Path | None) -> pd.DataFrame:
    d = add_nonoracle_blindspot_features(grid_rep)

    mono_cols = ["logP", "bpKa_phys", "apKa_phys", "mz", "tpsa", "hbd", "hba", "fsp3", "hetero_ratio"]
    window_only_cols = ["logP", "rplc_logP_quad", "low_mz_risk", "bpKa_phys", "apKa_phys", "mz", "tpsa"]
    window_response_cols = window_only_cols + ["kruve_pred_log_response_ood"]
    fp_cols = [f"mfp_{b}" for b in range(32)]

    panels = []
    scores = []

    # The shared-list design uses the same six QC compounds in training and held-out workflows.
    all_compounds = sorted(d["Compound"].unique())
    workflows = sorted(d["Workflow_ID"].unique())

    wl_methods = [
        "Random_Baseline",
        "Polarity_Mass_Rule",
        "Structure_Only_ML",
        "Window_KruveResponse_NoQC",
        "Full_NonOracle_6QC",
    ]

    for qc_seed in range(3):
        rng_qc = np.random.default_rng(1000 + qc_seed)
        qc_panel = set(rng_qc.choice(all_compounds, size=6, replace=False))

        qc_sub = d[d["Compound"].isin(qc_panel)]
        qc_run_rate = qc_sub.groupby(["Workflow_ID", "Sample"])["unreported"].mean().to_dict()

        cand_df = d[~d["Compound"].isin(qc_panel)].copy().reset_index(drop=True)
        cand_df["qc6_unrep_rate"] = [qc_run_rate.get((w, s), 0.10) for w, s in zip(cand_df["Workflow_ID"], cand_df["Sample"])]
        cand_df["qc_x_response"] = cand_df["qc6_unrep_rate"] * cand_df["kruve_pred_log_response_ood"]

        s_cols = mono_cols + fp_cols
        w_cols = window_response_cols + fp_cols + ["is_tap", "is_surface"]
        f_cols = w_cols + ["qc6_unrep_rate", "qc_x_response"]

        te_preds_seed = []
        for w_idx, held_wf in enumerate(workflows):
            tr = cand_df[cand_df["Workflow_ID"] != held_wf]
            te = cand_df[cand_df["Workflow_ID"] == held_wf].copy()
            rng_r = np.random.default_rng(5000 + qc_seed * 100 + w_idx)

            m_s = HistGradientBoostingClassifier(max_iter=100, max_depth=4, min_samples_leaf=25, l2_regularization=2.0, random_state=42).fit(
                tr[s_cols], tr["unreported"]
            )
            m_w = HistGradientBoostingClassifier(max_iter=100, max_depth=4, min_samples_leaf=25, l2_regularization=2.0, random_state=42).fit(
                tr[w_cols], tr["unreported"]
            )
            m_f = HistGradientBoostingClassifier(max_iter=100, max_depth=4, min_samples_leaf=25, l2_regularization=2.0, random_state=42).fit(
                tr[f_cols], tr["unreported"]
            )

            te["Random_Baseline"] = rng_r.uniform(0.0, 1.0, size=len(te))
            te["Polarity_Mass_Rule"] = heuristic_polarity_mass_score(te)
            te["Structure_Only_ML"] = m_s.predict_proba(te[s_cols])[:, 1]
            te["Window_KruveResponse_NoQC"] = m_w.predict_proba(te[w_cols])[:, 1]
            te["Full_NonOracle_6QC"] = m_f.predict_proba(te[f_cols])[:, 1]
            te_preds_seed.append(te)

        pooled_wl = pd.concat(te_preds_seed, ignore_index=True)
        for m_name in wl_methods:
            met = top_k_recall_per_sample(pooled_wl, m_name, missed_col="unreported", group_cols=("Workflow_ID", "Sample"), ks=(3, 5, 10))
            panels.append(dict(split="Watchlist_Unseen_Workflow_LOLO_40Wfs", method=m_name,
                               partition=qc_seed, fold=None, n_candidates=cand_df.Compound.nunique(), **met))
        if prediction_dir is not None:
            scores.append(pooled_wl[["Workflow_ID", "Sample", "Compound", "unreported"] + wl_methods].assign(
                split="watchlist", partition=qc_seed, fold=None))

    # Rank candidates within each held-out scaffold fold, where a single model scores the entire panel.
    ood_methods = [
        "Random_Baseline",
        "Polarity_Mass_Rule",
        "Monotone_PhysChem_QSAR",
        "RPLC_Window_Only",
        "Window_plus_KruveResponse_NonOracle",
        "Full_NonOracle_6QC_Interact",
        "Oracle_KnownTier_Sensitivity",
    ]
    scafs = sorted(d["murcko_scaffold"].unique())

    for rep_i in range(5):
        rng_rep = np.random.default_rng(20261118 + rep_i * 100)
        folds = np.array_split(rng_rep.permutation(scafs), 5)

        for f_idx, test_scafs in enumerate(folds):
            t_set = set(test_scafs)
            tr = d[~d["murcko_scaffold"].isin(t_set)].copy()
            te = d[d["murcko_scaffold"].isin(t_set)].copy()
            assert len(set(tr["ik14"]) & set(te["ik14"])) == 0

            # QC compounds come from training scaffolds and contribute run summaries only.
            rng_q = np.random.default_rng(8000 + rep_i * 20 + f_idx)
            tr_c_list = sorted(tr["Compound"].unique())
            qc6 = set(rng_q.choice(tr_c_list, size=min(6, len(tr_c_list)), replace=False))
            qc_df = tr[tr["Compound"].isin(qc6)]
            qc_map = qc_df.groupby(["Workflow_ID", "Sample"])["unreported"].mean().to_dict()

            tr_fit = tr[~tr["Compound"].isin(qc6)].copy()
            for part_df in (tr_fit, te):
                part_df["qc6_unrep_rate"] = [qc_map.get((w, s), 0.10) for w, s in zip(part_df["Workflow_ID"], part_df["Sample"])]
                part_df["qc_x_response"] = part_df["qc6_unrep_rate"] * part_df["kruve_pred_log_response_ood"]
                part_df["tier_x_response_oracle"] = part_df["is_low_conc"] * part_df["kruve_pred_log_response_ood"]

            te["Random_Baseline"] = rng_q.uniform(0.0, 1.0, size=len(te))
            te["Polarity_Mass_Rule"] = heuristic_polarity_mass_score(te)

            for m_lbl, cols_m in [
                ("Monotone_PhysChem_QSAR", mono_cols),
                ("RPLC_Window_Only", window_only_cols),
                ("Window_plus_KruveResponse_NonOracle", window_response_cols),
                ("Full_NonOracle_6QC_Interact", window_response_cols + ["is_tap", "is_surface", "qc6_unrep_rate", "qc_x_response"]),
                ("Oracle_KnownTier_Sensitivity", window_response_cols + ["is_low_conc", "tier_x_response_oracle", "is_tap", "is_surface", "qc6_unrep_rate"]),
            ]:
                pipe = make_pipeline(StandardScaler(), LogisticRegression(C=0.30, max_iter=500)).fit(tr_fit[cols_m], tr_fit["unreported"])
                te[m_lbl] = pipe.predict_proba(te[cols_m])[:, 1]

            for m_lbl in ood_methods:
                met = top_k_recall_per_sample(te, m_lbl, missed_col="unreported", group_cols=("Workflow_ID", "Sample"), ks=(2, 3, 5))
                panels.append(dict(split="Unseen_Scaffold_SingleModel_HeldOutPanel", method=m_lbl,
                                   partition=rep_i, fold=f_idx, n_candidates=te.Compound.nunique(), **met))
            if prediction_dir is not None:
                scores.append(te[["Workflow_ID", "Sample", "Compound", "unreported"] + ood_methods].assign(
                    split="unseen_scaffold", partition=rep_i, fold=f_idx))

    panel_df = pd.DataFrame(panels)
    panel_df.to_csv(table_dir / "exp3b_panel_metrics.csv", index=False)
    if prediction_dir is not None:
        prediction_dir.mkdir(parents=True, exist_ok=True)
        pd.concat(scores, ignore_index=True).to_csv(prediction_dir / "norman_ranking_scores.csv.gz", index=False)
    return summarize_ranking_panels(panel_df)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-predictions", action="store_true", help="Write per-candidate held-out scores.")
    args = parser.parse_args()
    proc_dir = ROOT / "data" / "processed"
    tab_dir = ROOT / "results" / "tables"
    aud_dir = ROOT / "results" / "audits"
    tab_dir.mkdir(parents=True, exist_ok=True)
    aud_dir.mkdir(parents=True, exist_ok=True)

    grid_rep = pd.read_csv(proc_dir / "malm2024_spiked_grid_reported.csv", low_memory=False)
    grid_reproc = pd.read_csv(proc_dir / "malm2024_spiked_grid_reprocessed.csv", low_memory=False)
    kruve_df = pd.read_csv(proc_dir / "kruve_reported_response.csv", low_memory=False)

    tier_decomp, wf_summary = decompose_nonreporting(grid_rep, grid_reproc)
    tier_decomp.to_csv(tab_dir / "exp3a_blindspot_concentration_matrix_decomp.csv", index=False)
    wf_summary.to_csv(tab_dir / "exp3a_blindspot_workflow_decomp.csv", index=False)

    reconstruction = paired_tier_sensitivity(grid_rep, grid_reproc, wf_summary)
    reconstruction.to_csv(tab_dir / "exp3a_malm2026_reprocessed_decomp_sensitivity.csv", index=False)

    grid_bridged = attach_reference_response(grid_rep, kruve_df, tab_dir)
    bridged_path = proc_dir / "malm2024_spiked_grid_with_kruve_response.csv"
    grid_bridged.to_csv(bridged_path, index=False)

    triage_summary = evaluate_prioritization(grid_bridged, tab_dir, ROOT / "results" / "predictions" if args.write_predictions else None)
    triage_summary.to_csv(tab_dir / "exp3b_blindspot_triage_summary.csv", index=False)

    (aud_dir / "exp3_blindspot_audit.json").write_text(
        json.dumps(
            {
                "matched_shared_cells": int(wf_summary["n_cells"].sum()),
                "matched_shared_runs": int(wf_summary["n_shared_runs"].iloc[0]),
                "matched_shared_workflows": int(wf_summary["n_shared_workflows"].iloc[0]),
                "bridged_grid_sha256": sha256_of_file(bridged_path),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("Quantification across matched workflow cells")
    print(wf_summary.to_string(index=False))
    print("\nCandidate ranking by held-out workflow or scaffold")
    print(triage_summary.to_string(index=False))


if __name__ == "__main__":
    main()
