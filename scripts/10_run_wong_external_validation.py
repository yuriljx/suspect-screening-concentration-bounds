"""Evaluate closed-list reporting-absence rankings in the Wong et al. produce ring trial."""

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
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.blindspot_model import predict_reference_response, top_k_recall_per_sample
from src.data_curation import read_xlsx_raw_grid


def add_shared_window_features(d: pd.DataFrame) -> pd.DataFrame:
    out = d.copy()
    out["low_mz_risk"] = np.clip(150.0 - out["exact_mw"], 0.0, None)
    out["high_mz_risk"] = np.clip(out["exact_mw"] - 600.0, 0.0, None)
    out["rplc_logP_quad"] = (out["rdkit_clogp"] - 2.0) ** 2
    return out


def compute_heuristic_score(d: pd.DataFrame) -> np.ndarray:
    return (
        0.50 * np.clip(1.5 - d["rdkit_clogp"].to_numpy(dtype=float), -2.0, 5.0)
        + 0.30 * np.clip((180.0 - d["exact_mw"].to_numpy(dtype=float)) / 50.0, 0.0, 3.0)
        + 0.20 * d["fg_carboxylic_acid"].to_numpy(dtype=float)
    )


def assign_deterministic_balanced_group_folds(scaf_groups: pd.DataFrame, n_splits: int = 5) -> pd.Series:
    """Balance scaffold folds by size, breaking ties with the smallest pesticide entry number."""
    grp_stats = scaf_groups.groupby("group_key", as_index=False).agg(cnt=("number", "count"), min_num=("number", "min"))
    grp_stats = grp_stats.sort_values(by=["cnt", "min_num"], ascending=[False, True], kind="mergesort").reset_index(drop=True)
    assert grp_stats["min_num"].is_unique, "Expected strictly unique min_entry_number per scaffold group!"
    fold_loads = [0] * n_splits
    grp_to_fold: dict[str, int] = {}
    for _, gr in grp_stats.iterrows():
        best_f = min(range(n_splits), key=lambda f: (fold_loads[f], f))
        fold_loads[best_f] += int(gr["cnt"])
        grp_to_fold[str(gr["group_key"])] = best_f
    return scaf_groups["group_key"].map(grp_to_fold)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-predictions", action="store_true", help="Write E1 and primary E2 per-candidate held-out scores.")
    args = parser.parse_args()
    proc_dir = ROOT / "data" / "processed"
    raw_dir = ROOT / "data" / "raw"
    tab_dir = ROOT / "results" / "tables"
    aud_dir = ROOT / "results" / "audits"
    tab_dir.mkdir(parents=True, exist_ok=True)
    aud_dir.mkdir(parents=True, exist_ok=True)

    ver_df = pd.read_csv(proc_dir / "wong2025_pesticides_rdkit.csv").sort_values("number").reset_index(drop=True)
    cells_clean = pd.read_csv(proc_dir / "wong2025_fortified_cells_clean.csv")
    kruve_df = pd.read_csv(proc_dir / "kruve_reported_response.csv")
    response = predict_reference_response(ver_df.set_index("number", verify_integrity=True), kruve_df)
    response.to_csv(tab_dir / "exp4_source_response_predictions.csv", index_label="number")
    ver_df = ver_df.join(response[["kruve_pred_log_response_ood"]], on="number", validate="one_to_one")
    ver_df = add_shared_window_features(ver_df)

    cells = cells_clean.merge(ver_df, on="number", how="left")
    cells["is_low_conc"] = (cells["conc_ppb"] == 10).astype(float)

    mat_rows = []
    for mat, grp in cells.groupby("matrix"):
        r10 = grp[grp["conc_ppb"] == 10]["unreported"]
        r100 = grp[grp["conc_ppb"] == 100]["unreported"]
        mat_rows.append(
            {
                "matrix": str(mat),
                "n_cells_10ppb": int(len(r10)),
                "unreported_pct_10ppb": float(r10.mean() * 100.0),
                "n_cells_100ppb": int(len(r100)),
                "unreported_pct_100ppb": float(r100.mean() * 100.0),
                "overall_unreported_pct": float(grp["unreported"].mean() * 100.0),
            }
        )
    mat_df = pd.DataFrame(mat_rows).sort_values("unreported_pct_10ppb", ascending=False).reset_index(drop=True)
    mat_df.to_csv(tab_dir / "exp4_wong_matrix_tier_summary.csv", index=False)

    mono_cols = ["rdkit_clogp", "exact_mw", "tpsa", "hbd", "hba", "fsp3", "hetero_ratio"]
    win_cols = ["rdkit_clogp", "rplc_logP_quad", "low_mz_risk", "high_mz_risk", "exact_mw", "tpsa", "hbd", "fg_basic_amine", "fg_carboxylic_acid"]
    win_response_cols = win_cols + ["kruve_pred_log_response_ood"]
    fp32_cols = win_cols + [f"mfp_{b}" for b in range(32)]

    summary_rows = []

    # E1 transfers the water-panel model to produce entries with disjoint structures and scaffolds.
    norman_df = pd.read_csv(proc_dir / "malm2024_spiked_grid_with_kruve_response.csv")
    norman_df["unreported"] = norman_df["missed"].astype(int) if "missed" in norman_df.columns else norman_df["unreported"].astype(int)
    norman_df = add_shared_window_features(norman_df)
    norman_iks = set(norman_df["ik14"].unique())
    norman_scafs = set(norman_df["murcko_scaffold"].unique()) - {"ACYCLIC"}

    wong_disj = cells[(~cells["ik14"].isin(norman_iks)) & (~cells["murcko_scaffold"].isin(norman_scafs))].copy()
    assert len(set(wong_disj["ik14"]).intersection(norman_iks)) == 0
    assert len((set(wong_disj["murcko_scaffold"]) - {"ACYCLIC"}).intersection(norman_scafs)) == 0

    rng_e1 = np.random.default_rng(20261118)
    wong_disj["Random_Baseline"] = rng_e1.uniform(0.0, 1.0, size=len(wong_disj))
    wong_disj["Polarity_Mass_Rule"] = compute_heuristic_score(wong_disj)

    e1_specs = [
        ("Random_Baseline", None, False),
        ("Polarity_Mass_Rule", None, False),
        ("NORMAN_ZeroShot_MonotoneQSAR", mono_cols, False),
        ("NORMAN_ZeroShot_RPLC_Window", win_cols, False),
        ("NORMAN_ZeroShot_Window_FP32", fp32_cols, False),
        ("NORMAN_ZeroShot_Window_KruveResponse", win_response_cols, False),
    ]
    n_cands_e1 = int(round(len(wong_disj) / wong_disj["run_id"].nunique()))
    per_lab_fold_rows = []
    n_pos_runs_e1 = 0
    for m_lbl, cols_m, uses_ora in e1_specs:
        if cols_m is not None:
            assert "is_low_conc" not in cols_m and "conc_ppb" not in cols_m
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.30, max_iter=500)).fit(norman_df[cols_m], norman_df["unreported"])
            wong_disj[m_lbl] = clf.predict_proba(wong_disj[cols_m])[:, 1]
        met = top_k_recall_per_sample(wong_disj, m_lbl, missed_col="unreported", group_cols=("run_id",), ks=(25, 50, 100))
        n_pos_runs_e1 = int(met["n_runs_with_unreported"])
        summary_rows.append(
            {
                "protocol": "E1_ZeroShot_NORMAN_to_Wong_DisjointScaffolds",
                "method": m_lbl,
                "uses_oracle_tier": uses_ora,
                "candidate_pool_per_run": n_cands_e1,
                "n_panels": 1,
                "n_runs_evaluated": int(met["n_runs_total"]),
                "n_runs_with_unreported": n_pos_runs_e1,
                "roc_auc": float(met["roc_auc"]),
                "ap": float(met["ap"]),
                "recall_k1_pct": float(met["recall_at_25"] * 100.0),
                "recall_k2_pct": float(met["recall_at_50"] * 100.0),
                "recall_k3_pct": float(met["recall_at_100"] * 100.0),
                "precision_k1_pct": float(met["precision_at_25"] * 100.0),
                "budget_labels": "Top-25 / Top-50 / Top-100 (of ~778)",
            }
        )
        if m_lbl in ("Polarity_Mass_Rule", "NORMAN_ZeroShot_RPLC_Window", "NORMAN_ZeroShot_Window_KruveResponse"):
            for lab_k, g_l in wong_disj.groupby("lab"):
                ml = top_k_recall_per_sample(g_l, m_lbl, missed_col="unreported", group_cols=("run_id",), ks=(25, 50, 100))
                per_lab_fold_rows.append(
                    {
                        "protocol": "E1_ZeroShot",
                        "held_lab": str(lab_k),
                        "scaffold_fold": "All_778_Disjoint",
                        "method": m_lbl,
                        "cands_per_run": int(round(len(g_l) / max(g_l["run_id"].nunique(), 1))),
                        "n_runs_total": int(ml["n_runs_total"]),
                        "n_runs_with_unreported": int(ml["n_runs_with_unreported"]),
                        "roc_auc": round(float(ml["roc_auc"]), 4),
                        "ap": round(float(ml["ap"]), 4),
                        "recall_k1_pct": round(float(ml["recall_at_25"] * 100.0), 2),
                        "recall_k2_pct": round(float(ml["recall_at_50"] * 100.0), 2),
                        "recall_k3_pct": round(float(ml["recall_at_100"] * 100.0), 2),
                    }
                )

    # E2 holds out both a laboratory and a scaffold group.
    labs = ["Lab_1", "Lab_2", "Lab_3"]
    scaf_groups = cells[["number", "murcko_scaffold", "ik14"]].drop_duplicates().sort_values("number").reset_index(drop=True)
    scaf_groups["group_key"] = np.where(scaf_groups["murcko_scaffold"] == "ACYCLIC", "ACYC_" + scaf_groups["ik14"], scaf_groups["murcko_scaffold"])
    scaf_groups["det_fold"] = assign_deterministic_balanced_group_folds(scaf_groups, n_splits=5)

    e2_specs = [
        ("Random_Baseline", None, False),
        ("Polarity_Mass_Rule", None, False),
        ("Monotone_PhysChem_QSAR", mono_cols, False),
        ("RPLC_Window_Only", win_cols, False),
        ("Window_plus_MorganFP32_Overfit", fp32_cols, False),
        ("Window_plus_KruveResponse_NonOracle", win_response_cols, False),
        ("Full_NonOracle_20QC_Interact", win_response_cols + ["qc20_unrep_rate", "qc_x_response"], False),
        ("Oracle_KnownTier_Sensitivity", win_response_cols + ["is_low_conc", "qc20_unrep_rate", "qc_x_response"], True),
    ]
    e2_collect: dict[str, list[dict]] = {m: [] for m, _, _ in e2_specs}

    prediction_frames = []
    if args.write_predictions:
        prediction_frames.append(wong_disj[["run_id", "lab", "number", "unreported"] + [m for m, _, _ in e1_specs]].assign(
            protocol="E1_ZeroShot", scaffold_fold=None))

    for l_idx, held_lab in enumerate(labs):
        tr_l = cells[cells["lab"] != held_lab]
        te_l = cells[cells["lab"] == held_lab]
        for f_idx in range(5):
            tr_nums = set(scaf_groups[scaf_groups["det_fold"] != f_idx]["number"])
            te_nums = set(scaf_groups[scaf_groups["det_fold"] == f_idx]["number"])
            tr_raw = tr_l[tr_l["number"].isin(tr_nums)]
            te = te_l[te_l["number"].isin(te_nums)].copy()
            assert len(set(tr_raw["ik14"]) & set(te["ik14"])) == 0
            assert len((set(tr_raw["murcko_scaffold"]) - {"ACYCLIC"}) & (set(te["murcko_scaffold"]) - {"ACYCLIC"})) == 0

            rng_q = np.random.default_rng(9000 + l_idx * 20 + f_idx)
            qc20 = set(rng_q.choice(sorted(tr_nums), size=20, replace=False))
            qc_all_runs = cells[cells["number"].isin(qc20)].groupby("run_id")["unreported"].mean().to_dict()
            tr_fit = tr_raw[~tr_raw["number"].isin(qc20)].copy()

            for part in (tr_fit, te):
                part["qc20_unrep_rate"] = [qc_all_runs.get(rid, 0.05) for rid in part["run_id"]]
                part["qc_x_response"] = part["qc20_unrep_rate"] * part["kruve_pred_log_response_ood"]

            te["Random_Baseline"] = rng_q.uniform(0.0, 1.0, size=len(te))
            te["Polarity_Mass_Rule"] = compute_heuristic_score(te)

            for m_lbl, cols_m, uses_ora in e2_specs:
                if cols_m is not None:
                    if not uses_ora:
                        assert "is_low_conc" not in cols_m and "conc_ppb" not in cols_m
                    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.30, max_iter=500)).fit(tr_fit[cols_m], tr_fit["unreported"])
                    te[m_lbl] = clf.predict_proba(te[cols_m])[:, 1]
                met = top_k_recall_per_sample(te, m_lbl, missed_col="unreported", group_cols=("run_id",), ks=(10, 20, 40))
                met["cands_per_run"] = float(len(te) / max(te["run_id"].nunique(), 1))
                e2_collect[m_lbl].append(met)
                if m_lbl in ("Polarity_Mass_Rule", "RPLC_Window_Only", "Window_plus_MorganFP32_Overfit", "Full_NonOracle_20QC_Interact"):
                    per_lab_fold_rows.append(
                        {
                            "protocol": "E2_Lab_x_Scaffold",
                            "held_lab": held_lab,
                            "scaffold_fold": f"Fold_{f_idx + 1}",
                            "method": m_lbl,
                            "cands_per_run": int(round(met["cands_per_run"])),
                            "n_runs_total": int(met["n_runs_total"]),
                            "n_runs_with_unreported": int(met["n_runs_with_unreported"]),
                            "roc_auc": round(float(met["roc_auc"]), 4),
                            "ap": round(float(met["ap"]), 4),
                            "recall_k1_pct": round(float(met["recall_at_10"] * 100.0), 2),
                            "recall_k2_pct": round(float(met["recall_at_20"] * 100.0), 2),
                            "recall_k3_pct": round(float(met["recall_at_40"] * 100.0), 2),
                        }
                    )

            if args.write_predictions:
                prediction_frames.append(te[["run_id", "lab", "number", "unreported"] + [m for m, _, _ in e2_specs]].assign(
                    protocol="E2_WithinWong", scaffold_fold=f_idx))
    if args.write_predictions:
        prediction_dir = ROOT / "results" / "predictions"
        prediction_dir.mkdir(parents=True, exist_ok=True)
        pd.concat(prediction_frames, ignore_index=True).to_csv(prediction_dir / "wong_ranking_scores.csv.gz", index=False)

    for m_lbl, _, uses_ora in e2_specs:
        df_m = pd.DataFrame(e2_collect[m_lbl])
        summary_rows.append(
            {
                "protocol": "E2_WithinWong_Lab_x_UnseenScaffold_DoubleOOD",
                "method": m_lbl,
                "uses_oracle_tier": uses_ora,
                "candidate_pool_per_run": int(round(float(df_m["cands_per_run"].mean()))),
                "n_panels": len(df_m),
                "n_runs_evaluated": int(df_m["n_runs_total"].iloc[0]),
                "n_runs_with_unreported": round(float(df_m["n_runs_with_unreported"].mean()), 1),
                "roc_auc": float(df_m["roc_auc"].mean()),
                "ap": float(df_m["ap"].mean()),
                "recall_k1_pct": float(df_m["recall_at_10"].mean() * 100.0),
                "recall_k2_pct": float(df_m["recall_at_20"].mean() * 100.0),
                "recall_k3_pct": float(df_m["recall_at_40"].mean() * 100.0),
                "precision_k1_pct": float(df_m["precision_at_10"].mean() * 100.0),
                "budget_labels": "Top-10 / Top-20 / Top-40 (of 200)",
            }
        )

    out_df = pd.DataFrame(summary_rows)
    out_df.to_csv(tab_dir / "exp4_wong_external_validation.csv", index=False)
    pd.DataFrame(per_lab_fold_rows).to_csv(tab_dir / "exp4_wong_per_lab_fold_results.csv", index=False)

    grp_order_df = scaf_groups.groupby("group_key", as_index=False).agg(min_num=("number", "min")).sort_values("min_num", kind="mergesort")
    uniq_gks = grp_order_df["group_key"].tolist()
    stab_rows = []
    stab_specs = [
        ("Polarity_Mass_Rule", None),
        ("RPLC_Window_Only", win_cols),
        ("Window_plus_MorganFP32_Overfit", fp32_cols),
        ("Full_NonOracle_20QC_Interact", win_response_cols + ["qc20_unrep_rate", "qc_x_response"]),
    ]
    for s_r in range(5):
        rng_s = np.random.default_rng(20263000 + s_r)
        perm_gks = rng_s.permutation(uniq_gks)
        sp_gks = np.array_split(perm_gks, 5)
        gk_map = {gk: fi for fi, arr in enumerate(sp_gks) for gk in arr}
        f_col = scaf_groups["group_key"].map(gk_map)
        s_col: dict[str, list[dict]] = {m: [] for m, _ in stab_specs}
        for l_idx, held_lab in enumerate(labs):
            tr_l = cells[cells["lab"] != held_lab]
            te_l = cells[cells["lab"] == held_lab]
            for f_idx in range(5):
                tr_nums = set(scaf_groups[f_col != f_idx]["number"])
                te_nums = set(scaf_groups[f_col == f_idx]["number"])
                rng_q = np.random.default_rng(9000 + l_idx * 20 + f_idx)
                qc20 = set(rng_q.choice(sorted(tr_nums), size=20, replace=False))
                qc_all = cells[cells["number"].isin(qc20)].groupby("run_id")["unreported"].mean().to_dict()
                tr_f = tr_l[tr_l["number"].isin(tr_nums - qc20)].copy()
                te_s = te_l[te_l["number"].isin(te_nums)].copy()
                for part in (tr_f, te_s):
                    part["qc20_unrep_rate"] = [qc_all.get(rid, 0.05) for rid in part["run_id"]]
                    part["qc_x_response"] = part["qc20_unrep_rate"] * part["kruve_pred_log_response_ood"]
                te_s["Polarity_Mass_Rule"] = compute_heuristic_score(te_s)
                for m_lbl, cols_m in stab_specs:
                    if cols_m is not None:
                        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.30, max_iter=500)).fit(tr_f[cols_m], tr_f["unreported"])
                        te_s[m_lbl] = clf.predict_proba(te_s[cols_m])[:, 1]
                    s_col[m_lbl].append(top_k_recall_per_sample(te_s, m_lbl, missed_col="unreported", group_cols=("run_id",), ks=(10, 20, 40)))
        for m_lbl, _ in stab_specs:
            dm = pd.DataFrame(s_col[m_lbl])
            stab_rows.append(
                {
                    "partition_seed": s_r,
                    "method": m_lbl,
                    "roc_auc": float(dm["roc_auc"].mean()),
                    "ap": float(dm["ap"].mean()),
                    "recall_top10_pct": float(dm["recall_at_10"].mean() * 100.0),
                    "recall_top20_pct": float(dm["recall_at_20"].mean() * 100.0),
                    "recall_top40_pct": float(dm["recall_at_40"].mean() * 100.0),
                }
            )
    pd.DataFrame(stab_rows).to_csv(tab_dir / "exp4_wong_partition_stability.csv", index=False)

    # This sensitivity analysis treats the ambiguous 'x' and 's' cells as unreported.
    g_w10 = read_xlsx_raw_grid(raw_dir / "wong2025_jf5c00264_si_007.xlsx", "03_False Negative Pest 10 ppb ")
    g_w100 = read_xlsx_raw_grid(raw_dir / "wong2025_jf5c00264_si_007.xlsx", "04_False Negative Pest 100 ppb ")
    w_matrices = ["Apple", "Banana", "Broccoli", "Carrot", "Grape", "Lettuce", "Orange", "Potato", "Strawberry", "Tomato"]
    w_col_meta = [(4 + m_i * 6 + l_i * 2 + (dup - 1), mat, lab, dup) for m_i, mat in enumerate(w_matrices) for l_i, lab in enumerate(labs) for dup in (1, 2)]
    ver_num_set = set(ver_df["number"].astype(int))
    inc_cells = []
    for conc_ppb, grid_w, s_row, e_row in [(10, g_w10, 7, 1094), (100, g_w100, 8, 1096)]:
        for r_i in range(s_row, e_row):
            r = grid_w[r_i]
            if not r[2].strip().isdigit():
                continue
            p_num = int(r[2].strip())
            if p_num not in ver_num_set:
                continue
            for c_idx, mat, lab, dup in w_col_meta:
                v_str = r[c_idx].strip() if c_idx < len(r) else ""
                inc_cells.append(
                    {
                        "number": p_num,
                        "conc_ppb": conc_ppb,
                        "lab": lab,
                        "run_id": f"{lab}_{mat}_{conc_ppb}ppb_r{dup}",
                        "unreported": 0 if v_str == "1" else 1,
                    }
                )
    inc_df = pd.DataFrame(inc_cells).merge(ver_df, on="number", how="left")
    inc_disj = inc_df[(~inc_df["ik14"].isin(norman_iks)) & (~inc_df["murcko_scaffold"].isin(norman_scafs))].copy()

    xs_sens_deltas: dict[str, dict[str, float]] = {}
    for m_lbl, cols_m in [("NORMAN_ZeroShot_RPLC_Window", win_cols), ("NORMAN_ZeroShot_Window_KruveResponse", win_response_cols)]:
        clf_chk = make_pipeline(StandardScaler(), LogisticRegression(C=0.30, max_iter=500)).fit(norman_df[cols_m], norman_df["unreported"])
        inc_disj[m_lbl] = clf_chk.predict_proba(inc_disj[cols_m])[:, 1]
        m_inc = top_k_recall_per_sample(inc_disj, m_lbl, missed_col="unreported", group_cols=("run_id",), ks=(25, 50, 100))
        ref_r = out_df[(out_df["protocol"] == "E1_ZeroShot_NORMAN_to_Wong_DisjointScaffolds") & (out_df["method"] == m_lbl)].iloc[0]
        xs_sens_deltas[f"E1_{m_lbl}"] = {
            "abs_roc_auc_diff": round(abs(float(m_inc["roc_auc"]) - float(ref_r["roc_auc"])), 6),
            "abs_ap_diff": round(abs(float(m_inc["ap"]) - float(ref_r["ap"])), 6),
            "abs_recall_k1_pct_diff": round(abs(float(m_inc["recall_at_25"] * 100.0) - float(ref_r["recall_k1_pct"])), 4),
            "abs_recall_k2_pct_diff": round(abs(float(m_inc["recall_at_50"] * 100.0) - float(ref_r["recall_k2_pct"])), 4),
            "abs_recall_k3_pct_diff": round(abs(float(m_inc["recall_at_100"] * 100.0) - float(ref_r["recall_k3_pct"])), 4),
        }

    e2_inc_win, e2_inc_qc = [], []
    for l_idx, held_lab in enumerate(labs):
        tr_l = inc_df[inc_df["lab"] != held_lab]
        te_l = inc_df[inc_df["lab"] == held_lab]
        for f_idx in range(5):
            tr_nums = set(scaf_groups[scaf_groups["det_fold"] != f_idx]["number"])
            te_nums = set(scaf_groups[scaf_groups["det_fold"] == f_idx]["number"])
            tr_raw = tr_l[tr_l["number"].isin(tr_nums)]
            te_s = te_l[te_l["number"].isin(te_nums)].copy()
            rng_q = np.random.default_rng(9000 + l_idx * 20 + f_idx)
            qc20 = set(rng_q.choice(sorted(tr_nums), size=20, replace=False))
            qc_all = inc_df[inc_df["number"].isin(qc20)].groupby("run_id")["unreported"].mean().to_dict()
            tr_f = tr_raw[~tr_raw["number"].isin(qc20)].copy()
            for part in (tr_f, te_s):
                part["qc20_unrep_rate"] = [qc_all.get(rid, 0.05) for rid in part["run_id"]]
                part["qc_x_response"] = part["qc20_unrep_rate"] * part["kruve_pred_log_response_ood"]
            c_w = make_pipeline(StandardScaler(), LogisticRegression(C=0.30, max_iter=500)).fit(tr_f[win_cols], tr_f["unreported"])
            te_s["w_s"] = c_w.predict_proba(te_s[win_cols])[:, 1]
            e2_inc_win.append(top_k_recall_per_sample(te_s, "w_s", missed_col="unreported", group_cols=("run_id",), ks=(10, 20, 40)))
            q_cols = win_response_cols + ["qc20_unrep_rate", "qc_x_response"]
            c_q = make_pipeline(StandardScaler(), LogisticRegression(C=0.30, max_iter=500)).fit(tr_f[q_cols], tr_f["unreported"])
            te_s["q_s"] = c_q.predict_proba(te_s[q_cols])[:, 1]
            e2_inc_qc.append(top_k_recall_per_sample(te_s, "q_s", missed_col="unreported", group_cols=("run_id",), ks=(10, 20, 40)))

    for m_lbl, lst in [("RPLC_Window_Only", e2_inc_win), ("Full_NonOracle_20QC_Interact", e2_inc_qc)]:
        dm = pd.DataFrame(lst)
        ref_r = out_df[(out_df["protocol"] == "E2_WithinWong_Lab_x_UnseenScaffold_DoubleOOD") & (out_df["method"] == m_lbl)].iloc[0]
        xs_sens_deltas[f"E2_{m_lbl}"] = {
            "abs_roc_auc_diff": round(abs(float(dm["roc_auc"].mean()) - float(ref_r["roc_auc"])), 6),
            "abs_ap_diff": round(abs(float(dm["ap"].mean()) - float(ref_r["ap"])), 6),
            "abs_recall_k1_pct_diff": round(abs(float(dm["recall_at_10"].mean() * 100.0) - float(ref_r["recall_k1_pct"])), 4),
            "abs_recall_k2_pct_diff": round(abs(float(dm["recall_at_20"].mean() * 100.0) - float(ref_r["recall_k2_pct"])), 4),
            "abs_recall_k3_pct_diff": round(abs(float(dm["recall_at_40"].mean() * 100.0) - float(ref_r["recall_k3_pct"])), 4),
        }

    marker_rows = []
    for experiment_method, deltas in xs_sens_deltas.items():
        protocol, method = experiment_method.split("_", 1)
        budgets = (25, 50, 100) if protocol == "E1" else (10, 20, 40)
        marker_rows.append(dict(protocol=protocol, method=method, k1=budgets[0], k2=budgets[1],
                                k3=budgets[2], **deltas))
    pd.DataFrame(marker_rows).to_csv(tab_dir / "exp4_wong_marker_sensitivity.csv", index=False)

    p_fnr = cells.groupby("number")["unreported"].mean().rename("fnr").reset_index().merge(ver_df, on="number")
    e1_cyclic_scafs = int(len(set(wong_disj["murcko_scaffold"].unique()) - {"ACYCLIC"}))
    e2_cyclic_scafs = int(len(set(ver_df["murcko_scaffold"].unique()) - {"ACYCLIC"}))
    e2_acyclic_entries = int((ver_df["murcko_scaffold"] == "ACYCLIC").sum())
    audit_info = {
        "mass_verified_pesticides": int(len(ver_df)),
        "unique_ik14": int(ver_df["ik14"].nunique()),
        "unique_murcko_scaffold_labels": int(ver_df["murcko_scaffold"].nunique()),
        "e2_cyclic_scaffold_labels": e2_cyclic_scafs,
        "e2_acyclic_entries": e2_acyclic_entries,
        "e2_ik14_isolated_group_keys": int(scaf_groups["group_key"].nunique()),
        "norman_disjoint_pesticides_e1": int(wong_disj["number"].nunique()),
        "norman_disjoint_scaffold_labels_e1": int(wong_disj["murcko_scaffold"].nunique()),
        "norman_disjoint_cyclic_scaffolds_e1": e1_cyclic_scafs,
        "norman_disjoint_acyclic_entries_e1": int((wong_disj[["number", "murcko_scaffold"]].drop_duplicates()["murcko_scaffold"] == "ACYCLIC").sum()),
        "clean_cells_evaluated": int(len(cells)),
        "e1_runs_with_unreported": n_pos_runs_e1,
        "e2_mean_runs_with_unreported": round(float(pd.DataFrame(e2_collect["RPLC_Window_Only"])["n_runs_with_unreported"].mean()), 2),
        "e2_fold_splitting_rule": "deterministic mergesort balanced grouping by (-group_count, min_entry_number) with zero tie ambiguity",
        "tie_breaking_rule": "deterministic mergesort preserving ascending entry order",
        "zero_oracle_enforced_in_primary_models": True,
        "corr_kruve_ood_response_vs_wong_fnr": round(float(np.corrcoef(p_fnr["kruve_pred_log_response_ood"], p_fnr["fnr"])[0, 1]), 4),
        "corr_carboxylic_acid_vs_wong_fnr": round(float(np.corrcoef(p_fnr["fg_carboxylic_acid"], p_fnr["fnr"])[0, 1]), 4),
        "xs_marker_sensitivity_e1_and_e2": xs_sens_deltas,
        "scope_boundary_note": "Validates fixed-budget retrospective closed-panel reporting-absence candidate ranking only; does not validate concentration upper bounds, open-world unknown discovery, causal failure mechanisms, or analytical recovery upon re-injection.",
    }
    (aud_dir / "exp4_wong_audit.json").write_text(json.dumps(audit_info, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Wong reporting and ranking metrics:", json.dumps(audit_info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
