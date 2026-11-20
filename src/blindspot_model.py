"""Candidate ranking metrics and baseline rule for unreported fortified analytes."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data_curation import RDKIT_PHYSCHEM_COLS


def predict_reference_response(targets: pd.DataFrame, archive: pd.DataFrame) -> pd.DataFrame:
    """Predict one published positive-ion response scale for a closed-list ranking covariate.

    The source is the most populated Liigand positive-ion instrument/solvent/pH
    combination (doi:10.1038/s41598-020-62573-z). The published response scale
    uses tetraethylammonium as a reference and methyl benzoate as its zero under
    the fixed acidified acetonitrile condition. The score is a ranking covariate.
    Every prediction excludes the target scaffold (including the
    shared ACYCLIC label) and all target connectivity keys in its scaffold group.
    """
    source = archive.loc[
        (archive["publication"] == "Liigand") & (archive["is_pos"] == 1)
        & (archive["instrument_model"] == "Agilent XCT") & (archive["organic_modifier"] == "MeCN")
        & (archive["organic_pc"] == 80) & (archive["pH.aq."] == 2.7)
    ].reset_index(drop=True)
    if source.empty or len(source["eluent_composition"].unique()) != 1:
        raise ValueError("Expected a single documented Liigand source condition.")
    feat = RDKIT_PHYSCHEM_COLS + [f"mfp_{b}" for b in range(64)]
    output = targets[["ik14", "murcko_scaffold"]].copy()
    fields = ["kruve_pred_log_response_ood", "source_train_rows", "source_train_ik14", "source_train_scaffolds"]
    # Scaffolds absent from the source can share an exclusion mask and a fitted model.
    cache = {}
    for scaffold, target in targets.groupby("murcko_scaffold", sort=True):
        exclude = (source["murcko_scaffold"] == scaffold) | source["ik14"].isin(target["ik14"])
        key = tuple(source.index[exclude])
        if key not in cache:
            train = source.loc[~exclude]
            if train.empty:
                raise ValueError(f"No disjoint source structures for scaffold {scaffold}")
            weights = 1.0 / train.groupby("ik14")["ik14"].transform("size")
            model = HistGradientBoostingRegressor(
                max_iter=120, max_depth=5, min_samples_leaf=20, random_state=42, early_stopping=False,
            )
            model.fit(train[feat], train["reported_log_response"], sample_weight=weights)
            cache[key] = (model, len(train), train["ik14"].nunique(), train["murcko_scaffold"].nunique())
        model, n_rows, n_ik, n_scaffolds = cache[key]
        output.loc[target.index, fields[0]] = model.predict(target[feat])
        output.loc[target.index, fields[1:]] = [n_rows, n_ik, n_scaffolds]
    if output[fields].isna().any().any():
        raise ValueError("Every target must have a source-disjoint response prediction.")
    output[fields[1:]] = output[fields[1:]].astype(int)
    return output


def heuristic_polarity_mass_score(df: pd.DataFrame) -> np.ndarray:
    """Baseline polarity, low-mass, and basicity risk score for RPLC-ESI(+) screening."""
    logp = pd.to_numeric(df["logP"], errors="coerce").fillna(1.5).to_numpy(dtype=float)
    mz = pd.to_numeric(df["mz"], errors="coerce").fillna(250.0).to_numpy(dtype=float)
    bpka = pd.to_numeric(df["bpKa"], errors="coerce").fillna(-4.0).to_numpy(dtype=float)
    polar_risk = np.clip(1.5 - logp, -2.0, 5.0)
    low_mz_risk = np.clip((180.0 - mz) / 50.0, 0.0, 3.0)
    weak_base_risk = np.clip((3.0 - bpka) / 4.0, -1.0, 2.5)
    return 0.50 * polar_risk + 0.30 * low_mz_risk + 0.20 * weak_base_risk


def top_k_recall_per_sample(
    df: pd.DataFrame,
    score_col: str,
    missed_col: str = "unreported",
    group_cols: Tuple[str, ...] = ("Workflow_ID", "Sample"),
    ks: Tuple[int, ...] = (3, 5, 10),
) -> Dict[str, float]:
    """Compute within-run Recall@K, all-run Precision@K, ROC-AUC, and Average Precision."""
    recalls: Dict[int, List[float]] = {k: [] for k in ks}
    precisions_all_runs: Dict[int, List[float]] = {k: [] for k in ks}
    n_total_runs = 0
    n_pos_runs = 0

    for _, g in df.groupby(list(group_cols)):
        n_total_runs += 1
        g_sorted = g.sort_values(score_col, ascending=False, kind="mergesort")
        y = g_sorted[missed_col].to_numpy(dtype=int)
        n_missed = int(y.sum())
        if n_missed > 0:
            n_pos_runs += 1
        for k in ks:
            denom_k = min(k, len(y))
            if denom_k == 0:
                continue
            top_hits = int(y[:denom_k].sum())
            precisions_all_runs[k].append(top_hits / denom_k)
            if n_missed > 0:
                recalls[k].append(top_hits / n_missed)

    out: Dict[str, float] = {
        "n_runs_total": float(n_total_runs),
        "n_runs_with_unreported": float(n_pos_runs),
        "zero_unreported_run_frac": float((n_total_runs - n_pos_runs) / max(n_total_runs, 1)),
    }
    for k in ks:
        out[f"recall_at_{k}"] = float(np.mean(recalls[k])) if recalls[k] else np.nan
        out[f"precision_at_{k}"] = float(np.mean(precisions_all_runs[k])) if precisions_all_runs[k] else np.nan

    y_all = df[missed_col].to_numpy(dtype=int)
    s_all = df[score_col].to_numpy(dtype=float)
    if len(np.unique(y_all)) == 2:
        out["roc_auc"] = float(roc_auc_score(y_all, s_all))
        out["ap"] = float(average_precision_score(y_all, s_all))
    else:
        out["roc_auc"] = np.nan
        out["ap"] = np.nan
    return out


def summarize_ranking_panels(panels: pd.DataFrame) -> pd.DataFrame:
    """Average each literal budget over QC panels or scaffold folds with no re-indexing."""
    rows = []
    for (split, method), p in panels.groupby(["split", "method"], sort=False):
        row = dict(split=split, method=method, n_panels=len(p),
                   candidate_pool_per_run=p.n_candidates.mean(),
                   min_candidate_pool=p.n_candidates.min(), max_candidate_pool=p.n_candidates.max(),
                   n_runs_total=int(p.n_runs_total.iloc[0]),
                   n_runs_with_unreported=p.n_runs_with_unreported.mean(),
                   roc_auc=p.roc_auc.mean(), ap=p.ap.mean(), ap_panel_sd=p.ap.std(ddof=0))
        for k in (2, 3, 5, 10):
            row[f"recall_at_{k}"] = p[f"recall_at_{k}"].mean()
            row[f"precision_at_{k}_all_runs"] = p[f"precision_at_{k}"].mean()
        rows.append(row)
    return pd.DataFrame(rows)
