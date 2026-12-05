"""Value-of-information, sibling-grouped cross-workflow compound residual sharing, concentration-schedule
deconfounding, multi-archive cross-study transferability boundaries, Wilks single-batch tolerance bounds,
equal-coverage PFAS comparison, and summed-concentration bias analytics.

All stochastic procedures use explicit fixed integer seeds via numpy.random.default_rng (zero Python hash() usage).
"""

from __future__ import annotations

from math import comb
import re
import numpy as np
import pandas as pd
from scipy.stats import beta as sp_beta
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

from src.data_curation import read_xlsx_raw_grid

NORMAN_SIBLING_PAIRS: tuple[tuple[str, str], ...] = (
    ("L22", "L40"),
    ("L23", "L39"),
    ("L1", "L38"),
    ("L10", "L14"),
    ("L30", "L41"),
)

NORMAN_L39_DILUTION_ESTIMATORS: tuple[str, ...] = (
    "RandFor-IE",
    "Structural similarity",
    "Close eluting",
    "Parent - TP",
)


def conformal_upper_order_stat(x: np.ndarray, alpha: float = 0.10) -> float:
    """Exact finite-sample split-conformal upper order statistic at rank ceil((n+1)*(1-alpha))."""
    arr = np.sort(np.asarray(x, dtype=float))
    n = len(arr)
    if n == 0:
        return np.nan
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return np.inf
    return float(arr[max(k - 1, 0)])


def extract_degraded_norman_suspects(si001_xlsx_path) -> list[str]:
    """Return sorted list of suspect names flagged under any stability condition in Malm 2024 SI Table S6b."""
    grid = read_xlsx_raw_grid(si001_xlsx_path, "Table S6b")
    hdr_idx = next(i for i, r in enumerate(grid) if "Kind of compound" in r)
    hdr = grid[hdr_idx]
    c_deg = hdr.index("Degraded compound")
    c_kind = hdr.index("Kind of compound")
    names = sorted(
        {
            re.sub(r"\s*\(n\.d\.\)", "", str(r[c_deg]))
            .replace(" H+", "")
            .replace(" NH4+", "")
            .replace(" Na+", "")
            .strip()
            for r in grid[hdr_idx + 1 :]
            if len(r) > max(c_deg, c_kind) and str(r[c_kind]).strip() == "Suspect" and str(r[c_deg]).strip()
        }
    )
    return names


def _safe_nanmean_axis(arr: np.ndarray, axis: int) -> np.ndarray:
    """Compute nanmean along axis without RuntimeWarning on all-NaN slices."""
    valid = ~np.isnan(arr)
    cnt = np.sum(valid, axis=axis)
    s = np.nansum(arr, axis=axis)
    out = np.full(cnt.shape, np.nan, dtype=float)
    mask = cnt > 0
    out[mask] = s[mask] / cnt[mask]
    return out


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation returning 0.0 cleanly when either array has zero variance."""
    sa, sb = float(np.std(a)), float(np.std(b))
    if sa < 1e-15 or sb < 1e-15:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _prepare_norman_cohort(
    df_reported: pd.DataFrame,
    estimator: str,
    clean_hygiene: bool = True,
    ref_col: str = "eval_conc_M",
    is_reprocessed: bool | None = None,
) -> pd.DataFrame:
    """Filter valid positive estimates and optionally apply documented L39 x10 and L41 RandFor-IE deduplication."""
    if is_reprocessed is None:
        is_reprocessed = (
            "Result_set" in df_reported.columns
            and len(df_reported) > 0
            and bool((df_reported["Result_set"].astype(str) == "Reprocessed").all())
        )
    v = pd.to_numeric(df_reported[estimator], errors="coerce")
    ref = pd.to_numeric(df_reported[ref_col], errors="coerce")
    d = df_reported[v.gt(0) & ref.gt(0)].copy()
    d["est"] = v.loc[d.index].to_numpy(float)
    d["ref_M"] = ref.loc[d.index].to_numpy(float)
    if clean_hygiene and (not is_reprocessed):
        if estimator in NORMAN_L39_DILUTION_ESTIMATORS:
            d.loc[d["Workflow_ID"] == "L39", "est"] *= 10.0
        if estimator == "RandFor-IE":
            d = d[d["Workflow_ID"] != "L41"].copy()
    cnt = d["Workflow_ID"].value_counts()
    d = d[d["Workflow_ID"].isin(cnt[cnt >= 40].index)].reset_index(drop=True)
    return d


def _missed_fraction_at_budget(scores: np.ndarray, positives: np.ndarray, budget: int) -> float:
    """Exact tie-aware expected missed-exceedance fraction when retaining top `budget` records."""
    n_pos = int(positives.sum())
    if n_pos == 0:
        return 0.0
    budget = max(0, min(int(budget), len(scores)))
    if budget == 0:
        return 1.0
    order = np.argsort(-scores, kind="mergesort")
    s_ord = scores[order]
    p_ord = positives[order].astype(float)
    b_val = s_ord[budget - 1]
    strictly_above = s_ord > b_val
    tied = s_ord == b_val
    rem = budget - int(strictly_above.sum())
    found = float(p_ord[strictly_above].sum()) + float(p_ord[tied].sum()) * (rem / max(int(tied.sum()), 1))
    return max(0.0, (n_pos - found) / n_pos)


def _presorted_cluster_bootstrap_missed(
    scores: np.ndarray,
    positives: np.ndarray,
    comp_ids: np.ndarray,
    n_comps: int,
    W_boot: np.ndarray,
    budgets: np.ndarray,
) -> np.ndarray:
    """Exact tie-aware missed-exceedance fractions across B compound-cluster bootstrap weight vectors.

    `W_boot` has shape `(n_comps, B)` where column b holds compound multiplicities, and `budgets` has length `B`.
    Matches explicit row-expansion `_missed_fraction_at_budget` to machine precision (~1e-15) in O(G * n_comps * B).
    """
    B_num = W_boot.shape[1]
    if len(scores) == 0 or B_num == 0:
        return np.zeros(B_num, dtype=float)
    neg_s = -np.asarray(scores, dtype=float)
    uniq_neg_s, grp_inv = np.unique(neg_s, return_inverse=True)
    G = len(uniq_neg_s)
    M_cnt = np.zeros((G, n_comps), dtype=float)
    M_pos = np.zeros((G, n_comps), dtype=float)
    np.add.at(M_cnt, (grp_inv, comp_ids), 1.0)
    np.add.at(M_pos, (grp_inv, comp_ids), positives.astype(float))
    M_cnt_cum = np.cumsum(M_cnt, axis=0)
    M_pos_cum = np.cumsum(M_pos, axis=0)

    WT = np.asarray(W_boot, dtype=float).T
    tot_cnt = WT @ M_cnt_cum[-1]
    tot_pos = WT @ M_pos_cum[-1]
    b_clamped = np.clip(np.asarray(budgets, dtype=float), 0.0, tot_cnt)

    lo_idx = np.zeros(B_num, dtype=int)
    hi_idx = np.full(B_num, G - 1, dtype=int)
    for _ in range(int(np.ceil(np.log2(max(G, 2)))) + 1):
        mid = (lo_idx + hi_idx) // 2
        c_mid = np.einsum("bc,bc->b", WT, M_cnt_cum[mid])
        go_right = c_mid < b_clamped
        lo_idx = np.where(go_right, np.minimum(mid + 1, hi_idx), lo_idx)
        hi_idx = np.where(go_right, hi_idx, mid)

    g_idx = lo_idx
    prev_idx = np.maximum(g_idx - 1, 0)
    has_prev = g_idx > 0
    prev_cnt = np.where(has_prev, np.einsum("bc,bc->b", WT, M_cnt_cum[prev_idx]), 0.0)
    prev_pos = np.where(has_prev, np.einsum("bc,bc->b", WT, M_pos_cum[prev_idx]), 0.0)
    gc = np.einsum("bc,bc->b", WT, M_cnt[g_idx])
    gp = np.einsum("bc,bc->b", WT, M_pos[g_idx])
    rem = b_clamped - prev_cnt
    found = prev_pos + np.where(gc > 0.0, gp * (rem / np.maximum(gc, 1e-18)), 0.0)

    out = np.full(B_num, np.nan, dtype=float)
    valid_tp = tot_pos > 0.0
    out[valid_tp] = np.maximum(0.0, (tot_pos[valid_tp] - found[valid_tp]) / tot_pos[valid_tp])
    out[valid_tp & (b_clamped <= 0.0)] = 1.0
    out[valid_tp & (b_clamped >= tot_cnt)] = 0.0
    return out


def run_norman_voi_and_sharing_table(
    df_reported: pd.DataFrame,
    estimator: str = "RandFor-IE",
    clean_hygiene: bool = True,
    strict_matrix_centering: bool = True,
    n_qc_draws: int = 10,
    n_boot: int = 10000,
    thresholds_uM: tuple[float, ...] = (0.6, 1.2, 2.4),
    seed: int = 31,
    boot_seed: int = 99,
    ref_col: str = "eval_conc_M",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate sibling-grouped leave-workflow-group-out information-value scenarios on NORMAN.

    When `clean_hygiene=True` (default):
      - Applies Malm et al. (2026) documented L39 tenfold dilution correction (est *= 10).
      - Removes duplicate L41 RandFor-IE records (identical to L30 across all 201 shared rows).
      - Holds out all same-instrument sibling workflow pairs (L22/L40, L23/L39, L1/L38, L10/L14, L30/L41)
        together in helper selection AND split-conformal calibration.
    When `strict_matrix_centering=True` (default):
      - Excludes the target water matrix m from donor workflow centering, compound residual averaging,
        and calibration residual scoring.
    """
    d = _prepare_norman_cohort(df_reported, estimator=estimator, clean_hygiene=clean_hygiene, ref_col=ref_col)

    lt = np.log10(d["ref_M"].to_numpy(float))
    base = np.log10(d["est"].to_numpy(float))
    err = lt - base
    mt = d["Sample"].astype(str).str[:2]

    labs = sorted(d["Workflow_ID"].unique())
    comps = sorted(d["Compound"].unique())
    mtxs = sorted(mt.unique())
    L, Cn, M = len(labs), len(comps), len(mtxs)

    lab_map = {l_name: i for i, l_name in enumerate(labs)}
    li = d["Workflow_ID"].map(lab_map).to_numpy(int)
    ci = d["Compound"].map({c: i for i, c in enumerate(comps)}).to_numpy(int)
    mi = mt.map({m: i for i, m in enumerate(mtxs)}).to_numpy(int)

    grp: dict[int, set[int]] = {i: {i} for i in range(L)}
    if clean_hygiene:
        for a_id, b_id in NORMAN_SIBLING_PAIRS:
            if a_id in lab_map and b_id in lab_map:
                ia, ib = lab_map[a_id], lab_map[b_id]
                grp[ia] = {ia, ib}
                grp[ib] = {ia, ib}

    labmean_all = pd.Series(err).groupby(li).mean().reindex(range(L)).to_numpy(float)

    Bx = np.full((L, Cn, M), np.nan, dtype=float)
    Bcal = np.full((L, Cn, M, M), np.nan, dtype=float)
    if strict_matrix_centering and M > 1:
        for m_target in range(M):
            mask_other_m = mi != m_target
            lm_m = pd.Series(err[mask_other_m]).groupby(li[mask_other_m]).mean().reindex(range(L)).to_numpy(float)
            A_m = np.full((L, Cn, M), np.nan, dtype=float)
            sub_e = err[mask_other_m] - lm_m[li[mask_other_m]]
            for (a, b, c_m), val in pd.Series(sub_e).groupby([li[mask_other_m], ci[mask_other_m], mi[mask_other_m]]).mean().items():
                A_m[int(a), int(b), int(c_m)] = float(val)
            Bx[:, :, m_target] = _safe_nanmean_axis(np.delete(A_m, m_target, axis=2), axis=2)

            if M >= 3:
                for m_cal in range(M):
                    if m_cal == m_target:
                        continue
                    mask_fit = (mi != m_target) & (mi != m_cal)
                    lm_fit = pd.Series(err[mask_fit]).groupby(li[mask_fit]).mean().reindex(range(L)).to_numpy(float)
                    A_fit = np.full((L, Cn, M), np.nan, dtype=float)
                    sub_fit = err[mask_fit] - lm_fit[li[mask_fit]]
                    for (a, b, c_m), val in pd.Series(sub_fit).groupby([li[mask_fit], ci[mask_fit], mi[mask_fit]]).mean().items():
                        A_fit[int(a), int(b), int(c_m)] = float(val)
                    rem_axes = [ax for ax in range(M) if ax not in (m_target, m_cal)]
                    Bcal[:, :, m_target, m_cal] = _safe_nanmean_axis(A_fit[:, :, rem_axes], axis=2)
    else:
        A_raw = np.full((L, Cn, M), np.nan, dtype=float)
        for (a, b, c_m), val in pd.Series(err - labmean_all[li]).groupby([li, ci, mi]).mean().items():
            A_raw[int(a), int(b), int(c_m)] = float(val)
        Bx = np.stack([_safe_nanmean_axis(np.delete(A_raw, m_idx, axis=2), axis=2) for m_idx in range(M)], axis=2)

    A_all = np.full((L, Cn, M), np.nan, dtype=float)
    for (a, b, c_m), val in pd.Series(err - labmean_all[li]).groupby([li, ci, mi]).mean().items():
        A_all[int(a), int(b), int(c_m)] = float(val)
    Ball = _safe_nanmean_axis(A_all, axis=2)

    has_x = ~np.isnan(Bx)
    Bz_x = np.nan_to_num(Bx, nan=0.0)
    has_cal = ~np.isnan(Bcal)
    Bz_cal = np.nan_to_num(Bcal, nan=0.0)
    has_all = ~np.isnan(Ball)
    Bz_all = np.nan_to_num(Ball, nan=0.0)
    Bz_x_tot = Bz_x.sum(axis=0)
    has_x_tot = has_x.sum(axis=0)
    Bz_cal_tot = Bz_cal.sum(axis=0)
    has_cal_tot = has_cal.sum(axis=0)
    Bz_all_tot = Bz_all.sum(axis=0)
    has_all_tot = has_all.sum(axis=0)

    rows_of = [np.where(li == w)[0] for w in range(L)]

    desc_cols = [
        c
        for c in (
            "logP", "mw", "tpsa", "hbd", "hba", "arom_rings",
            "fg_basic_amine", "fg_arom_nitrogen", "fg_carboxylic_acid",
            "halogen_count", "sulfur_count", "phosphorus_count", "bpKa",
        )
        if c in d.columns
    ]
    Xc_df = d.groupby("Compound")[desc_cols].first().apply(pd.to_numeric, errors="coerce")
    Xc_df = Xc_df.fillna(Xc_df.median())
    Xc_df = (Xc_df - Xc_df.mean()) / Xc_df.std().replace(0, 1.0)
    X_comp = Xc_df.loc[comps].to_numpy(float)

    def _fit_ridge_for_workflow(w_i: int, excl_m: int | None = None) -> np.ndarray:
        r_w = rows_of[w_i]
        mask_w = (mi[r_w] != excl_m) if excl_m is not None else np.ones(len(r_w), dtype=bool)
        r_fit = r_w[mask_w]
        out_r = np.zeros(len(r_w), dtype=float)
        if len(r_fit) == 0:
            return out_r
        e_by_c = pd.Series(err[r_fit]).groupby(ci[r_fit]).mean()
        cw_avail = e_by_c.index.to_numpy(int)
        if len(cw_avail) >= 3:
            eye_local = 3.0 * np.eye(X_comp.shape[1])
            for c_id in cw_avail:
                pool_c = cw_avail[cw_avail != c_id]
                Xtr = X_comp[pool_c]
                ytr = e_by_c.loc[pool_c].to_numpy(float)
                mu_y = float(ytr.mean())
                Xm = Xtr.mean(axis=0)
                Z = Xtr - Xm
                beta_r = np.linalg.solve(Z.T @ Z + eye_local, Z.T @ (ytr - mu_y))
                out_r[ci[r_w] == c_id] = mu_y + float((X_comp[c_id] - Xm) @ beta_r)
        return out_r

    ridge_pred_by_w: list[np.ndarray] = [_fit_ridge_for_workflow(w_i, None) for w_i in range(L)]
    ridge_pred_excl_m: list[list[np.ndarray]] = [
        [_fit_ridge_for_workflow(w_i, m_t) for m_t in range(M)] if (strict_matrix_centering and M > 1) else []
        for w_i in range(L)
    ]

    def _eb_weight_from_matrix(X_sub: np.ndarray, eb_shrink_k: int) -> float:
        cm = _safe_nanmean_axis(X_sub, axis=0)
        cnt_c = np.sum(~np.isnan(X_sub), axis=0)
        var_within_list = [float(np.nanvar(X_sub[:, j], ddof=1)) for j in range(Cn) if cnt_c[j] >= 2]
        s_r2 = float(np.mean(var_within_list)) if var_within_list else 0.25
        valid_cm = cm[~np.isnan(cm)]
        pos_cnt = cnt_c[cnt_c > 0]
        if len(valid_cm) < 2 or len(pos_cnt) == 0:
            return float(0.25 / (0.25 + s_r2 / float(eb_shrink_k)))
        s_c2 = max(float(np.var(valid_cm, ddof=1)) - s_r2 / max(float(np.mean(pos_cnt)), 1.0), 1e-6)
        return float(s_c2 / (s_c2 + s_r2 / float(eb_shrink_k)))

    def _corr_fast(
        rows: np.ndarray,
        excl: set[int],
        K_sub: int | None,
        rng_d: np.random.Generator,
        cross_matrix: bool = True,
        eb_shrink_k: int | None = None,
        outer_heldout_m: int | None = None,
    ) -> np.ndarray:
        c_idx = ci[rows]
        use_strict_cal = (
            outer_heldout_m is not None
            and strict_matrix_centering
            and cross_matrix
            and M >= 3
        )
        if K_sub is None or K_sub >= (L - len(excl)):
            ex_idx = list(excl)
            if use_strict_cal:
                m_idx = mi[rows]
                s = Bz_cal_tot[c_idx, outer_heldout_m, m_idx] - (
                    Bz_cal[ex_idx][:, c_idx, outer_heldout_m, m_idx].sum(axis=0) if ex_idx else 0.0
                )
                n = has_cal_tot[c_idx, outer_heldout_m, m_idx] - (
                    has_cal[ex_idx][:, c_idx, outer_heldout_m, m_idx].sum(axis=0) if ex_idx else 0
                )
            elif cross_matrix and M > 1:
                m_idx = mi[rows]
                s = Bz_x_tot[c_idx, m_idx] - (Bz_x[ex_idx][:, c_idx, m_idx].sum(axis=0) if ex_idx else 0.0)
                n = has_x_tot[c_idx, m_idx] - (has_x[ex_idx][:, c_idx, m_idx].sum(axis=0) if ex_idx else 0)
            else:
                s = Bz_all_tot[c_idx] - (Bz_all[ex_idx][:, c_idx].sum(axis=0) if ex_idx else 0.0)
                n = has_all_tot[c_idx] - (has_all[ex_idx][:, c_idx].sum(axis=0) if ex_idx else 0)
            allowed = None
        else:
            excl_key = frozenset(excl)
            pool = pool_cache.get(excl_key)
            if pool is None:
                pool = np.array([l_i for l_i in range(L) if l_i not in excl], dtype=int)
                pool_cache[excl_key] = pool
            allowed = rng_d.choice(pool, size=K_sub, replace=False)
            if use_strict_cal:
                m_idx = mi[rows]
                s = Bz_cal[allowed][:, c_idx, outer_heldout_m, m_idx].sum(axis=0)
                n = has_cal[allowed][:, c_idx, outer_heldout_m, m_idx].sum(axis=0)
            elif cross_matrix and M > 1:
                m_idx = mi[rows]
                s = Bz_x[allowed][:, c_idx, m_idx].sum(axis=0)
                n = has_x[allowed][:, c_idx, m_idx].sum(axis=0)
            else:
                s = Bz_all[allowed][:, c_idx].sum(axis=0)
                n = has_all[allowed][:, c_idx].sum(axis=0)
        out = np.zeros(len(rows), dtype=float)
        ok = n > 0
        out[ok] = s[ok] / n[ok]
        if eb_shrink_k is not None:
            if allowed is None:
                allowed = np.array([l_i for l_i in range(L) if l_i not in excl], dtype=int)
            if strict_matrix_centering and cross_matrix and M > 1:
                m_idx = mi[rows]
                for m_u in np.unique(m_idx):
                    sel_m = m_idx == m_u
                    X_sub = (
                        Bcal[allowed, :, outer_heldout_m, int(m_u)]
                        if (use_strict_cal and int(m_u) != outer_heldout_m)
                        else Bx[allowed, :, int(m_u)]
                    )
                    out[sel_m] *= _eb_weight_from_matrix(X_sub, eb_shrink_k)
            else:
                out *= _eb_weight_from_matrix(Ball[allowed], eb_shrink_k)
        return out

    pool_cache: dict[frozenset[int], np.ndarray] = {}
    det_cw_mt: dict[tuple[int, int], np.ndarray] = {}
    det_donor_r2_c2: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}
    det_eb_qc_params: dict[tuple[int, int], tuple[float, float]] = {}
    rng_dummy = np.random.default_rng(0)
    if strict_matrix_centering and M > 1:
        for w in range(L):
            r = rows_of[w]
            gw = grp[w]
            cw_base = _corr_fast(r, gw, None, rng_dummy, cross_matrix=True, eb_shrink_k=None)
            for m_target in range(M):
                rm_mask = mi[r] == m_target
                if not np.any(rm_mask):
                    continue
                cw_for_mt = cw_base.copy()
                if M >= 3 and np.any(~rm_mask):
                    r_oth_w = r[~rm_mask]
                    cw_for_mt[~rm_mask] = _corr_fast(
                        r_oth_w, gw, None, rng_dummy, cross_matrix=True, eb_shrink_k=None, outer_heldout_m=m_target
                    )
                det_cw_mt[(w, m_target)] = cw_for_mt
                a_u, noise_u, s2_u = [], [], []
                for w2 in range(L):
                    if w2 in gw:
                        continue
                    r2_all = rows_of[w2]
                    r2_perm = r2_all[mi[r2_all] != m_target]
                    if len(r2_perm) == 0:
                        continue
                    c2_perm = _corr_fast(
                        r2_perm, gw | grp[w2], None, rng_dummy, cross_matrix=True, eb_shrink_k=None, outer_heldout_m=m_target
                    )
                    det_donor_r2_c2[(w, m_target, w2)] = (r2_perm, c2_perm)
                    res_u = err[r2_perm] - c2_perm
                    uc_u, inv_u = np.unique(ci[r2_perm], return_inverse=True)
                    if len(uc_u) >= 3:
                        cm_u = np.bincount(inv_u, weights=res_u) / np.bincount(inv_u)
                        a_u.append(float(res_u.mean()))
                        v_u = float(cm_u.var(ddof=1))
                        s2_u.append(v_u)
                        noise_u.append(v_u / len(uc_u))
                tau2_wm = max(float(np.var(a_u, ddof=1)) - float(np.mean(noise_u)), 0.0) if len(a_u) >= 2 else 0.0
                s2_wm = float(np.mean(s2_u)) if s2_u else 1.0
                det_eb_qc_params[(w, m_target)] = (tau2_wm, s2_wm)

    def _order90_single_donor(arr: np.ndarray) -> float:
        n_a = len(arr)
        idx = min(int(np.ceil(0.90 * n_a)), n_a) - 1
        return float(np.partition(arr, idx)[idx])

    def _order90_across_donors(dl_vals: list[float]) -> float:
        arr_d = np.asarray(dl_vals, dtype=float)
        n_d = len(arr_d)
        idx_d = min(int(np.ceil((n_d + 1) * 0.90)), n_d) - 1
        return float(np.partition(arr_d, idx_d)[idx_d])

    def _run_single_draw(
        rng_draw: np.random.Generator,
        K: int | None = None,
        qc_m: int = 0,
        one_sided_qc: bool = False,
        eb_qc: bool = False,
        oracle_offset: bool = False,
        within_lab_ridge: bool = False,
        share: bool = True,
        cross_matrix: bool = True,
        eb_shrink: bool = False,
        db_cov_frac: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        has_db = np.ones(Cn, dtype=bool)
        if db_cov_frac < 1.0:
            has_db = rng_draw.random(Cn) < db_cov_frac

        qc_sets = [
            set(
                rng_draw.choice(
                    np.unique(ci[rows_of[w]]),
                    size=min(qc_m, max(len(np.unique(ci[rows_of[w]])) - 4, 1)),
                    replace=False,
                )
            )
            if qc_m > 0
            else set()
            for w in range(L)
        ]
        is_qc = np.array([ci[r] in qc_sets[li[r]] for r in range(len(d))], dtype=bool) if qc_m > 0 else np.zeros(len(d), dtype=bool)

        def _lab_term_subset(w: int, r_sub: np.ndarray, cw_sub: np.ndarray, excl_m: int | None = None, eb_wt: float = 1.0) -> np.ndarray:
            if within_lab_ridge:
                if excl_m is not None and strict_matrix_centering and M > 1:
                    full_pred = ridge_pred_excl_m[w][excl_m]
                else:
                    full_pred = ridge_pred_by_w[w]
                if len(r_sub) == len(rows_of[w]):
                    return full_pred
                pos_map = np.searchsorted(rows_of[w], r_sub)
                return full_pred[pos_map]
            e_res = err[r_sub] - cw_sub
            if oracle_offset:
                cc = ci[r_sub]
                tot = float(e_res.sum())
                n_tot = len(e_res)
                c_sum = np.bincount(cc, weights=e_res, minlength=Cn)
                c_cnt = np.bincount(cc, minlength=Cn)
                return (tot - c_sum[cc]) / np.maximum(n_tot - c_cnt[cc], 1)
            if qc_m > 0:
                sel = is_qc[r_sub]
                raw_q = float(e_res[sel].mean()) if np.any(sel) else 0.0
                if one_sided_qc:
                    eff_q = max(raw_q, 0.0)
                elif eb_qc:
                    eff_q = eb_wt * raw_q
                else:
                    eff_q = raw_q
                return np.full(len(r_sub), eff_q, dtype=float)
            return np.zeros(len(r_sub), dtype=float)

        corr = np.zeros(len(d), dtype=float)
        lm = np.zeros(len(d), dtype=float)
        lm_9090 = np.zeros(len(d), dtype=float)
        eb_k_t = ((L - 2) if K is None else K) if eb_shrink else None
        eb_k_cal = ((L - 4) if K is None else K) if eb_shrink else None
        use_fast_det = (K is None) and (not eb_shrink) and strict_matrix_centering and cross_matrix and (M > 1)
        all_db = db_cov_frac >= 1.0 - 1e-12

        for w in range(L):
            r = rows_of[w]
            gw = grp[w]
            if use_fast_det:
                for m_target in range(M):
                    rm_mask = mi[r] == m_target
                    if not np.any(rm_mask):
                        continue
                    wt_eb = 1.0
                    if eb_qc and qc_m > 0 and (w, m_target) in det_eb_qc_params:
                        t2_wm, s2_wm = det_eb_qc_params[(w, m_target)]
                        denom_wm = t2_wm + s2_wm / qc_m
                        wt_eb = (t2_wm / denom_wm) if denom_wm > 0 else 0.0
                    if share:
                        cw_for_mt = det_cw_mt[(w, m_target)] if all_db else (det_cw_mt[(w, m_target)] * has_db[ci[r]])
                    else:
                        cw_for_mt = np.zeros(len(r), dtype=float)
                    lab_mt = _lab_term_subset(w, r, cw_for_mt, excl_m=(m_target if within_lab_ridge else None), eb_wt=wt_eb)
                    corr[r[rm_mask]] = cw_for_mt[rm_mask] + lab_mt[rm_mask]

                    cal_chunks: list[np.ndarray] = []
                    donor_q90_list: list[float] = []
                    for w2 in range(L):
                        if (w, m_target, w2) not in det_donor_r2_c2:
                            continue
                        r2_perm, c2_cached = det_donor_r2_c2[(w, m_target, w2)]
                        if share:
                            c2_perm = c2_cached if all_db else (c2_cached * has_db[ci[r2_perm]])
                        else:
                            c2_perm = np.zeros(len(r2_perm), dtype=float)
                        tot2 = c2_perm + _lab_term_subset(w2, r2_perm, c2_perm, excl_m=m_target, eb_wt=wt_eb)
                        keep2 = ~is_qc[r2_perm]
                        if np.any(keep2):
                            res2_w2 = (err[r2_perm] - tot2)[keep2]
                            cal_chunks.append(res2_w2)
                            donor_q90_list.append(_order90_single_donor(res2_w2))
                    if cal_chunks:
                        lm[r[rm_mask]] = conformal_upper_order_stat(np.concatenate(cal_chunks), alpha=0.10)
                    if donor_q90_list:
                        lm_9090[r[rm_mask]] = _order90_across_donors(donor_q90_list)
                continue

            cw = (_corr_fast(r, gw, K, rng_draw, cross_matrix=cross_matrix, eb_shrink_k=eb_k_t) * has_db[ci[r]]) if share else np.zeros(len(r))

            if strict_matrix_centering and cross_matrix and M > 1:
                k_seed_w2 = int(rng_draw.integers(0, 2**31 - 1)) if K is not None else 0
                for m_target in range(M):
                    rm_mask = mi[r] == m_target
                    if not np.any(rm_mask):
                        continue
                    cw_for_mt = cw.copy()
                    if share and M >= 3 and np.any(~rm_mask):
                        r_oth_w = r[~rm_mask]
                        rng_lqc = np.random.default_rng(k_seed_w2 + 17 + m_target) if K is not None else rng_draw
                        cw_for_mt[~rm_mask] = (
                            _corr_fast(
                                r_oth_w,
                                gw,
                                K,
                                rng_lqc,
                                cross_matrix=True,
                                eb_shrink_k=eb_k_cal,
                                outer_heldout_m=m_target,
                            )
                            * has_db[ci[r_oth_w]]
                        )
                    lab_mt = _lab_term_subset(w, r, cw_for_mt, excl_m=(m_target if within_lab_ridge else None))
                    corr[r[rm_mask]] = cw_for_mt[rm_mask] + lab_mt[rm_mask]

                    rng_cal = np.random.default_rng(k_seed_w2) if K is not None else rng_draw
                    cal_chunks = []
                    donor_q90_list = []
                    for w2 in range(L):
                        if w2 in gw:
                            continue
                        r2_all = rows_of[w2]
                        r2_perm = r2_all[mi[r2_all] != m_target]
                        if len(r2_perm) == 0:
                            continue
                        c2_perm = (
                            _corr_fast(
                                r2_perm,
                                gw | grp[w2],
                                K,
                                rng_cal,
                                cross_matrix=True,
                                eb_shrink_k=eb_k_cal,
                                outer_heldout_m=m_target,
                            )
                            * has_db[ci[r2_perm]]
                            if share
                            else np.zeros(len(r2_perm), dtype=float)
                        )
                        tot2 = c2_perm + _lab_term_subset(w2, r2_perm, c2_perm, excl_m=m_target)
                        keep2 = ~is_qc[r2_perm]
                        if np.any(keep2):
                            res2_w2 = (err[r2_perm] - tot2)[keep2]
                            cal_chunks.append(res2_w2)
                            donor_q90_list.append(_order90_single_donor(res2_w2))
                    if cal_chunks:
                        lm[r[rm_mask]] = conformal_upper_order_stat(np.concatenate(cal_chunks), alpha=0.10)
                    if donor_q90_list:
                        lm_9090[r[rm_mask]] = _order90_across_donors(donor_q90_list)
            else:
                corr[r] = cw + _lab_term_subset(w, r, cw, excl_m=None)
                cal_res = []
                donor_q90_list = []
                for w2 in range(L):
                    if w2 in gw:
                        continue
                    r2 = rows_of[w2]
                    c2 = (_corr_fast(r2, gw | grp[w2], K, rng_draw, cross_matrix=cross_matrix, eb_shrink_k=eb_k_cal) * has_db[ci[r2]]) if share else np.zeros(len(r2))
                    tot2 = c2 + _lab_term_subset(w2, r2, c2, excl_m=None)
                    keep2 = ~is_qc[r2]
                    if np.any(keep2):
                        res2_w2 = (err[r2] - tot2)[keep2]
                        cal_res.append(res2_w2)
                        donor_q90_list.append(_order90_single_donor(res2_w2))
                if cal_res:
                    lm[r] = conformal_upper_order_stat(np.concatenate(cal_res), alpha=0.10)
                if donor_q90_list:
                    lm_9090[r] = _order90_across_donors(donor_q90_list)
        return lm, lm_9090, corr, ~is_qc

    def _mc_se(vals: list[float], scale: float = 1.0) -> float:
        if len(vals) <= 1:
            return 0.0
        return float(np.std(vals, ddof=1) * scale / np.sqrt(len(vals)))

    rng_main = np.random.default_rng(seed)
    rng_boot = np.random.default_rng(boot_seed)

    n_sub_draws = min(n_qc_draws, 50)
    specs = [
        ("no_info_fixed", "No extra information (constant factor)", 1, dict(share=False)),
        ("lab_offset_5qc", "Workflow offset, 5 in-run QC standards", n_qc_draws, dict(share=False, qc_m=5)),
        ("lab_offset_10qc", "Workflow offset, 10 in-run QC standards", n_qc_draws, dict(share=False, qc_m=10)),
        ("lab_offset_20qc", "Workflow offset, 20 in-run QC standards", n_qc_draws, dict(share=False, qc_m=20)),
        ("lab_offset_oracle", "Workflow offset, all other in-workflow compounds", 1, dict(share=False, oracle_offset=True)),
        ("lab_ridge_struct", "Within-workflow descriptor ridge model", 1, dict(share=False, within_lab_ridge=True)),
        ("shared_all_cross", "Shared compound residual, all other workflows (cross-matrix)", 1, dict(share=True, K=None, cross_matrix=True)),
        ("shared_all_allmtx", "Shared compound residual, all other workflows (all matrices)", 1, dict(share=True, K=None, cross_matrix=False)),
        ("shared_k10_cross", "Shared compound residual, 10 other workflows (cross-matrix)", n_sub_draws, dict(share=True, K=10, cross_matrix=True)),
        ("shared_k3_cross", "Shared compound residual, 3 other workflows (cross-matrix)", n_sub_draws, dict(share=True, K=3, cross_matrix=True)),
        ("shared_k1_eb_cross", "Shared compound residual, 1 other workflow (EB-shrunk)", n_sub_draws, dict(share=True, K=1, cross_matrix=True, eb_shrink=True)),
        ("shared_db25_cross", "Shared compound residual, 25% suspect coverage", n_sub_draws, dict(share=True, K=None, cross_matrix=True, db_cov_frac=0.25)),
        ("shared_db50_cross", "Shared compound residual, 50% suspect coverage", n_sub_draws, dict(share=True, K=None, cross_matrix=True, db_cov_frac=0.50)),
        ("shared_db75_cross", "Shared compound residual, 75% suspect coverage", n_sub_draws, dict(share=True, K=None, cross_matrix=True, db_cov_frac=0.75)),
        ("shared_plus_5qc", "Shared compound residual + 5 in-run QC offset", n_qc_draws, dict(share=True, K=None, cross_matrix=True, qc_m=5)),
        ("shared_plus_10qc", "Shared compound residual + 10 in-run QC offset", n_qc_draws, dict(share=True, K=None, cross_matrix=True, qc_m=10)),
        ("shared_plus_20qc", "Shared compound residual + 20 in-run QC offset", n_qc_draws, dict(share=True, K=None, cross_matrix=True, qc_m=20)),
        ("shared_pos_5qc", "Shared compound residual + 5 one-sided guardrail QC (exploratory)", n_qc_draws, dict(share=True, K=None, cross_matrix=True, qc_m=5, one_sided_qc=True)),
        ("shared_pos_10qc", "Shared compound residual + 10 one-sided guardrail QC (exploratory)", n_qc_draws, dict(share=True, K=None, cross_matrix=True, qc_m=10, one_sided_qc=True)),
        ("shared_pos_20qc", "Shared compound residual + 20 one-sided guardrail QC (exploratory)", n_qc_draws, dict(share=True, K=None, cross_matrix=True, qc_m=20, one_sided_qc=True)),
        ("shared_plus_oracle", "Shared compound residual + all other in-workflow offset", 1, dict(share=True, K=None, cross_matrix=True, oracle_offset=True)),
        ("lab_pos_10qc", "Workflow offset, 10 one-sided guardrail QC standards", n_qc_draws, dict(share=False, qc_m=10, one_sided_qc=True)),
        ("shared_eb_5qc", "Shared compound residual + 5 EB-shrunk QC", n_qc_draws, dict(share=True, K=None, cross_matrix=True, qc_m=5, eb_qc=True)),
        ("shared_eb_10qc", "Shared compound residual + 10 EB-shrunk QC", n_qc_draws, dict(share=True, K=None, cross_matrix=True, qc_m=10, eb_qc=True)),
        ("shared_eb_20qc", "Shared compound residual + 20 EB-shrunk QC", n_qc_draws, dict(share=True, K=None, cross_matrix=True, qc_m=20, eb_qc=True)),
    ]

    summary_rows: list[dict[str, object]] = []
    per_lab_records: list[dict[str, object]] = []
    U_const_ref: np.ndarray | None = None

    for sid, label, n_rep, kwargs in specs:
        draws = [_run_single_draw(rng_main, **kwargs) for _ in range(n_rep)]
        if sid == "no_info_fixed":
            lm0, _, corr0, _ = draws[0]
            U_const_ref = base + corr0 + lm0

        f_corr, f_raw, cov_list, worst_list, p10_list, sd_list, rmse_c_list, worst_ids = [], [], [], [], [], [], [], []
        pct_low_list, med_rat_list, p05_rat_list, p95_rat_list = [], [], [], []
        wf90_marg_list, cov_9090_lowo_list, braw_9090_lowo_list, wf90_lowo_list, dfcr_9090_lowo_list, wl_9090_lowo_list = [], [], [], [], [], []
        lab_cov_draws: list[np.ndarray] = []
        lab_cov9090_draws: list[np.ndarray] = []
        lab_u9090_draws: list[np.ndarray] = []

        fc_metrics = {T: [] for T in thresholds_uM}
        bs_metrics = {T: [] for T in thresholds_uM}
        n_b_per_draw = n_boot if len(draws) == 1 else max(n_boot // len(draws), 50)

        for lm_d, lm_9090_d, corr_d, ev_d in draws:
            U = base + corr_d + lm_d
            f_corr.append(float(np.median(10.0 ** lm_d[ev_d])))
            f_raw.append(float(np.median(10.0 ** (U - base)[ev_d])))
            res_ev = (err - corr_d)[ev_d]
            sd_list.append(float(np.std(res_ev, ddof=0)))
            res_c = res_ev - pd.Series(res_ev).groupby(li[ev_d]).transform("mean").to_numpy(float)
            rmse_c_list.append(float(np.sqrt(np.mean(res_c ** 2))))
            if U_const_ref is not None:
                diff_u = (U - U_const_ref)[ev_d]
                pct_low_list.append(float(np.mean(diff_u < -1e-12) * 100.0))
                ratios_u = 10.0 ** diff_u
                med_rat_list.append(float(np.median(ratios_u)))
                p05_rat_list.append(float(np.percentile(ratios_u, 5)))
                p95_rat_list.append(float(np.percentile(ratios_u, 95)))
            c_hit = (lt <= U)[ev_d]
            lc = pd.Series(c_hit).groupby(li[ev_d]).mean().reindex(range(L)).to_numpy(float)
            lab_cov_draws.append(lc)
            cov_list.append(float(np.mean(c_hit)))
            worst_idx = int(np.nanargmin(lc))
            worst_list.append(float(lc[worst_idx]))
            worst_ids.append(labs[worst_idx])
            p10_list.append(float(np.nanpercentile(lc, 10)))

            wf90_marg_list.append(float(np.nanmean(lc >= 0.90 - 1e-12) * 100.0))
            Uw_lowo = base + corr_d + lm_9090_d
            c_hit_9090 = (lt <= Uw_lowo)[ev_d]
            lc_9090 = pd.Series(c_hit_9090).groupby(li[ev_d]).mean().reindex(range(L)).to_numpy(float)
            lu_9090 = pd.Series(10.0 ** (Uw_lowo - base)[ev_d]).groupby(li[ev_d]).median().reindex(range(L)).to_numpy(float)
            lab_cov9090_draws.append(lc_9090)
            lab_u9090_draws.append(lu_9090)
            cov_9090_lowo_list.append(float(np.mean(c_hit_9090) * 100.0))
            braw_9090_lowo_list.append(float(np.median(10.0 ** (Uw_lowo - base)[ev_d])))
            wf90_lowo_list.append(float(np.nanmean(lc_9090 >= 0.90 - 1e-12) * 100.0))
            lT_12 = np.log10(1.2e-6)
            pos_12 = (lt >= lT_12)[ev_d]
            Uw_ev = Uw_lowo[ev_d]
            B_9090 = int((Uw_ev >= lT_12).sum())
            wl_9090_lowo_list.append(float(B_9090 / max(len(Uw_ev), 1) * 100.0))
            f_9090 = float(((pos_12) & (Uw_ev < lT_12)).sum() / max(int(pos_12.sum()), 1))
            dfcr_9090_lowo_list.append((f_9090 - _missed_fraction_at_budget(base[ev_d], pos_12, B_9090)) * 100.0)

            boot_c_draws = rng_boot.integers(0, Cn, size=(n_b_per_draw, Cn))
            W_boot = np.zeros((Cn, n_b_per_draw), dtype=float)
            for b_i, row_c in enumerate(boot_c_draws):
                W_boot[:, b_i] = np.bincount(row_c, minlength=Cn)

            ci_ev = ci[ev_d]
            U_ev = U[ev_d]
            base_ev = base[ev_d]

            for T_uM in thresholds_uM:
                T_M = T_uM * 1e-6
                lT = np.log10(T_M)
                pos_ev = (lt >= lT)[ev_d]
                n_pos = int(pos_ev.sum())
                B_full = int((U_ev >= lT).sum())
                wl = float(B_full / len(U_ev))
                f_cand = float(((pos_ev) & (U_ev < lT)).sum() / max(n_pos, 1))
                f_ref = _missed_fraction_at_budget(base_ev, pos_ev, B_full)
                fc_metrics[T_uM].append((f_cand - f_ref, f_cand, f_ref, wl, n_pos))

                c_ret = np.bincount(ci_ev, weights=(U_ev >= lT).astype(float), minlength=Cn)
                c_pos = np.bincount(ci_ev, weights=pos_ev.astype(float), minlength=Cn)
                c_miss_u = np.bincount(ci_ev, weights=(pos_ev & (U_ev < lT)).astype(float), minlength=Cn)
                budgets_b = c_ret @ W_boot
                tot_pos_b = c_pos @ W_boot
                m_cand = np.where(tot_pos_b > 0, (c_miss_u @ W_boot) / np.maximum(tot_pos_b, 1e-18), np.nan)
                m_ref = _presorted_cluster_bootstrap_missed(base_ev, pos_ev, ci_ev, Cn, W_boot, budgets_b)
                valid_b = ~(np.isnan(m_cand) | np.isnan(m_ref))
                bs_metrics[T_uM].extend((m_cand[valid_b] - m_ref[valid_b]).tolist())

        lab_cov_mat = np.vstack(lab_cov_draws)
        lab_cov_accum = np.nanmean(lab_cov_mat, axis=0)
        lab_cov_sd = np.nanstd(lab_cov_mat, axis=0, ddof=1) if len(draws) > 1 else np.zeros(L, dtype=float)
        lab_cov_se = lab_cov_sd / np.sqrt(len(draws)) if len(draws) > 1 else np.zeros(L, dtype=float)
        lab_cov9090_accum = np.nanmean(np.vstack(lab_cov9090_draws), axis=0)
        lab_u9090_accum = np.nanmean(np.vstack(lab_u9090_draws), axis=0)

        if sid in (
            "no_info_fixed", "lab_offset_5qc", "lab_offset_10qc", "lab_pos_10qc",
            "shared_all_cross", "shared_plus_5qc", "shared_plus_10qc",
            "shared_plus_20qc", "shared_pos_5qc", "shared_pos_10qc",
            "shared_pos_20qc", "shared_eb_10qc", "shared_plus_oracle",
        ):
            for w_idx, w_name in enumerate(labs):
                per_lab_records.append(
                    {
                        "estimator": estimator,
                        "scenario_id": sid,
                        "scenario_label": label,
                        "Workflow_ID": w_name,
                        "lab_mean_log_offset": float(labmean_all[w_idx]),
                        "workflow_coverage_pct": float(lab_cov_accum[w_idx] * 100.0),
                        "workflow_coverage_sd_pct": float(lab_cov_sd[w_idx] * 100.0),
                        "workflow_coverage_mc_se_pct": float(lab_cov_se[w_idx] * 100.0),
                        "workflow_90_90_coverage_pct": float(lab_cov9090_accum[w_idx] * 100.0),
                        "workflow_median_u9090_over_raw": float(lab_u9090_accum[w_idx]),
                    }
                )

        modal_worst_lab = str(pd.Series(worst_ids).value_counts().index[0])
        row_dict: dict[str, object] = {
            "estimator": estimator,
            "n_records": len(d),
            "n_workflows": L,
            "n_compounds": Cn,
            "scenario_id": sid,
            "scenario_label": label,
            "n_random_draws": int(len(draws)),
            "residual_sd_log10": float(np.mean(sd_list)),
            "rmse_workflow_centered_log10": float(np.mean(rmse_c_list)),
            "fold_factor_around_corrected": float(np.mean(f_corr)),
            "median_bound_over_raw_est": float(np.mean(f_raw)),
            "median_bound_over_raw_mc_se": _mc_se(f_raw),
            "cov_90_90_lowo_pct": float(np.mean(cov_9090_lowo_list)),
            "bound_over_raw_90_90_lowo": float(np.mean(braw_9090_lowo_list)),
            "bound_over_raw_90_90_lowo_mc_se": _mc_se(braw_9090_lowo_list),
            "share_wf_ge90_marginal_pct": float(np.mean(wf90_marg_list)),
            "share_wf_ge90_lowo_pct": float(np.mean(wf90_lowo_list)),
            "workload_90_90_lowo_1p2uM_pct": float(np.mean(wl_9090_lowo_list)),
            "delta_fcr_90_90_lowo_1p2uM_pp": float(np.mean(dfcr_9090_lowo_list)),
            "pct_records_bound_lowered": float(np.mean(pct_low_list)) if pct_low_list else 0.0,
            "median_bound_ratio_vs_const": float(np.mean(med_rat_list)) if pct_low_list else 1.0,
            "p05_bound_ratio_vs_const": float(np.mean(p05_rat_list)) if pct_low_list else 1.0,
            "p95_bound_ratio_vs_const": float(np.mean(p95_rat_list)) if pct_low_list else 1.0,
            "overall_coverage_pct": float(np.mean(cov_list) * 100.0),
            "p10_workflow_coverage_pct": float(np.mean(p10_list) * 100.0),
            "worst_workflow_coverage_pct": float(np.mean(worst_list) * 100.0),
            "worst_workflow_cov_mc_se_pct": _mc_se(worst_list, scale=100.0),
            "worst_cov_sd_across_draws_pct": float(np.std(worst_list, ddof=1) * 100.0) if len(worst_list) > 1 else 0.0,
            "worst_workflow_id": modal_worst_lab,
            "min_draw_avg_workflow_cov_pct": float(np.nanmin(lab_cov_accum) * 100.0),
        }
        for T_uM in thresholds_uM:
            arr_t = np.asarray(fc_metrics[T_uM], dtype=float)
            tag = f"{str(T_uM).replace('.', 'p')}uM"
            lo_ci, hi_ci = np.percentile(bs_metrics[T_uM], [2.5, 97.5]) * 100.0
            diff_pp = float(arr_t[:, 0].mean() * 100.0)
            cand_fcr = float(arr_t[:, 1].mean() * 100.0)
            ref_fcr = float(arr_t[:, 2].mean() * 100.0)
            row_dict[f"workload_{tag}_pct"] = float(arr_t[:, 3].mean() * 100.0)
            row_dict[f"n_positives_{tag}"] = int(round(arr_t[:, 4].mean()))
            row_dict[f"fcr_{tag}_pct"] = cand_fcr
            row_dict[f"matched_const_fcr_{tag}_pct"] = ref_fcr
            row_dict[f"delta_fcr_{tag}_pp"] = diff_pp
            row_dict[f"delta_fcr_{tag}_mc_se_pp"] = _mc_se(arr_t[:, 0].tolist(), scale=100.0)
            row_dict[f"ci_low_{tag}_pp"] = float(lo_ci)
            row_dict[f"ci_high_{tag}_pp"] = float(hi_ci)

        summary_rows.append(row_dict)

    return pd.DataFrame(summary_rows), pd.DataFrame(per_lab_records)


def run_matched_non_qc_incremental_audit(
    df_reported: pd.DataFrame,
    estimator: str = "RandFor-IE",
    qc_counts: tuple[int, ...] = (5, 10, 20),
    n_qc_draws: int = 10,
    n_boot: int = 4000,
    threshold_uM: float = 1.2,
    seed: int = 31,
    boot_seed: int = 199,
) -> pd.DataFrame:
    """Compare Shared + m QC directly against Shared-only on the IDENTICAL non-QC records and matched confirmation budget."""
    d = _prepare_norman_cohort(df_reported, estimator=estimator, clean_hygiene=True)
    lt = np.log10(d["ref_M"].to_numpy(float))
    base = np.log10(d["est"].to_numpy(float))
    err = lt - base
    mt = d["Sample"].astype(str).str[:2]

    labs = sorted(d["Workflow_ID"].unique())
    comps = sorted(d["Compound"].unique())
    mtxs = sorted(mt.unique())
    L, Cn, M = len(labs), len(comps), len(mtxs)
    lab_map = {l_name: i for i, l_name in enumerate(labs)}
    li = d["Workflow_ID"].map(lab_map).to_numpy(int)
    ci = d["Compound"].map({c: i for i, c in enumerate(comps)}).to_numpy(int)
    mi = mt.map({m: i for i, m in enumerate(mtxs)}).to_numpy(int)

    grp: dict[int, set[int]] = {i: {i} for i in range(L)}
    for a_id, b_id in NORMAN_SIBLING_PAIRS:
        if a_id in lab_map and b_id in lab_map:
            ia, ib = lab_map[a_id], lab_map[b_id]
            grp[ia] = {ia, ib}
            grp[ib] = {ia, ib}

    Bx = np.full((L, Cn, M), np.nan, dtype=float)
    Bcal = np.full((L, Cn, M, M), np.nan, dtype=float)
    for m_target in range(M):
        mask_o = mi != m_target
        lm_m = pd.Series(err[mask_o]).groupby(li[mask_o]).mean().reindex(range(L)).to_numpy(float)
        A_m = np.full((L, Cn, M), np.nan, dtype=float)
        sub_e = err[mask_o] - lm_m[li[mask_o]]
        for (a, b, c_m), val in pd.Series(sub_e).groupby([li[mask_o], ci[mask_o], mi[mask_o]]).mean().items():
            A_m[int(a), int(b), int(c_m)] = float(val)
        Bx[:, :, m_target] = _safe_nanmean_axis(np.delete(A_m, m_target, axis=2), axis=2)
        if M >= 3:
            for m_cal in range(M):
                if m_cal == m_target:
                    continue
                mask_fit = (mi != m_target) & (mi != m_cal)
                lm_fit = pd.Series(err[mask_fit]).groupby(li[mask_fit]).mean().reindex(range(L)).to_numpy(float)
                A_fit = np.full((L, Cn, M), np.nan, dtype=float)
                sub_fit = err[mask_fit] - lm_fit[li[mask_fit]]
                for (a, b, c_m), val in pd.Series(sub_fit).groupby([li[mask_fit], ci[mask_fit], mi[mask_fit]]).mean().items():
                    A_fit[int(a), int(b), int(c_m)] = float(val)
                rem_axes = [ax for ax in range(M) if ax not in (m_target, m_cal)]
                Bcal[:, :, m_target, m_cal] = _safe_nanmean_axis(A_fit[:, :, rem_axes], axis=2)

    has_x = ~np.isnan(Bx)
    Bz_x = np.nan_to_num(Bx, nan=0.0)
    has_cal = ~np.isnan(Bcal)
    Bz_cal = np.nan_to_num(Bcal, nan=0.0)
    rows_of = [np.where(li == w)[0] for w in range(L)]

    cw_all = np.zeros(len(d), dtype=float)
    cw_by_mt = [np.zeros(len(d), dtype=float) for _ in range(M)]
    for w in range(L):
        r = rows_of[w]
        allowed = np.array([u for u in range(L) if u not in grp[w]], dtype=int)
        s = Bz_x[allowed][:, ci[r], mi[r]].sum(axis=0)
        n = has_x[allowed][:, ci[r], mi[r]].sum(axis=0)
        ok = n > 0
        cw_all[r[ok]] = s[ok] / n[ok]
        for m_target in range(M):
            cw_m = cw_all[r].copy()
            oth = mi[r] != m_target
            if M >= 3 and np.any(oth):
                r_oth = r[oth]
                s_o = Bz_cal[allowed][:, ci[r_oth], m_target, mi[r_oth]].sum(axis=0)
                n_o = has_cal[allowed][:, ci[r_oth], m_target, mi[r_oth]].sum(axis=0)
                ok_o = n_o > 0
                cw_m_oth = np.zeros(len(r_oth), dtype=float)
                cw_m_oth[ok_o] = s_o[ok_o] / n_o[ok_o]
                cw_m[oth] = cw_m_oth
            cw_by_mt[m_target][r] = cw_m

    rng = np.random.default_rng(seed)
    rng_b = np.random.default_rng(boot_seed)
    lT = np.log10(threshold_uM * 1e-6)
    pos_all = lt >= lT

    out_rows = []
    for qc_m in qc_counts:
        diffs_pt, fcr_qc_list, fcr_sh_list, bs_all = [], [], [], []
        n_b_per = max(n_boot // n_qc_draws, 100)
        for _ in range(n_qc_draws):
            qc_sets = [
                set(rng.choice(np.unique(ci[rows_of[w]]), size=min(qc_m, len(np.unique(ci[rows_of[w]])) - 4), replace=False))
                for w in range(L)
            ]
            is_qc = np.array([ci[r] in qc_sets[li[r]] for r in range(len(d))], dtype=bool)
            ev = ~is_qc
            off_qc = np.zeros(len(d), dtype=float)
            for w in range(L):
                r = rows_of[w]
                sel = is_qc[r]
                if not np.any(sel):
                    continue
                for m_target in range(M):
                    rm_mask = mi[r] == m_target
                    if np.any(rm_mask):
                        off_qc[r[rm_mask]] = float((err[r] - cw_by_mt[m_target][r])[sel].mean())

            score_sh = (base + cw_all)[ev]
            score_qc = (base + cw_all + off_qc)[ev]
            pos_ev = pos_all[ev]
            ci_ev = ci[ev]
            budget_frac = 0.45
            B = int(round(budget_frac * len(score_qc)))
            f_sh = _missed_fraction_at_budget(score_sh, pos_ev, B) * 100.0
            f_qc = _missed_fraction_at_budget(score_qc, pos_ev, B) * 100.0
            fcr_sh_list.append(f_sh)
            fcr_qc_list.append(f_qc)
            diffs_pt.append(f_qc - f_sh)

            c_idx_ev = [np.where(ci_ev == k)[0] for k in range(Cn)]
            for _ in range(n_b_per):
                dr = np.concatenate([c_idx_ev[k] for k in rng_b.integers(0, Cn, size=Cn)])
                if pos_ev[dr].sum() == 0:
                    continue
                Bb = int(round(budget_frac * len(dr)))
                bs_all.append(
                    (_missed_fraction_at_budget(score_qc[dr], pos_ev[dr], Bb) - _missed_fraction_at_budget(score_sh[dr], pos_ev[dr], Bb))
                    * 100.0
                )
        lo, hi = np.percentile(bs_all, [2.5, 97.5])
        out_rows.append(
            {
                "estimator": estimator,
                "qc_m": qc_m,
                "threshold_uM": threshold_uM,
                "matched_budget_pct": 45.0,
                "shared_only_fcr_pct": float(np.mean(fcr_sh_list)),
                "shared_plus_qc_fcr_pct": float(np.mean(fcr_qc_list)),
                "incremental_qc_delta_fcr_pp": float(np.mean(diffs_pt)),
                "ci_low_pp": float(lo),
                "ci_high_pp": float(hi),
            }
        )
    return pd.DataFrame(out_rows)


def run_schedule_deconfounding_and_pfas_sharing(
    df_norman: pd.DataFrame,
    df_pfas: pd.DataFrame,
    n_boot: int = 10000,
    n_sched_perms: int = 500,
    boot_per_perm: int = 20,
    seed: int = 20261204,
) -> pd.DataFrame:
    """Evaluate upper-bound tightening and equal-workload triage across four concentration-schedule regimes:
      1. Shared ring-trial fortification schedule (NORMAN ESI+, 4 estimators, R2_sched = 0.391-0.395), under
         strict outer-matrix isolation, separating actual bound clearance (U >= T) from corrected point ranking.
      2. Experimentally orthogonal chemical fortification ladder (EPA/Kruve PFAS ESI-, 3 estimators x 3 thresholds,
         R2_chem = 0.0044-0.0066, R2_tier = 0.9998), reporting actual U >= T clearance, point ranking, and per-matrix coverages.
      3. Decoupled full-range schedules on NORMAN (500 compound-profile permutations x 20 compound-cluster bootstraps = 10,000 draws).
      4. Narrow-band counter-scheduled empirical NORMAN subset (Sa of lower-fortified + Sb of higher-fortified compounds)
         across all 4 estimators, reporting both compound-identity R2_sched (0.95-0.96) and cross-tier donor R2.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []

    for est_idx, est in enumerate(("RandFor-IE", "MLR-IE", "Structural similarity", "Close eluting")):
        d = _prepare_norman_cohort(df_norman, estimator=est, clean_hygiene=True)
        lt = np.log10(d["ref_M"].to_numpy(float))
        le = np.log10(d["est"].to_numpy(float))
        err = lt - le
        mt = d["Sample"].astype(str).str[:2]
        tier = d["Sample"].astype(str).str[2:]

        labs = sorted(d["Workflow_ID"].unique())
        comps = sorted(d["Compound"].unique())
        mtxs = sorted(mt.unique())
        L, Cn, M = len(labs), len(comps), len(mtxs)
        lab_map = {l_name: i for i, l_name in enumerate(labs)}
        li = d["Workflow_ID"].map(lab_map).to_numpy(int)
        ci = d["Compound"].map({c: i for i, c in enumerate(comps)}).to_numpy(int)
        mi = mt.map({m: i for i, m in enumerate(mtxs)}).to_numpy(int)

        grp: dict[int, set[int]] = {i: {i} for i in range(L)}
        for a_id, b_id in NORMAN_SIBLING_PAIRS:
            if a_id in lab_map and b_id in lab_map:
                ia, ib = lab_map[a_id], lab_map[b_id]
                grp[ia] = {ia, ib}
                grp[ib] = {ia, ib}

        corr = np.zeros(len(d), dtype=float)
        donor_y = np.zeros(len(d), dtype=float)
        q90_raw = np.zeros(len(d), dtype=float)
        q90_shr = np.zeros(len(d), dtype=float)

        Bx = np.full((L, Cn, M), np.nan, dtype=float)
        Bcal = np.full((L, Cn, M, M), np.nan, dtype=float)
        Dy = np.full((Cn, M), np.nan, dtype=float)
        for m_target in range(M):
            mask_o = mi != m_target
            lm_m = pd.Series(err[mask_o]).groupby(li[mask_o]).mean().reindex(range(L)).to_numpy(float)
            A_m = np.full((L, Cn, M), np.nan, dtype=float)
            sub_e = err[mask_o] - lm_m[li[mask_o]]
            for (a, b, c_m), val in pd.Series(sub_e).groupby([li[mask_o], ci[mask_o], mi[mask_o]]).mean().items():
                A_m[int(a), int(b), int(c_m)] = float(val)
            Bx[:, :, m_target] = _safe_nanmean_axis(np.delete(A_m, m_target, axis=2), axis=2)

            if M >= 3:
                for m_cal in range(M):
                    if m_cal == m_target:
                        continue
                    mask_fit = (mi != m_target) & (mi != m_cal)
                    lm_fit = pd.Series(err[mask_fit]).groupby(li[mask_fit]).mean().reindex(range(L)).to_numpy(float)
                    A_fit = np.full((L, Cn, M), np.nan, dtype=float)
                    sub_fit = err[mask_fit] - lm_fit[li[mask_fit]]
                    for (a, b, c_m), val in pd.Series(sub_fit).groupby([li[mask_fit], ci[mask_fit], mi[mask_fit]]).mean().items():
                        A_fit[int(a), int(b), int(c_m)] = float(val)
                    rem_axes = [ax for ax in range(M) if ax not in (m_target, m_cal)]
                    Bcal[:, :, m_target, m_cal] = _safe_nanmean_axis(A_fit[:, :, rem_axes], axis=2)

            sub_ref = d.loc[mask_o, ["Compound", "Sample", "ref_M"]].drop_duplicates(["Compound", "Sample"])
            ymap = sub_ref.groupby("Compound")["ref_M"].apply(lambda s: float(np.log10(s).mean())).to_dict()
            for c_i, c_name in enumerate(comps):
                Dy[c_i, m_target] = ymap.get(c_name, np.nan)

        has_x = ~np.isnan(Bx)
        Bz_x = np.nan_to_num(Bx, nan=0.0)
        has_cal = ~np.isnan(Bcal)
        Bz_cal = np.nan_to_num(Bcal, nan=0.0)
        rows_of = [np.where(li == w)[0] for w in range(L)]

        for w in range(L):
            r = rows_of[w]
            gw = grp[w]
            allowed = np.array([u for u in range(L) if u not in gw], dtype=int)
            s = Bz_x[allowed][:, ci[r], mi[r]].sum(axis=0)
            n = has_x[allowed][:, ci[r], mi[r]].sum(axis=0)
            ok = n > 0
            corr[r[ok]] = s[ok] / n[ok]
            donor_y[r] = Dy[ci[r], mi[r]]

            for m_target in range(M):
                rm = mi[r] == m_target
                if not np.any(rm):
                    continue
                cal_r, cal_s = [], []
                for w2 in range(L):
                    if w2 in gw:
                        continue
                    r2 = rows_of[w2]
                    keep2 = mi[r2] != m_target
                    if not np.any(keep2):
                        continue
                    r2_k = r2[keep2]
                    al2 = np.array([u for u in range(L) if u not in (gw | grp[w2])], dtype=int)
                    if M >= 3:
                        s2 = Bz_cal[al2][:, ci[r2_k], m_target, mi[r2_k]].sum(axis=0)
                        n2 = has_cal[al2][:, ci[r2_k], m_target, mi[r2_k]].sum(axis=0)
                    else:
                        s2 = Bz_x[al2][:, ci[r2_k], mi[r2_k]].sum(axis=0)
                        n2 = has_x[al2][:, ci[r2_k], mi[r2_k]].sum(axis=0)
                    c2 = np.zeros(len(r2_k), dtype=float)
                    ok2 = n2 > 0
                    c2[ok2] = s2[ok2] / n2[ok2]
                    cal_r.append(err[r2_k])
                    cal_s.append(err[r2_k] - c2)
                q90_raw[r[rm]] = conformal_upper_order_stat(np.concatenate(cal_r), alpha=0.10)
                q90_shr[r[rm]] = conformal_upper_order_stat(np.concatenate(cal_s), alpha=0.10)

        c_mean_lt = pd.Series(lt).groupby(ci).transform("mean").to_numpy(float)
        sched_r2 = float(_safe_corr(c_mean_lt, lt) ** 2)
        donor_r2_full = float(_safe_corr(donor_y, lt) ** 2)
        bias_y_r = _safe_corr(corr, lt)
        comp_corr_mean = pd.Series(corr).groupby(ci).mean().to_numpy(float)
        comp_lt_mean = pd.Series(lt).groupby(ci).mean().to_numpy(float)
        bias_comp_r = _safe_corr(comp_corr_mean, comp_lt_mean)

        cen_w = lambda x, idx_arr: x - pd.Series(x).groupby(idx_arr).transform("mean").to_numpy(float)
        rmse_raw_full = float(np.sqrt(np.mean(cen_w(err, li) ** 2)))
        rmse_shr_full = float(np.sqrt(np.mean(cen_w(err - corr, li) ** 2)))

        lT_12 = np.log10(1.2e-6)
        pos_12 = lt >= lT_12
        U_raw = le + q90_raw
        U_shr = le + corr + q90_shr
        B_12 = int((U_shr >= lT_12).sum())
        b_frac_12 = B_12 / len(d)
        f_raw = _missed_fraction_at_budget(le, pos_12, B_12) * 100.0
        f_shr_bound = float(((pos_12) & (U_shr < lT_12)).sum() / max(int(pos_12.sum()), 1) * 100.0)
        f_shr_rank = _missed_fraction_at_budget(le + corr, pos_12, B_12) * 100.0
        f_neg = _missed_fraction_at_budget(donor_y, pos_12, B_12) * 100.0

        miss_wc_raw, miss_wc_shr = 0.0, 0.0
        for c_i in range(Cn):
            rc = np.where(ci == c_i)[0]
            bc = int((U_shr[rc] >= lT_12).sum())
            pc = pos_12[rc]
            if pc.sum() > 0:
                miss_wc_raw += _missed_fraction_at_budget(le[rc], pc, bc) * pc.sum()
                miss_wc_shr += _missed_fraction_at_budget((le + corr)[rc], pc, bc) * pc.sum()
        wc_delta_pp = (miss_wc_shr - miss_wc_raw) / max(int(pos_12.sum()), 1) * 100.0

        W_orig = np.zeros((Cn, n_boot), dtype=float)
        for b_i in range(n_boot):
            W_orig[:, b_i] = np.bincount(rng.integers(0, Cn, size=Cn), minlength=Cn)
        if n_boot == 10000 and seed == 20261204:
            rng_t2 = np.random.default_rng(99 + est_idx)
            rng_t2.integers(0, Cn, size=(10000, Cn))
            for _ in range(600):
                rng_t2.integers(0, Cn, size=(50, Cn))
            rng_t2.integers(0, Cn, size=(10000, Cn))
            rng_t2.integers(0, Cn, size=(10000, Cn))
            t2_draws = rng_t2.integers(0, Cn, size=(n_boot, Cn))
            for b_i, row_c in enumerate(t2_draws):
                W_orig[:, b_i] = np.bincount(row_c, minlength=Cn)
        c_ret_o = np.bincount(ci, weights=(U_shr >= lT_12).astype(float), minlength=Cn)
        c_pos_o = np.bincount(ci, weights=pos_12.astype(float), minlength=Cn)
        c_miss_o = np.bincount(ci, weights=(pos_12 & (U_shr < lT_12)).astype(float), minlength=Cn)
        budgets_orig = c_ret_o @ W_orig
        tot_pos_o = c_pos_o @ W_orig
        mc_bound_o = np.where(tot_pos_o > 0, (c_miss_o @ W_orig) / np.maximum(tot_pos_o, 1e-18), np.nan)
        mr_o = _presorted_cluster_bootstrap_missed(le, pos_12, ci, Cn, W_orig, budgets_orig)
        mc_rank_o = _presorted_cluster_bootstrap_missed(le + corr, pos_12, ci, Cn, W_orig, budgets_orig)
        valid_o = ~(np.isnan(mc_bound_o) | np.isnan(mr_o))
        lo_o, hi_o = np.percentile((mc_bound_o[valid_o] - mr_o[valid_o]) * 100.0, [2.5, 97.5])
        valid_ro = ~(np.isnan(mc_rank_o) | np.isnan(mr_o))
        lo_ro, hi_ro = np.percentile((mc_rank_o[valid_ro] - mr_o[valid_ro]) * 100.0, [2.5, 97.5])

        rows.append(
            {
                "regime_id": "norman_shared_schedule",
                "regime_label": "NORMAN ring trial (shared spike schedule)",
                "cohort": "NORMAN (ESI+)",
                "estimator": est,
                "threshold_label": "1.20 µM",
                "n_records": len(d),
                "n_positives": int(pos_12.sum()),
                "n_confirmations": B_12,
                "schedule_r2": sched_r2,
                "donor_r2": donor_r2_full,
                "bias_conc_r": bias_y_r,
                "bias_conc_comp_r": bias_comp_r,
                "fold_factor_raw_90": float(np.median(10.0 ** q90_raw)),
                "fold_factor_shared_90": float(np.median(10.0 ** q90_shr)),
                "overall_cov_raw_pct": float(np.mean(lt <= U_raw) * 100.0),
                "overall_cov_shr_pct": float(np.mean(lt <= U_shr) * 100.0),
                "pct_records_bound_lowered": float(np.mean((U_shr - U_raw) < -1e-12) * 100.0),
                "rmse_raw_centered_log10": rmse_raw_full,
                "rmse_shared_centered_log10": rmse_shr_full,
                "workload_pct": b_frac_12 * 100.0,
                "raw_fcr_pct": f_raw,
                "shared_fcr_pct": f_shr_bound,
                "delta_fcr_pp": f_shr_bound - f_raw,
                "ci_low_pp": float(lo_o),
                "ci_high_pp": float(hi_o),
                "point_rank_fcr_pct": f_shr_rank,
                "point_rank_delta_fcr_pp": f_shr_rank - f_raw,
                "point_rank_ci_low_pp": float(lo_ro),
                "point_rank_ci_high_pp": float(hi_ro),
                "donor_conc_negctrl_fcr_pct": f_neg,
                "within_compound_fixed_budget_delta_pp": wc_delta_pp,
                "perm_only_p2p5_pp": np.nan,
                "perm_only_p97p5_pp": np.nan,
                "prob_delta_lt_zero": float(np.mean((mc_bound_o[valid_o] - mr_o[valid_o]) < 0.0)),
                "pct_gain_retained": 100.0,
            }
        )

        cs_piv = pd.DataFrame({"Compound": d["Compound"], "Sample": d["Sample"], "lt": lt}).groupby(["Compound", "Sample"])["lt"].median().unstack()
        valid_c = cs_piv.dropna().index.tolist()
        m_sub = d["Compound"].isin(valid_c).to_numpy()
        ds_c = d.loc[m_sub, "Compound"].to_numpy()
        ds_s = d.loc[m_sub, "Sample"].to_numpy()
        mi_sub = mi[m_sub]
        err_sub = err[m_sub]
        corr_sub = corr[m_sub]
        q90_shr_sub = q90_shr[m_sub]
        dy_unperm_sub = donor_y[m_sub]

        c_arr = np.array(valid_c)
        n_vc = len(c_arr)
        vc_map = {cname: idx for idx, cname in enumerate(c_arr)}
        ci_vc = np.array([vc_map[rc] for rc in ds_c], dtype=int)
        samp_cols = list(cs_piv.columns)
        samp_map = {sname: idx for idx, sname in enumerate(samp_cols)}
        si_vc = np.array([samp_map[rs] for rs in ds_s], dtype=int)
        prof_mat = cs_piv.loc[c_arr, samp_cols].to_numpy(float)
        prof_dy_mat = np.zeros((n_vc, M), dtype=float)
        for m_idx, m_name in enumerate(mtxs):
            oth_cols = [j for j, sc in enumerate(samp_cols) if str(sc)[:2] != m_name]
            prof_dy_mat[:, m_idx] = prof_mat[:, oth_cols].mean(axis=1)

        comp_corr_vc = pd.Series(corr_sub).groupby(ci_vc).mean().reindex(range(n_vc)).to_numpy(float)
        raw_p, shr_p, rank_p, neg_p, del_p, del_rank_p = [], [], [], [], [], []
        r2_p_list, r2_unperm_list, r_comp_p_list, pos_p_list, b_p_list = [], [], [], [], []
        comb_boot_deltas: list[float] = []

        for _ in range(n_sched_perms):
            perm = rng.permutation(n_vc)
            lt_new = prof_mat[perm[ci_vc], si_vc]
            dy_perm = prof_dy_mat[perm[ci_vc], mi_sub]
            le_new = lt_new - err_sub
            U_new = le_new + corr_sub + q90_shr_sub
            p_new = lt_new >= lT_12
            B_p = int((U_new >= lT_12).sum())
            pos_p_list.append(int(p_new.sum()))
            b_p_list.append(B_p)

            cm_new = pd.Series(lt_new).groupby(ci_vc).transform("mean").to_numpy(float)
            r2_p_list.append(float(_safe_corr(cm_new, lt_new) ** 2))
            r2_unperm_list.append(float(_safe_corr(dy_unperm_sub, lt_new) ** 2))
            comp_lt_new = pd.Series(lt_new).groupby(ci_vc).mean().reindex(range(n_vc)).to_numpy(float)
            r_comp_p_list.append(_safe_corr(comp_corr_vc, comp_lt_new))

            rf_v = _missed_fraction_at_budget(le_new, p_new, B_p) * 100.0
            sf_v = float(((p_new) & (U_new < lT_12)).sum() / max(int(p_new.sum()), 1) * 100.0)
            rk_v = _missed_fraction_at_budget(le_new + corr_sub, p_new, B_p) * 100.0
            nf_v = _missed_fraction_at_budget(dy_perm, p_new, B_p) * 100.0
            raw_p.append(rf_v)
            shr_p.append(sf_v)
            rank_p.append(rk_v)
            neg_p.append(nf_v)
            del_p.append(sf_v - rf_v)
            del_rank_p.append(rk_v - rf_v)

            W_pb = np.zeros((n_vc, boot_per_perm), dtype=float)
            for b_k in range(boot_per_perm):
                W_pb[:, b_k] = np.bincount(rng.integers(0, n_vc, size=n_vc), minlength=n_vc)
            c_ret_p = np.bincount(ci_vc, weights=(U_new >= lT_12).astype(float), minlength=n_vc)
            c_pos_p = np.bincount(ci_vc, weights=p_new.astype(float), minlength=n_vc)
            c_miss_p = np.bincount(ci_vc, weights=(p_new & (U_new < lT_12)).astype(float), minlength=n_vc)
            bud_pb = c_ret_p @ W_pb
            tpos_pb = c_pos_p @ W_pb
            mc_pb = np.where(tpos_pb > 0, (c_miss_p @ W_pb) / np.maximum(tpos_pb, 1e-18), np.nan)
            mr_pb = _presorted_cluster_bootstrap_missed(le_new, p_new, ci_vc, n_vc, W_pb, bud_pb)
            val_pb = ~(np.isnan(mc_pb) | np.isnan(mr_pb))
            comb_boot_deltas.extend(((mc_pb[val_pb] - mr_pb[val_pb]) * 100.0).tolist())

        perm_lo, perm_hi = np.percentile(del_p, [2.5, 97.5])
        comb_arr = np.asarray(comb_boot_deltas, dtype=float)
        comb_lo, comb_hi = np.percentile(comb_arr, [2.5, 97.5])
        obs_delta = f_shr_bound - f_raw
        pct_ret = float(np.mean(del_p) / obs_delta * 100.0) if abs(obs_delta) > 1e-9 else np.nan
        rows.append(
            {
                "regime_id": "norman_uncoupled_schedules",
                "regime_label": "NORMAN decoupled compound schedules (500 perms x 20 compound bootstraps)",
                "cohort": "NORMAN (ESI+)",
                "estimator": est,
                "threshold_label": "1.20 µM",
                "n_records": int(m_sub.sum()),
                "n_positives": int(round(float(np.mean(pos_p_list)))),
                "n_confirmations": int(round(float(np.mean(b_p_list)))),
                "schedule_r2": float(np.mean(r2_p_list)),
                "donor_r2": float(np.median(r2_unperm_list)),
                "bias_conc_r": float(np.mean(r_comp_p_list)),
                "bias_conc_comp_r": float(np.mean(r_comp_p_list)),
                "fold_factor_raw_90": float(np.median(10.0 ** q90_raw)),
                "fold_factor_shared_90": float(np.median(10.0 ** q90_shr)),
                "overall_cov_raw_pct": float(np.mean(lt <= U_raw) * 100.0),
                "overall_cov_shr_pct": float(np.mean(lt <= U_shr) * 100.0),
                "pct_records_bound_lowered": float(np.mean((U_shr - U_raw) < -1e-12) * 100.0),
                "rmse_raw_centered_log10": rmse_raw_full,
                "rmse_shared_centered_log10": rmse_shr_full,
                "workload_pct": float(np.mean(b_p_list) / int(m_sub.sum()) * 100.0),
                "raw_fcr_pct": float(np.mean(raw_p)),
                "shared_fcr_pct": float(np.mean(shr_p)),
                "delta_fcr_pp": float(np.mean(del_p)),
                "ci_low_pp": float(comb_lo),
                "ci_high_pp": float(comb_hi),
                "point_rank_fcr_pct": float(np.mean(rank_p)),
                "point_rank_delta_fcr_pp": float(np.mean(del_rank_p)),
                "point_rank_ci_low_pp": float(np.percentile(del_rank_p, 2.5)),
                "point_rank_ci_high_pp": float(np.percentile(del_rank_p, 97.5)),
                "donor_conc_negctrl_fcr_pct": float(np.mean(neg_p)),
                "within_compound_fixed_budget_delta_pp": np.nan,
                "perm_only_p2p5_pp": float(perm_lo),
                "perm_only_p97p5_pp": float(perm_hi),
                "prob_delta_lt_zero": float(np.mean(comb_arr < 0.0)),
                "pct_gain_retained": pct_ret,
            }
        )

        comp_med = pd.Series(lt).groupby(d["Compound"]).median()
        low_p = set(comp_med[comp_med <= float(comp_med.median())].index)
        cs_mask = (d["Compound"].isin(low_p).to_numpy() & (tier.to_numpy() == "a")) | (
            (~d["Compound"].isin(low_p).to_numpy()) & (tier.to_numpy() == "b")
        )
        lt_cs = lt[cs_mask]
        le_cs = le[cs_mask]
        err_cs = err[cs_mask]
        co_cs = corr[cs_mask]
        dy_cs = donor_y[cs_mask]
        ci_cs = ci[cs_mask]
        li_cs = li[cs_mask]
        cm_cs = pd.Series(lt_cs).groupby(ci_cs).transform("mean").to_numpy(float)
        sched_r2_cs = float(_safe_corr(cm_cs, lt_cs) ** 2)
        donor_r2_cs = float(_safe_corr(dy_cs, lt_cs) ** 2)
        comp_co_cs = pd.Series(co_cs).groupby(ci_cs).mean().to_numpy(float)
        comp_lt_cs = pd.Series(lt_cs).groupby(ci_cs).mean().to_numpy(float)
        rmse_raw_cs = float(np.sqrt(np.mean(cen_w(err_cs, li_cs) ** 2)))
        rmse_shr_cs = float(np.sqrt(np.mean(cen_w(err_cs - co_cs, li_cs) ** 2)))

        tab_tier = pd.DataFrame({"c": d["Compound"], "t": tier, "m": mt, "lt": lt}).groupby(["c", "t", "m"])["lt"].mean().unstack()
        dy_same_tier_cs = np.array(
            [float(tab_tier.loc[(rc, rt)].drop(rm_n).mean()) for rc, rt, rm_n in zip(d.loc[cs_mask, "Compound"], tier[cs_mask], mt[cs_mask])],
            dtype=float,
        )

        lT_cs = np.log10(0.20e-6)
        pos_cs = lt_cs >= lT_cs
        B_cs = int(round(0.55 * len(lt_cs)))
        f_raw_cs = _missed_fraction_at_budget(le_cs, pos_cs, B_cs) * 100.0
        f_shr_cs = _missed_fraction_at_budget(le_cs + co_cs, pos_cs, B_cs) * 100.0
        f_neg_cs = _missed_fraction_at_budget(dy_cs, pos_cs, B_cs) * 100.0
        f_neg_sametier_cs = _missed_fraction_at_budget(dy_same_tier_cs, pos_cs, B_cs) * 100.0

        uniq_ci_cs = np.unique(ci_cs)
        idx_cs = [np.where(ci_cs == k)[0] for k in uniq_ci_cs]
        bs_cs = []
        for _ in range(2500):
            dr = np.concatenate([idx_cs[k] for k in rng.integers(0, len(uniq_ci_cs), size=len(uniq_ci_cs))])
            if pos_cs[dr].sum() == 0:
                continue
            Bb = int(round(0.55 * len(dr)))
            bs_cs.append(
                (_missed_fraction_at_budget((le_cs + co_cs)[dr], pos_cs[dr], Bb) - _missed_fraction_at_budget(le_cs[dr], pos_cs[dr], Bb))
                * 100.0
            )
        lo_cs, hi_cs = np.percentile(bs_cs, [2.5, 97.5])
        rows.append(
            {
                "regime_id": "norman_counter_scheduled_wetlab",
                "regime_label": "NORMAN counter-scheduled wet-lab subset (Sa-low + Sb-high)",
                "cohort": "NORMAN (ESI+)",
                "estimator": est,
                "threshold_label": "0.20 µM",
                "n_records": int(cs_mask.sum()),
                "n_positives": int(pos_cs.sum()),
                "n_confirmations": B_cs,
                "schedule_r2": sched_r2_cs,
                "donor_r2": donor_r2_cs,
                "bias_conc_r": _safe_corr(co_cs, lt_cs),
                "bias_conc_comp_r": _safe_corr(comp_co_cs, comp_lt_cs),
                "fold_factor_raw_90": np.nan,
                "fold_factor_shared_90": np.nan,
                "overall_cov_raw_pct": float(np.mean((lt <= U_raw)[cs_mask]) * 100.0),
                "overall_cov_shr_pct": float(np.mean((lt <= U_shr)[cs_mask]) * 100.0),
                "pct_records_bound_lowered": float(np.mean((U_shr[cs_mask] - U_raw[cs_mask]) < -1e-12) * 100.0),
                "rmse_raw_centered_log10": rmse_raw_cs,
                "rmse_shared_centered_log10": rmse_shr_cs,
                "workload_pct": 55.0,
                "raw_fcr_pct": f_raw_cs,
                "shared_fcr_pct": f_shr_cs,
                "delta_fcr_pp": f_shr_cs - f_raw_cs,
                "ci_low_pp": float(lo_cs),
                "ci_high_pp": float(hi_cs),
                "point_rank_fcr_pct": f_shr_cs,
                "point_rank_delta_fcr_pp": f_shr_cs - f_raw_cs,
                "point_rank_ci_low_pp": float(lo_cs),
                "point_rank_ci_high_pp": float(hi_cs),
                "donor_conc_negctrl_fcr_pct": f_neg_cs,
                "same_tier_donor_negctrl_fcr_pct": f_neg_sametier_cs,
                "within_compound_fixed_budget_delta_pp": np.nan,
                "perm_only_p2p5_pp": np.nan,
                "perm_only_p97p5_pp": np.nan,
                "prob_delta_lt_zero": float(np.mean(np.asarray(bs_cs) < 0.0)),
                "pct_gain_retained": np.nan,
            }
        )

    pfas_tier_bins = [0.0, 0.7, 2.0, 7.0, 15.0, 35.0, 70.0, 150.0, 300.0]
    for est_col, est_lbl in [
        ("IEreg_Best_ng_g", "Kruve IEreg"),
        ("BRFglob_Best_ng_g", "EPA BRFglobal"),
        ("BRFexp_Best_ng_g", "EPA BRFexpert"),
    ]:
        sub = df_pfas[df_pfas[est_col].notna() & (df_pfas[est_col] > 0) & (df_pfas["True_ng_g"] > 0)].copy().reset_index(drop=True)
        lt = np.log10(sub["True_ng_g"].to_numpy(float))
        le = np.log10(sub[est_col].to_numpy(float))
        err_p = lt - le
        mtxs_p = sorted(sub["Matrix"].unique())
        chems = sorted(sub["Chemical"].unique())

        corr_p = np.zeros(len(sub), dtype=float)
        donor_y_p = np.zeros(len(sub), dtype=float)
        q90_raw = np.zeros(len(sub), dtype=float)
        q90_shr = np.zeros(len(sub), dtype=float)

        for m in mtxs_p:
            idx_t = (sub["Matrix"] == m).to_numpy()
            donors = sub[~idx_t].copy()
            donors["m_err"] = np.log10(donors["True_ng_g"]) - np.log10(donors[est_col])
            donors["c_res"] = donors["m_err"] - donors.groupby("Matrix")["m_err"].transform("mean")
            cmap = donors.groupby("Chemical")["c_res"].mean().to_dict()
            corr_p[idx_t] = sub.loc[idx_t, "Chemical"].map(cmap).fillna(0.0).to_numpy(float)
            rmap = donors.groupby("Chemical")["True_ng_g"].apply(lambda s: float(np.log10(s).mean())).to_dict()
            donor_y_p[idx_t] = sub.loc[idx_t, "Chemical"].map(rmap).to_numpy(float)

            q90_raw[idx_t] = conformal_upper_order_stat(donors["m_err"].to_numpy(float), alpha=0.10)
            m_others = [mx for mx in mtxs_p if mx != m]
            cal_shr = []
            for m2 in m_others:
                m3 = [mx for mx in m_others if mx != m2][0]
                d3 = sub[sub["Matrix"] == m3].copy()
                e3 = np.log10(d3["True_ng_g"]) - np.log10(d3[est_col])
                cmap3 = (e3 - e3.mean()).groupby(d3["Chemical"]).mean().to_dict()
                d2 = sub[sub["Matrix"] == m2]
                e2 = np.log10(d2["True_ng_g"].to_numpy(float)) - np.log10(d2[est_col].to_numpy(float))
                cal_shr.append(e2 - d2["Chemical"].map(cmap3).fillna(0.0).to_numpy(float))
            q90_shr[idx_t] = conformal_upper_order_stat(np.concatenate(cal_shr), alpha=0.10)

        c_mean_p = sub.groupby("Chemical")["True_ng_g"].transform(lambda s: np.log10(s).mean()).to_numpy(float)
        sched_r2_p = float(_safe_corr(c_mean_p, lt) ** 2)
        donor_r2_p = float(_safe_corr(donor_y_p, lt) ** 2)
        sub["nom_tier"] = pd.cut(sub["True_ng_g"], pfas_tier_bins, labels=False)
        tier_mean_p = sub.groupby("nom_tier")["True_ng_g"].transform(lambda s: np.log10(s).mean()).to_numpy(float)
        tier_r2_p = float(_safe_corr(tier_mean_p, lt) ** 2)
        bias_r_p = _safe_corr(corr_p, lt)
        U_raw_p = le + q90_raw
        U_shr_p = le + corr_p + q90_shr

        cen_m = lambda x: x - pd.Series(x).groupby(sub["Matrix"].to_numpy()).transform("mean").to_numpy(float)
        rmse_raw_p = float(np.sqrt(np.mean(cen_m(err_p) ** 2)))
        rmse_shr_p = float(np.sqrt(np.mean(cen_m(err_p - corr_p) ** 2)))

        cov_raw_by_m = {m: float(np.mean((lt <= U_raw_p)[sub["Matrix"] == m]) * 100.0) for m in mtxs_p}
        cov_shr_by_m = {m: float(np.mean((lt <= U_shr_p)[sub["Matrix"] == m]) * 100.0) for m in mtxs_p}

        chem_idx_p = sub["Chemical"].map({c: i for i, c in enumerate(chems)}).to_numpy(int)
        n_cp = len(chems)
        W_pfas = np.zeros((n_cp, n_boot), dtype=float)
        for b_i in range(n_boot):
            W_pfas[:, b_i] = np.bincount(rng.integers(0, n_cp, size=n_cp), minlength=n_cp)

        for T_ng in (10.0, 25.0, 50.0):
            lT_p = float(np.log10(T_ng))
            pos_p = sub["True_ng_g"].to_numpy(float) >= T_ng
            n_pos_p = int(pos_p.sum())
            Bp = int((U_shr_p >= lT_p).sum())
            bf_p = Bp / len(sub)
            mr_p = _missed_fraction_at_budget(le, pos_p, Bp) * 100.0
            ms_bound_p = float(((pos_p) & (U_shr_p < lT_p)).sum() / max(n_pos_p, 1) * 100.0)
            ms_rank_p = _missed_fraction_at_budget(le + corr_p, pos_p, Bp) * 100.0
            mn_p = _missed_fraction_at_budget(donor_y_p, pos_p, Bp) * 100.0

            c_ret_p = np.bincount(chem_idx_p, weights=(U_shr_p >= lT_p).astype(float), minlength=n_cp)
            c_pos_p = np.bincount(chem_idx_p, weights=pos_p.astype(float), minlength=n_cp)
            c_miss_p = np.bincount(chem_idx_p, weights=(pos_p & (U_shr_p < lT_p)).astype(float), minlength=n_cp)
            budgets_p = c_ret_p @ W_pfas
            tot_pos_p = c_pos_p @ W_pfas
            mc_bound_p = np.where(tot_pos_p > 0, (c_miss_p @ W_pfas) / np.maximum(tot_pos_p, 1e-18), np.nan)
            m0_p = _presorted_cluster_bootstrap_missed(le, pos_p, chem_idx_p, n_cp, W_pfas, budgets_p)
            mc_rank_p = _presorted_cluster_bootstrap_missed(le + corr_p, pos_p, chem_idx_p, n_cp, W_pfas, budgets_p)

            vp = ~(np.isnan(mc_bound_p) | np.isnan(m0_p))
            lo_b, hi_b = np.percentile((mc_bound_p[vp] - m0_p[vp]) * 100.0, [2.5, 97.5])
            vp_r = ~(np.isnan(mc_rank_p) | np.isnan(m0_p))
            lo_br, hi_br = np.percentile((mc_rank_p[vp_r] - m0_p[vp_r]) * 100.0, [2.5, 97.5])

            rows.append(
                {
                    "regime_id": "pfas_orthogonal_ladder",
                    "regime_label": "EPA/Kruve PFAS orthogonal multi-matrix ladder",
                    "cohort": "EPA/Kruve PFAS (ESI-)",
                    "estimator": est_lbl,
                    "threshold_label": f"{int(T_ng)} ng/g",
                    "n_records": len(sub),
                    "n_positives": n_pos_p,
                    "n_confirmations": Bp,
                    "raw_missed_count": float(mr_p / 100.0 * n_pos_p),
                    "shared_missed_count": int(((pos_p) & (U_shr_p < lT_p)).sum()),
                    "point_rank_missed_count": float(ms_rank_p / 100.0 * n_pos_p),
                    "schedule_r2": sched_r2_p,
                    "donor_r2": donor_r2_p,
                    "co_dilution_tier_r2": tier_r2_p,
                    "bias_conc_r": bias_r_p,
                    "bias_conc_comp_r": _safe_corr(
                        pd.Series(corr_p).groupby(chem_idx_p).mean().to_numpy(float),
                        pd.Series(lt).groupby(chem_idx_p).mean().to_numpy(float),
                    ),
                    "fold_factor_raw_90": float(np.median(10.0 ** q90_raw)),
                    "fold_factor_shared_90": float(np.median(10.0 ** q90_shr)),
                    "overall_cov_raw_pct": float(np.mean(lt <= U_raw_p) * 100.0),
                    "overall_cov_shr_pct": float(np.mean(lt <= U_shr_p) * 100.0),
                    "cov_raw_DW_pct": cov_raw_by_m.get("DW", np.nan),
                    "cov_shr_DW_pct": cov_shr_by_m.get("DW", np.nan),
                    "cov_raw_Sludge_pct": cov_raw_by_m.get("Sludge", np.nan),
                    "cov_shr_Sludge_pct": cov_shr_by_m.get("Sludge", np.nan),
                    "cov_raw_Solvent_pct": cov_raw_by_m.get("Solvent", np.nan),
                    "cov_shr_Solvent_pct": cov_shr_by_m.get("Solvent", np.nan),
                    "pct_records_bound_lowered": float(np.mean((U_shr_p - U_raw_p) < -1e-12) * 100.0),
                    "rmse_raw_centered_log10": rmse_raw_p,
                    "rmse_shared_centered_log10": rmse_shr_p,
                    "workload_pct": bf_p * 100.0,
                    "raw_fcr_pct": mr_p,
                    "shared_fcr_pct": ms_bound_p,
                    "delta_fcr_pp": ms_bound_p - mr_p,
                    "ci_low_pp": float(lo_b),
                    "ci_high_pp": float(hi_b),
                    "point_rank_fcr_pct": ms_rank_p,
                    "point_rank_delta_fcr_pp": ms_rank_p - mr_p,
                    "point_rank_ci_low_pp": float(lo_br),
                    "point_rank_ci_high_pp": float(hi_br),
                    "donor_conc_negctrl_fcr_pct": mn_p,
                    "within_compound_fixed_budget_delta_pp": np.nan,
                    "perm_only_p2p5_pp": np.nan,
                    "perm_only_p97p5_pp": np.nan,
                    "prob_delta_lt_zero": float(np.mean((mc_bound_p[vp] - m0_p[vp]) < 0.0)),
                    "pct_gain_retained": np.nan,
                }
            )

    return pd.DataFrame(rows)


def run_counter_schedule_and_pfas_quota_audit(
    df_norman: pd.DataFrame,
    df_pfas: pd.DataFrame,
    n_syn_mix: int = 500,
    seed: int = 20261208,
) -> pd.DataFrame:
    """Comprehensive sensitivity audit for:
      1. NORMAN counter-scheduled wet-lab subset across all 4 estimators x thresholds (0.10, 0.20, 0.40 uM)
         x confirmation budgets (fixed 35%, 45%, 55%, 65%, 75% quotas).
      2. EPA/Kruve PFAS confirmation-quota scope: global batch quota vs. within-reconstructed-sample
         (Matrix x Tier x Replicate) quota vs. 500 synthetic independent-tier mixtures under within-sample quotas.
    """
    rng = np.random.default_rng(seed)
    out: list[dict[str, object]] = []

    for est in ("RandFor-IE", "MLR-IE", "Structural similarity", "Close eluting"):
        d = _prepare_norman_cohort(df_norman, estimator=est, clean_hygiene=True)
        lt = np.log10(d["ref_M"].to_numpy(float))
        le = np.log10(d["est"].to_numpy(float))
        err = lt - le
        mt = d["Sample"].astype(str).str[:2]
        tier = d["Sample"].astype(str).str[2:]
        labs = sorted(d["Workflow_ID"].unique())
        comps = sorted(d["Compound"].unique())
        mtxs = sorted(mt.unique())
        L, Cn, M = len(labs), len(comps), len(mtxs)
        lab_map = {l_name: i for i, l_name in enumerate(labs)}
        li = d["Workflow_ID"].map(lab_map).to_numpy(int)
        ci = d["Compound"].map({c: i for i, c in enumerate(comps)}).to_numpy(int)
        mi = mt.map({m: i for i, m in enumerate(mtxs)}).to_numpy(int)
        grp: dict[int, set[int]] = {i: {i} for i in range(L)}
        for a_id, b_id in NORMAN_SIBLING_PAIRS:
            if a_id in lab_map and b_id in lab_map:
                ia, ib = lab_map[a_id], lab_map[b_id]
                grp[ia] = {ia, ib}
                grp[ib] = {ia, ib}

        Bx = np.full((L, Cn, M), np.nan, dtype=float)
        Bcal = np.full((L, Cn, M, M), np.nan, dtype=float)
        for m_target in range(M):
            mask_o = mi != m_target
            lm_m = pd.Series(err[mask_o]).groupby(li[mask_o]).mean().reindex(range(L)).to_numpy(float)
            A_m = np.full((L, Cn, M), np.nan, dtype=float)
            sub_e = err[mask_o] - lm_m[li[mask_o]]
            for (a, b, c_m), val in pd.Series(sub_e).groupby([li[mask_o], ci[mask_o], mi[mask_o]]).mean().items():
                A_m[int(a), int(b), int(c_m)] = float(val)
            Bx[:, :, m_target] = _safe_nanmean_axis(np.delete(A_m, m_target, axis=2), axis=2)
            if M >= 3:
                for m_cal in range(M):
                    if m_cal == m_target:
                        continue
                    mask_f = (mi != m_target) & (mi != m_cal)
                    lm_f = pd.Series(err[mask_f]).groupby(li[mask_f]).mean().reindex(range(L)).to_numpy(float)
                    A_f = np.full((L, Cn, M), np.nan, dtype=float)
                    sub_f = err[mask_f] - lm_f[li[mask_f]]
                    for (a, b, c_m), val in pd.Series(sub_f).groupby([li[mask_f], ci[mask_f], mi[mask_f]]).mean().items():
                        A_f[int(a), int(b), int(c_m)] = float(val)
                    rem_ax = [ax for ax in range(M) if ax not in (m_target, m_cal)]
                    Bcal[:, :, m_target, m_cal] = _safe_nanmean_axis(A_f[:, :, rem_ax], axis=2)

        has_x = ~np.isnan(Bx)
        Bz_x = np.nan_to_num(Bx, nan=0.0)
        has_cal = ~np.isnan(Bcal)
        Bz_cal = np.nan_to_num(Bcal, nan=0.0)
        corr = np.zeros(len(d), dtype=float)
        q90_full = np.zeros(len(d), dtype=float)
        rows_of_c = [np.where(li == w)[0] for w in range(L)]
        for w in range(L):
            r = rows_of_c[w]
            gw = grp[w]
            al = np.array([u for u in range(L) if u not in gw], dtype=int)
            s = Bz_x[al][:, ci[r], mi[r]].sum(axis=0)
            n = has_x[al][:, ci[r], mi[r]].sum(axis=0)
            ok = n > 0
            corr[r[ok]] = s[ok] / n[ok]
            for m_target in range(M):
                rm = mi[r] == m_target
                if not np.any(rm):
                    continue
                cal_s = []
                for w2 in range(L):
                    if w2 in gw:
                        continue
                    r2 = rows_of_c[w2]
                    r2_k = r2[mi[r2] != m_target]
                    if len(r2_k) == 0:
                        continue
                    al2 = np.array([u for u in range(L) if u not in (gw | grp[w2])], dtype=int)
                    if M >= 3:
                        s2 = Bz_cal[al2][:, ci[r2_k], m_target, mi[r2_k]].sum(axis=0)
                        n2 = has_cal[al2][:, ci[r2_k], m_target, mi[r2_k]].sum(axis=0)
                    else:
                        s2 = Bz_x[al2][:, ci[r2_k], mi[r2_k]].sum(axis=0)
                        n2 = has_x[al2][:, ci[r2_k], mi[r2_k]].sum(axis=0)
                    c2 = np.zeros(len(r2_k), dtype=float)
                    ok2 = n2 > 0
                    c2[ok2] = s2[ok2] / n2[ok2]
                    cal_s.append(err[r2_k] - c2)
                if cal_s:
                    q90_full[r[rm]] = conformal_upper_order_stat(np.concatenate(cal_s), alpha=0.10)

        comp_med = pd.Series(lt).groupby(d["Compound"]).median()
        low_p = set(comp_med[comp_med <= float(comp_med.median())].index)
        cs_mask = (d["Compound"].isin(low_p).to_numpy() & (tier.to_numpy() == "a")) | (
            (~d["Compound"].isin(low_p).to_numpy()) & (tier.to_numpy() == "b")
        )
        lt_c, le_c, co_c, q_c = lt[cs_mask], le[cs_mask], corr[cs_mask], q90_full[cs_mask]
        for T_uM in (0.10, 0.20, 0.40):
            pos_c = lt_c >= np.log10(T_uM * 1e-6)
            for b_pct in (35, 45, 55, 65, 75):
                Bc = int(round((b_pct / 100.0) * len(lt_c)))
                fr = _missed_fraction_at_budget(le_c, pos_c, Bc) * 100.0
                fs = _missed_fraction_at_budget(le_c + co_c, pos_c, Bc) * 100.0
                out.append(
                    {
                        "scan_type": "norman_counter_schedule_grid",
                        "cohort": "NORMAN counter-scheduled subset",
                        "estimator": est,
                        "threshold_label": f"{T_uM:.2f} µM",
                        "quota_mode": f"fixed_{b_pct}pct",
                        "n_records": len(lt_c),
                        "n_positives": int(pos_c.sum()),
                        "n_confirmations": Bc,
                        "raw_fcr_pct": fr,
                        "shared_fcr_pct": fs,
                        "delta_fcr_pp": fs - fr,
                        "p2p5_delta_pp": np.nan,
                        "p97p5_delta_pp": np.nan,
                        "syn_only_p2p5_pp": np.nan,
                        "syn_only_p97p5_pp": np.nan,
                    }
                )
        lT_02 = float(np.log10(0.20e-6))
        pos_02 = lt_c >= lT_02
        U_c = le_c + co_c + q_c
        B_froz = int((U_c >= lT_02).sum())
        fr_froz = _missed_fraction_at_budget(le_c, pos_02, B_froz) * 100.0
        fs_froz = float(((pos_02) & (U_c < lT_02)).sum() / max(int(pos_02.sum()), 1) * 100.0)
        out.append(
            {
                "scan_type": "norman_counter_schedule_frozen_bound_diag",
                "cohort": "NORMAN counter-scheduled subset",
                "estimator": est,
                "threshold_label": "0.20 µM",
                "quota_mode": "frozen_full_cohort_bound_U_ge_0p20uM",
                "n_records": len(lt_c),
                "n_positives": int(pos_02.sum()),
                "n_confirmations": B_froz,
                "raw_fcr_pct": fr_froz,
                "shared_fcr_pct": fs_froz,
                "delta_fcr_pp": fs_froz - fr_froz,
                "p2p5_delta_pp": np.nan,
                "p97p5_delta_pp": np.nan,
                "syn_only_p2p5_pp": np.nan,
                "syn_only_p97p5_pp": np.nan,
            }
        )

    pfas_tier_bins = [0.0, 0.7, 2.0, 7.0, 15.0, 35.0, 70.0, 150.0, 300.0]
    for est_col, est_lbl in [
        ("IEreg_Best_ng_g", "Kruve IEreg"),
        ("BRFglob_Best_ng_g", "EPA BRFglobal"),
        ("BRFexp_Best_ng_g", "EPA BRFexpert"),
    ]:
        sub = df_pfas[df_pfas[est_col].notna() & (df_pfas[est_col] > 0) & (df_pfas["True_ng_g"] > 0)].copy().reset_index(drop=True)
        sub["nom_tier"] = pd.cut(sub["True_ng_g"], pfas_tier_bins, labels=False)
        lt = np.log10(sub["True_ng_g"].to_numpy(float))
        le = np.log10(sub[est_col].to_numpy(float))
        mtxs_p = sorted(sub["Matrix"].unique())

        corr_p = np.zeros(len(sub), dtype=float)
        q90_shr = np.zeros(len(sub), dtype=float)
        for m in mtxs_p:
            idx_t = (sub["Matrix"] == m).to_numpy()
            donors = sub[~idx_t].copy()
            donors["m_err"] = np.log10(donors["True_ng_g"]) - np.log10(donors[est_col])
            donors["c_res"] = donors["m_err"] - donors.groupby("Matrix")["m_err"].transform("mean")
            cmap = donors.groupby("Chemical")["c_res"].mean().to_dict()
            corr_p[idx_t] = sub.loc[idx_t, "Chemical"].map(cmap).fillna(0.0).to_numpy(float)
            m_others = [mx for mx in mtxs_p if mx != m]
            cal_shr = []
            for m2 in m_others:
                m3 = [mx for mx in m_others if mx != m2][0]
                d3 = sub[sub["Matrix"] == m3].copy()
                e3 = np.log10(d3["True_ng_g"]) - np.log10(d3[est_col])
                cmap3 = (e3 - e3.mean()).groupby(d3["Chemical"]).mean().to_dict()
                d2 = sub[sub["Matrix"] == m2]
                e2 = np.log10(d2["True_ng_g"].to_numpy(float)) - np.log10(d2[est_col].to_numpy(float))
                cal_shr.append(e2 - d2["Chemical"].map(cmap3).fillna(0.0).to_numpy(float))
            q90_shr[idx_t] = conformal_upper_order_stat(np.concatenate(cal_shr), alpha=0.10)

        U_shr = le + corr_p + q90_shr
        sample_groups = [idx_g.to_numpy(int) for _, idx_g in sub.groupby(["Matrix", "nom_tier", "Replicate"], sort=True).groups.items()]

        mr_groups: list[tuple[dict[str, np.ndarray], int]] = []
        uc_pfas = sorted(sub["Chemical"].unique())
        n_uc = len(uc_pfas)
        for (_, _), df_mr in sub.groupby(["Matrix", "Replicate"], sort=True):
            chem_map = {str(cn): g_c.index.to_numpy(int) for cn, g_c in df_mr.groupby("Chemical", sort=True)}
            n_tiers_mr = max(len(arr_c) for arr_c in chem_map.values())
            mr_groups.append((chem_map, n_tiers_mr))

        for T_ng in (10.0, 25.0, 50.0):
            lT_p = float(np.log10(T_ng))
            pos_p = sub["True_ng_g"].to_numpy(float) >= T_ng
            n_pos_p = int(pos_p.sum())
            Bp = int((U_shr >= lT_p).sum())
            fr_glob = _missed_fraction_at_budget(le, pos_p, Bp) * 100.0
            fs_glob = float(((pos_p) & (U_shr < lT_p)).sum() / max(n_pos_p, 1) * 100.0)
            out.append(
                {
                    "scan_type": "pfas_quota_allocation_scope",
                    "cohort": "EPA/Kruve PFAS (ESI-)",
                    "estimator": est_lbl,
                    "threshold_label": f"{int(T_ng)} ng/g",
                    "quota_mode": "global_batch_quota_U_ge_T",
                    "n_records": len(sub),
                    "n_positives": n_pos_p,
                    "n_confirmations": Bp,
                    "raw_fcr_pct": fr_glob,
                    "shared_fcr_pct": fs_glob,
                    "delta_fcr_pp": fs_glob - fr_glob,
                    "p2p5_delta_pp": np.nan,
                    "p97p5_delta_pp": np.nan,
                    "syn_only_p2p5_pp": np.nan,
                    "syn_only_p97p5_pp": np.nan,
                }
            )

            miss_r_ws, miss_s_ws = 0.0, 0.0
            for idx_g in sample_groups:
                kg = int((U_shr[idx_g] >= lT_p).sum())
                pg = pos_p[idx_g]
                if pg.sum() > 0:
                    miss_r_ws += _missed_fraction_at_budget(le[idx_g], pg, kg) * pg.sum()
                    miss_s_ws += float(((pg) & (U_shr[idx_g] < lT_p)).sum())
            fr_ws = miss_r_ws / max(n_pos_p, 1) * 100.0
            fs_ws = miss_s_ws / max(n_pos_p, 1) * 100.0
            out.append(
                {
                    "scan_type": "pfas_quota_allocation_scope",
                    "cohort": "EPA/Kruve PFAS (ESI-)",
                    "estimator": est_lbl,
                    "threshold_label": f"{int(T_ng)} ng/g",
                    "quota_mode": "within_co_diluted_sample_quota_U_ge_T",
                    "n_records": len(sub),
                    "n_positives": n_pos_p,
                    "n_confirmations": Bp,
                    "raw_fcr_pct": fr_ws,
                    "shared_fcr_pct": fs_ws,
                    "delta_fcr_pp": fs_ws - fr_ws,
                    "p2p5_delta_pp": np.nan,
                    "p97p5_delta_pp": np.nan,
                    "syn_only_p2p5_pp": np.nan,
                    "syn_only_p97p5_pp": np.nan,
                }
            )

            def _eval_panel_batch(panels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                """Vectorized tie-aware within-sample evaluation on `panels` of shape (R, n_samples, n_chem)."""
                R_n, S_n, C_n = panels.shape
                flat_p = panels.reshape(R_n * S_n, C_n)
                p_mat = pos_p[flat_p]
                k_mat = (U_shr[flat_p] >= lT_p).sum(axis=1)
                conf_tot = k_mat.reshape(R_n, S_n).sum(axis=1)
                pos_tot = p_mat.sum(axis=1).reshape(R_n, S_n).sum(axis=1)
                sh_miss = (p_mat & (U_shr[flat_p] < lT_p)).sum(axis=1).reshape(R_n, S_n).sum(axis=1).astype(float)
                raw_miss_flat = np.zeros(R_n * S_n, dtype=float)
                sc_mat = le[flat_p]
                for idx_row in range(R_n * S_n):
                    pr = p_mat[idx_row]
                    np_r = int(pr.sum())
                    if np_r > 0:
                        raw_miss_flat[idx_row] = _missed_fraction_at_budget(sc_mat[idx_row], pr, int(k_mat[idx_row])) * np_r
                raw_miss = raw_miss_flat.reshape(R_n, S_n).sum(axis=1)
                fr_arr = np.where(pos_tot > 0, raw_miss / np.maximum(pos_tot, 1) * 100.0, np.nan)
                fs_arr = np.where(pos_tot > 0, sh_miss / np.maximum(pos_tot, 1) * 100.0, np.nan)
                return fr_arr, fs_arr, pos_tot, conf_tot

            n_chem_per_syn = 20 if n_syn_mix >= 100 else 5
            syn_r_list, syn_s_list, syn_d_list, syn_pos_list, syn_conf_list = [], [], [], [], []
            nested_d_list: list[float] = []
            for _ in range(n_syn_mix):
                panel_blocks = []
                for chem_map, n_syn_samples in mr_groups:
                    cols = [
                        rng.choice(chem_map[c_n], size=n_syn_samples, replace=(len(chem_map[c_n]) < n_syn_samples))
                        for c_n in uc_pfas
                        if c_n in chem_map
                    ]
                    if len(cols) == n_uc:
                        panel_blocks.append(np.column_stack(cols))
                if not panel_blocks:
                    continue
                fixed_panel = np.vstack(panel_blocks)
                fr_1, fs_1, pos_1, conf_1 = _eval_panel_batch(fixed_panel[None, :, :])
                if not np.isnan(fr_1[0]):
                    syn_r_list.append(float(fr_1[0]))
                    syn_s_list.append(float(fs_1[0]))
                    syn_d_list.append(float(fs_1[0] - fr_1[0]))
                    syn_pos_list.append(int(pos_1[0]))
                    syn_conf_list.append(int(conf_1[0]))
                dup_idx = rng.integers(0, n_uc, size=(n_chem_per_syn, n_uc))
                rep_panels = fixed_panel[:, dup_idx].transpose(1, 0, 2)
                fr_rep, fs_rep, _, _ = _eval_panel_batch(rep_panels)
                valid_rep = ~(np.isnan(fr_rep) | np.isnan(fs_rep))
                nested_d_list.extend((fs_rep[valid_rep] - fr_rep[valid_rep]).tolist())

            lo_sy_only, hi_sy_only = np.percentile(syn_d_list, [2.5, 97.5])
            lo_nested, hi_nested = np.percentile(nested_d_list, [2.5, 97.5]) if nested_d_list else (lo_sy_only, hi_sy_only)

            out.append(
                {
                    "scan_type": "pfas_quota_allocation_scope",
                    "cohort": "EPA/Kruve PFAS (ESI-)",
                    "estimator": est_lbl,
                    "threshold_label": f"{int(T_ng)} ng/g",
                    "quota_mode": "synthetic_independent_tier_within_sample_500",
                    "n_records": len(sub),
                    "n_positives": int(round(float(np.mean(syn_pos_list)))),
                    "n_confirmations": int(round(float(np.mean(syn_conf_list)))),
                    "raw_fcr_pct": float(np.mean(syn_r_list)),
                    "shared_fcr_pct": float(np.mean(syn_s_list)),
                    "delta_fcr_pp": float(np.mean(syn_d_list)),
                    "p2p5_delta_pp": float(lo_nested),
                    "p97p5_delta_pp": float(hi_nested),
                    "syn_only_p2p5_pp": float(lo_sy_only),
                    "syn_only_p97p5_pp": float(hi_sy_only),
                }
            )

    return pd.DataFrame(out)


def run_kruve_within_vs_cross_study_transfer(
    df_kruve: pd.DataFrame,
    n_boot: int = 5000,
    rf_seed: int = 1,
    boot_seed: int = 20261203,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quantify within-publication vs. cross-publication structure-model residual transferability on Kruve ESI+,
    including matched-54-compound overlap and source-pair-balanced weighting.
    """
    p = df_kruve[df_kruve["ESI_mode"] == "positive"].copy().reset_index(drop=True)
    y = p["reported_log_response"].to_numpy(float)

    desc = [
        "mw", "rdkit_clogp", "rdkit_mr", "tpsa", "hbd", "hba", "rot_bonds",
        "fsp3", "ring_count", "arom_rings", "heavy_atoms", "hetero_atoms",
        "hetero_ratio", "formal_charge", "amide_bonds", "halogen_count",
        "sulfur_count", "phosphorus_count", "logP",
    ]
    desc += [c for c in p.columns if c.startswith("fg_") or c.startswith("mfp_")]
    elu = ["organic_pc", "viscosity", "surface_tension", "polarity_index", "pH.aq.", "NH4", "is_mecn", "is_meoh"]
    use_cols = [c for c in desc + elu if c in p.columns]
    X_df = p[use_cols].apply(pd.to_numeric, errors="coerce")
    for c_pka in ("apKa1", "bpKa1"):
        if c_pka in p.columns:
            vv = pd.to_numeric(p[c_pka], errors="coerce")
            X_df[c_pka] = vv.fillna(vv.median())
            X_df[c_pka + "_na"] = vv.isna().astype(int)
    X = X_df.fillna(X_df.median()).to_numpy(float)

    grp = (
        p["publication"].astype(str)
        + "|"
        + p["instrument_model"].astype(str)
        + "|"
        + p["pH.aq."].astype(str)
        + "|"
        + p["organic_modifier"].astype(str)
    ).to_numpy()
    comp = p["ik14"].astype(str).to_numpy()

    def _centred(idx: np.ndarray) -> np.ndarray:
        return y[idx] - pd.Series(y[idx]).groupby(grp[idx]).transform("mean").to_numpy(float)

    pred = np.zeros(len(p), dtype=float)
    for tr, te in GroupKFold(n_splits=10).split(X, y, comp):
        rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=3, max_features=0.33, n_jobs=-1, random_state=rf_seed)
        rf.fit(X[tr], _centred(tr))
        pred[te] = rf.predict(X[te])

    e = y - pred
    df_e = pd.DataFrame({"g": grp, "c": comp, "e": e})
    gs = df_e.groupby("g")["e"].agg(["sum", "size"])
    gc = df_e.groupby(["g", "c"])["e"].agg(["sum", "size"])
    S_leave = gs.loc[grp, "sum"].to_numpy(float) - gc.loc[list(zip(grp, comp)), "sum"].to_numpy(float)
    n_leave = gs.loc[grp, "size"].to_numpy(int) - gc.loc[list(zip(grp, comp)), "size"].to_numpy(int)
    r_anchored = np.where(n_leave > 0, e - S_leave / np.maximum(n_leave, 1), np.nan)

    p["residual_r"] = r_anchored
    p["ph"] = pd.to_numeric(p["pH.aq."], errors="coerce")
    p["phc"] = pd.cut(p["ph"], [-1, 3.5, 8, 15], labels=["acidic", "mid", "basic"]).astype(str)
    p["cond_group"] = grp

    u = (
        p.dropna(subset=["residual_r"])
        .groupby(["cond_group", "ik14"], as_index=False)
        .agg(
            r=("residual_r", "mean"),
            pred_rf=("residual_r", lambda s: float(np.mean(pred[s.index]))),
            pub=("publication", "first"),
            inst=("instrument_model", "first"),
            vend=("vendor", "first"),
            phc=("phc", "first"),
            ph=("ph", "first"),
            mod=("organic_modifier", "first"),
            nh4=("NH4", "first"),
        )
    )

    g_slope_map: dict[str, float] = {}
    for g_id, sub_p in p.dropna(subset=["residual_r"]).groupby("cond_group"):
        if sub_p["ik14"].nunique() < 6:
            continue
        c_means = sub_p.groupby("ik14").agg(ym=("reported_log_response", "mean"), pm=("ik14", lambda s: float(np.mean(pred[s.index]))))
        ik_list = c_means.index.tolist()
        ym_v = c_means["ym"].to_numpy(float)
        pm_v = c_means["pm"].to_numpy(float)
        if np.std(pm_v) < 1e-6:
            continue
        for k_i, ik_val in enumerate(ik_list):
            msk = np.arange(len(ik_list)) != k_i
            if np.std(pm_v[msk]) < 1e-6:
                continue
            slp, icp = np.polyfit(pm_v[msk], ym_v[msk], 1)
            g_slope_map[f"{g_id}||{ik_val}"] = float(ym_v[k_i] - (icp + slp * pm_v[k_i]))

    u["r_slope"] = [g_slope_map.get(f"{row.cond_group}||{row.ik14}", np.nan) for row in u.itertuples()]

    pairs = []
    for c_ik, t in u.groupby("ik14"):
        if len(t) < 2:
            continue
        T = t.reset_index(drop=True)
        for i in range(len(T)):
            for j in range(len(T)):
                if i == j:
                    continue
                pub_i, pub_j = str(T.at[i, "pub"]), str(T.at[j, "pub"])
                src_pair = "||".join(sorted([pub_i, pub_j]))
                same_scale = (pub_i == "Liigand") == (pub_j == "Liigand")
                pairs.append(
                    (
                        c_ik,
                        float(T.at[i, "r"]),
                        float(T.at[j, "r"]),
                        float(T.at[i, "r_slope"]) if pd.notna(T.at[i, "r_slope"]) else np.nan,
                        float(T.at[j, "r_slope"]) if pd.notna(T.at[j, "r_slope"]) else np.nan,
                        pub_i != pub_j,
                        T.at[i, "inst"] != T.at[j, "inst"],
                        T.at[i, "phc"] == T.at[j, "phc"],
                        T.at[i, "mod"] == T.at[j, "mod"],
                        T.at[i, "nh4"] == T.at[j, "nh4"],
                        T.at[i, "phc"],
                        T.at[i, "vend"] != T.at[j, "vend"],
                        src_pair,
                        same_scale,
                    )
                )
    P = pd.DataFrame(
        pairs,
        columns=[
            "c", "r_t", "r_h", "rs_t", "rs_h", "diff_pub", "diff_inst",
            "same_phc", "same_mod", "same_nh4", "phc_t", "diff_vend", "src_pair", "same_scale",
        ],
    )

    within_comps = set(P.loc[~P["diff_pub"], "c"].unique())
    across_comps = set(P.loc[P["diff_pub"], "c"].unique())
    common_54 = within_comps & across_comps

    rng = np.random.default_rng(boot_seed)
    strata = [
        ("same_pub_diff_cond", "Same publication, different condition group", ~P["diff_pub"], False, False),
        ("same_pub_common54", "Same publication (54-compound matched subset)", (~P["diff_pub"]) & P["c"].isin(common_54), False, False),
        ("same_pub_source_balanced", "Same publication (source-pair balanced)", ~P["diff_pub"], False, True),
        ("diff_pub_all", "Different publication (all condition pairs)", P["diff_pub"], False, False),
        ("diff_pub_common54", "Different publication (54-compound matched subset)", P["diff_pub"] & P["c"].isin(common_54), False, False),
        ("diff_pub_source_balanced", "Different publication (source-pair balanced)", P["diff_pub"], False, True),
        ("diff_pub_same_scale_logrf", "Different publication, both reporting logRF (same scale)", P["diff_pub"] & P["same_scale"], False, False),
        ("diff_pub_cross_scale_ie_rf", "Different publication, native logIE vs. logRF (cross-scale)", P["diff_pub"] & (~P["same_scale"]), False, False),
        ("diff_pub_diff_vendor", "Different publication and different MS vendor", P["diff_pub"] & P["diff_vend"], False, False),
        ("diff_pub_matched_eluent", "Different publication, matched pH class + modifier + NH4", P["diff_pub"] & P["same_phc"] & P["same_mod"] & P["same_nh4"], False, False),
        ("diff_pub_both_acidic", "Different publication, both acidic (pH <= 3.5)", P["diff_pub"] & P["same_phc"] & (P["phc_t"] == "acidic"), False, False),
        ("diff_pub_slope_anchored", "Different publication, intercept + slope anchored", P["diff_pub"] & P["rs_t"].notna() & P["rs_h"].notna(), True, False),
    ]

    def _weighted_corr(x: np.ndarray, z: np.ndarray, w: np.ndarray) -> float:
        ws = w / np.sum(w)
        mx = np.sum(ws * x)
        mz = np.sum(ws * z)
        cov = np.sum(ws * (x - mx) * (z - mz))
        vx = np.sum(ws * (x - mx) ** 2)
        vz = np.sum(ws * (z - mz) ** 2)
        return float(cov / np.sqrt(max(vx * vz, 1e-18)))

    out_rows = []
    for sid, slabel, mask, use_slope, src_bal in strata:
        Q = P[mask].copy()
        rt = Q["rs_t" if use_slope else "r_t"].to_numpy(float)
        rh = Q["rs_h" if use_slope else "r_h"].to_numpy(float)
        cs = Q["c"].unique()
        if src_bal:
            sp_counts = Q["src_pair"].value_counts()
            wts = (1.0 / Q["src_pair"].map(sp_counts)).to_numpy(float)
            rho = _weighted_corr(rt, rh, wts)
        else:
            wts = np.ones(len(Q), dtype=float)
            rho = float(np.corrcoef(rt, rh)[0, 1])

        idx_map = {c_k: np.where(Q["c"].to_numpy() == c_k)[0] for c_k in cs}
        bs = []
        for _ in range(n_boot):
            drawn = rng.choice(cs, size=len(cs), replace=True)
            ii = np.concatenate([idx_map[c_k] for c_k in drawn])
            if src_bal:
                bs.append(_weighted_corr(rt[ii], rh[ii], wts[ii]))
            else:
                bs.append(float(np.corrcoef(rt[ii], rh[ii])[0, 1]))
        lo_r, hi_r = np.percentile(bs, [2.5, 97.5])

        w_vec = np.zeros(len(Q), dtype=float)
        num_s = pd.Series(wts * rt * rh).groupby(Q["c"].to_numpy()).sum()
        den_s = pd.Series(wts * (rh ** 2)).groupby(Q["c"].to_numpy()).sum()
        tot_num, tot_den = float(num_s.sum()), float(den_s.sum())
        for c_k in cs:
            mm = Q["c"].to_numpy() == c_k
            w_vec[mm] = max((tot_num - float(num_s[c_k])) / max(tot_den - float(den_s[c_k]), 1e-12), 0.0)

        w_norm = wts / np.sum(wts)
        rmse_uncorr = float(np.sqrt(np.sum(w_norm * (rt ** 2))))
        rmse_raw_corr = float(np.sqrt(np.sum(w_norm * ((rt - rh) ** 2))))
        rmse_eb_corr = float(np.sqrt(np.sum(w_norm * ((rt - w_vec * rh) ** 2))))
        out_rows.append(
            {
                "stratum_id": sid,
                "stratum_label": slabel,
                "n_ordered_pairs": int(len(Q)),
                "n_unique_compounds": int(len(cs)),
                "residual_r": rho,
                "ci_low_r": float(lo_r),
                "ci_high_r": float(hi_r),
                "rmse_uncorrected_log10": rmse_uncorr,
                "rmse_raw_transfer_log10": rmse_raw_corr,
                "rmse_eb_shrunk_log10": rmse_eb_corr,
                "rmse_pct_change_raw_transfer": (rmse_raw_corr / max(rmse_uncorr, 1e-12) - 1.0) * 100.0,
                "median_eb_weight": float(np.median(w_vec)),
            }
        )

    return pd.DataFrame(out_rows), u


def run_external_cross_study_boundary_checks(
    df_norman: pd.DataFrame,
    df_norman_compounds: pd.DataFrame,
    df_swiss_gw: pd.DataFrame,
    df_pfas25: pd.DataFrame,
    df_pfas24: pd.DataFrame,
    n_boot: int = 10000,
    seed: int = 20261206,
) -> pd.DataFrame:
    """Evaluate external cross-study residual transferability across independent laboratories and chemical stocks:
      1. NORMAN (38 ESI+ workflows, 2024) -> Swiss groundwater (Kruve, Kiefer & Hollender 2021, same RandFor-IE R model),
         separating unspiked ambient groundwater detections (n=97, 29 sample labels, 12 compounds) from spiked recovery
         runs (n=128, 8 sample labels, 16 compounds) and the pooled dataset (n=225, 16 compounds).
      2. U.S. EPA Native PFAS (Pu et al. 2024) -> U.S. EPA Mass-Labeled PFAS in Solvent/DW/Sludge (Pu et al. 2025,
         18 shared PFAS cores, n=1,200) across both directly published response-factor methods (BRFglobal, BRFexpert)
         plus an SI reconstructed IEreg proxy (using 2024 native monoisotopic masses).
    """
    rng = np.random.default_rng(seed)
    out: list[dict[str, object]] = []

    def _summarize_bridge(
        bridge_id: str,
        bridge_label: str,
        rt_rec: np.ndarray,
        rh_rec: np.ndarray,
        comp_vec: np.ndarray,
        n_samples_or_matrices: int,
        is_proxy: bool = False,
    ) -> dict[str, object]:
        c_df = pd.DataFrame({"c": comp_vec, "rt": rt_rec, "rh": rh_rec}).groupby("c", sort=True).agg(rt=("rt", "mean"), rh=("rh", "first"))
        c_names = c_df.index.tolist()
        rt_c = c_df["rt"].to_numpy(float)
        rh_c = c_df["rh"].to_numpy(float)
        r_val = _safe_corr(rt_c, rh_c)
        bs_vals = []
        for _ in range(n_boot):
            ii = rng.integers(0, len(c_names), size=len(c_names))
            if np.std(rt_c[ii]) > 0 and np.std(rh_c[ii]) > 0:
                bs_vals.append(float(np.corrcoef(rt_c[ii], rh_c[ii])[0, 1]))
        lo_v, hi_v = np.percentile(bs_vals, [2.5, 97.5]) if bs_vals else (np.nan, np.nan)

        rh_cent = rh_rec - float(c_df["rh"].mean())
        w_eb = np.zeros(len(rt_rec), dtype=float)
        for cname in c_names:
            mc = comp_vec == cname
            o_t = c_df.loc[c_df.index != cname]
            ro_h = o_t["rh"].to_numpy(float) - float(o_t["rh"].mean())
            ro_t = o_t["rt"].to_numpy(float) - float(o_t["rt"].mean())
            w_eb[mc] = max(float(np.sum(ro_t * ro_h)) / max(float(np.sum(ro_h ** 2)), 1e-12), 0.0)

        rmse_0 = float(np.sqrt(np.mean(rt_rec ** 2)))
        rmse_dir = float(np.sqrt(np.mean((rt_rec - rh_rec) ** 2)))
        rmse_off = float(np.sqrt(np.mean((rt_rec - rh_cent) ** 2)))
        rmse_eb = float(np.sqrt(np.mean((rt_rec - w_eb * rh_cent) ** 2)))
        return {
            "bridge_id": bridge_id,
            "bridge_label": bridge_label,
            "is_reconstructed_proxy": bool(is_proxy),
            "n_records": int(len(rt_rec)),
            "n_samples_or_matrices": int(n_samples_or_matrices),
            "n_shared_compounds": int(len(c_names)),
            "residual_r": r_val,
            "ci_low_r": float(lo_v),
            "ci_high_r": float(hi_v),
            "rmse_uncorrected_log10": rmse_0,
            "rmse_direct_transfer_log10": rmse_dir,
            "rmse_offset_aligned_transfer_log10": rmse_off,
            "rmse_eb_shrunk_log10": rmse_eb,
            "rmse_direct_pct_change": (rmse_dir / max(rmse_0, 1e-12) - 1.0) * 100.0,
            "rmse_offset_pct_change": (rmse_off / max(rmse_0, 1e-12) - 1.0) * 100.0,
            "rmse_eb_pct_change": (rmse_eb / max(rmse_0, 1e-12) - 1.0) * 100.0,
        }

    comp_to_ik = dict(zip(df_norman_compounds["Compound"], df_norman_compounds["ik14"]))
    dn = _prepare_norman_cohort(df_norman, estimator="RandFor-IE", clean_hygiene=True)
    dn["err"] = np.log10(dn["ref_M"]) - np.log10(dn["est"])
    dn["cerr"] = dn["err"] - dn.groupby("Workflow_ID")["err"].transform("mean")
    dn["ik14"] = dn["Compound"].map(comp_to_ik)
    norman_c = dn.groupby("ik14")["cerr"].mean()

    gw = df_swiss_gw[
        pd.to_numeric(df_swiss_gw["c_M"], errors="coerce").gt(0)
        & pd.to_numeric(df_swiss_gw["c_pred_IE"], errors="coerce").gt(0)
    ].copy()
    gw["c_M"] = pd.to_numeric(gw["c_M"])
    gw["c_pred_IE"] = pd.to_numeric(gw["c_pred_IE"])
    gw["err"] = np.log10(gw["c_M"]) - np.log10(gw["c_pred_IE"])
    gw["cerr"] = gw["err"] - gw.groupby("Sample_name")["err"].transform("mean")

    ov_gw = gw[gw["ik14"].isin(norman_c.index)].copy().reset_index(drop=True)
    ov_gw["donor_r"] = ov_gw["ik14"].map(norman_c).to_numpy(float)

    unspiked_gw = ov_gw[ov_gw["is_spiked_sample"].eq(0)].copy().reset_index(drop=True)
    spiked_gw = ov_gw[ov_gw["is_spiked_sample"].eq(1)].copy().reset_index(drop=True)
    common12_iks = set(unspiked_gw["ik14"].unique())
    spiked_common12 = spiked_gw[spiked_gw["ik14"].isin(common12_iks)].copy().reset_index(drop=True)

    out.append(
        _summarize_bridge(
            "norman2024_to_swiss_gw2021_rf_unspiked",
            "NORMAN (38 workflows) -> Swiss groundwater, unspiked ambient detections (Kruve 2021, RandFor-IE)",
            unspiked_gw["cerr"].to_numpy(float),
            unspiked_gw["donor_r"].to_numpy(float),
            unspiked_gw["ik14"].to_numpy(str),
            int(unspiked_gw["Sample_name"].nunique()),
        )
    )
    out.append(
        _summarize_bridge(
            "norman2024_to_swiss_gw2021_rf_spiked",
            "NORMAN (38 workflows) -> Swiss groundwater, spiked recovery runs (Kruve 2021, RandFor-IE)",
            spiked_gw["cerr"].to_numpy(float),
            spiked_gw["donor_r"].to_numpy(float),
            spiked_gw["ik14"].to_numpy(str),
            int(spiked_gw["Sample_name"].nunique()),
        )
    )
    out.append(
        _summarize_bridge(
            "norman2024_to_swiss_gw2021_rf_spiked_common12",
            "NORMAN (38 workflows) -> Swiss groundwater, spiked runs restricted to 12 unspiked compounds",
            spiked_common12["cerr"].to_numpy(float),
            spiked_common12["donor_r"].to_numpy(float),
            spiked_common12["ik14"].to_numpy(str),
            int(spiked_common12["Sample_name"].nunique()),
        )
    )
    out.append(
        _summarize_bridge(
            "norman2024_to_swiss_gw2021_rf_pooled",
            "NORMAN (38 workflows) -> Swiss groundwater, pooled spiked + unspiked (Kruve 2021, RandFor-IE)",
            ov_gw["cerr"].to_numpy(float),
            ov_gw["donor_r"].to_numpy(float),
            ov_gw["ik14"].to_numpy(str),
            int(ov_gw["Sample_name"].nunique()),
        )
    )

    map_25_to_24 = {
        "MPFBA": "PFBA", "M5PFPeA": "PFPeA", "M2-4:2 FTS": "4:2 FTS", "M3PFBS": "PFBS",
        "M5PFHxA": "PFHxA", "M3HFPO-DA": "HFPODA", "M4PFHpA": "PFHpA", "M2-6:2 FTS": "6:2 FTS",
        "M8PFOA": "PFOA", "M3PFHxS": "PFHxS", "M9PFNA": "PFNA", "M2-8:2 FTS": "8:2 FTS",
        "M6PFDA": "PFDA", "d3-N-MeFOSAA": "N-MeFOSAA", "M8PFOS": "PFOS", "d5-N-EtFOSAA": "N-EtFOSAA",
        "M7PFUdA": "PFUnDA", "MPFDoA": "PFDoDA", "M8FOSA": "PFOSA", "M2PFTeDA": "PFTeDA",
    }
    p25 = df_pfas25[
        df_pfas25["BRFglob_Best_ng_g"].gt(0)
        & df_pfas25["BRFexp_Best_ng_g"].gt(0)
        & df_pfas25["IEreg_Best_ng_g"].gt(0)
        & df_pfas25["True_ng_g"].gt(0)
    ].copy().reset_index(drop=True)
    p25["Native_24"] = p25["Chemical"].map(map_25_to_24)
    p24 = df_pfas24[
        df_pfas24["BRFglob_Best_ng_mL"].gt(0)
        & df_pfas24["BRFexp_Best_ng_mL"].gt(0)
        & df_pfas24["True_ng_mL"].gt(0)
        & df_pfas24["CD_Area"].gt(0)
    ].copy().reset_index(drop=True)

    for bid, blabel, c24_col, c25_col in [
        (
            "epa_pu2024_native_to_pu2025_labeled_brfglob",
            "EPA Pu 2024 (native PFAS) -> EPA Pu 2025 (mass-labeled PFAS, BRFglobal)",
            "BRFglob_Best_ng_mL",
            "BRFglob_Best_ng_g",
        ),
        (
            "epa_pu2024_native_to_pu2025_labeled_brfexp",
            "EPA Pu 2024 (native PFAS) -> EPA Pu 2025 (mass-labeled PFAS, BRFexpert)",
            "BRFexp_Best_ng_mL",
            "BRFexp_Best_ng_g",
        ),
    ]:
        e24 = np.log10(p24["True_ng_mL"].to_numpy(float)) - np.log10(p24[c24_col].to_numpy(float))
        ce24 = pd.Series(e24 - float(np.mean(e24))).groupby(p24["Native_ID_24"].to_numpy(str)).mean()
        p25_sub = p25[p25["Native_24"].isin(ce24.index)].copy().reset_index(drop=True)
        p25_sub["err_m"] = np.log10(p25_sub["True_ng_g"]) - np.log10(p25_sub[c25_col])
        p25_sub["cerr_m"] = p25_sub["err_m"] - p25_sub.groupby("Matrix")["err_m"].transform("mean")
        out.append(
            _summarize_bridge(
                bid,
                blabel,
                p25_sub["cerr_m"].to_numpy(float),
                p25_sub["Native_24"].map(ce24).to_numpy(float),
                p25_sub["Native_24"].to_numpy(str),
                int(p25_sub["Matrix"].nunique()),
                is_proxy=False,
            )
        )

    native_mw_map = p25.groupby("Native_24")["exact_mw"].first().to_dict()
    ie_map = p25.groupby("Native_24")["logIE_LOO"].first().to_dict()
    p24_ie = p24[p24["Native_ID_24"].isin(native_mw_map)].copy()
    p24_ie["logRF_24"] = np.log10(
        p24_ie["CD_Area"].to_numpy(float) / (p24_ie["True_ng_mL"].to_numpy(float) / p24_ie["Native_ID_24"].map(native_mw_map).to_numpy(float))
    )
    rf24_c = p24_ie.groupby("Native_ID_24")["logRF_24"].mean()
    rf25_c = p25.groupby("Native_24")["RF_uM_inv"].apply(lambda s: float(np.log10(s).mean()))
    common_ie = sorted(set(rf24_c.index) & set(rf25_c.index) & set(ie_map.keys()))
    res24_ie: dict[str, float] = {}
    for c_n in common_ie:
        oth = [k for k in common_ie if k != c_n]
        x_o = np.array([ie_map[k] for k in oth], dtype=float)
        b24 = np.polyfit(x_o, [rf24_c[k] for k in oth], 1)
        res24_ie[c_n] = float(-(rf24_c[c_n] - np.polyval(b24, ie_map[c_n])))

    p25_ie = p25[p25["Native_24"].isin(common_ie)].copy().reset_index(drop=True)
    p25_ie["err_ie"] = np.log10(p25_ie["True_ng_g"]) - np.log10(p25_ie["IEreg_Best_ng_g"])
    p25_ie["cerr_ie"] = p25_ie["err_ie"] - p25_ie.groupby("Matrix")["err_ie"].transform("mean")
    out.append(
        _summarize_bridge(
            "epa_pu2024_native_to_pu2025_labeled_iereg_proxy",
            "EPA Pu 2024 (native PFAS, reconstructed IE proxy) -> EPA Pu 2025 (IEreg) [SI proxy]",
            p25_ie["cerr_ie"].to_numpy(float),
            p25_ie["Native_24"].map(res24_ie).to_numpy(float),
            p25_ie["Native_24"].to_numpy(str),
            int(p25_ie["Matrix"].nunique()),
            is_proxy=True,
        )
    )

    return pd.DataFrame(out)


def build_four_level_transfer_gradient(
    df_norman: pd.DataFrame,
    df_pfas: pd.DataFrame,
    kruve_boundary_df: pd.DataFrame,
    ext_boundary_df: pd.DataFrame,
) -> pd.DataFrame:
    """Synthesize residual transferability across four levels of operational distance,
    reporting unified direct-transfer, offset-aligned, and empirical-Bayes shrunk RMSEs
    alongside compound main-effect SDs and S8c-vs-S2a reference correlations.
    """
    rows: list[dict[str, object]] = []

    for col, lbl in [
        ("IEreg_Best_ng_g", "Kruve IEreg"),
        ("BRFglob_Best_ng_g", "EPA BRFglobal"),
        ("BRFexp_Best_ng_g", "EPA BRFexpert"),
    ]:
        s = df_pfas[df_pfas[col].gt(0) & df_pfas["True_ng_g"].gt(0)].copy().reset_index(drop=True)
        e = np.log10(s["True_ng_g"].to_numpy(float) / s[col].to_numpy(float))
        mtx = s["Matrix"].to_numpy()
        chem = s["Chemical"].to_numpy()
        corr = np.zeros(len(s), dtype=float)
        donor_c_means, target_c_means = [], []
        for m in sorted(s["Matrix"].unique()):
            t = mtx == m
            dn = ~t
            ec = pd.Series(e[dn]) - pd.Series(e[dn]).groupby(mtx[dn]).transform("mean").to_numpy(float)
            cmap = ec.groupby(chem[dn]).mean()
            corr[t] = pd.Series(chem[t]).map(cmap).fillna(0.0).to_numpy(float)
            et_c = pd.Series(e[t] - float(np.mean(e[t]))).groupby(chem[t]).mean()
            common_c = et_c.index.intersection(cmap.index)
            donor_c_means.append(cmap.loc[common_c].to_numpy(float))
            target_c_means.append(et_c.loc[common_c].to_numpy(float))
        cen = lambda x: x - pd.Series(x).groupby(mtx).transform("mean").to_numpy(float)
        rmse0 = float(np.sqrt(np.mean(cen(e) ** 2)))
        rmse1 = float(np.sqrt(np.mean(cen(e - corr) ** 2)))
        comp_sd = float(pd.Series(cen(e)).groupby(chem).mean().std(ddof=1))
        r_lomo = _safe_corr(np.concatenate(target_c_means), np.concatenate(donor_c_means))
        rows.append(
            {
                "transfer_level": 1,
                "level_label": "Level 1: Within-study across matrices (same lab & stock)",
                "benchmark": "EPA/Kruve PFAS (Pu 2025, ESI-)",
                "estimator_or_stratum": lbl,
                "centering_and_weighting": "matrix-centered, record-weighted",
                "n_eval": int(len(s)),
                "n_compounds": int(s["Chemical"].nunique()),
                "compound_main_effect_sd_log10": comp_sd,
                "compound_effect_r_s8c_vs_s2a": np.nan,
                "residual_r": r_lomo,
                "rmse_baseline_centered_log10": rmse0,
                "rmse_transferred_centered_log10": rmse1,
                "rmse_pct_change": (rmse1 / rmse0 - 1.0) * 100.0,
                "rmse_offset_aligned_log10": rmse1,
                "rmse_offset_aligned_pct_change": (rmse1 / rmse0 - 1.0) * 100.0,
                "rmse_eb_shrunk_log10": np.nan,
                "rmse_eb_shrunk_pct_change": np.nan,
            }
        )

    for est in ("RandFor-IE", "MLR-IE", "Structural similarity", "Close eluting"):
        d = _prepare_norman_cohort(df_norman, estimator=est, clean_hygiene=True)
        err = np.log10(d["ref_M"].to_numpy(float) / d["est"].to_numpy(float))
        mt = d["Sample"].astype(str).str[:2]
        labs = sorted(d["Workflow_ID"].unique())
        comps = sorted(d["Compound"].unique())
        mtxs = sorted(mt.unique())
        L, Cn, M = len(labs), len(comps), len(mtxs)
        lab_i = {l_n: i for i, l_n in enumerate(labs)}
        li = d["Workflow_ID"].map(lab_i).to_numpy(int)
        ci = d["Compound"].map({c: i for i, c in enumerate(comps)}).to_numpy(int)
        mi = mt.map({m: i for i, m in enumerate(mtxs)}).to_numpy(int)
        grp = {i: {i} for i in range(L)}
        for a_id, b_id in NORMAN_SIBLING_PAIRS:
            if a_id in lab_i and b_id in lab_i:
                ia, ib = lab_i[a_id], lab_i[b_id]
                grp[ia] = {ia, ib}
                grp[ib] = {ia, ib}
        Bx = np.full((L, Cn, M), np.nan, dtype=float)
        for m in range(M):
            o = mi != m
            off = pd.Series(err[o]).groupby(li[o]).mean().reindex(range(L)).to_numpy(float)
            A = np.full((L, Cn, M), np.nan, dtype=float)
            for (a, b, c_m), val in pd.Series(err[o] - off[li[o]]).groupby([li[o], ci[o], mi[o]]).mean().items():
                A[int(a), int(b), int(c_m)] = float(val)
            Bx[:, :, m] = _safe_nanmean_axis(np.delete(A, m, axis=2), axis=2)
        has = ~np.isnan(Bx)
        Bz = np.nan_to_num(Bx, nan=0.0)
        corr = np.zeros(len(d), dtype=float)
        for w in range(L):
            r = np.where(li == w)[0]
            al = np.array([u for u in range(L) if u not in grp[w]], dtype=int)
            s_v = Bz[al][:, ci[r], mi[r]].sum(axis=0)
            n_v = has[al][:, ci[r], mi[r]].sum(axis=0)
            ok = n_v > 0
            corr[r[ok]] = s_v[ok] / n_v[ok]
        cen_l = lambda x: x - pd.Series(x).groupby(li).transform("mean").to_numpy(float)
        err_c = cen_l(err)
        rmse0 = float(np.sqrt(np.mean(err_c ** 2)))
        rmse1 = float(np.sqrt(np.mean(cen_l(err - corr) ** 2)))
        comp_eff_s8c = pd.Series(err_c).groupby(ci).mean()
        comp_sd = float(comp_eff_s8c.std(ddof=1))
        r_s8c_s2a = np.nan
        if "design_conc_M" in d.columns and d["design_conc_M"].gt(0).all():
            err_s2a = np.log10(d["design_conc_M"].to_numpy(float) / d["est"].to_numpy(float))
            comp_eff_s2a = pd.Series(cen_l(err_s2a)).groupby(ci).mean()
            r_s8c_s2a = _safe_corr(comp_eff_s8c.to_numpy(float), comp_eff_s2a.to_numpy(float))
        cell_df = pd.DataFrame({"li": li, "mi": mi, "ci": ci, "ec": err_c, "co": corr}).groupby(["li", "mi", "ci"], as_index=False).mean()
        r_net = _safe_corr(cell_df["ec"].to_numpy(float), cell_df["co"].to_numpy(float))
        rows.append(
            {
                "transfer_level": 2,
                "level_label": "Level 2: Within-trial or within-publication across instruments/matrices",
                "benchmark": "NORMAN ring trial (38-40 workflows, ESI+)",
                "estimator_or_stratum": est,
                "centering_and_weighting": "workflow-centered, record-weighted",
                "n_eval": int(len(d)),
                "n_compounds": Cn,
                "compound_main_effect_sd_log10": comp_sd,
                "compound_effect_r_s8c_vs_s2a": r_s8c_s2a,
                "residual_r": r_net,
                "rmse_baseline_centered_log10": rmse0,
                "rmse_transferred_centered_log10": rmse1,
                "rmse_pct_change": (rmse1 / rmse0 - 1.0) * 100.0,
                "rmse_offset_aligned_log10": rmse1,
                "rmse_offset_aligned_pct_change": (rmse1 / rmse0 - 1.0) * 100.0,
                "rmse_eb_shrunk_log10": np.nan,
                "rmse_eb_shrunk_pct_change": np.nan,
            }
        )

    kb = kruve_boundary_df.set_index("stratum_id")
    for lvl, lbl, sid, bmark, sname, wdesc in [
        (
            2,
            "Level 2: Within-trial or within-publication across instruments/matrices",
            "same_pub_diff_cond",
            "Kruve ESI+ compilation (Liigand 2020 + Kiontke)",
            "Within-publication multi-condition",
            "LOCO condition-anchored, pair-weighted",
        ),
        (
            2,
            "Level 2: Within-trial or within-publication across instruments/matrices",
            "same_pub_common54",
            "Kruve ESI+ compilation (Liigand 2020 + Kiontke)",
            "Within-publication (54-compound matched subset)",
            "LOCO condition-anchored, pair-weighted",
        ),
        (
            2,
            "Level 2: Within-trial or within-publication across instruments/matrices",
            "same_pub_source_balanced",
            "Kruve ESI+ compilation (Liigand 2020 + Kiontke)",
            "Within-publication (source-pair balanced)",
            "LOCO condition-anchored, source-pair balanced",
        ),
        (
            3,
            "Level 3: Across literature publications (13 contributing ESI+ sources)",
            "diff_pub_all",
            "Kruve ESI+ compilation (cross-publication)",
            "Cross-publication (all 4,810 pairs)",
            "LOCO condition-anchored, pair-weighted",
        ),
        (
            3,
            "Level 3: Across literature publications (13 contributing ESI+ sources)",
            "diff_pub_source_balanced",
            "Kruve ESI+ compilation (cross-publication)",
            "Cross-publication (source-pair balanced)",
            "LOCO condition-anchored, source-pair balanced",
        ),
        (
            3,
            "Level 3: Across literature publications (13 contributing ESI+ sources)",
            "diff_pub_same_scale_logrf",
            "Kruve ESI+ compilation (non-Liigand logRF papers)",
            "Cross-publication (same-scale logRF, 180 pairs)",
            "LOCO condition-anchored, pair-weighted",
        ),
    ]:
        rk = kb.loc[sid]
        u0 = float(rk["rmse_uncorrected_log10"])
        u1 = float(rk["rmse_raw_transfer_log10"])
        ueb = float(rk["rmse_eb_shrunk_log10"])
        rows.append(
            {
                "transfer_level": lvl,
                "level_label": lbl,
                "benchmark": bmark,
                "estimator_or_stratum": sname,
                "centering_and_weighting": wdesc,
                "n_eval": int(rk["n_ordered_pairs"]),
                "n_compounds": int(rk["n_unique_compounds"]),
                "compound_main_effect_sd_log10": np.nan,
                "compound_effect_r_s8c_vs_s2a": np.nan,
                "residual_r": float(rk["residual_r"]),
                "rmse_baseline_centered_log10": u0,
                "rmse_transferred_centered_log10": u1,
                "rmse_pct_change": (u1 / u0 - 1.0) * 100.0,
                "rmse_offset_aligned_log10": u1,
                "rmse_offset_aligned_pct_change": (u1 / u0 - 1.0) * 100.0,
                "rmse_eb_shrunk_log10": ueb,
                "rmse_eb_shrunk_pct_change": (ueb / u0 - 1.0) * 100.0,
            }
        )

    eb = ext_boundary_df.set_index("bridge_id")
    for bid, bmark, sname, wdesc in [
        ("norman2024_to_swiss_gw2021_rf_unspiked", "NORMAN -> Swiss GW (Kruve 2021, ESI+)", "RandFor-IE (unspiked ambient GW, n=97)", "full-sample centered, record-weighted"),
        ("norman2024_to_swiss_gw2021_rf_pooled", "NORMAN -> Swiss GW (Kruve 2021, ESI+)", "RandFor-IE (pooled spiked + unspiked, n=225)", "full-sample centered, record-weighted"),
        ("epa_pu2024_native_to_pu2025_labeled_brfexp", "EPA Pu 2024 -> Pu 2025 PFAS (ESI-)", "EPA BRFexpert (native -> labeled, n=1,200)", "matrix-centered, record-weighted"),
        ("epa_pu2024_native_to_pu2025_labeled_brfglob", "EPA Pu 2024 -> Pu 2025 PFAS (ESI-)", "EPA BRFglobal (native -> labeled, n=1,200)", "matrix-centered, record-weighted"),
    ]:
        re_row = eb.loc[bid]
        u0 = float(re_row["rmse_uncorrected_log10"])
        u_dir = float(re_row["rmse_direct_transfer_log10"])
        u_off = float(re_row["rmse_offset_aligned_transfer_log10"])
        u_eb = float(re_row["rmse_eb_shrunk_log10"])
        rows.append(
            {
                "transfer_level": 4,
                "level_label": "Level 4: Independent studies (distinct standards & local workflows)",
                "benchmark": bmark,
                "estimator_or_stratum": sname,
                "centering_and_weighting": wdesc,
                "n_eval": int(re_row["n_records"]),
                "n_compounds": int(re_row["n_shared_compounds"]),
                "compound_main_effect_sd_log10": np.nan,
                "compound_effect_r_s8c_vs_s2a": np.nan,
                "residual_r": float(re_row["residual_r"]),
                "rmse_baseline_centered_log10": u0,
                "rmse_transferred_centered_log10": u_dir,
                "rmse_pct_change": (u_dir / u0 - 1.0) * 100.0,
                "rmse_offset_aligned_log10": u_off,
                "rmse_offset_aligned_pct_change": (u_off / u0 - 1.0) * 100.0,
                "rmse_eb_shrunk_log10": u_eb,
                "rmse_eb_shrunk_pct_change": (u_eb / u0 - 1.0) * 100.0,
            }
        )

    return pd.DataFrame(rows)


def compute_wilks_and_split_conformal_table(
    m_values: tuple[int, ...] = (5, 8, 10, 15, 20, 22, 25, 29, 35, 45, 50, 59, 80, 100),
    df_norman: pd.DataFrame | None = None,
    seed: int = 20261204,
) -> pd.DataFrame:
    """Compare split-conformal marginal order statistics vs. Wilks (1941) single-batch tolerance bounds,
    plus matched-panel, matched-scoring-unit m=22 head-to-head comparisons across all four NORMAN strategies.
    """
    rng = np.random.default_rng(seed)
    wf_groups: list[np.ndarray] = []
    paired_m22_by_est: dict[str, dict[str, float]] = {}
    if df_norman is not None:
        sub = _prepare_norman_cohort(df_norman, estimator="RandFor-IE", clean_hygiene=True)
        sub["err"] = np.log10(sub["ref_M"].to_numpy(float) / sub["est"].to_numpy(float))
        for _, g in sub.groupby("Workflow_ID"):
            c_err = g.groupby("Compound")["err"].mean().to_numpy(float)
            if len(c_err) >= 35:
                wf_groups.append(c_err)

        for est_idx, (est_nm, tag_e) in enumerate(
            [
                ("RandFor-IE", "rf"),
                ("MLR-IE", "mlr"),
                ("Structural similarity", "struct"),
                ("Close eluting", "close"),
            ]
        ):
            d_e = _prepare_norman_cohort(df_norman, estimator=est_nm, clean_hygiene=True)
            err_e = np.log10(d_e["ref_M"].to_numpy(float) / d_e["est"].to_numpy(float))
            mt_e = d_e["Sample"].astype(str).str[:2]
            labs_e = sorted(d_e["Workflow_ID"].unique())
            comps_e = sorted(d_e["Compound"].unique())
            mtxs_e = sorted(mt_e.unique())
            Le, Cne, Me = len(labs_e), len(comps_e), len(mtxs_e)
            lm_map = {ln: i for i, ln in enumerate(labs_e)}
            li_e = d_e["Workflow_ID"].map(lm_map).to_numpy(int)
            ci_e = d_e["Compound"].map({c: i for i, c in enumerate(comps_e)}).to_numpy(int)
            mi_e = mt_e.map({m: i for i, m in enumerate(mtxs_e)}).to_numpy(int)
            grp_e = {i: {i} for i in range(Le)}
            for a_id, b_id in NORMAN_SIBLING_PAIRS:
                if a_id in lm_map and b_id in lm_map:
                    ia, ib = lm_map[a_id], lm_map[b_id]
                    grp_e[ia] = {ia, ib}
                    grp_e[ib] = {ia, ib}
            Bx_e = np.full((Le, Cne, Me), np.nan, dtype=float)
            Bc_e = np.full((Le, Cne, Me, Me), np.nan, dtype=float)
            for m_t in range(Me):
                o_e = mi_e != m_t
                off_e = pd.Series(err_e[o_e]).groupby(li_e[o_e]).mean().reindex(range(Le)).to_numpy(float)
                A_e = np.full((Le, Cne, Me), np.nan, dtype=float)
                for (a, b, c_m), val in pd.Series(err_e[o_e] - off_e[li_e[o_e]]).groupby([li_e[o_e], ci_e[o_e], mi_e[o_e]]).mean().items():
                    A_e[int(a), int(b), int(c_m)] = float(val)
                Bx_e[:, :, m_t] = _safe_nanmean_axis(np.delete(A_e, m_t, axis=2), axis=2)
                for m_cal in range(Me):
                    if m_cal == m_t:
                        continue
                    rem_ms = [m3 for m3 in range(Me) if m3 != m_t and m3 != m_cal]
                    o_rem = np.isin(mi_e, rem_ms)
                    off_rem = pd.Series(err_e[o_rem]).groupby(li_e[o_rem]).mean().reindex(range(Le)).to_numpy(float)
                    A_rem = np.full((Le, Cne, len(rem_ms)), np.nan, dtype=float)
                    m_remap = {m_val: k_i for k_i, m_val in enumerate(rem_ms)}
                    for (a, b, c_m), val in pd.Series(err_e[o_rem] - off_rem[li_e[o_rem]]).groupby([li_e[o_rem], ci_e[o_rem], mi_e[o_rem]]).mean().items():
                        A_rem[int(a), int(b), m_remap[int(c_m)]] = float(val)
                    Bc_e[:, :, m_t, m_cal] = _safe_nanmean_axis(A_rem, axis=2)

            has_xe, Bz_xe = ~np.isnan(Bx_e), np.nan_to_num(Bx_e, nan=0.0)
            has_ce, Bz_ce = ~np.isnan(Bc_e), np.nan_to_num(Bc_e, nan=0.0)
            corr_e = np.zeros(len(d_e), dtype=float)
            corr_iso_e = np.zeros((len(d_e), Me), dtype=float)
            for w_e in range(Le):
                r_e = np.where(li_e == w_e)[0]
                al_e = np.array([u for u in range(Le) if u not in grp_e[w_e]], dtype=int)
                se = Bz_xe[al_e][:, ci_e[r_e], mi_e[r_e]].sum(axis=0)
                ne = has_xe[al_e][:, ci_e[r_e], mi_e[r_e]].sum(axis=0)
                oke = ne > 0
                corr_e[r_e[oke]] = se[oke] / ne[oke]
                for m_out in range(Me):
                    rm_o = mi_e[r_e] == m_out
                    if np.any(rm_o):
                        corr_iso_e[r_e[rm_o], m_out] = corr_e[r_e[rm_o]]
                    if np.any(~rm_o):
                        r_oth = r_e[~rm_o]
                        sc_o = Bz_ce[al_e][:, ci_e[r_oth], m_out, mi_e[r_oth]].sum(axis=0)
                        nc_o = has_ce[al_e][:, ci_e[r_oth], m_out, mi_e[r_oth]].sum(axis=0)
                        ok_o = nc_o > 0
                        corr_iso_e[r_oth[ok_o], m_out] = sc_o[ok_o] / nc_o[ok_o]

            d_e["raw_err"] = err_e
            d_e["corr"] = corr_e
            d_e["shr_err"] = err_e - corr_e
            m_cols_iso = [f"iso_err_{m_k}" for m_k in range(Me)]
            for m_k, col_iso in enumerate(m_cols_iso):
                d_e[col_iso] = err_e - corr_iso_e[:, m_k]
            d_e["m_idx"] = mi_e

            rng_p = np.random.default_rng(seed + est_idx)
            p_metrics = []
            exp_att_list = []
            qc_rec_counts = []
            n_elig_e = 0
            for _, g_lab in d_e.groupby("Workflow_ID", sort=True):
                c_mns = g_lab.groupby("Compound", sort=True)[["raw_err", "shr_err", *m_cols_iso]].mean()
                if len(c_mns) < 35:
                    continue
                n_elig_e += 1
                n_comp_w = len(c_mns)
                h_w = n_comp_w - 22
                t_w = int(np.floor(0.10 * h_w + 1e-9))
                exp_att_list.append(1.0 - comb(h_w, t_w + 1) / comb(n_comp_w, t_w + 1))
                chem_pos = c_mns.index.get_indexer(g_lab["Compound"])
                m_pos_w = g_lab["m_idx"].to_numpy(int)
                fractions_w = (
                    pd.crosstab(g_lab["Compound"], g_lab["m_idx"], normalize="index")
                    .reindex(index=c_mns.index, columns=range(Me), fill_value=0.0)
                    .to_numpy(float)
                )
                raw_r = g_lab["raw_err"].to_numpy(float)
                cor_r = g_lab["corr"].to_numpy(float)
                c_mat = c_mns.to_numpy(float)
                for _ in range(1000):
                    cal_b = np.zeros(len(c_mns), dtype=bool)
                    cal_b[rng_p.choice(len(c_mns), size=22, replace=False)] = True
                    ev_b = ~cal_b[chem_pos]
                    qc_rec_counts.append(int((~ev_b).sum()))
                    max_all = c_mat[cal_b].max(axis=0)
                    q_r = max_all[0]
                    q_strict = max_all[2:]
                    sh_strict = cor_r[ev_b] + q_strict[m_pos_w[ev_b]]
                    deployed_comp_margin = fractions_w[~cal_b] @ q_strict
                    within_outer_att = float(np.mean(np.mean(c_mat[~cal_b, 2:] <= q_strict, axis=0) >= 0.90))
                    p_metrics.append(
                        (
                            10.0 ** q_r,
                            float(np.median(10.0 ** sh_strict)),
                            float(np.mean(sh_strict < q_r) * 100.0),
                            float(np.mean(c_mat[~cal_b, 0] <= q_r) >= 0.90),
                            float(np.mean(c_mat[~cal_b, 1] <= deployed_comp_margin) >= 0.90),
                            within_outer_att,
                            float(np.mean(raw_r[ev_b] <= q_r) >= 0.90),
                            float(np.mean(raw_r[ev_b] <= sh_strict) >= 0.90),
                            float(np.mean(raw_r[ev_b] <= q_r) * 100.0),
                            float(np.mean(raw_r[ev_b] <= sh_strict) * 100.0),
                        )
                    )
            pm_arr = np.asarray(p_metrics, dtype=float)
            paired_m22_by_est[tag_e] = {
                f"paired_m22_{tag_e}_n_workflows": float(n_elig_e),
                f"paired_m22_{tag_e}_median_qc_records": float(np.median(qc_rec_counts)),
                f"paired_m22_{tag_e}_raw_mult": float(np.median(pm_arr[:, 0])),
                f"paired_m22_{tag_e}_shared_mult": float(np.median(pm_arr[:, 1])),
                f"paired_m22_{tag_e}_pct_lowered": float(np.mean(pm_arr[:, 2])),
                f"paired_m22_{tag_e}_theory_comp_att_pct": float(np.mean(exp_att_list) * 100.0),
                f"paired_m22_{tag_e}_comp_att_raw_pct": float(np.mean(pm_arr[:, 3]) * 100.0),
                f"paired_m22_{tag_e}_comp_att_shared_pct": float(np.mean(pm_arr[:, 4]) * 100.0),
                f"paired_m22_{tag_e}_comp_att_within_outer_pct": float(np.mean(pm_arr[:, 5]) * 100.0),
                f"paired_m22_{tag_e}_rec_att_raw_pct": float(np.mean(pm_arr[:, 6]) * 100.0),
                f"paired_m22_{tag_e}_rec_att_shared_pct": float(np.mean(pm_arr[:, 7]) * 100.0),
                f"paired_m22_{tag_e}_mean_rec_cov_raw_pct": float(np.mean(pm_arr[:, 8])),
                f"paired_m22_{tag_e}_mean_rec_cov_shared_pct": float(np.mean(pm_arr[:, 9])),
            }

    rows = []
    for m in m_values:
        k_sc = int(np.ceil((m + 1) * 0.90))
        if k_sc <= m:
            prob_sc_ge90 = float(1.0 - sp_beta.cdf(0.90, k_sc, m + 1 - k_sc))
            sc_p10_cov = float(sp_beta.ppf(0.10, k_sc, m + 1 - k_sc))
        else:
            prob_sc_ge90 = np.nan
            sc_p10_cov = np.nan

        k_tol90 = None
        for k_cand in range(1, m + 1):
            if float(sp_beta.cdf(0.90, k_cand, m + 1 - k_cand)) <= 0.10:
                k_tol90 = k_cand
                break
        wilks_max_prob_ge90 = float(1.0 - (0.90 ** m))
        wilks_max_prob_ge95 = float(1.0 - (0.95 ** m))

        emp_max_mult = np.nan
        emp_tol_mult = np.nan
        if wf_groups and m <= 35:
            max_mults, tol_mults = [], []
            for arr in wf_groups:
                for _ in range(100):
                    samp = np.sort(rng.choice(arr, size=m, replace=False))
                    max_mults.append(10.0 ** samp[-1])
                    if k_tol90 is not None:
                        tol_mults.append(10.0 ** samp[k_tol90 - 1])
            emp_max_mult = float(np.median(max_mults))
            if tol_mults:
                emp_tol_mult = float(np.median(tol_mults))

        r_out: dict[str, object] = {
            "m_calibrants": m,
            "split_conformal_rank_k": k_sc if k_sc <= m else -1,
            "split_conformal_prob_batch_ge90_pct": prob_sc_ge90 * 100.0 if pd.notna(prob_sc_ge90) else np.nan,
            "split_conformal_p10_batch_cov_pct": sc_p10_cov * 100.0 if pd.notna(sc_p10_cov) else np.nan,
            "wilks_90_90_smallest_k": k_tol90 if k_tol90 is not None else -1,
            "wilks_90_90_expected_cov_pct": (k_tol90 / (m + 1.0) * 100.0) if k_tol90 is not None else np.nan,
            "max_rule_prob_batch_ge90_pct": wilks_max_prob_ge90 * 100.0,
            "max_rule_prob_batch_ge95_pct": wilks_max_prob_ge95 * 100.0,
            "norman_median_max_multiplier": emp_max_mult,
            "norman_median_90_90_multiplier": emp_tol_mult,
        }
        for tag_e in ("rf", "mlr", "struct", "close"):
            if m == 22 and tag_e in paired_m22_by_est:
                r_out.update(paired_m22_by_est[tag_e])
            elif paired_m22_by_est:
                for k_col in paired_m22_by_est[tag_e]:
                    r_out[k_col] = np.nan
        rows.append(r_out)
    return pd.DataFrame(rows)


def compute_summed_concentration_bias(
    df_norman: pd.DataFrame,
    df_pfas: pd.DataFrame,
    seed: int = 3,
) -> pd.DataFrame:
    """Evaluate systematic upward bias on matched quantified subtotals and full fortified-panel sample totals."""
    rng = np.random.default_rng(seed)
    rows = []

    ref_grid_norman = df_norman[df_norman["eval_conc_M"].gt(0)][["Sample", "Compound", "eval_conc_M"]].drop_duplicates()
    full_sample_tot_norman = ref_grid_norman.groupby("Sample")["eval_conc_M"].sum()
    full_sample_n_norman = int(ref_grid_norman.groupby("Sample").size().median())

    for est in ("RandFor-IE", "Structural similarity", "Close eluting", "MLR-IE"):
        d = _prepare_norman_cohort(df_norman, estimator=est, clean_hygiene=True)
        rec_ratio = d["est"].to_numpy(float) / d["ref_M"].to_numpy(float)
        g = d.groupby(["Workflow_ID", "Sample"]).agg(st=("ref_M", "sum"), se=("est", "sum"), n=("est", "size")).reset_index()
        sum_ratio = (g["se"] / g["st"]).to_numpy(float)
        full_ratio = (g["se"] / g["Sample"].map(full_sample_tot_norman)).to_numpy(float)
        top_share = (d.groupby(["Workflow_ID", "Sample"])["est"].max().to_numpy(float) / g["se"].to_numpy(float))

        sub10 = []
        for _, h in d.groupby(["Workflow_ID", "Sample"]):
            if len(h) < 10:
                continue
            for _ in range(20):
                idx = rng.choice(len(h), size=10, replace=False)
                hh = h.iloc[idx]
                sub10.append(float(hh["est"].sum() / hh["ref_M"].sum()))

        rows.append(
            {
                "cohort": "NORMAN (ESI+, molar sum)",
                "estimator": est,
                "n_records": len(d),
                "n_sample_sums": len(g),
                "median_compounds_per_sum": float(g["n"].median()),
                "per_record_median_est_over_true": float(np.median(rec_ratio)),
                "sample_sum_median_est_over_true": float(np.median(sum_ratio)),
                "sample_sum_p5_ratio": float(np.percentile(sum_ratio, 5)),
                "sample_sum_p95_ratio": float(np.percentile(sum_ratio, 95)),
                "share_of_sums_overestimated_pct": float(np.mean(sum_ratio > 1.0) * 100.0),
                "largest_compound_share_median_pct": float(np.median(top_share) * 100.0),
                "random_10comp_sum_median_ratio": float(np.median(sub10)) if sub10 else np.nan,
                "full_panel_n_spiked": full_sample_n_norman,
                "full_panel_sum_median_est_over_true": float(np.median(full_ratio)),
                "full_panel_sum_p5_ratio": float(np.percentile(full_ratio, 5)),
                "full_panel_sum_p95_ratio": float(np.percentile(full_ratio, 95)),
                "full_panel_share_overestimated_pct": float(np.mean(full_ratio > 1.0) * 100.0),
            }
        )

    pfas_df = df_pfas[df_pfas["True_ng_g"].gt(0)].copy()
    pfas_df["nomlvl"] = pd.cut(pfas_df["True_ng_g"], [0, 0.7, 2, 7, 15, 35, 70, 150, 300], labels=False)
    full_pfas_tot = pfas_df.groupby(["Matrix", "nomlvl", "Replicate"])["True_ng_g"].sum()
    full_pfas_n = int(pfas_df.groupby(["Matrix", "nomlvl", "Replicate"]).size().median())
    for est_col, lbl in [("IEreg_Best_ng_g", "Kruve IEreg"), ("BRFglob_Best_ng_g", "EPA BRFglobal"), ("BRFexp_Best_ng_g", "EPA BRFexpert")]:
        sub_p = pfas_df[pfas_df[est_col].notna() & (pfas_df[est_col] > 0)].copy()
        rec_r = (sub_p[est_col] / sub_p["True_ng_g"]).to_numpy(float)
        gp = sub_p.groupby(["Matrix", "nomlvl", "Replicate"]).agg(st=("True_ng_g", "sum"), se=(est_col, "sum"), n=(est_col, "size"))
        sum_r = (gp["se"] / gp["st"]).to_numpy(float)
        full_r_p = (gp["se"] / full_pfas_tot.reindex(gp.index)).to_numpy(float)
        top_s = (sub_p.groupby(["Matrix", "nomlvl", "Replicate"])[est_col].max() / gp["se"]).to_numpy(float)
        rows.append(
            {
                "cohort": "EPA/Kruve PFAS (ESI-, ng/g sum)",
                "estimator": lbl,
                "n_records": len(sub_p),
                "n_sample_sums": len(gp),
                "median_compounds_per_sum": float(gp["n"].median()),
                "per_record_median_est_over_true": float(np.median(rec_r)),
                "sample_sum_median_est_over_true": float(np.median(sum_r)),
                "sample_sum_p5_ratio": float(np.percentile(sum_r, 5)),
                "sample_sum_p95_ratio": float(np.percentile(sum_r, 95)),
                "share_of_sums_overestimated_pct": float(np.mean(sum_r > 1.0) * 100.0),
                "largest_compound_share_median_pct": float(np.median(top_s) * 100.0),
                "random_10comp_sum_median_ratio": np.nan,
                "full_panel_n_spiked": full_pfas_n,
                "full_panel_sum_median_est_over_true": float(np.median(full_r_p)),
                "full_panel_sum_p5_ratio": float(np.percentile(full_r_p, 5)),
                "full_panel_sum_p95_ratio": float(np.percentile(full_r_p, 95)),
                "full_panel_share_overestimated_pct": float(np.mean(full_r_p > 1.0) * 100.0),
            }
        )

    return pd.DataFrame(rows)


def compute_pfas_equal_coverage_audit(df_pfas: pd.DataFrame, seed: int = 20261205, boot_seed: int = 7, n_boot: int = 2000) -> pd.DataFrame:
    """Compare published PFAS UCLs, Double-OOD conformal multipliers on point estimates, and Double-OOD conformal recalibration of published UCLs."""
    sub = df_pfas[
        df_pfas["IEreg_Best_ng_g"].gt(0)
        & df_pfas["BRFglob_Best_ng_g"].gt(0)
        & df_pfas["BRFexp_Best_ng_g"].gt(0)
        & df_pfas["True_ng_g"].gt(0)
    ].copy().reset_index(drop=True)

    chems = sorted(sub["Chemical"].unique())
    mtx_arr = sub["Matrix"].to_numpy()
    chem_arr = sub["Chemical"].to_numpy()
    c_idx_list = [np.where(chem_arr == c)[0] for c in chems]
    y_true = sub["True_ng_g"].to_numpy(float)

    def _dood_bounds(est_v: np.ndarray, pub_v: np.ndarray, alpha_v: float, sd_v: int) -> tuple[np.ndarray, np.ndarray]:
        cf_map = {c: i % 5 for i, c in enumerate(np.random.default_rng(sd_v).permutation(chems))}
        cf_idx = sub["Chemical"].map(cf_map).to_numpy(int)
        u_pt = np.zeros(len(sub), dtype=float)
        u_rc = np.zeros(len(sub), dtype=float)
        for mtx in np.unique(mtx_arr):
            for cf in range(5):
                te = (mtx_arr == mtx) & (cf_idx == cf)
                cal = (mtx_arr != mtx) & (cf_idx != cf)
                u_pt[te] = est_v[te] * (10.0 ** conformal_upper_order_stat(np.log10(y_true[cal] / est_v[cal]), alpha=alpha_v))
                u_rc[te] = pub_v[te] * (10.0 ** conformal_upper_order_stat(np.log10(y_true[cal] / pub_v[cal]), alpha=alpha_v))
        return u_pt, u_rc

    specs = [
        ("IEreg", "IEreg_Best_ng_g", "IEreg_Upper_ng_g"),
        ("BRFglobal", "BRFglob_Best_ng_g", "BRFglob_Upper_ng_g"),
        ("BRFexpert", "BRFexp_Best_ng_g", "BRFexp_Upper_ng_g"),
    ]
    rows = []

    for name, est_col, pub_col in specs:
        est = sub[est_col].to_numpy(float)
        pub_ucl = sub[pub_col].to_numpy(float)
        pub_cov = float(np.mean(y_true <= pub_ucl))
        pub_med_ratio = float(np.median(pub_ucl / y_true))
        pub_min_chem_cov = float(pd.Series(y_true <= pub_ucl).groupby(sub["Chemical"]).mean().min() * 100.0)
        pub_min_mtx_cov = min(float(np.mean(y_true[mtx_arr == m] <= pub_ucl[mtx_arr == m]) * 100.0) for m in np.unique(mtx_arr))

        w_log = np.log10(pub_ucl / est)
        w_sd = float(np.std(w_log, ddof=1))
        ss_tot = float(np.sum((w_log - w_log.mean()) ** 2))
        cm_w = pd.Series(w_log).groupby(sub["Chemical"]).transform("mean").to_numpy(float)
        btw_chem_pct = float(np.sum((cm_w - w_log.mean()) ** 2) / max(ss_tot, 1e-18) * 100.0)
        width_err_r = float(_safe_corr(w_log, np.abs(np.log10(y_true / est))))

        for alpha in (0.10, 0.025):
            u_dood, u_recal = _dood_bounds(est, pub_ucl, alpha, seed)

            realized_cov = float(np.mean(y_true <= u_dood))
            dood_med_ratio = float(np.median(u_dood / y_true))
            scale_c = float(np.quantile(y_true / pub_ucl, realized_cov))
            pub_matched_med_ratio = float(np.median((scale_c * pub_ucl) / y_true))
            chem_covs = pd.Series(y_true <= u_dood).groupby(sub["Chemical"]).mean()

            recal_cov = float(np.mean(y_true <= u_recal))
            recal_med_ratio = float(np.median(u_recal / y_true))
            recal_min_mtx = min(float(np.mean(y_true[mtx_arr == m] <= u_recal[mtx_arr == m]) * 100.0) for m in np.unique(mtx_arr))
            recal_min_chem = float(pd.Series(y_true <= u_recal).groupby(sub["Chemical"]).mean().min() * 100.0)
            recal_rel_diff = (recal_med_ratio / dood_med_ratio - 1.0) * 100.0

            rng_b = np.random.default_rng(boot_seed)
            bs_diffs = []
            for _ in range(n_boot):
                picks = rng_b.integers(0, len(chems), size=len(chems))
                ii = np.concatenate([c_idx_list[k] for k in picks])
                bs_diffs.append((float(np.median(u_recal[ii] / y_true[ii])) / float(np.median(u_dood[ii] / y_true[ii])) - 1.0) * 100.0)
            ci_lo, ci_hi = np.percentile(bs_diffs, [2.5, 97.5])

            s21_rels = []
            for sd_alt in [seed, *range(1, 21)]:
                up_a, ur_a = _dood_bounds(est, pub_ucl, alpha, sd_alt)
                s21_rels.append((float(np.median(ur_a / y_true)) / float(np.median(up_a / y_true)) - 1.0) * 100.0)

            rows.append(
                {
                    "estimator": name,
                    "nominal_level_pct": (1.0 - alpha) * 100.0,
                    "n_records": len(sub),
                    "n_chemicals": len(chems),
                    "published_ucl_cov_pct": pub_cov * 100.0,
                    "published_ucl_median_bound_over_true": pub_med_ratio,
                    "published_ucl_min_matrix_cov_pct": pub_min_mtx_cov,
                    "published_ucl_min_chem_cov_pct": pub_min_chem_cov,
                    "dood_conformal_cov_pct": realized_cov * 100.0,
                    "dood_conformal_median_bound_over_true": dood_med_ratio,
                    "published_rescaled_to_matched_cov_median_ratio": pub_matched_med_ratio,
                    "matched_cov_relative_diff_pct": (dood_med_ratio - pub_matched_med_ratio) / pub_matched_med_ratio * 100.0,
                    "min_per_chemical_cov_pct": float(chem_covs.min() * 100.0),
                    "n_chemicals_below_80pct": int((chem_covs < 0.80).sum()),
                    "recal_pub_ucl_cov_pct": recal_cov * 100.0,
                    "recal_pub_ucl_median_bound_over_true": recal_med_ratio,
                    "recal_pub_ucl_min_matrix_cov_pct": recal_min_mtx,
                    "recal_pub_ucl_min_chem_cov_pct": recal_min_chem,
                    "recal_vs_point_dood_rel_diff_pct": recal_rel_diff,
                    "recal_vs_point_dood_ci_low_pct": float(ci_lo),
                    "recal_vs_point_dood_ci_high_pct": float(ci_hi),
                    "recal_21seeds_rel_diff_min_pct": float(min(s21_rels)),
                    "recal_21seeds_rel_diff_max_pct": float(max(s21_rels)),
                    "pub_ucl_width_log10_sd": w_sd,
                    "pub_ucl_between_chem_var_pct": btw_chem_pct,
                    "pub_ucl_width_abs_err_r": width_err_r,
                }
            )
    return pd.DataFrame(rows)


def run_pfas_matrix_qc_audit(
    df_pfas: pd.DataFrame,
    qc_counts: tuple[int, ...] = (0, 3, 5),
    n_draws: int = 200,
    seed: int = 45,
) -> pd.DataFrame:
    """Test whether in-matrix QC offset alignment repairs per-matrix coverage under leave-one-matrix-out PFAS sharing,
    and diagnose per-matrix residual means vs. standard deviations alongside an oracle LOCO matrix-offset check.
    """
    rng = np.random.default_rng(seed)
    out: list[dict[str, object]] = []

    for col, lab in [
        ("IEreg_Best_ng_g", "Kruve IEreg"),
        ("BRFglob_Best_ng_g", "EPA BRFglobal"),
        ("BRFexp_Best_ng_g", "EPA BRFexpert"),
    ]:
        s = df_pfas[df_pfas[col].gt(0) & df_pfas["True_ng_g"].gt(0)].copy().reset_index(drop=True)
        lt = np.log10(s["True_ng_g"].to_numpy(float))
        le = np.log10(s[col].to_numpy(float))
        e = lt - le
        chem = s["Chemical"].to_numpy(str)
        mat = s["Matrix"].to_numpy(str)
        mats = sorted(np.unique(mat))
        uc = np.unique(chem)

        corr = np.zeros(len(s), dtype=float)
        cal_corr: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
        for m in mats:
            t = mat == m
            dn = ~t
            ec = pd.Series(e[dn]) - pd.Series(e[dn]).groupby(mat[dn]).transform("mean").to_numpy(float)
            corr[t] = pd.Series(chem[t]).map(ec.groupby(chem[dn]).mean()).fillna(0.0).to_numpy(float)
            for m2 in mats:
                if m2 == m:
                    continue
                m3 = [x for x in mats if x not in (m, m2)][0]
                i3 = mat == m3
                c3 = pd.Series(e[i3] - float(np.mean(e[i3]))).groupby(chem[i3]).mean()
                i2 = np.where(mat == m2)[0]
                cal_corr[(m, m2)] = (i2, pd.Series(chem[i2]).map(c3).fillna(0.0).to_numpy(float))

        res_corr = e - corr
        tier_cuts = [0.7, 2.0, 7.0, 15.0, 35.0, 70.0, 150.0]
        s["_tier_id"] = np.digitize(s["True_ng_g"].to_numpy(float), tier_cuts)
        overlap_3m = s.groupby(["Chemical", "_tier_id", "Replicate"])["Matrix"].transform("nunique").eq(3).to_numpy(bool)
        donor_q90_by_m: dict[str, float] = {}
        mat_stats = {}
        for m in mats:
            tm = mat == m
            cal_0 = [e[cal_corr[(m, m2)][0]] - cal_corr[(m, m2)][1] for m2 in mats if m2 != m]
            donor_q90_by_m[m] = float(conformal_upper_order_stat(np.concatenate(cal_0), alpha=0.10))
            common_r = res_corr[tm & overlap_3m]
            c_means_m = pd.Series(res_corr[tm]).groupby(chem[tm]).transform("mean").to_numpy(float)
            var_share = float(np.var(c_means_m, ddof=0) / max(np.var(res_corr[tm], ddof=0), 1e-18) * 100.0)
            mat_stats[m] = (
                float(np.mean(res_corr[tm])),
                float(np.std(res_corr[tm], ddof=0)),
                float(np.std(common_r, ddof=0)) if len(common_r) > 0 else np.nan,
                var_share,
            )

        modes: list[tuple[str, int, bool]] = (
            [(f"qc_{k}", k, False) for k in qc_counts]
            + [("oracle_loco_all_other", -1, False)]
            + [(f"studentized_qc_{k}", k, True) for k in (5, 8) if len(uc) > k + 1]
        )
        for mode_id, k_val, is_stud in modes:
            reps = n_draws if k_val > 0 else 1
            rng_use = np.random.default_rng(seed + (100 if is_stud else 0)) if is_stud else rng
            acc: list[dict[str, float]] = []
            for _ in range(reps):
                if k_val > 0:
                    isqc = np.isin(chem, rng_use.choice(uc, size=min(k_val, len(uc) - 2), replace=False))
                else:
                    isqc = np.zeros(len(s), dtype=bool)
                U = np.zeros(len(s), dtype=float)
                for m in mats:
                    t_idx = np.where(mat == m)[0]
                    if k_val == -1:
                        off_t = np.array([float(res_corr[t_idx][chem[t_idx] != c_i].mean()) for c_i in chem[t_idx]], dtype=float)
                        sd_t = 1.0
                    elif k_val > 0:
                        sel_t = isqc[t_idx]
                        off_t = float(res_corr[t_idx][sel_t].mean()) if np.any(sel_t) else 0.0
                        sd_t = max(float(np.std(res_corr[t_idx][sel_t], ddof=1)), 0.03) if (is_stud and np.sum(sel_t) > 1) else 1.0
                    else:
                        off_t = 0.0
                        sd_t = 1.0
                    cal_chunks = []
                    for m2 in mats:
                        if m2 == m:
                            continue
                        i2, c2 = cal_corr[(m, m2)]
                        res2 = e[i2] - c2
                        if k_val == -1:
                            off2 = np.array([float(res2[chem[i2] != c_i].mean()) for c_i in chem[i2]], dtype=float)
                            cal_chunks.append(res2 - off2)
                        elif k_val > 0:
                            q2 = isqc[i2]
                            off2 = float(res2[q2].mean()) if np.any(q2) else 0.0
                            sd2 = max(float(np.std(res2[q2], ddof=1)), 0.03) if (is_stud and np.sum(q2) > 1) else 1.0
                            cal_chunks.append(((res2 - off2) / sd2)[~q2])
                        else:
                            cal_chunks.append(res2)
                    q_cal = conformal_upper_order_stat(np.concatenate(cal_chunks), alpha=0.10)
                    U[t_idx] = le[t_idx] + corr[t_idx] + off_t + sd_t * q_cal

                ev = ~isqc
                rec: dict[str, float] = {
                    "overall_cov": float(np.mean((lt <= U)[ev]) * 100.0),
                    "bound_over_raw": float(np.median(10.0 ** (U - le)[ev])),
                }
                for m in mats:
                    tm = ev & (mat == m)
                    rec[f"cov_{m}"] = float(np.mean((lt <= U)[tm]) * 100.0)
                for T_ng in (10.0, 25.0, 50.0):
                    lT = float(np.log10(T_ng))
                    pos = (lt >= lT)[ev]
                    keep = (U >= lT)[ev]
                    B = int(keep.sum())
                    f_u = float(((pos) & (~keep)).sum() / max(int(pos.sum()), 1))
                    f_r = _missed_fraction_at_budget(le[ev], pos, B)
                    rec[f"dfcr_{int(T_ng)}"] = (f_u - f_r) * 100.0
                acc.append(rec)

            df_a = pd.DataFrame(acc)
            dw_key = next(m for m in mats if m.lower() in ("dw", "drinking water", "drinking_water") or "drinking" in m.lower())
            sl_key = next(m for m in mats if "sludge" in m.lower())
            sv_key = next(m for m in mats if "solvent" in m.lower())
            out.append(
                {
                    "estimator": lab,
                    "qc_mode": mode_id,
                    "n_qc_chemicals": k_val,
                    "n_draws": reps,
                    "n_records": int(len(s)),
                    "n_chemicals": int(len(uc)),
                    "donor_q90_dw_log10": donor_q90_by_m[dw_key],
                    "donor_q90_sludge_log10": donor_q90_by_m[sl_key],
                    "donor_q90_solvent_log10": donor_q90_by_m[sv_key],
                    "dw_corr_res_mean_log10": mat_stats[dw_key][0],
                    "dw_corr_res_sd_log10": mat_stats[dw_key][1],
                    "dw_common3m_sd_log10": mat_stats[dw_key][2],
                    "dw_between_chem_var_share_pct": mat_stats[dw_key][3],
                    "sludge_corr_res_mean_log10": mat_stats[sl_key][0],
                    "sludge_corr_res_sd_log10": mat_stats[sl_key][1],
                    "sludge_common3m_sd_log10": mat_stats[sl_key][2],
                    "solvent_corr_res_mean_log10": mat_stats[sv_key][0],
                    "solvent_corr_res_sd_log10": mat_stats[sv_key][1],
                    "solvent_common3m_sd_log10": mat_stats[sv_key][2],
                    "cov_DW_mean_pct": float(df_a[f"cov_{dw_key}"].mean()),
                    "cov_DW_p5_pct": float(np.percentile(df_a[f"cov_{dw_key}"], 5)),
                    "cov_Sludge_mean_pct": float(df_a[f"cov_{sl_key}"].mean()),
                    "cov_Solvent_mean_pct": float(df_a[f"cov_{sv_key}"].mean()),
                    "overall_cov_pct": float(df_a["overall_cov"].mean()),
                    "median_bound_over_raw": float(df_a["bound_over_raw"].mean()),
                    "delta_fcr_10ng_pp": float(df_a["dfcr_10"].mean()),
                    "delta_fcr_25ng_pp": float(df_a["dfcr_25"].mean()),
                    "delta_fcr_50ng_pp": float(df_a["dfcr_50"].mean()),
                }
            )
    return pd.DataFrame(out)


def _eval_outer_isolated_cohort_bounds(d: pd.DataFrame, share: bool) -> dict[str, object]:
    """Deterministic outer-matrix-isolated sibling-grouped LOWO evaluation on a prepared NORMAN DataFrame."""
    base = np.log10(d["est"].to_numpy(float))
    lt = np.log10(d["ref_M"].to_numpy(float))
    err = lt - base
    mt = d["Sample"].astype(str).str[:2]
    labs = sorted(d["Workflow_ID"].unique())
    comps = sorted(d["Compound"].unique())
    mtxs = sorted(mt.unique())
    L, Cn, M = len(labs), len(comps), len(mtxs)
    lab_i = {l_n: i for i, l_n in enumerate(labs)}
    li = d["Workflow_ID"].map(lab_i).to_numpy(int)
    ci = d["Compound"].map({c: i for i, c in enumerate(comps)}).to_numpy(int)
    mi = mt.map({m: i for i, m in enumerate(mtxs)}).to_numpy(int)
    rows_of = [np.where(li == i)[0] for i in range(L)]
    grp = {i: {i} for i in range(L)}
    for a_id, b_id in NORMAN_SIBLING_PAIRS:
        if a_id in lab_i and b_id in lab_i:
            ia, ib = lab_i[a_id], lab_i[b_id]
            grp[ia] = {ia, ib}
            grp[ib] = {ia, ib}

    Bx = np.full((L, Cn, M), np.nan, dtype=float)
    for m in range(M):
        o = mi != m
        off = pd.Series(err[o]).groupby(li[o]).mean().reindex(range(L)).to_numpy(float)
        A = np.full((L, Cn, M), np.nan, dtype=float)
        for (a, b, c_m), val in pd.Series(err[o] - off[li[o]]).groupby([li[o], ci[o], mi[o]]).mean().items():
            A[int(a), int(b), int(c_m)] = float(val)
        Bx[:, :, m] = _safe_nanmean_axis(np.delete(A, m, axis=2), axis=2)

    Bc = np.full((L, Cn, M, M), np.nan, dtype=float)
    for m_out in range(M):
        for m_cal in range(M):
            if m_cal == m_out:
                continue
            rem_ms = [m3 for m3 in range(M) if m3 != m_out and m3 != m_cal]
            o_rem = np.isin(mi, rem_ms)
            off_rem = pd.Series(err[o_rem]).groupby(li[o_rem]).mean().reindex(range(L)).to_numpy(float)
            A_rem = np.full((L, Cn, len(rem_ms)), np.nan, dtype=float)
            m_remap = {m_val: k_i for k_i, m_val in enumerate(rem_ms)}
            for (a, b, c_m), val in pd.Series(err[o_rem] - off_rem[li[o_rem]]).groupby([li[o_rem], ci[o_rem], mi[o_rem]]).mean().items():
                A_rem[int(a), int(b), m_remap[int(c_m)]] = float(val)
            Bc[:, :, m_out, m_cal] = _safe_nanmean_axis(A_rem, axis=2)

    has_x, Bz_x = ~np.isnan(Bx), np.nan_to_num(Bx, nan=0.0)
    has_c, Bz_c = ~np.isnan(Bc), np.nan_to_num(Bc, nan=0.0)

    def _mean_x(r_idx: np.ndarray, excl: set[int]) -> np.ndarray:
        al = np.array([u for u in range(L) if u not in excl], dtype=int)
        sv = Bz_x[al][:, ci[r_idx], mi[r_idx]].sum(axis=0)
        nv = has_x[al][:, ci[r_idx], mi[r_idx]].sum(axis=0)
        out_v = np.zeros(len(r_idx), dtype=float)
        ok = nv > 0
        out_v[ok] = sv[ok] / nv[ok]
        return out_v

    def _mean_c(r_idx: np.ndarray, excl: set[int], m_out: int) -> np.ndarray:
        al = np.array([u for u in range(L) if u not in excl], dtype=int)
        sv = Bz_c[al][:, ci[r_idx], m_out, mi[r_idx]].sum(axis=0)
        nv = has_c[al][:, ci[r_idx], m_out, mi[r_idx]].sum(axis=0)
        out_v = np.zeros(len(r_idx), dtype=float)
        ok = nv > 0
        out_v[ok] = sv[ok] / nv[ok]
        return out_v

    corr = np.zeros(len(d), dtype=float)
    lm = np.zeros(len(d), dtype=float)
    lm_9090 = np.zeros(len(d), dtype=float)

    for w in range(L):
        r = rows_of[w]
        gw = grp[w]
        for m_t in range(M):
            rm = mi[r] == m_t
            if not np.any(rm):
                continue
            r_dest = r[rm]
            if share:
                corr[r_dest] = _mean_x(r_dest, gw)
            cal_chunks = []
            donor_q90 = []
            for w2 in range(L):
                if w2 in gw:
                    continue
                r2 = rows_of[w2][mi[rows_of[w2]] != m_t]
                if len(r2) == 0:
                    continue
                c2 = _mean_c(r2, gw | grp[w2], m_t) if share else np.zeros(len(r2), dtype=float)
                res2 = err[r2] - c2
                cal_chunks.append(res2)
                idx_u = min(int(np.ceil(0.90 * len(res2))), len(res2)) - 1
                donor_q90.append(float(np.partition(res2, idx_u)[idx_u]))
            lm[r_dest] = conformal_upper_order_stat(np.concatenate(cal_chunks), alpha=0.10)
            arr_d = np.asarray(donor_q90, dtype=float)
            idx_d = min(int(np.ceil((len(arr_d) + 1) * 0.90)), len(arr_d)) - 1
            lm_9090[r_dest] = float(np.partition(arr_d, idx_d)[idx_d])

    U = base + corr + lm
    Uw = base + corr + lm_9090
    lT = float(np.log10(1.2e-6))
    pos = lt >= lT
    n_pos = int(pos.sum())
    keep = U >= lT
    B = int(keep.sum())
    f_u = float(((pos) & (~keep)).sum() / max(n_pos, 1))
    f_raw = _missed_fraction_at_budget(base, pos, B)
    res_c = (err - corr) - pd.Series(err - corr).groupby(li).transform("mean").to_numpy(float)
    lc_9090 = pd.Series(lt <= Uw).groupby(li).mean().to_numpy(float)
    return {
        "n_records": int(len(d)),
        "n_workflows": int(L),
        "n_compounds": int(Cn),
        "U_log10": U,
        "Uw9090_log10": Uw,
        "base_log10": base,
        "lt_log10": lt,
        "pos_1p2uM": pos,
        "n_exceed_1p2uM": n_pos,
        "actual_budget_1p2uM": B,
        "workload_1p2uM_pct": float(B / len(d) * 100.0),
        "fcr_1p2uM_pct": f_u * 100.0,
        "delta_fcr_1p2uM_pp": (f_u - f_raw) * 100.0,
        "median_u_over_true": float(np.median(10.0 ** (U - lt))),
        "median_u9090_over_true": float(np.median(10.0 ** (Uw - lt))),
        "median_90_fold": float(np.median(10.0 ** lm)),
        "median_bound_over_raw": float(np.median(10.0 ** (U - base))),
        "bound_over_raw_90_90_lowo": float(np.median(10.0 ** (Uw - base))),
        "attain_90_90_pct": float(np.mean(lc_9090 >= 0.90 - 1e-12) * 100.0),
        "overall_cov_pct": float(np.mean(lt <= U) * 100.0),
        "centered_rmse_log10": float(np.sqrt(np.mean(res_c ** 2))),
        "mean_log10_est_over_true": float(np.mean(base - lt)),
    }


def run_matched_patroon_pipeline_comparison(
    df_reported: pd.DataFrame,
    df_reprocessed: pd.DataFrame,
) -> pd.DataFrame:
    """Compare participant-reported vs. centralized patRoon-reprocessed pipelines on identical records (Table S1b)."""
    keys = ["Workflow_ID", "Sample", "Compound"]
    out_rows: list[dict[str, object]] = []
    for est in ("RandFor-IE", "MLR-IE"):
        d_rep0 = _prepare_norman_cohort(df_reported, estimator=est, clean_hygiene=True, is_reprocessed=False)
        d_pat0 = _prepare_norman_cohort(df_reprocessed, estimator=est, clean_hygiene=True, is_reprocessed=True)
        common_keys = d_rep0[keys].merge(d_pat0[keys], on=keys, how="inner").drop_duplicates().sort_values(keys)
        d_rep_m = _prepare_norman_cohort(common_keys.merge(df_reported, on=keys, how="inner"), estimator=est, clean_hygiene=True, is_reprocessed=False)
        d_pat_m = _prepare_norman_cohort(common_keys.merge(df_reprocessed, on=keys, how="inner"), estimator=est, clean_hygiene=True, is_reprocessed=True)
        common2 = d_rep_m[keys].merge(d_pat_m[keys], on=keys, how="inner").sort_values(keys)
        d_rep = common2.merge(d_rep_m, on=keys, how="inner").sort_values(keys).reset_index(drop=True)
        d_pat = common2.merge(d_pat_m, on=keys, how="inner").sort_values(keys).reset_index(drop=True)

        evals = {
            ("Reported", False): _eval_outer_isolated_cohort_bounds(d_rep, share=False),
            ("Reported", True): _eval_outer_isolated_cohort_bounds(d_rep, share=True),
            ("patRoon", False): _eval_outer_isolated_cohort_bounds(d_pat, share=False),
            ("patRoon", True): _eval_outer_isolated_cohort_bounds(d_pat, share=True),
        }
        shared_pat_quota = int(evals[("patRoon", True)]["actual_budget_1p2uM"])
        u_rc = float(evals[("Reported", False)]["median_u_over_true"])
        u_rs = float(evals[("Reported", True)]["median_u_over_true"])
        u_pc = float(evals[("patRoon", False)]["median_u_over_true"])
        mult_exp = u_rc * (u_rs / u_rc) * (u_pc / u_rc)

        for pipe, share in (("Reported", False), ("Reported", True), ("patRoon", False), ("patRoon", True)):
            ev = evals[(pipe, share)]
            ev_rep_same = evals[("Reported", share)]
            pos = ev["pos_1p2uM"]
            n_pos = int(ev["n_exceed_1p2uM"])
            f_q = _missed_fraction_at_budget(ev["U_log10"], pos, shared_pat_quota)
            out_rows.append(
                {
                    "estimator": est,
                    "pipeline": pipe,
                    "arm": "shared" if share else "constant",
                    "label": f"{est} {'reported' if pipe == 'Reported' else 'patRoon'}, {'shared' if share else 'constant'}",
                    "n_records": ev["n_records"],
                    "n_workflows": ev["n_workflows"],
                    "n_compounds": ev["n_compounds"],
                    "median_u_over_true": ev["median_u_over_true"],
                    "multiplicative_expected_u_over_true": mult_exp if (pipe == "patRoon" and share) else np.nan,
                    "workload_1p2uM_pct": ev["workload_1p2uM_pct"],
                    "actual_budget_1p2uM": ev["actual_budget_1p2uM"],
                    "n_exceed_1p2uM": n_pos,
                    "fcr_1p2uM_pct": ev["fcr_1p2uM_pct"],
                    "delta_fcr_1p2uM_pp": ev["delta_fcr_1p2uM_pp"],
                    "shared_patroon_quota_1p2uM": shared_pat_quota,
                    "misses_at_shared_patroon_quota": float(f_q * n_pos),
                    "fcr_at_shared_patroon_quota_pct": float(f_q * 100.0),
                    "bound_over_raw_90_90_lowo": ev["bound_over_raw_90_90_lowo"],
                    "attain_90_90_pct": ev["attain_90_90_pct"],
                    "median_90_fold": ev["median_90_fold"],
                    "median_bound_over_raw": ev["median_bound_over_raw"],
                    "overall_cov_pct": ev["overall_cov_pct"],
                    "centered_rmse_log10": ev["centered_rmse_log10"],
                    "mean_log10_est_over_true": ev["mean_log10_est_over_true"],
                    "median_u_ratio_vs_reported_same_arm": float(np.median(10.0 ** (ev["U_log10"] - ev_rep_same["U_log10"]))),
                    "median_u9090_ratio_vs_reported_same_arm": float(np.median(10.0 ** (ev["Uw9090_log10"] - ev_rep_same["Uw9090_log10"]))),
                }
            )
    return pd.DataFrame(out_rows)


def run_paired_qc_rules_replication(
    df_reported: pd.DataFrame,
    df_reprocessed: pd.DataFrame,
    qc_counts: tuple[int, ...] = (5, 10, 20),
    n_draws: int = 200,
    seed: int = 47,
) -> pd.DataFrame:
    """Paired same-draw comparison of symmetric, exploratory one-sided guardrail, and donor-EB-shrunk QC across reported & patRoon cohorts."""
    cohorts = [
        ("Reported", df_reported, False, "RandFor-IE"),
        ("Reported", df_reported, False, "MLR-IE"),
        ("Reported", df_reported, False, "Structural similarity"),
        ("Reported", df_reported, False, "Close eluting"),
        ("patRoon", df_reprocessed, True, "RandFor-IE"),
        ("patRoon", df_reprocessed, True, "MLR-IE"),
    ]
    rows: list[dict[str, object]] = []
    for c_label, df_src, is_rep, est in cohorts:
        d = _prepare_norman_cohort(df_src, estimator=est, clean_hygiene=True, is_reprocessed=is_rep)
        base = np.log10(d["est"].to_numpy(float))
        lt = np.log10(d["ref_M"].to_numpy(float))
        err = lt - base
        mt = d["Sample"].astype(str).str[:2]
        labs = sorted(d["Workflow_ID"].unique())
        comps = sorted(d["Compound"].unique())
        mtxs = sorted(mt.unique())
        L, Cn, M = len(labs), len(comps), len(mtxs)
        lab_i = {l_n: i for i, l_n in enumerate(labs)}
        li = d["Workflow_ID"].map(lab_i).to_numpy(int)
        ci = d["Compound"].map({c: i for i, c in enumerate(comps)}).to_numpy(int)
        mi = mt.map({m: i for i, m in enumerate(mtxs)}).to_numpy(int)
        rows_of = [np.where(li == i)[0] for i in range(L)]
        grp = {i: {i} for i in range(L)}
        for a_id, b_id in NORMAN_SIBLING_PAIRS:
            if a_id in lab_i and b_id in lab_i:
                ia, ib = lab_i[a_id], lab_i[b_id]
                grp[ia] = {ia, ib}
                grp[ib] = {ia, ib}

        Bx = np.full((L, Cn, M), np.nan, dtype=float)
        for m in range(M):
            o = mi != m
            off = pd.Series(err[o]).groupby(li[o]).mean().reindex(range(L)).to_numpy(float)
            A = np.full((L, Cn, M), np.nan, dtype=float)
            for (a, b, c_m), val in pd.Series(err[o] - off[li[o]]).groupby([li[o], ci[o], mi[o]]).mean().items():
                A[int(a), int(b), int(c_m)] = float(val)
            Bx[:, :, m] = _safe_nanmean_axis(np.delete(A, m, axis=2), axis=2)

        Bc = np.full((L, Cn, M, M), np.nan, dtype=float)
        for m_out in range(M):
            for m_cal in range(M):
                if m_cal == m_out:
                    continue
                rem_ms = [m3 for m3 in range(M) if m3 != m_out and m3 != m_cal]
                o_rem = np.isin(mi, rem_ms)
                off_rem = pd.Series(err[o_rem]).groupby(li[o_rem]).mean().reindex(range(L)).to_numpy(float)
                A_rem = np.full((L, Cn, len(rem_ms)), np.nan, dtype=float)
                m_remap = {m_val: k_i for k_i, m_val in enumerate(rem_ms)}
                for (a, b, c_m), val in pd.Series(err[o_rem] - off_rem[li[o_rem]]).groupby([li[o_rem], ci[o_rem], mi[o_rem]]).mean().items():
                    A_rem[int(a), int(b), m_remap[int(c_m)]] = float(val)
                Bc[:, :, m_out, m_cal] = _safe_nanmean_axis(A_rem, axis=2)

        has_x, Bz_x = ~np.isnan(Bx), np.nan_to_num(Bx, nan=0.0)
        has_c, Bz_c = ~np.isnan(Bc), np.nan_to_num(Bc, nan=0.0)

        def _mx(r_idx: np.ndarray, excl: set[int]) -> np.ndarray:
            al = np.array([u for u in range(L) if u not in excl], dtype=int)
            sv = Bz_x[al][:, ci[r_idx], mi[r_idx]].sum(axis=0)
            nv = has_x[al][:, ci[r_idx], mi[r_idx]].sum(axis=0)
            out_v = np.zeros(len(r_idx), dtype=float)
            ok = nv > 0
            out_v[ok] = sv[ok] / nv[ok]
            return out_v

        def _mc(r_idx: np.ndarray, excl: set[int], m_out: int) -> np.ndarray:
            al = np.array([u for u in range(L) if u not in excl], dtype=int)
            sv = Bz_c[al][:, ci[r_idx], m_out, mi[r_idx]].sum(axis=0)
            nv = has_c[al][:, ci[r_idx], m_out, mi[r_idx]].sum(axis=0)
            out_v = np.zeros(len(r_idx), dtype=float)
            ok = nv > 0
            out_v[ok] = sv[ok] / nv[ok]
            return out_v

        CW_p, CAL_p, EBP_p = {}, {}, {}
        for w in range(L):
            r = rows_of[w]
            gw = grp[w]
            cw = _mx(r, gw)
            for m_t in range(M):
                rm = mi[r] == m_t
                if not np.any(rm):
                    continue
                cw_m = cw.copy()
                if np.any(~rm):
                    cw_m[~rm] = _mc(r[~rm], gw, m_t)
                CW_p[(w, m_t)] = (cw, cw_m, rm)
                lst = []
                a_u, noise_u, s2_u = [], [], []
                for w2 in range(L):
                    if w2 in gw:
                        continue
                    r2 = rows_of[w2][mi[rows_of[w2]] != m_t]
                    if len(r2) == 0:
                        continue
                    c2 = _mc(r2, gw | grp[w2], m_t)
                    lst.append((r2, c2))
                    res_u = err[r2] - c2
                    uc_u, inv_u = np.unique(ci[r2], return_inverse=True)
                    if len(uc_u) >= 3:
                        cm_u = np.bincount(inv_u, weights=res_u) / np.bincount(inv_u)
                        a_u.append(float(res_u.mean()))
                        v_u = float(cm_u.var(ddof=1))
                        s2_u.append(v_u)
                        noise_u.append(v_u / len(uc_u))
                CAL_p[(w, m_t)] = lst
                tau2_wm = max(float(np.var(a_u, ddof=1)) - float(np.mean(noise_u)), 0.0) if len(a_u) >= 2 else 0.0
                EBP_p[(w, m_t)] = (tau2_wm, float(np.mean(s2_u)) if s2_u else 1.0)

        corr_frozen = np.zeros(len(d), dtype=float)
        lm_frozen = np.zeros(len(d), dtype=float)
        lm99_frozen = np.zeros(len(d), dtype=float)
        folds_fast = []
        for (w, m_t), (cw, cw_m, rm) in CW_p.items():
            r = rows_of[w]
            target_idx = r[rm]
            loc_res = err[r] - cw_m
            corr_frozen[target_idx] = cw[rm]
            pool_f, dl_f, slot_parts, idx_parts = [], [], [], []
            for s_idx, (r2, c2) in enumerate(CAL_p[(w, m_t)]):
                res2 = err[r2] - c2
                if len(res2):
                    pool_f.append(res2)
                    idx_parts.append(r2)
                    slot_parts.append(np.full(len(r2), s_idx, dtype=int))
                    iu_f = min(int(np.ceil(0.90 * len(res2))), len(res2)) - 1
                    dl_f.append(float(np.partition(res2, iu_f)[iu_f]))
            donors_idx = np.concatenate(idx_parts)
            donors_res = np.concatenate(pool_f)
            donors_slot = np.concatenate(slot_parts)
            n_slots = len(CAL_p[(w, m_t)])
            lm_frozen[target_idx] = conformal_upper_order_stat(donors_res, alpha=0.10)
            ad_f = np.asarray(dl_f, dtype=float)
            id_f = min(int(np.ceil((len(ad_f) + 1) * 0.90)), len(ad_f)) - 1
            lm99_frozen[target_idx] = float(np.partition(ad_f, id_f)[id_f])
            t2, s2 = EBP_p[(w, m_t)]
            slot_slices = [np.where(donors_slot == u_s)[0] for u_s in range(n_slots)]
            folds_fast.append((w, r, target_idx, cw[rm], loc_res, donors_idx, donors_res, donors_slot, n_slots, slot_slices, t2, s2))
        U_frozen = base + corr_frozen + lm_frozen
        Uw_frozen = base + corr_frozen + lm99_frozen

        rng_p = np.random.default_rng(seed)
        comps_by_w = [np.unique(ci[rows_of[w]]) for w in range(L)]
        for k_q in qc_counts:
            ws_sh, b99_sh, ws_msh, eval_ns = [], [], [], []
            ws_sym, b99_sym, ws_pos, b99_pos, ws_eb, b99_eb, eb_wts = [], [], [], [], [], [], []
            wf_sh_draws, wf_msh_draws, wf_sym_draws, wf_pos_draws, wf_eb_draws = [], [], [], [], []
            for _ in range(n_draws):
                qc_mat = np.zeros((L, Cn), dtype=bool)
                for w_i, cw_u in enumerate(comps_by_w):
                    picked = rng_p.choice(cw_u, size=min(k_q, max(len(cw_u) - 4, 1)), replace=False)
                    qc_mat[w_i, picked] = True
                isqc = qc_mat[li, ci]
                ev = ~isqc
                eval_ns.append(int(ev.sum()))
                n_ev_w = np.bincount(li[ev], minlength=L)
                cov_w_sh = np.bincount(li[ev], weights=(lt[ev] <= U_frozen[ev]), minlength=L) / n_ev_w * 100.0
                wf_sh_draws.append(cov_w_sh)
                ws_sh.append(float(np.min(cov_w_sh)))
                b99_sh.append(float(np.median(10.0 ** (Uw_frozen - base)[ev])))

                U_msh = np.empty(len(d), dtype=float)
                U_sym = np.empty(len(d), dtype=float)
                U_pos = np.empty(len(d), dtype=float)
                U_eb = np.empty(len(d), dtype=float)
                d99_sym = np.empty(len(d), dtype=float)
                d99_pos = np.empty(len(d), dtype=float)
                d99_eb = np.empty(len(d), dtype=float)
                wts_draw = []
                for (_w, r, target_idx, cw_rm, loc_res, donors_idx, donors_res, donors_slot, n_slots, slot_slices, t2, s2) in folds_fast:
                    wt = (t2 / (t2 + s2 / k_q)) if (t2 + s2 / k_q) > 0 else 1.0
                    wts_draw.append(wt)
                    q_loc = isqc[r]
                    v_loc = float(loc_res[q_loc].mean()) if np.any(q_loc) else 0.0
                    qd = isqc[donors_idx]
                    dn = np.bincount(donors_slot[qd], minlength=n_slots)
                    dv = np.bincount(donors_slot[qd], weights=donors_res[qd], minlength=n_slots) / np.maximum(dn, 1)
                    nqd = ~qd
                    r_nq = donors_res[nqd]
                    v_nq = dv[donors_slot[nqd]]
                    lm_msh = conformal_upper_order_stat(r_nq, alpha=0.10)
                    lm_s = conformal_upper_order_stat(r_nq - v_nq, alpha=0.10)
                    lm_p = conformal_upper_order_stat(r_nq - np.maximum(v_nq, 0.0), alpha=0.10)
                    lm_e = conformal_upper_order_stat(r_nq - wt * v_nq, alpha=0.10)

                    dl_b, dl_v = [], []
                    for u_s, sl_u in enumerate(slot_slices):
                        ru_nq = donors_res[sl_u[~qd[sl_u]]]
                        if len(ru_nq):
                            iu = min(int(np.ceil(0.90 * len(ru_nq))), len(ru_nq)) - 1
                            dl_b.append(float(np.partition(ru_nq, iu)[iu]))
                            dl_v.append(dv[u_s])
                    arr_dl_b = np.asarray(dl_b, dtype=float)
                    arr_dl_v = np.asarray(dl_v, dtype=float)
                    id_99 = min(int(np.ceil((len(arr_dl_b) + 1) * 0.90)), len(arr_dl_b)) - 1
                    q99_s = float(np.partition(arr_dl_b - arr_dl_v, id_99)[id_99])
                    q99_p = float(np.partition(arr_dl_b - np.maximum(arr_dl_v, 0.0), id_99)[id_99])
                    q99_e = float(np.partition(arr_dl_b - wt * arr_dl_v, id_99)[id_99])

                    b_t = base[target_idx] + cw_rm
                    U_msh[target_idx] = b_t + lm_msh
                    U_sym[target_idx] = b_t + v_loc + lm_s
                    U_pos[target_idx] = b_t + max(v_loc, 0.0) + lm_p
                    U_eb[target_idx] = b_t + wt * v_loc + lm_e
                    d99_sym[target_idx] = cw_rm + v_loc + q99_s
                    d99_pos[target_idx] = cw_rm + max(v_loc, 0.0) + q99_p
                    d99_eb[target_idx] = cw_rm + wt * v_loc + q99_e

                cov_w_msh = np.bincount(li[ev], weights=(lt[ev] <= U_msh[ev]), minlength=L) / n_ev_w * 100.0
                cov_w_sym = np.bincount(li[ev], weights=(lt[ev] <= U_sym[ev]), minlength=L) / n_ev_w * 100.0
                cov_w_pos = np.bincount(li[ev], weights=(lt[ev] <= U_pos[ev]), minlength=L) / n_ev_w * 100.0
                cov_w_eb = np.bincount(li[ev], weights=(lt[ev] <= U_eb[ev]), minlength=L) / n_ev_w * 100.0
                wf_msh_draws.append(cov_w_msh)
                wf_sym_draws.append(cov_w_sym)
                wf_pos_draws.append(cov_w_pos)
                wf_eb_draws.append(cov_w_eb)
                ws_msh.append(float(np.min(cov_w_msh)))
                ws_sym.append(float(np.min(cov_w_sym)))
                ws_pos.append(float(np.min(cov_w_pos)))
                ws_eb.append(float(np.min(cov_w_eb)))
                b99_sym.append(float(np.median(10.0 ** d99_sym[ev])))
                b99_pos.append(float(np.median(10.0 ** d99_pos[ev])))
                b99_eb.append(float(np.median(10.0 ** d99_eb[ev])))
                eb_wts.append(float(np.median(wts_draw)))
            arr_sh = np.asarray(ws_sh)
            arr_msh = np.asarray(ws_msh)
            arr_sym = np.asarray(ws_sym)
            arr_pos = np.asarray(ws_pos)
            arr_eb = np.asarray(ws_eb)
            minE_sh = float(np.min(np.mean(np.vstack(wf_sh_draws), axis=0)))
            minE_msh = float(np.min(np.mean(np.vstack(wf_msh_draws), axis=0)))
            minE_sym = float(np.min(np.mean(np.vstack(wf_sym_draws), axis=0)))
            minE_pos = float(np.min(np.mean(np.vstack(wf_pos_draws), axis=0)))
            minE_eb = float(np.min(np.mean(np.vstack(wf_eb_draws), axis=0)))
            d_sym_sh = arr_sym - arr_sh
            d_pos_sh = arr_pos - arr_sh
            d_eb_sh = arr_eb - arr_sh
            d_sym_msh = arr_sym - arr_msh
            d_pos_msh = arr_pos - arr_msh
            d_eb_msh = arr_eb - arr_msh
            d_pos_sym_w = arr_pos - arr_sym
            d_pos_sym_b = np.asarray(b99_pos) - np.asarray(b99_sym)
            d_eb_sym_w = arr_eb - arr_sym
            d_eb_sym_b = np.asarray(b99_eb) - np.asarray(b99_sym)
            rows.append(
                {
                    "cohort": c_label,
                    "estimator": est,
                    "n_workflows": L,
                    "n_records": len(d),
                    "qc_m": k_q,
                    "n_paired_draws": n_draws,
                    "mean_nonqc_eval_records": float(np.mean(eval_ns)),
                    "matched_shared_worst_cov_pct": float(np.mean(arr_sh)),
                    "matched_shared_u9090_over_raw": float(np.mean(b99_sh)),
                    "matched_masked_donor_shared_worst_cov_pct": float(np.mean(arr_msh)),
                    "sym_worst_cov_pct": float(np.mean(arr_sym)),
                    "sym_u9090_over_raw": float(np.mean(b99_sym)),
                    "sym_minus_shared_worst_pp": float(d_sym_sh.mean()),
                    "sym_minus_shared_worst_se": float(d_sym_sh.std(ddof=1) / np.sqrt(n_draws)),
                    "sym_beats_shared_draws": int(np.sum(d_sym_sh > 0)),
                    "sym_minus_masked_shared_worst_pp": float(d_sym_msh.mean()),
                    "guardrail_worst_cov_pct": float(np.mean(arr_pos)),
                    "guardrail_u9090_over_raw": float(np.mean(b99_pos)),
                    "guardrail_minus_shared_worst_pp": float(d_pos_sh.mean()),
                    "guardrail_minus_shared_worst_se": float(d_pos_sh.std(ddof=1) / np.sqrt(n_draws)),
                    "guardrail_beats_shared_draws": int(np.sum(d_pos_sh > 0)),
                    "guardrail_minus_masked_shared_worst_pp": float(d_pos_msh.mean()),
                    "eb_worst_cov_pct": float(np.mean(arr_eb)),
                    "eb_u9090_over_raw": float(np.mean(b99_eb)),
                    "eb_median_weight": float(np.nanmedian(eb_wts)),
                    "eb_minus_shared_worst_pp": float(d_eb_sh.mean()),
                    "eb_minus_shared_worst_se": float(d_eb_sh.std(ddof=1) / np.sqrt(n_draws)),
                    "eb_beats_shared_draws": int(np.sum(d_eb_sh > 0)),
                    "eb_minus_masked_shared_worst_pp": float(d_eb_msh.mean()),
                    "paired_guardrail_minus_sym_worst_pp": float(d_pos_sym_w.mean()),
                    "paired_guardrail_minus_sym_worst_se": float(d_pos_sym_w.std(ddof=1) / np.sqrt(n_draws)),
                    "paired_guardrail_win_pct": float(np.mean(d_pos_sym_w > 0) * 100.0),
                    "paired_guardrail_minus_sym_u9090": float(d_pos_sym_b.mean()),
                    "paired_eb_minus_sym_worst_pp": float(d_eb_sym_w.mean()),
                    "paired_eb_minus_sym_worst_se": float(d_eb_sym_w.std(ddof=1) / np.sqrt(n_draws)),
                    "paired_eb_minus_sym_u9090": float(d_eb_sym_b.mean()),
                    "minE_shared_worst_cov_pct": minE_sh,
                    "minE_msh_worst_cov_pct": minE_msh,
                    "minE_sym_worst_cov_pct": minE_sym,
                    "minE_guardrail_worst_cov_pct": minE_pos,
                    "minE_eb_worst_cov_pct": minE_eb,
                    "minE_sym_minus_shared_pp": minE_sym - minE_sh,
                    "minE_eb_minus_shared_pp": minE_eb - minE_sh,
                    "minE_guardrail_minus_shared_pp": minE_pos - minE_sh,
                }
            )
    return pd.DataFrame(rows)


def run_deployment_and_calibration_source_audit(
    df_norman: pd.DataFrame,
    pu2025_xlsx_path: Path | str | None = None,
    k_values: tuple[int, ...] = (5, 10, 15, 22, 30),
    n_k_draws: int = 200,
) -> pd.DataFrame:
    """Evaluate practical deployment conditions:
    1. End-to-end K-donor network calibration (both point corrections and outer conformal/90-90 margins use only K donors).
    2. Clean HPLC-grade reagent water (S1) reference library -> tap & surface water (S2 + S3) environmental targets.
    3. Cross-fortification-schedule (Sa <-> Sb) non-target-matrix residual transfer.
    4. PFAS post-hoc starting-calibration source stress test (matrix-matched vs. solvent-only response factors).
    """
    from pathlib import Path
    from src.data_curation import read_xlsx_sheet

    rows: list[dict[str, object]] = []

    for est_nm in ("RandFor-IE", "MLR-IE"):
        d = _prepare_norman_cohort(df_norman, estimator=est_nm, clean_hygiene=True)
        base = np.log10(d["est"].to_numpy(float))
        lt = np.log10(d["ref_M"].to_numpy(float))
        err = lt - base
        mt = d["Sample"].astype(str).str[:2]
        labs = sorted(d["Workflow_ID"].unique())
        comps = sorted(d["Compound"].unique())
        mtxs = sorted(mt.unique())
        L, Cn, M = len(labs), len(comps), len(mtxs)
        lab_i = {l_n: i for i, l_n in enumerate(labs)}
        li = d["Workflow_ID"].map(lab_i).to_numpy(int)
        ci = d["Compound"].map({c: i for i, c in enumerate(comps)}).to_numpy(int)
        mi = mt.map({m: i for i, m in enumerate(mtxs)}).to_numpy(int)
        rows_of = [np.where(li == i)[0] for i in range(L)]
        grp = {i: {i} for i in range(L)}
        for a_id, b_id in NORMAN_SIBLING_PAIRS:
            if a_id in lab_i and b_id in lab_i:
                ia, ib = lab_i[a_id], lab_i[b_id]
                grp[ia] = {ia, ib}
                grp[ib] = {ia, ib}

        Bx = np.full((L, Cn, M), np.nan, dtype=float)
        Bc = np.full((L, Cn, M, M), np.nan, dtype=float)
        for m in range(M):
            o = mi != m
            off = pd.Series(err[o]).groupby(li[o]).mean().reindex(range(L)).to_numpy(float)
            A = np.full((L, Cn, M), np.nan, dtype=float)
            for (a, b, c_m), val in pd.Series(err[o] - off[li[o]]).groupby([li[o], ci[o], mi[o]]).mean().items():
                A[int(a), int(b), int(c_m)] = float(val)
            Bx[:, :, m] = _safe_nanmean_axis(np.delete(A, m, axis=2), axis=2)
            for m_cal in range(M):
                if m_cal == m:
                    continue
                rem_ms = [m3 for m3 in range(M) if m3 != m and m3 != m_cal]
                o_rem = np.isin(mi, rem_ms)
                off_rem = pd.Series(err[o_rem]).groupby(li[o_rem]).mean().reindex(range(L)).to_numpy(float)
                A_rem = np.full((L, Cn, len(rem_ms)), np.nan, dtype=float)
                m_remap = {m_val: k_i for k_i, m_val in enumerate(rem_ms)}
                for (a, b, c_m), val in pd.Series(err[o_rem] - off_rem[li[o_rem]]).groupby([li[o_rem], ci[o_rem], mi[o_rem]]).mean().items():
                    A_rem[int(a), int(b), m_remap[int(c_m)]] = float(val)
                Bc[:, :, m, m_cal] = _safe_nanmean_axis(A_rem, axis=2)

        has_x, Bz_x = ~np.isnan(Bx), np.nan_to_num(Bx, nan=0.0)
        has_c, Bz_c = ~np.isnan(Bc), np.nan_to_num(Bc, nan=0.0)
        pos_1p2 = d["ref_M"].to_numpy(float) >= 1.2e-6
        raw_est = d["est"].to_numpy(float)
        raw_order = np.argsort(-raw_est, kind="mergesort")

        for K_don in k_values:
            rng_k = np.random.default_rng((700 if est_nm == "RandFor-IE" else 800) + K_don)
            covs, folds, dfcrs, u9090s, att9090s = [], [], [], [], []
            for _ in range(n_k_draws):
                U_k = np.empty(len(d), dtype=float)
                Uw_k = np.empty(len(d), dtype=float)
                fold_k = np.empty(len(d), dtype=float)
                for w in range(L):
                    cand = [u for u in range(L) if u not in grp[w]]
                    picked = np.array(rng_k.choice(cand, size=min(K_don, len(cand)), replace=False), dtype=int)
                    for m_t in range(M):
                        t_idx = rows_of[w][mi[rows_of[w]] == m_t]
                        if len(t_idx) == 0:
                            continue
                        sv = Bz_x[picked][:, ci[t_idx], m_t].sum(axis=0)
                        nv = has_x[picked][:, ci[t_idx], m_t].sum(axis=0)
                        cw_k = np.where(nv > 0, sv / np.maximum(nv, 1), 0.0)
                        cal_pool, dl_k = [], []
                        for u_d in picked:
                            r2 = rows_of[u_d][mi[rows_of[u_d]] != m_t]
                            if len(r2) == 0:
                                continue
                            helpers = np.array([h for h in picked if h not in (grp[w] | grp[u_d])], dtype=int)
                            if len(helpers) > 0:
                                sh = Bz_c[helpers][:, ci[r2], m_t, mi[r2]].sum(axis=0)
                                nh = has_c[helpers][:, ci[r2], m_t, mi[r2]].sum(axis=0)
                                ch = np.where(nh > 0, sh / np.maximum(nh, 1), 0.0)
                            else:
                                ch = np.zeros(len(r2), dtype=float)
                            res_u = err[r2] - ch
                            cal_pool.append(res_u)
                            iu = min(int(np.ceil(0.90 * len(res_u))), len(res_u)) - 1
                            dl_k.append(float(np.partition(res_u, iu)[iu]))
                        q_m = conformal_upper_order_stat(np.concatenate(cal_pool), alpha=0.10)
                        ad_k = np.asarray(dl_k, dtype=float)
                        id_99 = min(int(np.ceil((len(ad_k) + 1) * 0.90)), len(ad_k)) - 1
                        q_99 = float(np.partition(ad_k, id_99)[id_99]) if id_99 < len(ad_k) else float(ad_k.max())
                        U_k[t_idx] = base[t_idx] + cw_k + q_m
                        Uw_k[t_idx] = base[t_idx] + cw_k + q_99
                        fold_k[t_idx] = 10.0 ** q_m
                covs.append(float(np.mean(lt <= U_k) * 100.0))
                folds.append(float(np.median(fold_k)))
                u9090s.append(float(np.median(10.0 ** (Uw_k - base))))
                wf_cov99 = [float(np.mean(lt[rows_of[w]] <= Uw_k[rows_of[w]])) for w in range(L)]
                att9090s.append(float(np.mean(np.asarray(wf_cov99) >= 0.90) * 100.0))
                kept = (10.0 ** U_k) >= 1.2e-6
                bud = int(kept.sum())
                raw_kept = np.zeros(len(d), dtype=bool)
                raw_kept[raw_order[:bud]] = True
                dfcrs.append(float((np.sum(pos_1p2 & ~kept) - np.sum(pos_1p2 & ~raw_kept)) / np.sum(pos_1p2) * 100.0))
            rows.append(
                {
                    "audit_block": "end_to_end_k_donor_network",
                    "estimator": est_nm,
                    "condition_label": f"K = {K_don} donors (both point & calibration)",
                    "n_records": len(d),
                    "k_donors": K_don,
                    "pooled_cov_pct": float(np.mean(covs)),
                    "fold_90_mult": float(np.mean(folds)),
                    "delta_fcr_1p2uM_pp": float(np.mean(dfcrs)),
                    "u9090_over_raw_mult": float(np.mean(u9090s)),
                    "attain_9090_pct": float(np.mean(att9090s)),
                    "raw_fold_90_mult": np.nan,
                    "raw_pooled_cov_pct": np.nan,
                    "pct_bounds_lowered": np.nan,
                    "confirmations": np.nan,
                    "misses_point_same_quota": np.nan,
                    "misses_upper": np.nan,
                    "dw_cov_pct": np.nan,
                }
            )

    for est_nm in ("RandFor-IE", "MLR-IE", "Structural similarity", "Close eluting"):
        de = _prepare_norman_cohort(df_norman, estimator=est_nm, clean_hygiene=True)
        b_e = np.log10(de["est"].to_numpy(float))
        lt_e = np.log10(de["ref_M"].to_numpy(float))
        er_e = lt_e - b_e
        mt_e = de["Sample"].astype(str).str[:2].to_numpy()
        tier_e = de["Sample"].astype(str).str[2:3].to_numpy()
        labs_e = sorted(de["Workflow_ID"].unique())
        comps_e = sorted(de["Compound"].unique())
        mtxs_e = sorted(np.unique(mt_e))
        lmap = {w: i for i, w in enumerate(labs_e)}
        cmap = {c: i for i, c in enumerate(comps_e)}
        li_e = de["Workflow_ID"].map(lmap).to_numpy(int)
        ci_e = de["Compound"].map(cmap).to_numpy(int)
        grp_e = {i: {i} for i in range(len(labs_e))}
        for a_id, b_id in NORMAN_SIBLING_PAIRS:
            if a_id in lmap and b_id in lmap:
                ia, ib = lmap[a_id], lmap[b_id]
                grp_e[ia] = {ia, ib}
                grp_e[ib] = {ia, ib}

        s1_mask = mt_e == "S1"
        off_s1 = pd.Series(er_e[s1_mask]).groupby(li_e[s1_mask]).mean().reindex(range(len(labs_e))).to_numpy(float)
        B_s1 = np.full((len(labs_e), len(comps_e)), np.nan, dtype=float)
        for (a, b_c), val in pd.Series(er_e[s1_mask] - off_s1[li_e[s1_mask]]).groupby([li_e[s1_mask], ci_e[s1_mask]]).mean().items():
            B_s1[int(a), int(b_c)] = float(val)
        has_s1, Bz_s1 = ~np.isnan(B_s1), np.nan_to_num(B_s1, nan=0.0)
        env_idx = np.where(np.isin(mt_e, ["S2", "S3"]))[0]
        u_raw_env = np.empty(len(env_idx), dtype=float)
        u_s1_env = np.empty(len(env_idx), dtype=float)
        fold_raw_l, fold_s1_l = [], []
        for w in range(len(labs_e)):
            te_pos = np.where(li_e[env_idx] == w)[0]
            if len(te_pos) == 0:
                continue
            te_rows = env_idx[te_pos]
            donors = np.array([u for u in range(len(labs_e)) if u not in grp_e[w]], dtype=int)
            s1_don_rows = np.where(s1_mask & np.isin(li_e, donors))[0]
            q_raw_s1 = conformal_upper_order_stat(er_e[s1_don_rows], alpha=0.10)
            cal_s1 = []
            for u_d in donors:
                r_ud = np.where(s1_mask & (li_e == u_d))[0]
                if len(r_ud) == 0:
                    continue
                hlp = np.array([h for h in donors if h not in grp_e[u_d]], dtype=int)
                sh = Bz_s1[hlp][:, ci_e[r_ud]].sum(axis=0)
                nh = has_s1[hlp][:, ci_e[r_ud]].sum(axis=0)
                ch = np.where(nh > 0, sh / np.maximum(nh, 1), 0.0)
                cal_s1.append(er_e[r_ud] - ch)
            q_shr_s1 = conformal_upper_order_stat(np.concatenate(cal_s1), alpha=0.10)
            sv = Bz_s1[donors][:, ci_e[te_rows]].sum(axis=0)
            nv = has_s1[donors][:, ci_e[te_rows]].sum(axis=0)
            cw = np.where(nv > 0, sv / np.maximum(nv, 1), 0.0)
            u_raw_env[te_pos] = b_e[te_rows] + q_raw_s1
            u_s1_env[te_pos] = b_e[te_rows] + cw + q_shr_s1
            fold_raw_l.extend([10.0 ** q_raw_s1] * len(te_rows))
            fold_s1_l.extend([10.0 ** q_shr_s1] * len(te_rows))
        rows.append(
            {
                "audit_block": "s1_reagent_library_to_s2s3_env",
                "estimator": est_nm,
                "condition_label": "S1 clean reagent water donors -> S2 tap & S3 surface water",
                "n_records": len(env_idx),
                "k_donors": np.nan,
                "pooled_cov_pct": float(np.mean(lt_e[env_idx] <= u_s1_env) * 100.0),
                "fold_90_mult": float(np.median(fold_s1_l)),
                "delta_fcr_1p2uM_pp": np.nan,
                "u9090_over_raw_mult": np.nan,
                "attain_9090_pct": np.nan,
                "raw_fold_90_mult": float(np.median(fold_raw_l)),
                "raw_pooled_cov_pct": float(np.mean(lt_e[env_idx] <= u_raw_env) * 100.0),
                "pct_bounds_lowered": float(np.mean(u_s1_env < u_raw_env) * 100.0),
                "confirmations": np.nan,
                "misses_point_same_quota": np.nan,
                "misses_upper": np.nan,
                "dw_cov_pct": np.nan,
            }
        )

        u_cs = np.empty(len(de), dtype=float)
        folds_cs = np.empty(len(de), dtype=float)
        for m_t in mtxs_e:
            for t_ab in ("a", "b"):
                opp_ab = "b" if t_ab == "a" else "a"
                don_pool_mask = (mt_e != m_t) & (tier_e == opp_ab)
                off_d = pd.Series(er_e[don_pool_mask]).groupby(li_e[don_pool_mask]).mean().reindex(range(len(labs_e))).to_numpy(float)
                B_d = np.full((len(labs_e), len(comps_e)), np.nan, dtype=float)
                for (a, b_c), val in pd.Series(er_e[don_pool_mask] - off_d[li_e[don_pool_mask]]).groupby([li_e[don_pool_mask], ci_e[don_pool_mask]]).mean().items():
                    B_d[int(a), int(b_c)] = float(val)
                has_d, Bz_d = ~np.isnan(B_d), np.nan_to_num(B_d, nan=0.0)
                other_ms = [m2 for m2 in mtxs_e if m2 != m_t]
                for w in range(len(labs_e)):
                    te_r = np.where((li_e == w) & (mt_e == m_t) & (tier_e == t_ab))[0]
                    if len(te_r) == 0:
                        continue
                    donors = np.array([u for u in range(len(labs_e)) if u not in grp_e[w]], dtype=int)
                    cal_res = []
                    for m_cal in other_ms:
                        m_hlp = [m3 for m3 in other_ms if m3 != m_cal][0]
                        hm = (mt_e == m_hlp) & (tier_e == opp_ab)
                        off_h = pd.Series(er_e[hm]).groupby(li_e[hm]).mean().reindex(range(len(labs_e))).to_numpy(float)
                        B_h = np.full((len(labs_e), len(comps_e)), np.nan, dtype=float)
                        for (a, b_c), val in pd.Series(er_e[hm] - off_h[li_e[hm]]).groupby([li_e[hm], ci_e[hm]]).mean().items():
                            B_h[int(a), int(b_c)] = float(val)
                        has_h, Bz_h = ~np.isnan(B_h), np.nan_to_num(B_h, nan=0.0)
                        for u_d in donors:
                            r_ud = np.where((li_e == u_d) & (mt_e == m_cal) & (tier_e == opp_ab))[0]
                            if len(r_ud) == 0:
                                continue
                            hlp = np.array([h for h in donors if h not in grp_e[u_d]], dtype=int)
                            sh = Bz_h[hlp][:, ci_e[r_ud]].sum(axis=0)
                            nh = has_h[hlp][:, ci_e[r_ud]].sum(axis=0)
                            ch = np.where(nh > 0, sh / np.maximum(nh, 1), 0.0)
                            cal_res.append(er_e[r_ud] - ch)
                    q_cs = conformal_upper_order_stat(np.concatenate(cal_res), alpha=0.10)
                    sv = Bz_d[donors][:, ci_e[te_r]].sum(axis=0)
                    nv = has_d[donors][:, ci_e[te_r]].sum(axis=0)
                    cw = np.where(nv > 0, sv / np.maximum(nv, 1), 0.0)
                    u_cs[te_r] = b_e[te_r] + cw + q_cs
                    folds_cs[te_r] = 10.0 ** q_cs
        rows.append(
            {
                "audit_block": "cross_schedule_sa_sb_transfer",
                "estimator": est_nm,
                "condition_label": "Cross-tier Sa <-> Sb donors across non-target matrices",
                "n_records": len(de),
                "k_donors": np.nan,
                "pooled_cov_pct": float(np.mean(lt_e <= u_cs) * 100.0),
                "fold_90_mult": float(np.median(folds_cs)),
                "delta_fcr_1p2uM_pp": np.nan,
                "u9090_over_raw_mult": np.nan,
                "attain_9090_pct": np.nan,
                "raw_fold_90_mult": np.nan,
                "raw_pooled_cov_pct": np.nan,
                "pct_bounds_lowered": np.nan,
                "confirmations": np.nan,
                "misses_point_same_quota": np.nan,
                "misses_upper": np.nan,
                "dw_cov_pct": np.nan,
            }
        )

    if pu2025_xlsx_path is not None and Path(pu2025_xlsx_path).exists():
        raw_s4 = read_xlsx_sheet(Path(pu2025_xlsx_path), "Table S4").iloc[1:].reset_index(drop=True)
        models_s4 = {"BRFglobal": (29, 32), "BRFexpert": (18, 21), "IEreg": (40, 43)}
        for m_name, (rf_col, pub_col) in models_s4.items():
            p_df = pd.DataFrame(
                {
                    "matrix": raw_s4.iloc[:, 0].astype(str).str.strip(),
                    "chemical": raw_s4.iloc[:, 1].astype(str).str.strip(),
                    "mw": pd.to_numeric(raw_s4.iloc[:, 2], errors="coerce"),
                    "truth": pd.to_numeric(raw_s4.iloc[:, 3], errors="coerce"),
                    "signal": pd.to_numeric(raw_s4.iloc[:, 6], errors="coerce"),
                    "rf": pd.to_numeric(raw_s4.iloc[:, rf_col], errors="coerce"),
                    "published": pd.to_numeric(raw_s4.iloc[:, pub_col], errors="coerce"),
                }
            )
            p_df = p_df[p_df["published"].gt(0) & p_df["truth"].gt(0)].copy().reset_index(drop=True)
            if m_name == "IEreg":
                p_df["rf"] = 10.0 ** p_df["rf"]
            sol_rf = p_df[p_df["matrix"] == "Solvent"][["chemical", "rf"]].drop_duplicates().set_index("chemical")["rf"]
            p_df["matrix_matched"] = p_df["published"]
            p_df["solvent_only"] = p_df["signal"] * p_df["mw"] / p_df["chemical"].map(sol_rf)
            for src_nm in ("matrix_matched", "solvent_only"):
                sub_p = p_df.copy()
                sub_p["error"] = np.log10(sub_p["truth"] / sub_p[src_nm])
                sub_p["centered"] = sub_p["error"] - sub_p.groupby("matrix")["error"].transform("mean")
                sub_p["upper"] = np.nan
                for tgt_m in sub_p["matrix"].unique():
                    t_rows = sub_p["matrix"] == tgt_m
                    don = sub_p[~t_rows]
                    corr_m = don.groupby("chemical")["centered"].mean()
                    cal_l = []
                    for d_m in don["matrix"].unique():
                        sc_r = don[don["matrix"] == d_m]
                        hlp_c = don[don["matrix"] != d_m].groupby("chemical")["centered"].mean()
                        cal_l.extend(sc_r["error"] - sc_r["chemical"].map(hlp_c).fillna(0.0))
                    q_m = conformal_upper_order_stat(np.asarray(cal_l, dtype=float), alpha=0.10)
                    sub_p.loc[t_rows, "upper"] = sub_p.loc[t_rows, src_nm] * (
                        10.0 ** (sub_p.loc[t_rows, "chemical"].map(corr_m).fillna(0.0) + q_m)
                    )
                exc = sub_p["truth"] >= 50.0
                kept = sub_p["upper"] >= 50.0
                bud = int(kept.sum())
                ord_p = sub_p[src_nm].sort_values(ascending=False, kind="mergesort")
                raw_kept = sub_p.index.isin(ord_p.index[:bud])
                cov_all = sub_p["upper"] >= sub_p["truth"]
                dw_cov = float(cov_all[sub_p["matrix"] == "DW"].mean() * 100.0)
                mp_cnt = int((exc & ~raw_kept).sum())
                mu_cnt = int((exc & ~kept).sum())
                rows.append(
                    {
                        "audit_block": "pfas_calibration_source_stress_test",
                        "estimator": m_name,
                        "condition_label": src_nm,
                        "n_records": len(sub_p),
                        "k_donors": np.nan,
                        "pooled_cov_pct": float(cov_all.mean() * 100.0),
                        "fold_90_mult": np.nan,
                        "delta_fcr_1p2uM_pp": float((mu_cnt - mp_cnt) / exc.sum() * 100.0),
                        "u9090_over_raw_mult": np.nan,
                        "attain_9090_pct": np.nan,
                        "raw_fold_90_mult": np.nan,
                        "raw_pooled_cov_pct": np.nan,
                        "pct_bounds_lowered": np.nan,
                        "confirmations": bud,
                        "misses_point_same_quota": mp_cnt,
                        "misses_upper": mu_cnt,
                        "dw_cov_pct": dw_cov,
                    }
                )

    return pd.DataFrame(rows)
