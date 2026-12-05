"""Core statistical routines for two-way error variance decomposition, errors-in-variables shrinkage analysis, finite-calibrant single-batch coverage laws, and workload-matched screening contrasts."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

from src.conformal_risk import conformal_quantile


def fit_two_way_additive(
    y: np.ndarray,
    codes_a: np.ndarray,
    n_a: int,
    codes_b: np.ndarray,
    n_b: int,
    max_iter: int = 80,
    tol: float = 1e-11,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Fit exact least-squares two-way fixed effects y ~ mu + a_i + b_j via vectorized bincount alternating projections."""
    y_arr = np.asarray(y, dtype=float)
    mu = float(np.mean(y_arr))
    r = y_arr - mu
    cnt_a = np.maximum(np.bincount(codes_a, minlength=n_a), 1)
    cnt_b = np.maximum(np.bincount(codes_b, minlength=n_b), 1)
    eff_a = np.zeros_like(y_arr)
    eff_b = np.zeros_like(y_arr)
    for _ in range(max_iter):
        prev_a = eff_a
        prev_b = eff_b
        mean_a = np.bincount(codes_a, weights=r - eff_b, minlength=n_a) / cnt_a
        eff_a = mean_a[codes_a]
        mean_b = np.bincount(codes_b, weights=r - eff_a, minlength=n_b) / cnt_b
        eff_b = mean_b[codes_b]
        if max(float(np.max(np.abs(eff_a - prev_a))), float(np.max(np.abs(eff_b - prev_b)))) < tol:
            break
    return mu, eff_a, eff_b


def orthogonal_two_way_variance_decomposition(
    df: pd.DataFrame,
    err_col: str,
    group_a_col: str,
    group_b_col: str,
    conc_col: str,
    tier_col: Optional[str] = None,
    n_boot: int = 500,
    seed: int = 20261203,
) -> Dict[str, float]:
    """Decompose log10 concentration error into workflow/matrix, compound, interaction, and within-cell components with cluster bootstrap CIs."""
    sub = df.dropna(subset=[err_col, group_a_col, group_b_col, conc_col]).copy().reset_index(drop=True)
    y_full = sub[err_col].to_numpy(dtype=float)
    ca_full, uniq_a = pd.factorize(sub[group_a_col].astype(str), sort=True)
    cb_full, uniq_b = pd.factorize(sub[group_b_col].astype(str), sort=True)
    lc_full = np.log10(sub[conc_col].to_numpy(dtype=float))
    has_tier = tier_col is not None and tier_col in sub.columns
    ct_full, uniq_t = pd.factorize(sub[tier_col].astype(str), sort=True) if has_tier else (None, [])

    def _point_vec(yv: np.ndarray, ca: np.ndarray, na: int, cb: np.ndarray, nb: int, lcv: np.ndarray, ct: Optional[np.ndarray]) -> Dict[str, float]:
        mu0 = float(np.mean(yv))
        tot_ss = float(np.sum((yv - mu0) ** 2))
        if tot_ss <= 0.0:
            raise ValueError("Zero total sum of squares in variance decomposition.")
        cnt_a = np.maximum(np.bincount(ca, minlength=na), 1)
        cnt_b = np.maximum(np.bincount(cb, minlength=nb), 1)
        a_marg = (np.bincount(ca, weights=yv, minlength=na) / cnt_a)[ca] - mu0
        b_marg = (np.bincount(cb, weights=yv, minlength=nb) / cnt_b)[cb] - mu0
        _, ea, eb = fit_two_way_additive(yv, ca, na, cb, nb)
        add_pred = mu0 + ea + eb
        rem = yv - add_pred

        cab = ca * nb + cb
        cnt_ab = np.maximum(np.bincount(cab, minlength=na * nb), 1)
        ab_int = (np.bincount(cab, weights=rem, minlength=na * nb) / cnt_ab)[cab]
        within = rem - ab_int

        conc_r2 = float(np.corrcoef(lcv, yv)[0, 1] ** 2) if np.std(lcv) > 0 and np.std(yv) > 0 else 0.0
        tier_pct = np.nan
        if ct is not None:
            nt = len(uniq_t)
            cbt = cb * nt + ct
            cnt_bt = np.maximum(np.bincount(cbt, minlength=nb * nt), 1)
            t_eff = (np.bincount(cbt, weights=within, minlength=nb * nt) / cnt_bt)[cbt]
            tier_pct = float(np.sum(t_eff ** 2)) / tot_ss * 100.0

        return {
            "sd_log10": float(np.std(yv, ddof=1)),
            "p90_abs_fold": float(10.0 ** np.quantile(np.abs(yv), 0.90)),
            "p90_underest_fold": float(10.0 ** np.quantile(yv, 0.90)),
            "group_a_marg_pct": float(np.sum(a_marg ** 2)) / tot_ss * 100.0,
            "group_b_marg_pct": float(np.sum(b_marg ** 2)) / tot_ss * 100.0,
            "additive_pct": float(np.sum((add_pred - mu0) ** 2)) / tot_ss * 100.0,
            "interaction_pct": float(np.sum(ab_int ** 2)) / tot_ss * 100.0,
            "within_pct": float(np.sum(within ** 2)) / tot_ss * 100.0,
            "within_tier_pct": tier_pct,
            "marginal_conc_r2_pct": conc_r2 * 100.0,
        }

    na0, nb0 = len(uniq_a), len(uniq_b)
    pt = _point_vec(y_full, ca_full, na0, cb_full, nb0, lc_full, ct_full)
    pt["n_rows"] = int(len(sub))
    pt["n_group_a"] = int(na0)
    pt["n_group_b"] = int(nb0)

    if n_boot > 0:
        rng = np.random.default_rng(seed)
        idx_by_b = [np.flatnonzero(cb_full == b_i) for b_i in range(nb0)]
        boot_int: List[float] = []
        boot_b: List[float] = []
        boot_conc: List[float] = []
        for _ in range(n_boot):
            drawn_b = rng.integers(0, nb0, size=nb0)
            row_idx = np.concatenate([idx_by_b[b_i] for b_i in drawn_b])
            new_cb = np.repeat(np.arange(nb0, dtype=int), [len(idx_by_b[b_i]) for b_i in drawn_b])
            bs = _point_vec(
                y_full[row_idx], ca_full[row_idx], na0, new_cb, nb0, lc_full[row_idx],
                ct_full[row_idx] if ct_full is not None else None,
            )
            boot_int.append(bs["interaction_pct"])
            boot_b.append(bs["group_b_marg_pct"])
            boot_conc.append(bs["marginal_conc_r2_pct"])
        pt["interaction_pct_ci_low"] = float(np.quantile(boot_int, 0.025))
        pt["interaction_pct_ci_high"] = float(np.quantile(boot_int, 0.975))
        pt["group_b_pct_ci_low"] = float(np.quantile(boot_b, 0.025))
        pt["group_b_pct_ci_high"] = float(np.quantile(boot_b, 0.975))
        pt["conc_r2_ci_low"] = float(np.quantile(boot_conc, 0.025))
        pt["conc_r2_ci_high"] = float(np.quantile(boot_conc, 0.975))
    return pt


def attenuation_shrinkage_metrics(y_true_log10: np.ndarray, y_pred_log10: np.ndarray) -> Dict[str, float]:
    """Compute theoretical errors-in-variables attenuation exponent vs empirical OLS/QR slope of (y_true - y_pred) on y_pred."""
    yt = np.asarray(y_true_log10, dtype=float)
    yp = np.asarray(y_pred_log10, dtype=float)
    err = yt - yp
    var_yt = float(np.var(yt, ddof=1))
    var_err = float(np.var(err, ddof=1))
    var_yp = float(np.var(yp, ddof=1))
    slope_ols = float(np.cov(yp, err, ddof=1)[0, 1] / var_yp) if var_yp > 0 else 0.0
    gamma_emp = 1.0 + slope_ols
    gamma_theory_indep = var_yt / (var_yt + var_err) if (var_yt + var_err) > 0 else 1.0
    return {
        "var_log_true": var_yt,
        "var_log_err": var_err,
        "var_log_pred": var_yp,
        "ols_error_on_pred_slope": slope_ols,
        "empirical_gamma": gamma_emp,
        "theoretical_indep_gamma": gamma_theory_indep,
    }


def exact_beta_calibrant_law(
    target_cov: float = 0.90,
    conf_levels: Sequence[float] = (0.80, 0.90, 0.95),
    max_order_offset: int = 3,
) -> pd.DataFrame:
    """Compute exact minimum in-run calibrant count m such that P(Coverage(R_(m-j)) >= target_cov) >= conf_level under exchangeability.

    By classical distribution-free tolerance bound theory (Wilks 1941; Vovk 2012), for the k-th order statistic
    of m exchangeable calibration scores (1 <= k <= m), the conditional coverage on future draws follows Beta(k, m + 1 - k).
    """
    rows = []
    for offset in range(max_order_offset + 1):
        for cl in conf_levels:
            req_fail_prob = 1.0 - cl
            best_m = None
            for m in range(offset + 1, 500):
                k = m - offset
                prob_ok = 1.0 - float(beta_dist.cdf(target_cov, k, m + 1 - k))
                if prob_ok >= cl:
                    best_m = m
                    mean_cov = k / (m + 1.0)
                    p10_cov = float(beta_dist.ppf(0.10, k, m + 1 - k))
                    rows.append(
                        {
                            "order_offset_from_max": offset,
                            "order_statistic_rule": "Sample maximum R_(m)" if offset == 0 else f"Interior R_(m-{offset})",
                            "target_single_batch_coverage": target_cov,
                            "batch_confidence_level": cl,
                            "min_calibrants_m": best_m,
                            "selected_rank_k": k,
                            "exact_prob_meeting_target": round(prob_ok, 4),
                            "expected_coverage": round(mean_cov, 4),
                            "p10_batch_coverage": round(p10_cov, 4),
                        }
                    )
                    break
    return pd.DataFrame(rows)


def empirical_batch_calibrant_curve(
    err_matrix_wf_by_comp: pd.DataFrame,
    m_values: Sequence[int] = (3, 5, 8, 10, 15, 20, 25, 30, 35),
    alpha: float = 0.10,
    n_mc_per_wf: int = 400,
    seed: int = 20261203,
) -> pd.DataFrame:
    """Monte Carlo evaluation of single-workflow coverage distribution when drawing m in-run calibrants."""
    rng = np.random.default_rng(seed)
    out = []
    for m_cal in m_values:
        cov_conf: List[float] = []
        cov_emp: List[float] = []
        mult_conf: List[float] = []
        mult_emp: List[float] = []
        k_nom = int(np.ceil((m_cal + 1) * (1.0 - alpha)))
        finite_conf = k_nom <= m_cal
        k_used = min(k_nom, m_cal)
        for _, row_s in err_matrix_wf_by_comp.iterrows():
            vals = row_s.dropna().to_numpy(dtype=float)
            if len(vals) <= m_cal + 3:
                continue
            for _ in range(n_mc_per_wf):
                perm = rng.permutation(len(vals))
                cal_v = vals[perm[:m_cal]]
                tst_v = vals[perm[m_cal:]]
                q_c = float(np.sort(cal_v)[k_used - 1])
                q_e = float(np.quantile(cal_v, 1.0 - alpha))
                cov_conf.append(float(np.mean(tst_v <= q_c)))
                cov_emp.append(float(np.mean(tst_v <= q_e)))
                mult_conf.append(10.0 ** q_c)
                mult_emp.append(10.0 ** q_e)
        cc = np.asarray(cov_conf, dtype=float)
        ce = np.asarray(cov_emp, dtype=float)
        out.append(
            {
                "m_calibrants": int(m_cal),
                "finite_conformal_exists": bool(finite_conf),
                "order_rank_used": f"{k_used}/{m_cal}",
                "order_stat_mean_cov_pct": round(float(np.mean(cc)) * 100.0, 2),
                "order_stat_p10_cov_pct": round(float(np.quantile(cc, 0.10)) * 100.0, 2),
                "order_stat_p25_cov_pct": round(float(np.quantile(cc, 0.25)) * 100.0, 2),
                "order_stat_batches_ge90_pct": round(float(np.mean(cc >= 0.90)) * 100.0, 2),
                "order_stat_batches_ge85_pct": round(float(np.mean(cc >= 0.85)) * 100.0, 2),
                "order_stat_median_multiplier": round(float(np.median(mult_conf)), 2),
                "emp_p90_mean_cov_pct": round(float(np.mean(ce)) * 100.0, 2),
                "emp_p90_p10_cov_pct": round(float(np.quantile(ce, 0.10)) * 100.0, 2),
                "emp_p90_batches_ge90_pct": round(float(np.mean(ce >= 0.90)) * 100.0, 2),
                "emp_p90_median_multiplier": round(float(np.median(mult_emp)), 2),
            }
        )
    return pd.DataFrame(out)


def workload_matched_multiplier_contrast(
    df_pred: pd.DataFrame,
    bound_col: str,
    point_est_M_col: str,
    ref_M_col: str,
    workflow_col: str = "Workflow_ID",
    scaffold_col: str = "murcko_scaffold",
    threshold_M: float = 1.20e-6,
    n_boot: int = 2000,
    seed: int = 20261203,
) -> Dict[str, float]:
    """Compare a candidate upper bound against a global constant multiplier k * C_point matched to the exact same retained confirmation fraction."""
    u = df_pred[bound_col].to_numpy(dtype=float)
    c_pt = df_pred[point_est_M_col].to_numpy(dtype=float)
    ref = df_pred[ref_M_col].to_numpy(dtype=float)

    retained_frac = float(np.mean(u >= threshold_M))
    n_ret = int(np.sum(u >= threshold_M))
    order_pt = np.argsort(-c_pt, kind="mergesort")
    ret_pt_mask = np.zeros(len(df_pred), dtype=bool)
    if n_ret > 0:
        ret_pt_mask[order_pt[:n_ret]] = True
    k_eff = float(threshold_M / c_pt[order_pt[n_ret - 1]]) if 0 < n_ret <= len(c_pt) else np.nan

    high = ref >= threshold_M
    fcr_cand = float(np.mean((u < threshold_M)[high]))
    fcr_mult = float(np.mean((~ret_pt_mask)[high]))
    diff_pp = (fcr_cand - fcr_mult) * 100.0

    rng = np.random.default_rng(seed)
    wfs = df_pred[workflow_col].unique()
    scafs = df_pred[scaffold_col].unique() if scaffold_col in df_pred.columns else None
    wf_boot_diffs: List[float] = []
    two_axis_diffs: List[float] = []

    cand_clr = (u < threshold_M).astype(float)
    mult_clr = (~ret_pt_mask).astype(float)
    high_f = high.astype(float)
    wf_codes = pd.Categorical(df_pred[workflow_col]).codes
    n_w = len(wfs)

    wf_high = np.bincount(wf_codes, weights=high_f, minlength=n_w)
    wf_c_miss = np.bincount(wf_codes, weights=high_f * cand_clr, minlength=n_w)
    wf_m_miss = np.bincount(wf_codes, weights=high_f * mult_clr, minlength=n_w)
    for _ in range(n_boot):
        idx_w = rng.integers(0, n_w, size=n_w)
        denom = float(np.sum(wf_high[idx_w]))
        if denom > 0:
            d_val = (float(np.sum(wf_c_miss[idx_w])) - float(np.sum(wf_m_miss[idx_w]))) / denom * 100.0
            wf_boot_diffs.append(d_val)

    if scafs is not None:
        sc_codes = pd.Categorical(df_pred[scaffold_col]).codes
        n_s = len(scafs)
        cell_high = np.zeros((n_w, n_s), dtype=float)
        cell_c_miss = np.zeros((n_w, n_s), dtype=float)
        cell_m_miss = np.zeros((n_w, n_s), dtype=float)
        np.add.at(cell_high, (wf_codes, sc_codes), high_f)
        np.add.at(cell_c_miss, (wf_codes, sc_codes), high_f * cand_clr)
        np.add.at(cell_m_miss, (wf_codes, sc_codes), high_f * mult_clr)
        for _ in range(n_boot):
            iw = rng.integers(0, n_w, size=n_w)
            is_ = rng.integers(0, n_s, size=n_s)
            sub_h = cell_high[np.ix_(iw, is_)]
            denom = float(np.sum(sub_h))
            if denom > 0:
                sub_c = float(np.sum(cell_c_miss[np.ix_(iw, is_)]))
                sub_m = float(np.sum(cell_m_miss[np.ix_(iw, is_)]))
                two_axis_diffs.append((sub_c - sub_m) / denom * 100.0)

    return {
        "n_records": int(len(df_pred)),
        "n_retained_exact": n_ret,
        "retained_pct": round(retained_frac * 100.0, 2),
        "equivalent_multiplier_k": round(k_eff, 3),
        "n_exceedances": int(np.sum(high)),
        "candidate_missed_exceedances": int(np.sum(high & (u < threshold_M))),
        "multiplier_missed_exceedances": int(np.sum(high & (~ret_pt_mask))),
        "candidate_fcr_pct": round(fcr_cand * 100.0, 2),
        "multiplier_fcr_pct": round(fcr_mult * 100.0, 2),
        "fcr_diff_cand_minus_mult_pp": round(diff_pp, 2),
        "wf_boot_ci_low_pp": round(float(np.quantile(wf_boot_diffs, 0.025)), 2),
        "wf_boot_ci_high_pp": round(float(np.quantile(wf_boot_diffs, 0.975)), 2),
        "two_axis_boot_ci_low_pp": round(float(np.quantile(two_axis_diffs, 0.025)), 2) if two_axis_diffs else np.nan,
        "two_axis_boot_ci_high_pp": round(float(np.quantile(two_axis_diffs, 0.975)), 2) if two_axis_diffs else np.nan,
    }
