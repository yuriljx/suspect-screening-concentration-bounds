"""Workflow-by-scaffold cross-fitted conformal quantile regression and empirical-Bayes anchor calibration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import QuantileRegressor
from sklearn.preprocessing import StandardScaler

FORBIDDEN_ORACLE_QNTA_COLS: Set[str] = {
    "is_low_conc",
    "spiked_M",
    "design_conc_M",
    "eval_conc_M",
    "log_true",
    "target_underest",
    "Fold error (×)",
    "log error",
    "Concentration level",
}


def assert_observable_qnta_features(feature_cols: Iterable[str]) -> None:
    leaked = FORBIDDEN_ORACLE_QNTA_COLS.intersection(set(feature_cols))
    if leaked:
        raise ValueError(f"Unobservable experimental-design feature(s) in qNTA model: {sorted(leaked)}")


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Exact 1-based order-statistic (1 - alpha) split-conformal quantile."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    s = np.asarray(scores, dtype=float)
    s = s[np.isfinite(s)]
    n = len(s)
    if n == 0:
        raise ValueError("Cannot compute conformal quantile on an empty score array.")
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float("inf")
    s_sorted = np.sort(s)
    return float(s_sorted[k - 1])


def robust_loc_scale(
    residuals: np.ndarray,
    prior_sigma: float,
    prior_df: float = 6.0,
    center: bool = True,
) -> Tuple[float, float]:
    """Empirical-Bayes shrinkage estimator of group residual location and dispersion."""
    r = np.asarray(residuals, dtype=float)
    r = r[np.isfinite(r)]
    m = len(r)
    if m == 0:
        return 0.0, float(prior_sigma)
    loc = float(np.median(r)) if center else 0.0
    dev = r - loc
    mad_scale = float(np.median(np.abs(dev)) * 1.4826) if m >= 3 else float(np.sqrt(np.mean(dev**2)))
    rms_scale = float(np.sqrt(np.mean(dev**2)))
    emp_var = (0.5 * mad_scale + 0.5 * rms_scale) ** 2
    post_sigma = float(np.sqrt((prior_df * (prior_sigma**2) + m * emp_var) / (prior_df + m)))
    return loc, max(post_sigma, 0.15 * prior_sigma, 1e-4)


@dataclass
class AnchorIntervalResult:
    lower: np.ndarray
    upper: np.ndarray
    point_cal: np.ndarray
    lab_loc: float
    lab_scale: float


class LocationScaleAnchorCP:
    """Two-sided cross-study conformal interval with compound-grouped studentized calibration."""

    def __init__(self, alpha: float = 0.10, prior_df: float = 5.0, n_mc_draws: int = 12, seed: int = 42):
        self.alpha = alpha
        self.prior_df = prior_df
        self.n_mc_draws = n_mc_draws
        self.seed = seed
        self.prior_sigma_: float = 1.0
        self.q_naive_: float = 1.0
        self.q_loc_only_: Dict[int, float] = {}
        self.q_loc_scale_: Dict[int, float] = {}

    def calibrate_from_source_labs(
        self,
        cal_df: pd.DataFrame,
        lab_col: str,
        y_true_col: str,
        y_pred_col: str,
        anchor_budgets: List[int],
        compound_col: Optional[str] = None,
    ) -> "LocationScaleAnchorCP":
        rng = np.random.default_rng(self.seed)
        raw_res = (cal_df[y_true_col] - cal_df[y_pred_col]).to_numpy(dtype=float)
        self.q_naive_ = conformal_quantile(np.abs(raw_res), self.alpha)

        within_res = []
        for _, g in cal_df.groupby(lab_col):
            r = (g[y_true_col] - g[y_pred_col]).to_numpy(dtype=float)
            if len(r) >= 5:
                within_res.append(r - np.median(r))
        pooled_within = np.concatenate(within_res) if within_res else raw_res
        self.prior_sigma_ = float(np.median(np.abs(pooled_within)) * 1.4826)
        if self.prior_sigma_ <= 1e-5:
            self.prior_sigma_ = float(np.std(pooled_within))

        self.q_matched_: Dict[int, float] = {}
        self.q_affine_: Dict[int, float] = {}
        self.q_scale_only_: Dict[int, float] = {}
        # All corrections use the same source draw and the first archived row for each sampled compound.
        groups = []
        for _, group in cal_df.groupby(lab_col):
            p = group[y_pred_col].to_numpy(float)
            y = group[y_true_col].to_numpy(float)
            compound = group[compound_col].to_numpy() if compound_col else np.arange(len(group))
            if pd.isna(compound).any() or not np.isfinite(np.r_[p, y]).all():
                raise ValueError("Source calibration requires complete compound IDs and finite responses.")
            ids, first, codes = np.unique(compound, return_index=True, return_inverse=True)
            groups.append((ids, first, codes, p, y))
        for m in anchor_budgets:
            if m <= 0:
                self.q_loc_only_[0] = self.q_naive_
                self.q_loc_scale_[0] = self.q_naive_ / max(self.prior_sigma_, 1e-5)
                continue
            scores = {name: [] for name in ("unchanged", "location", "location_scale", "scale", "affine")}
            for ids, first, codes, p, y in groups:
                if len(ids) <= m + 2:
                    continue
                for _ in range(self.n_mc_draws):
                    selected = rng.choice(len(ids), size=m, replace=False)
                    anchor = first[selected]
                    eligible = np.flatnonzero(~np.isin(codes, selected))
                    evaluate = rng.permutation(eligible)[:25]
                    residual = y[evaluate] - p[evaluate]
                    anchor_residual = y[anchor] - p[anchor]
                    loc, scale = robust_loc_scale(anchor_residual, self.prior_sigma_, self.prior_df)
                    _, uncentered = robust_loc_scale(anchor_residual, self.prior_sigma_, self.prior_df, center=False)
                    intercept, slope = self.affine_parameters(y[anchor], p[anchor])
                    scores["unchanged"].extend(np.abs(residual))
                    scores["location"].extend(np.abs(residual - loc))
                    scores["location_scale"].extend(np.abs(residual - loc) / scale)
                    scores["scale"].extend(np.abs(residual) / uncentered)
                    scores["affine"].extend(np.abs(y[evaluate] - intercept - slope * p[evaluate]))
            self.q_matched_[m] = conformal_quantile(scores["unchanged"], self.alpha)
            self.q_loc_only_[m] = conformal_quantile(scores["location"], self.alpha)
            self.q_loc_scale_[m] = conformal_quantile(scores["location_scale"], self.alpha)
            self.q_scale_only_[m] = conformal_quantile(scores["scale"], self.alpha)
            self.q_affine_[m] = conformal_quantile(scores["affine"], self.alpha)
        return self

    @staticmethod
    def affine_parameters(y: np.ndarray, p: np.ndarray) -> Tuple[float, float]:
        """Fit a target intercept and slope; a constant predictor uses an intercept."""
        y, p = np.asarray(y, float), np.asarray(p, float)
        dx = p - p.mean()
        ss = float(dx @ dx)
        slope = float(dx @ (y - y.mean()) / ss) if ss > 1e-12 else 0.0
        return float(y.mean() - slope * p.mean()), slope

    def predict_matched(self, y_pred: np.ndarray, m: int) -> AnchorIntervalResult:
        p = np.asarray(y_pred, float)
        q = self.q_matched_[m]
        return AnchorIntervalResult(p - q, p + q, p, 0.0, self.prior_sigma_)

    def predict_affine(self, y_pred: np.ndarray, anchor_true: np.ndarray, anchor_pred: np.ndarray) -> AnchorIntervalResult:
        intercept, slope = self.affine_parameters(anchor_true, anchor_pred)
        p = intercept + slope * np.asarray(y_pred, float)
        q = self.q_affine_[len(anchor_true)]
        return AnchorIntervalResult(p - q, p + q, p, intercept, self.prior_sigma_)

    def predict_scale_only(self, y_pred: np.ndarray, anchor_true: np.ndarray, anchor_pred: np.ndarray) -> AnchorIntervalResult:
        p = np.asarray(y_pred, float)
        residuals = np.asarray(anchor_true, float) - np.asarray(anchor_pred, float)
        _, scale = robust_loc_scale(residuals, self.prior_sigma_, self.prior_df, center=False)
        width = self.q_scale_only_[len(residuals)] * scale
        return AnchorIntervalResult(p - width, p + width, p, 0.0, scale)

    def predict_naive(self, y_pred: np.ndarray) -> AnchorIntervalResult:
        p = np.asarray(y_pred, dtype=float)
        return AnchorIntervalResult(p - self.q_naive_, p + self.q_naive_, p, 0.0, self.prior_sigma_)

    def predict_location_only(self, y_pred: np.ndarray, anchor_true: np.ndarray, anchor_pred: np.ndarray) -> AnchorIntervalResult:
        p = np.asarray(y_pred, dtype=float)
        r_anc = np.asarray(anchor_true, dtype=float) - np.asarray(anchor_pred, dtype=float)
        m = len(r_anc)
        loc = float(np.median(r_anc)) if m > 0 else 0.0
        q = self.q_loc_only_.get(m, self.q_naive_)
        p_cal = p + loc
        return AnchorIntervalResult(p_cal - q, p_cal + q, p_cal, loc, self.prior_sigma_)

    def predict_location_scale(self, y_pred: np.ndarray, anchor_true: np.ndarray, anchor_pred: np.ndarray) -> AnchorIntervalResult:
        p = np.asarray(y_pred, dtype=float)
        r_anc = np.asarray(anchor_true, dtype=float) - np.asarray(anchor_pred, dtype=float)
        m = len(r_anc)
        loc, scale = robust_loc_scale(r_anc, self.prior_sigma_, prior_df=self.prior_df, center=True)
        q_std = self.q_loc_scale_.get(m, self.q_naive_ / max(self.prior_sigma_, 1e-5))
        half_w = q_std * scale
        p_cal = p + loc
        return AnchorIntervalResult(p_cal - half_w, p_cal + half_w, p_cal, loc, scale)


def _fit_quantile_learner(X: np.ndarray, y: np.ndarray, learner: str, quantile: float, seed: int):
    if learner == "Linear":
        sc = StandardScaler().fit(X)
        mod = QuantileRegressor(quantile=quantile, alpha=0.02, solver="highs").fit(sc.transform(X), y)
        return ("Linear", sc, mod)
    elif learner == "Tree":
        mod = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=quantile,
            max_iter=90,
            max_depth=4,
            min_samples_leaf=25,
            l2_regularization=2.0,
            random_state=seed,
        ).fit(X, y)
        return ("Tree", None, mod)
    else:
        raise ValueError(f"Unsupported learner: {learner}")


def _pred_quantile_learner(fitted_tuple, X: np.ndarray) -> np.ndarray:
    kind, sc, mod = fitted_tuple
    if kind == "Linear":
        return mod.predict(sc.transform(X))
    return mod.predict(X)


class BifactorCrossFitCQR:
    """1D and 2D scaffold-cross-fitted conformal quantile regression calibrator."""

    def __init__(
        self,
        alpha: float = 0.10,
        learner: str = "Linear",
        mode: str = "2D_ScaffoldCrossFit",
        n_splits: int = 4,
        base_quantile: Optional[float] = None,
        prior_df: float = 12.0,
        loc_shrinkage: float = 6.0,
        allow_oracle_sensitivity: bool = False,
        seed: int = 42,
    ):
        self.alpha = alpha
        self.learner = learner
        self.mode = mode
        self.n_splits = n_splits
        self.base_quantile = base_quantile if base_quantile is not None else min(0.92, max(0.70, 1.0 - 1.5 * alpha))
        self.prior_df = prior_df
        self.loc_shrinkage = loc_shrinkage
        self.allow_oracle_sensitivity = allow_oracle_sensitivity
        self.seed = seed

        self.models_: List[tuple] = []
        self.scaf_to_fold_: Dict[str, int] = {}
        self.zero_anchor_pad_: float = 0.0
        self.prior_sigma_: float = 0.5
        self.anchor_stud_q_: Dict[int, float] = {}

    def fit(
        self,
        fit_df: pd.DataFrame,
        cal_df: pd.DataFrame,
        feat_cols: Sequence[str],
        target_col: str,
        workflow_col: str = "Laboratory",
        compound_col: str = "Compound",
        scaf_col: str = "murcko_scaffold",
        anchor_budgets: Sequence[int] = (0,),
    ) -> "BifactorCrossFitCQR":
        if not self.allow_oracle_sensitivity:
            assert_observable_qnta_features(feat_cols)

        rng = np.random.default_rng(self.seed)
        cols = list(feat_cols)
        X_fit = fit_df[cols].to_numpy(dtype=float)
        y_fit = fit_df[target_col].to_numpy(dtype=float)
        X_cal = cal_df[cols].to_numpy(dtype=float)
        y_cal = cal_df[target_col].to_numpy(dtype=float)

        self.models_ = []
        self.scaf_to_fold_ = {}

        if self.mode == "1D_Full":
            self.models_.append(_fit_quantile_learner(X_fit, y_fit, self.learner, self.base_quantile, self.seed))
            q_cal = _pred_quantile_learner(self.models_[0], X_cal)
        elif self.mode == "1D_RandomFoldEnsemble":
            row_folds = np.array_split(rng.permutation(len(fit_df)), self.n_splits)
            for k in range(self.n_splits):
                mask = np.ones(len(fit_df), dtype=bool)
                mask[row_folds[k]] = False
                self.models_.append(_fit_quantile_learner(X_fit[mask], y_fit[mask], self.learner, self.base_quantile, self.seed + k))
            q_cal = np.mean(np.column_stack([_pred_quantile_learner(m, X_cal) for m in self.models_]), axis=1)
        elif self.mode == "2D_ScaffoldCrossFit":
            uniq_scafs = sorted(fit_df[scaf_col].unique())
            scaf_folds = np.array_split(rng.permutation(uniq_scafs), self.n_splits)
            for k, sf in enumerate(scaf_folds):
                for s in sf:
                    self.scaf_to_fold_[s] = k
                hk = set(sf)
                mask = (~fit_df[scaf_col].isin(hk)).to_numpy()
                self.models_.append(_fit_quantile_learner(X_fit[mask], y_fit[mask], self.learner, self.base_quantile, self.seed + k))
            cal_mat = np.column_stack([_pred_quantile_learner(m, X_cal) for m in self.models_])
            q_cal = np.array(
                [cal_mat[ic, self.scaf_to_fold_[sc]] if sc in self.scaf_to_fold_ else float(np.mean(cal_mat[ic])) for ic, sc in enumerate(cal_df[scaf_col])]
            )
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        res_cal = y_cal - q_cal
        self.zero_anchor_pad_ = conformal_quantile(res_cal, self.alpha)
        self.prior_sigma_ = float(np.median(np.abs(res_cal - np.median(res_cal))) * 1.4826)
        if self.prior_sigma_ <= 1e-4:
            self.prior_sigma_ = float(np.std(res_cal))

        cal_with_r = cal_df.copy()
        cal_with_r["_res"] = res_cal
        for m_anc in anchor_budgets:
            if m_anc <= 0:
                continue
            stud_scores: List[float] = []
            rng_mc = np.random.default_rng(self.seed + 100 * m_anc)
            for _, g in cal_with_r.groupby(workflow_col):
                uniq_c = sorted(g[compound_col].unique())
                if len(uniq_c) <= m_anc + 2:
                    continue
                for _ in range(12):
                    ac = set(rng_mc.choice(uniq_c, size=m_anc, replace=False))
                    g_anc = g[g[compound_col].isin(ac)].groupby(compound_col, as_index=False)["_res"].median()
                    r_a = g_anc["_res"].to_numpy(dtype=float)
                    r_e = g[~g[compound_col].isin(ac)]["_res"].to_numpy(dtype=float)
                    loc = (len(r_a) / (len(r_a) + self.loc_shrinkage)) * float(np.median(r_a))
                    _, sc_e = robust_loc_scale(r_a - loc, self.prior_sigma_, prior_df=self.prior_df, center=False)
                    stud_scores.extend(((r_e - loc) / max(sc_e, 0.20 * self.prior_sigma_)).tolist())
            self.anchor_stud_q_[m_anc] = conformal_quantile(np.array(stud_scores), self.alpha)
        return self

    def _predict_base_q(self, df: pd.DataFrame, feat_cols: Sequence[str], scaf_col: str, single_fold_for_test: bool = False) -> np.ndarray:
        X = df[list(feat_cols)].to_numpy(dtype=float)
        if len(self.models_) == 1 or single_fold_for_test:
            return _pred_quantile_learner(self.models_[0], X)
        mat = np.column_stack([_pred_quantile_learner(m, X) for m in self.models_])
        if self.mode == "2D_ScaffoldCrossFit":
            return np.array(
                [mat[i, self.scaf_to_fold_[sc]] if sc in self.scaf_to_fold_ else float(np.mean(mat[i])) for i, sc in enumerate(df[scaf_col])]
            )
        return np.mean(mat, axis=1)

    def predict_zero_anchor(
        self, eval_df: pd.DataFrame, feat_cols: Sequence[str], scaf_col: str = "murcko_scaffold", single_fold_for_test: bool = False
    ) -> np.ndarray:
        q_e = self._predict_base_q(eval_df, feat_cols, scaf_col, single_fold_for_test=single_fold_for_test)
        return q_e + self.zero_anchor_pad_

    def predict_single_panel_anchored(
        self,
        eval_df: pd.DataFrame,
        anchor_df: pd.DataFrame,
        feat_cols: Sequence[str],
        target_col: str,
        m_compounds: int,
        compound_col: str = "Compound",
        scaf_col: str = "murcko_scaffold",
    ) -> np.ndarray:
        """Predict upper log10 bound using an m-compound reference subset."""
        q_a = self._predict_base_q(anchor_df, feat_cols, scaf_col)
        anc_tmp = anchor_df[[compound_col, target_col]].copy()
        anc_tmp["_res"] = anc_tmp[target_col].to_numpy(dtype=float) - q_a
        anc_per_comp = anc_tmp.groupby(compound_col, as_index=False)["_res"].median()
        r_a = anc_per_comp["_res"].to_numpy(dtype=float)

        loc = (len(r_a) / (len(r_a) + self.loc_shrinkage)) * float(np.median(r_a)) if len(r_a) > 0 else 0.0
        _, sc_e = robust_loc_scale(r_a - loc, self.prior_sigma_, prior_df=self.prior_df, center=False)
        q_stud = self.anchor_stud_q_.get(m_compounds, float("inf"))

        q_e = self._predict_base_q(eval_df, feat_cols, scaf_col)
        return q_e + loc + q_stud * max(sc_e, 0.20 * self.prior_sigma_)
