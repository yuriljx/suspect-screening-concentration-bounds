"""Cross-study transfer of two-sided intervals for the log response reported by each archive source."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from src.conformal_risk import LocationScaleAnchorCP
from src.data_curation import RDKIT_PHYSCHEM_COLS


def compute_kruve_paired_bootstrap(all_paired: pd.DataFrame, n_boot: int = 2000, seed: int = 20261119) -> pd.DataFrame:
    """Study-resampling percentiles conditional on the fitted models and anchor draws."""
    rng = np.random.default_rng(seed)
    contrasts = [
        ("Cross_Study_LOLO_Paired", "Location_Scale_Anchor_CP", 10, "Naive_Split_CP_PairedSubset", 10),
        ("Cross_Study_LOLO_Paired", "Location_Scale_Anchor_CP", 10, "Location_Anchor_CP", 10),
        ("Cross_Study_LOLO_Paired", "Location_Scale_Anchor_CP", 5, "Location_Anchor_CP", 5),
        ("Double_OOD_Study_x_Scaffold_Paired", "Location_Scale_Anchor_CP", 10, "Naive_Split_CP_PairedSubset", 10),
        ("Double_OOD_Study_x_Scaffold_Paired", "Location_Scale_Anchor_CP", 10, "Location_Anchor_CP", 10),
    ]
    contrasts.extend((regime, FOCAL, 10, other, 10) for regime in (LOLO, DOUBLE) for other in (MATCHED, AFFINE))
    rows = []
    for regime, m_a, anc_a, m_b, anc_b in contrasts:
        sub_a = all_paired[(all_paired["regime"] == regime) & (all_paired["method"] == m_a) & (all_paired["anchor_m"] == anc_a)].set_index("held_out_study")
        sub_b = all_paired[(all_paired["regime"] == regime) & (all_paired["method"] == m_b) & (all_paired["anchor_m"] == anc_b)].set_index("held_out_study")
        studies = sorted(sub_a.index.intersection(sub_b.index))
        ca = sub_a.loc[studies, "coverage"].to_numpy(dtype=float) * 100.0
        cb = sub_b.loc[studies, "coverage"].to_numpy(dtype=float) * 100.0
        wa = sub_a.loc[studies, "mean_width_log10"].to_numpy(dtype=float)
        wb = sub_b.loc[studies, "mean_width_log10"].to_numpy(dtype=float)
        n_s = len(studies)
        idx = rng.integers(0, n_s, size=(n_boot, n_s))
        d_mean_cov = ca[idx].mean(axis=1) - cb[idx].mean(axis=1)
        d_worst_cov = ca[idx].min(axis=1) - cb[idx].min(axis=1)
        d_med_wid = np.median(wa[idx], axis=1) - np.median(wb[idx], axis=1)
        rows.append(
            {
                "regime": regime,
                "n_paired_studies": n_s,
                "focal_method": f"{m_a}_m{anc_a}",
                "reference_method": f"{m_b}_m{anc_b}",
                "delta_mean_cov_pct": float(ca.mean() - cb.mean()),
                "delta_mean_cov_ci95_low": float(np.quantile(d_mean_cov, 0.025)),
                "delta_mean_cov_ci95_high": float(np.quantile(d_mean_cov, 0.975)),
                "delta_worst_cov_pct": float(ca.min() - cb.min()),
                "delta_worst_cov_ci95_low": float(np.quantile(d_worst_cov, 0.025)),
                "delta_worst_cov_ci95_high": float(np.quantile(d_worst_cov, 0.975)),
                "delta_median_width_log10": float(np.median(wa) - np.median(wb)),
                "delta_median_width_ci95_low": float(np.quantile(d_med_wid, 0.025)),
                "delta_median_width_ci95_high": float(np.quantile(d_med_wid, 0.975)),
            }
        )
    return pd.DataFrame(rows)


UPSTREAM_URL = (
    "https://github.com/kruvelab/Ionization_Efficiency_Collection/blob/"
    "8c51c60a3078c5131e43edbd79fb68e6fb5a945d/Analytica_Chimica_Acta_Tutorial_Review.Rmd"
)
# Source scripts define these transformations of logRF_original.
# Imported response scales retain their published zero points.
SCALES = {
    ("Aalizadeh", "-"): ("imported log response", "logRF_original, supplied in aalizadeh_neg_natural_products.csv", "source-defined; no anchor recalculated in compilation", "328-L381"),
    ("Abrahamsson", "+"): ("reference-normalized RF", "log10(RF/RF_anchor)", "scopolamine hydrochloride", "410-L419"),
    ("Abrahamsson", "-"): ("reference-normalized RF", "log10(RF/RF_anchor)", "2,4-dinitrophenol", "471-L479"),
    ("Alymatiri", "+"): ("reference-normalized RF", "log10(RF/RF_anchor)", "ethinylestradiol", "572-L575"),
    ("Alymatiri", "-"): ("reference-normalized RF", "log10(RF/condition-specific RF_anchor)", "ethinylestradiol within each solvent system", "519-L525"),
    ("Bedner", "+"): ("reference-normalized RF", "log10(mean(RF_stock/RF_is))", "proxyphylline", "598-L615"),
    ("Byrdwell", "+"): ("reference-normalized RF", "log10(RF/RF_anchor)", "linolenic acid, 18:3", "646-L649"),
    ("Chalcraft", "+"): ("reference-normalized RF", "log10(RF/RF_anchor)", "D-Ala-D-Ala", "677-L680"),
    ("Cifkova", "+"): ("reference-normalized RF", "log10(RF/RF_anchor)", "sphingosyl PE, d17:1/12:0", "708-L711"),
    ("Cole", "+"): ("reference-normalized RF", "log10(adjusted RF/anchor)", "verapamil", "740-L743"),
    ("Cramer", "+"): ("reference-normalized RF", "log10(RF/RF_anchor)", "naproxen", "771-L774"),
    ("Ehrmann", "+"): ("reference-normalized RF", "log10(RF/RF_anchor)", "2-methoxyaniline", "805-L808"),
    ("Henriksen", "-"): ("reference-normalized RF", "log10(RF/RF_anchor)", "4-chloro-2-methylphenol in MeOH", "839-L842"),
    ("Hermans", "+"): ("reference-normalized RF", "log10(RF/RF_anchor)", "G (glycine; archive SMILES NCC(O)=O)", "877-L885"),
    ("Huffman", "-"): ("reference-normalized slope", "log10(corrected slope/anchor slope)", "benzoic acid in MeOH", "913-L921"),
    ("Kiontke", "+"): ("reference-normalized RF", "log10(RF/RF_anchor)", "pyridine in API_80_pH3", "973-L976"),
    ("Liigand", "+"): ("imported logIE", "source logIE copied into logRF_original", "tetraethylammonium assigned 3.95; methyl benzoate zero (0.1% formic acid/acetonitrile 20:80)", "1022-L1033"),
    ("Liigand", "-"): ("imported logIE", "source logIE copied into logRF_original", "benzoic acid zero (0.1% ammonia/acetonitrile 20:80)", "1062-L1073"),
    ("Lin", "-"): ("reference-normalized slope", "log10(corrected slope/anchor slope)", "perfluorobutane sulfonate", "1109-L1112"),
    ("Mandra", "+"): ("reference-normalized RF", "log10(RF/RF_anchor)", "acetaminophen", "1143-L1147"),
    ("Mayhew", "-"): ("reference-normalized RF", "log10(RF/RF_anchor)", "phthalic acid", "1175-L1178"),
    ("Pieke", "+"): ("reference-normalized RF", "log10(RRF corrected for analyte/anchor isotope factors)", "L-threonine", "1206-L1211"),
    ("Pieke", "-"): ("reference-normalized RF", "log10(RRF corrected for analyte/anchor isotope factors)", "L-threonine", "1239-L1244"),
    ("Tang", "-"): ("reference-normalized slope", "log10(corrected slope/anchor slope)", "scutellarin", "1273-L1276"),
    ("Thurman", "+"): ("reference-normalized RF", "log10(adjusted RF/anchor)", "isoproturon", "1309-L1312"),
    ("Thurman", "-"): ("reference-normalized RF", "log10(adjusted RF/anchor)", "3-nitrophenol", "1344-L1347"),
    ("Wu", "-"): ("reference-normalized slope", "log10(corrected slope/anchor slope)", "benzoic acid", "1375-L1378"),
    ("Yang", "+"): ("reference-normalized RF", "log10(adjusted RF/anchor)", "NA-NHS-Glu derivative (source label)", "1406-L1409"),
}
LOLO = "Cross_Study_LOLO_Paired"
SMALL = "Cross_Study_SmallPanel_ExcludedFromPaired"
DOUBLE = "Double_OOD_Study_x_Scaffold_Paired"
CONDITION = "Cross_Study_TargetInstrumentPolarity_Sensitivity"
RELATIVE = "Cross_Study_ReferenceNormalizedSources_Sensitivity"
RESPONSE = "reported_log_response"
PRED = "predicted_log_response"
BUDGETS = [0, 3, 5, 10, 15]
BASELINE = "Naive_Split_CP_PairedSubset"
MATCHED = "Draw_Matched_No_Anchor"
AFFINE = "Affine_Anchor_CP"
LOCATION = "Location_Anchor_CP"
FOCAL = "Location_Scale_Anchor_CP"


def make_scale_table(df):
    rows = []
    for (pub, mode), g in df.groupby(["publication", "ESI_mode"], dropna=False):
        polarity = {"positive": "+", "negative": "-"}[mode]
        scale, transform, reference, location = SCALES[(pub, polarity)]
        rows.append({
            "publication": pub, "esi_mode": mode, "n_curated_rows": len(g),
            "n_compounds": g.ik14.nunique(), "n_eluent_entries": g.eluent_composition.nunique(),
            "n_instruments": g.instrument_model.nunique(),
            "instrument_models": " | ".join(sorted(g.instrument_model.dropna().unique())),
            "source_id": " | ".join(sorted(g.doi.dropna().unique())),
            "archive_field": "logRF_original", "scale_family": scale,
            "upstream_transformation": transform, "upstream_reference": reference,
            "upstream_code": f"{UPSTREAM_URL}#L{location}",
        })
    if len(rows) != len(SCALES):
        raise ValueError("One or more expected archive study-by-polarity source scales are absent.")
    return pd.DataFrame(rows)


def fit_model(sources, target, cal_publications, seed):
    fit = sources[~sources.publication.isin(cal_publications)]
    cal = sources[sources.publication.isin(cal_publications)].copy()
    if not set(fit.publication).isdisjoint(cal.publication) or set(target.publication) & set(sources.publication):
        raise ValueError("Study leakage in response transfer.")
    features = ["is_pos", "is_mecn", "is_meoh", "organic_pc", "viscosity", "surface_tension",
                "polarity_index", "pH.aq.", "NH4", "logP", "apKa1", "bpKa1"] + RDKIT_PHYSCHEM_COLS + [f"mfp_{i}" for i in range(64)]
    reg = HistGradientBoostingRegressor(
        max_iter=180, max_depth=6, min_samples_leaf=20, l2_regularization=1.5, random_state=seed
    ).fit(fit[features], fit[RESPONSE])
    cal[PRED] = reg.predict(cal[features])
    target = target.copy()
    target[PRED] = reg.predict(target[features])
    cp = LocationScaleAnchorCP(alpha=.10, prior_df=5., n_mc_draws=12, seed=seed)
    cp.calibrate_from_source_labs(cal, "publication", RESPONSE, PRED, BUDGETS, compound_col="ik14")
    return cp, target


def choose_calibration(sources, rng):
    counts = sources.groupby("publication").ik14.nunique()
    eligible = sorted(p for p, count in counts.items() if count >= 20 and p != "Liigand")
    return sorted(rng.choice(eligible, size=min(5, len(eligible)), replace=False))


def measure(result, y):
    lower, upper = result.lower, result.upper
    return {
        "coverage": np.mean((y >= lower) & (y <= upper)),
        "mean_width_log10": np.mean(upper - lower),
        "rmse_log10": np.sqrt(np.mean((y - result.point_cal) ** 2)),
        "mean_interval_score": np.mean(upper - lower + 20 * (np.maximum(lower - y, 0) + np.maximum(y - upper, 0))),
    }


def panels(cp, target, regime, split, budgets, seed_for, fixed_test=None, condition="all"):
    ids = sorted(target.ik14.unique())
    pub = target.publication.iloc[0]
    base = {"regime": regime, "held_out_study": pub, "condition": condition, "split": split,
            "n_unique_ik14": len(ids) if fixed_test is None else len(set(ids) | set(fixed_test.ik14))}
    rows = []
    for m in budgets:
        if m and len(ids) < m + 4 and fixed_test is None:
            continue
        if m > len(ids):
            continue
        for i in range(10 if m else 1):
            seed = seed_for(m, i)
            selected = np.random.default_rng(seed).choice(ids, size=m, replace=False)
            anchor = target[target.ik14.isin(selected)].drop_duplicates(subset="ik14", keep="first")
            ev = fixed_test if fixed_test is not None else target[~target.ik14.isin(selected)]
            if set(anchor.ik14) & set(ev.ik14):
                raise ValueError("Compound leakage between target anchors and evaluation.")
            p, y = ev[PRED].to_numpy(), ev[RESPONSE].to_numpy()
            anchor_y, anchor_p = anchor[RESPONSE].to_numpy(), anchor[PRED].to_numpy()
            selected_rows = "|".join(map(str, sorted(anchor.curated_row_number)))
            selected_ids = "|".join(sorted(anchor.ik14))
            results = {BASELINE if m else "Naive_Split_CP": cp.predict_naive(p)}
            if m:
                results.update({
                    MATCHED: cp.predict_matched(p, m),
                    LOCATION: cp.predict_location_only(p, anchor_y, anchor_p),
                    AFFINE: cp.predict_affine(p, anchor_y, anchor_p),
                    FOCAL: cp.predict_location_scale(p, anchor_y, anchor_p),
                })
            for method, res in results.items():
                intercept, slope = cp.affine_parameters(anchor_y, anchor_p) if method == AFFINE else (res.lab_loc, 1.)
                rows.append({**base, "anchor_m": m, "panel": i, "rng_seed": seed, "method": method,
                             "n_evaluation_rows": len(ev), "n_evaluation_compounds": ev.ik14.nunique(),
                             "anchor_compounds": selected_ids, "anchor_curated_row_numbers": selected_rows,
                             "point_intercept": intercept, "point_slope": slope,
                             "half_width": float(np.mean(res.upper - res.lower) / 2),
                             **measure(res, y)})
    return rows


def summarize(rows):
    keys = ["regime", "held_out_study", "condition", "method", "anchor_m"]
    return rows.groupby(keys, as_index=False).agg(
        n_unique_ik14=("n_unique_ik14", "max"), coverage=("coverage", "mean"),
        coverage_seed_sd=("coverage", lambda x: x.std(ddof=0)),
        coverage_panel_min=("coverage", "min"), coverage_panel_p10=("coverage", lambda x: x.quantile(.1)),
        coverage_panel_p90=("coverage", lambda x: x.quantile(.9)), n_panels=("coverage", "size"),
        fraction_panels_below_80pct=("coverage", lambda x: np.mean(x < .8)),
        fraction_panels_below_90pct=("coverage", lambda x: np.mean(x < .9)),
        mean_width_log10=("mean_width_log10", "mean"), rmse_log10=("rmse_log10", "mean"),
        mean_interval_score=("mean_interval_score", "mean")
    )


def main() -> None:
    proc_dir = ROOT / "data" / "processed"
    tab = ROOT / "results" / "tables"
    aud_dir = ROOT / "results" / "audits"
    tab.mkdir(parents=True, exist_ok=True)
    aud_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(proc_dir / "kruve_reported_response.csv", low_memory=False)
    if not np.allclose(df[RESPONSE], df.logRF_original):
        raise ValueError("Curated log response disagrees with the raw archive field.")
    df["curated_row_number"] = np.arange(len(df)) + 2  # CSV header is row 1.
    make_scale_table(df).to_csv(tab / "exp1_kruve_source_scales.csv", index=False)
    stats = df.groupby("publication").agg(n=("ik14", "size"), compounds=("ik14", "nunique"))
    ge40 = sorted(stats.index[stats.n >= 40])
    paired = sorted(stats.index[(stats.n >= 40) & (stats.compounds >= 25)])
    records, splits, predictions = [], [], []
    trace_cols = ["curated_row_number", "ik14", "murcko_scaffold", "instrument_model", "ESI_mode", RESPONSE, PRED]
    for i, pub in enumerate(ge40):
        src, target = df[df.publication != pub], df[df.publication == pub]
        cal = choose_calibration(src, np.random.default_rng(202601 + i))
        cp, target = fit_model(src, target, cal, 42)
        regime = LOLO if pub in paired else SMALL
        predictions.append(target[trace_cols].assign(regime=regime, held_out_study=pub, split=0, role="target"))
        splits.append({"regime": regime, "publication": pub, "split": 0, "calibration": cal})
        def panel_seed(m, j):
            return 50000 + i * 100 + m * 10 + j
        records.extend(panels(cp, target, regime, 0, BUDGETS, panel_seed))
        # Restrict anchors and test compounds to one instrument and polarity within the held-out study.
        instruments = target.groupby(["instrument_model", "ESI_mode"])
        if len(instruments) > 1:
            for (model, mode), g in instruments:
                if g.ik14.nunique() >= 14:
                    records.extend(panels(cp, g, CONDITION, 0, [10], panel_seed, condition=f"{model} | {mode}"))
        # This subset uses analyte-to-reference ratios with study-specific reference compounds and conditions.
        if pub in paired and pub not in {"Aalizadeh", "Liigand"}:
            subset = src[~src.publication.isin(["Aalizadeh", "Liigand"])]
            ref_cal = choose_calibration(subset, np.random.default_rng(202601 + i))
            ref_cp, ref_target = fit_model(subset, target, ref_cal, 42)
            records.extend(panels(ref_cp, ref_target, RELATIVE, 0, [10], panel_seed))
            predictions.append(ref_target[trace_cols].assign(regime=RELATIVE, held_out_study=pub, split=0, role="target"))
            splits.append({"regime": RELATIVE, "publication": pub, "split": 0, "calibration": ref_cal})
    n_strict_splits = 0
    for i, pub in enumerate(paired):
        raw_target = df[df.publication == pub]
        scaf = sorted(set(raw_target.murcko_scaffold) - {"ACYCLIC"})
        if len(scaf) < 8:
            continue
        rng_cal = np.random.default_rng(80000 + i)
        for split in range(3):
            rng = np.random.default_rng(70000 + i * 10 + split)
            hold = set(rng.choice(scaf, size=len(scaf) // 2, replace=False))
            evaluation = raw_target[raw_target.murcko_scaffold.isin(hold)]
            exclude_ids = set(evaluation.ik14)
            allowed = ~raw_target.murcko_scaffold.isin(hold) & ~raw_target.ik14.isin(exclude_ids)
            anchor_pool = raw_target[allowed]
            if len(evaluation) < 12 or anchor_pool.ik14.nunique() < 18:
                continue
            src = df[(df.publication != pub) & ~df.murcko_scaffold.isin(hold) & ~df.ik14.isin(exclude_ids)]
            if set(src.ik14) & exclude_ids or set(src.murcko_scaffold) & hold:
                raise ValueError("Held-out scaffold or molecule found in a source group.")
            cal = choose_calibration(src, rng_cal)
            cp, target = fit_model(src, pd.concat([anchor_pool, evaluation]), cal, 42 + split)
            anc = target.loc[anchor_pool.index]
            ev = target.loc[evaluation.index]
            predictions.append(anc[trace_cols].assign(regime=DOUBLE, held_out_study=pub, split=split, role="anchor_pool"))
            predictions.append(ev[trace_cols].assign(regime=DOUBLE, held_out_study=pub, split=split, role="evaluation"))
            def split_seed(m, j):
                return 90000 + i * 100 + split * 20 + j
            records.extend(panels(cp, anc, DOUBLE, split, BUDGETS, split_seed, fixed_test=ev))
            splits.append({"regime": DOUBLE, "publication": pub, "split": split, "calibration": cal,
                           "held_out_scaffolds": sorted(hold)})
            n_strict_splits += 1
    rows = pd.DataFrame(records)
    pd.concat(predictions, ignore_index=True).to_csv(tab / "exp1_kruve_fold_predictions.csv", index=False)
    pd.DataFrame(splits).to_json(tab / "exp1_kruve_split_definitions.json", orient="records", indent=2)
    rows.to_csv(tab / "exp1_kruve_panels.csv", index=False)
    by_study = summarize(rows)
    by_study["exclusion_note"] = np.where(by_study.regime == SMALL, "Fewer than 25 distinct compounds", "")
    by_study[by_study.regime == CONDITION].to_csv(tab / "exp1_kruve_within_condition.csv", index=False)
    by_study[by_study.regime == RELATIVE].to_csv(tab / "exp1_kruve_relative_scale_subset.csv", index=False)
    by_study[by_study.regime == SMALL].to_csv(tab / "exp1_kruve_small_panel_studies.csv", index=False)
    paired_rows = by_study[by_study.regime.isin([LOLO, DOUBLE])]
    paired_rows.to_csv(tab / "exp1_kruve_per_lab_results.csv", index=False)
    summary = paired_rows.groupby(["regime", "method", "anchor_m"], as_index=False).agg(
        n_studies=("held_out_study", "nunique"), mean_coverage=("coverage", "mean"),
        median_coverage=("coverage", "median"), worst_study_coverage=("coverage", "min"),
        frac_studies_below_80pct=("coverage", lambda x: np.mean(x < .80)),
        median_width_log10=("mean_width_log10", "median"),
        median_fold_span=("mean_width_log10", lambda x: 10 ** np.median(x)),
        median_rmse_log10=("rmse_log10", "median"), mean_interval_score=("mean_interval_score", "mean"),
        study_mean_fraction_panels_below_80pct=("fraction_panels_below_80pct", "mean"),
        lowest_observed_panel_coverage=("coverage_panel_min", "min"),
    ).sort_values(["regime", "anchor_m", "method"])
    summary.to_csv(tab / "exp1_kruve_summary.csv", index=False)
    compute_kruve_paired_bootstrap(paired_rows).to_csv(tab / "exp1_kruve_paired_bootstrap.csv", index=False)
    (aud_dir / "exp1_audit.json").write_text(json.dumps({
        "paired_lolo_studies": paired, "excluded_small_panel_studies_ge40_rows": sorted(set(ge40) - set(paired)),
        "double_ood_zero_leakage_verified_splits": n_strict_splits, "exact_non_anchor_molecule_pairing_included": True,
        "source_scale_groups": len(SCALES), "response": "Kruve archive logRF_original in its reported study scale",
        "source_allocation": splits
    }, indent=2), encoding="utf-8")
    print(summary.loc[summary.anchor_m == 10].to_string(index=False))


if __name__ == "__main__":
    main()
