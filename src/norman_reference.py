"""Paired reference-concentration sensitivity for the NORMAN aqueous panel."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import pandas as pd

from src.conformal_risk import BifactorCrossFitCQR, conformal_quantile
from src.data_curation import read_xlsx_sheet


THRESHOLD_M = 1.20e-6
REF_COLS = {"S8c": "eval_conc_M", "S2a": "design_conc_M"}
ROW_ID = ["Workflow_ID", "Sample", "Compound"]
MODELS = ["cqr8", "cqr1", "panel", "static5", "static10"]
_WORKER_DATA = None
_WORKER_FEATURES = None


def eligible_workflows(data):
    counts = data.Workflow_ID.value_counts()
    return sorted(counts[counts >= 40].index)


def blocks_for_workflow(data, workflows, wi):
    """Outer fold and source split shared by the main and dual-reference analyses."""
    held = workflows[wi]
    source = data[data.Workflow_ID != held]
    target = data[data.Workflow_ID == held]
    folds = np.array_split(np.random.default_rng(20261118).permutation(
        sorted(data.murcko_scaffold.unique())), 5)
    cal_ids = np.random.default_rng(10000 + wi).choice(sorted(source.Workflow_ID.unique()), 8, replace=False)
    for fi, scaffolds in enumerate(folds):
        test = target[target.murcko_scaffold.isin(scaffolds)].copy().reset_index(drop=True)
        if test.empty:
            continue
        identities = test.ik14.unique()
        clean = source[~source.murcko_scaffold.isin(scaffolds) & ~source.ik14.isin(identities)]
        anchors = target[~target.murcko_scaffold.isin(scaffolds) & ~target.ik14.isin(identities)].reset_index(drop=True)
        fit = clean[~clean.Workflow_ID.isin(cal_ids)].reset_index(drop=True)
        cal = clean[clean.Workflow_ID.isin(cal_ids)].reset_index(drop=True)
        yield fi, test, anchors, clean, fit, cal


def fit_bound(fit, cal, features, seed, reference):
    col = REF_COLS[reference]
    fit = fit.assign(log_error=np.log10(fit[col]) - fit.log_rf)
    cal = cal.assign(log_error=np.log10(cal[col]) - cal.log_rf)
    model = BifactorCrossFitCQR(alpha=.10, learner="Linear", mode="2D_ScaffoldCrossFit",
                                base_quantile=.82, seed=seed)
    return model.fit(fit, cal, features, "log_error", "Workflow_ID", "Compound", "murcko_scaffold", [0])


EXAMPLE_FIELDS = ["RandFor-IE", "matrix", "logP", "bpKa", "apKa", "mz", "tpsa"]


def encode_inputs(records):
    """Convert observable columns to the exact eight inputs used in the main fits."""
    missing = set(EXAMPLE_FIELDS) - set(records.columns)
    if missing:
        raise ValueError("Missing example input columns: " + ", ".join(sorted(missing)))
    if records.empty or not records.matrix.isin(["HPLC", "tap", "surface"]).all():
        raise ValueError("At least one input with matrix HPLC, tap or surface is required")
    vals = records[["RandFor-IE", "logP", "bpKa", "apKa", "mz", "tpsa"]].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(vals.drop(columns=["bpKa","apKa"])).all().all() or (vals["RandFor-IE"]<=0).any():
        raise ValueError("Provide finite logP, mz and tpsa and a positive RandFor-IE estimate in M")
    if np.isinf(vals[["bpKa","apKa"]]).any().any():
        raise ValueError("bpKa and apKa must be finite or blank")
    return vals.assign(log_rf=np.log10(vals["RandFor-IE"]), bpKa_phys=vals.bpKa.fillna(-4.),
                       apKa_phys=vals.apKa.fillna(16.), is_tap=records.matrix.eq("tap").astype(float),
                       is_surface=records.matrix.eq("surface").astype(float))


def prediction_example(data, features, workflow="L1", fold=0, new_input=None):
    """Fit one reproducible benchmark fold and predict held-out or user-provided inputs."""
    workflows = eligible_workflows(data)
    if workflow not in workflows:
        raise ValueError(f"Unknown eligible workflow: {workflow}")
    wi = workflows.index(workflow)
    use = data[data.Workflow_ID.isin(workflows)]
    for fi, test, _, _, fit, cal in blocks_for_workflow(use, workflows, wi):
        if fold != fi:
            continue
        if new_input is None:
            first = test.iloc[[0]].copy()
            first["matrix"] = first.Sample.str[:-1].map({"S1":"HPLC","S2":"tap","S3":"surface"})
            records = first[EXAMPLE_FIELDS].copy()
            records["murcko_scaffold"] = first.murcko_scaffold
        else:
            records = pd.read_csv(new_input)
            if "murcko_scaffold" not in records or records.murcko_scaffold.isna().any():
                raise ValueError("Provide the RDKit Murcko scaffold label used by the study for each new record")
        inputs = encode_inputs(records)
        # Predictions for a new scaffold average all four source models.
        inputs["murcko_scaffold"] = records.murcko_scaffold
        if inputs.murcko_scaffold.isin(pd.concat([fit.murcko_scaffold, cal.murcko_scaffold])).any():
            raise ValueError("The example requires a scaffold outside the selected source fold")
        seed = 20000 + 10 * wi + fi
        model = fit_bound(fit, cal, features, seed, "S8c")
        out = records.copy()
        out["upper_bound_M"] = 10 ** (inputs.log_rf + model.predict_zero_anchor(inputs, features))
        out["held_out_workflow"] = workflow
        out["outer_scaffold_fold"] = fi
        if new_input is None:
            out["evaluation_sample"] = first.Sample
            out["evaluation_compound"] = first.Compound
        return out
    raise ValueError(f"No evaluated fold {fold} in {workflow}")


def set_worker_data(data, features):
    global _WORKER_DATA, _WORKER_FEATURES
    _WORKER_DATA, _WORKER_FEATURES = data, features


def predict_workflow(wi):
    data, features = _WORKER_DATA, _WORKER_FEATURES
    workflows = eligible_workflows(data)
    output = []
    for fi, test, _, _, fit, cal in blocks_for_workflow(data, workflows, wi):
        seed = 20000 + 10 * wi + fi
        rows = test[ROW_ID + ["ik14", "murcko_scaffold", "eval_conc_M", "design_conc_M", "log_rf"]].copy()
        rows["outer_scaffold_fold"] = fi
        rows["inner_seed"] = seed
        for ref, col in REF_COLS.items():
            rows["panel_" + ref] = conformal_quantile(cal[col].to_numpy(), .10)
            for name, inputs in [("cqr8", features), ("cqr1", ["log_rf"])]:
                model = fit_bound(fit, cal, inputs, seed, ref)
                rows[f"{name}_{ref}"] = 10 ** (test.log_rf + model.predict_zero_anchor(test, inputs))
                if name == "cqr8":
                    rows["gamma_" + ref] = 1 + np.mean([m.coef_[0] / scaler.scale_[0]
                                                         for _, scaler, m in model.models_])
        rows["static5"] = 5 * 10**test.log_rf
        rows["static10"] = 10 * 10**test.log_rf
        output.append(rows)
    return pd.concat(output, ignore_index=True)


def check_references(data, workbook):
    """Match both reference columns against the Excel file and its published errors."""
    s2 = read_xlsx_sheet(workbook, "Table S2a", 1).dropna(subset=["Compound"])
    s2 = s2.set_index("Compound")[["Concentration sample Sa (M)", "Concentration sample Sb (M)"]].astype(float)
    s8 = read_xlsx_sheet(workbook, "Table S8c", 1).dropna(subset=["Compound", "Sample"])
    conc = "Spiked concentration (M)"
    s8[conc] = pd.to_numeric(s8[conc], errors="raise")
    values = s8.groupby(["Compound", "Sample"])[conc]
    if not values.nunique().eq(1).all():
        raise ValueError("Conflicting S8c references for the same compound and sample")
    ratios = np.log10(pd.to_numeric(s8["Predicted concentration (M)"]) / s8[conc])
    stored = pd.to_numeric(s8["log error"])
    if not np.allclose(ratios, stored, rtol=0, atol=1e-10):
        raise ValueError("S8c reference does not reproduce the upstream log error")
    cells = data[["Compound", "Sample", "murcko_scaffold", *REF_COLS.values()]].drop_duplicates()
    if cells.duplicated(["Compound", "Sample"]).any():
        raise ValueError("More than one upstream reference in a compound/sample cell")
    cells = cells.sort_values(["Compound", "Sample"]).reset_index(drop=True)
    refs_s2 = [s2.loc[c, f"Concentration sample S{s[-1]} (M)"] for c,s in zip(cells.Compound, cells.Sample)]
    refs_s8 = values.first().reindex(pd.MultiIndex.from_frame(cells[["Compound", "Sample"]]))
    for observed, expected in [(cells.design_conc_M, refs_s2), (cells.eval_conc_M, refs_s8)]:
        if not np.allclose(observed, expected, rtol=1e-12, atol=0):
            raise ValueError("Derived reference differs from the primary Excel cell")
    cells["ratio_S8c_over_S2a"] = cells.eval_conc_M / cells.design_conc_M
    cells["exceeds_S8c"] = cells.eval_conc_M >= THRESHOLD_M
    cells["exceeds_S2a"] = cells.design_conc_M >= THRESHOLD_M
    cells.attrs["checks"] = {
        "source_workbook": workbook.name,
        "source_doi": "10.1021/acs.analchem.4c02902",
        "s2a_columns": list(s2.columns),
        "s8c_reference_column": conc,
        "s8c_error_reconstruction": "log10(predicted concentration / spiked concentration)",
        "s8c_rows_verified_by_set": {str(k):int(v) for k,v in s8.groupby("Result set").size().items()},
        "max_abs_stored_minus_recomputed_log_error": float((stored-ratios).abs().max()),
        "eligible_compound_sample_cells_matched_to_both_tables": len(cells),
        "n_changed_threshold_labels": int((cells.exceeds_S2a != cells.exceeds_S8c).sum()),
        "threshold_M": THRESHOLD_M,
    }
    return cells


def write_reference_receipt(cells, audit_dir):
    (audit_dir/"norman_reference_sources.json").write_text(
        json.dumps(cells.attrs["checks"], indent=2) + "\n", encoding="utf-8")


def pinball_log90(reference, upper):
    error = np.log10(reference / upper)
    return np.maximum(.90 * error, -.10 * error)


def upper_for(data, method, training_ref):
    return data[method if method.startswith("static") else f"{method}_{training_ref}"]


def summarize_reference(data, training_ref, assessment_ref, method):
    reference = data[REF_COLS[assessment_ref]]
    upper = upper_for(data, method, training_ref)
    tail = reference >= THRESHOLD_M
    clear = upper < THRESHOLD_M
    covered = upper >= reference
    row = {"fit_reference": training_ref, "score_reference": assessment_ref, "method": method,
           "threshold_M": THRESHOLD_M, "n_rows": len(data), "n_tail": int(tail.sum()),
           "n_tail_cells": len(data.loc[tail, ["Sample", "Compound"]].drop_duplicates()),
           "n_tail_compounds": data.loc[tail,"Compound"].nunique(),
           "n_tail_scaffolds": data.loc[tail,"murcko_scaffold"].nunique(),
           "macro_coverage": covered.groupby(data.Workflow_ID).mean().mean(),
           "median_workflow_median_upper_over_reference": (upper/reference).groupby(data.Workflow_ID).median().median(),
           "mean_log_pinball_90": pinball_log90(reference, upper).mean(),
           "n_tail_cleared": int((tail & clear).sum()), "n_low_cleared": int((~tail & clear).sum()),
           "n_cleared": int(clear.sum()), "tail_false_clearance": clear[tail].mean(),
           "below_threshold_clearance": clear[~tail].mean(), "tail_fraction_of_cleared": tail[clear].mean(),
           "tail_reference_coverage": covered[tail].mean()}
    pair = data.assign(tier=data.Sample.str[-1], matrix=data.Sample.str[:-1], value=upper).pivot(
        index=["Workflow_ID", "Compound", "matrix"], columns="tier", values="value").dropna()
    fold = pair["a"] / pair["b"]
    row.update(n_dilution_pairs=len(fold), median_upper_a_over_b=fold.median(), fraction_upper_a_gt_b=(fold>1).mean())
    return row


def cluster_percentiles(data, observations, seed=20261120, n_boot=5000):
    """Marginal and paired, fixed-prediction, row-weighted means with cluster multiplicities."""
    wf = pd.Categorical(data.Workflow_ID)
    sc = pd.Categorical(data.murcko_scaffold)
    nw, ns = len(wf.categories), len(sc.categories)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(nw, np.full(nw,1/nw), size=n_boot)
    S = rng.multinomial(ns, np.full(ns,1/ns), size=n_boot)
    def cell(values):
        out = np.zeros((nw,ns))
        np.add.at(out,(wf.codes,sc.codes),values)
        return out
    counts = cell(np.ones(len(data)))
    def totals(matrix, two_way):
        if two_way:
            return np.einsum("bi,ij,bj->b", W, matrix, S, optimize=True)
        return W @ matrix.sum(axis=1)
    out = []
    for target, obs in observations.items():
        numerator = cell(obs)
        for two_way in [False, True]:
            den = totals(counts, two_way)
            reps = totals(numerator,two_way)[den>0] / den[den>0]
            low, high = np.quantile(reps,[.025,.975])
            out.append({"quantity":target,"cluster_axes":"workflow+scaffold" if two_way else "workflow",
                        "n_workflows":nw,"n_scaffolds":ns,"n_rows":len(data),
                        "point":np.mean(obs),"p025":low,"p975":high,"draws":len(reps),"seed":seed})
    return pd.DataFrame(out)


def reference_reports(data):
    summary, strata, stress, deletion, uncertainty = [], [], [], [], []
    for training_ref, assessment_ref in [("S8c","S8c"),("S8c","S2a"),("S2a","S2a")]:
        for method in MODELS:
            summary.append(summarize_reference(data,training_ref,assessment_ref,method))
        if training_ref != assessment_ref:
            continue
        ref = data[REF_COLS[assessment_ref]]
        up = upper_for(data,"cqr8",training_ref)
        gamma = data["gamma_"+training_ref]
        for factor in [.5, 1., 2.]:
            hit = up * factor**gamma >= ref * factor
            stress.append({"reference":training_ref,"proportional_factor":factor,
                           "workflow_macro_coverage":hit.groupby(data.Workflow_ID).mean().mean(),
                           "row_coverage":hit.mean()})
        bands = pd.cut(ref, bins=[0,1e-7,THRESHOLD_M,np.inf], right=False,
                       labels=["below_0.1_uM","0.1_to_below_1.2_uM","at_or_above_1.2_uM"])
        for dimension, labels in [("fortification_tier",data.Sample.str[-1]),
                                  ("concentration",bands),("scaffold",data.murcko_scaffold)]:
            for label, idx in labels.groupby(labels,observed=True).groups.items():
                hits = up.loc[idx] >= ref.loc[idx]
                ratio = up.loc[idx] / ref.loc[idx]
                strata.append({"reference":training_ref,"stratum_type":dimension,"stratum":label,
                               "n_rows":len(idx),"n_workflows":data.loc[idx,"Workflow_ID"].nunique(),
                               "n_compounds":data.loc[idx,"Compound"].nunique(),
                               "workflow_macro_coverage":hits.groupby(data.loc[idx,"Workflow_ID"]).mean().mean(),
                               "row_coverage":hits.mean(),"row_median_upper_over_reference":ratio.median()})
        tail = data.loc[ref>=THRESHOLD_M]
        tail_errors = {m:(upper_for(tail,m,training_ref)<THRESHOLD_M).astype(float) for m in MODELS}
        losses = {m:pinball_log90(ref,upper_for(data,m,training_ref)) for m in MODELS}
        for label, vals, frame in [("tail_false_clearance",tail_errors,tail),("log90_pinball",losses,data)]:
            obs = {"cqr8":vals["cqr8"]}
            for m in MODELS[1:]:
                obs[f"cqr8_minus_{m}"]=vals["cqr8"]-vals[m]
            ci = cluster_percentiles(frame,obs)
            uncertainty.append(ci.assign(metric=label,reference=training_ref))
        for scaffold,g in tail.groupby("murcko_scaffold"):
            for m, flags in tail_errors.items():
                keep = tail.murcko_scaffold != scaffold
                deletion.append({"reference":training_ref,"scaffold":scaffold,"method":m,
                                 "compounds":" | ".join(sorted(g.Compound.unique())),"scaffold_rows":len(g),
                                 "scaffold_cells":len(g[["Sample","Compound"]].drop_duplicates()),
                                 "scaffold_false_clearance":flags.loc[g.index].mean(),
                                 "remaining_tail_rows":int(keep.sum()),"remaining_false_clearance":flags[keep].mean()})
    return {"reference_sensitivity":pd.DataFrame(summary),"reference_strata":pd.DataFrame(strata),
            "proportional_stress":pd.DataFrame(stress),"reference_tail_deletion":pd.DataFrame(deletion),
            "reference_cluster_percentiles":pd.concat(uncertainty,ignore_index=True)}


def run_reference_analysis(data, features, raw_dir, tab_dir, audit_dir, jobs=1):
    workflows = eligible_workflows(data)
    data = data[data.Workflow_ID.isin(workflows)].reset_index(drop=True)
    cells = check_references(data,raw_dir/"malm2024_ac4c02902_si_001.xlsx")
    if jobs == 1:
        set_worker_data(data,features)
        frames = [predict_workflow(wi) for wi in range(len(workflows))]
    else:
        with ProcessPoolExecutor(max_workers=jobs,initializer=set_worker_data,initargs=(data,features)) as pool:
            frames = list(pool.map(predict_workflow,range(len(workflows))))
    pred = pd.concat(frames,ignore_index=True)
    if pred.duplicated(ROW_ID).any() or len(pred)!=len(data):
        raise ValueError("Outer predictions must cover every eligible record exactly once")
    tables = reference_reports(pred)
    tables["reference_cells"] = cells
    write_reference_receipt(cells, audit_dir)
    for name, frame in tables.items():
        frame.to_csv(tab_dir/f"exp2_{name}.csv",index=False)
    pred.to_csv(audit_dir/"norman_reference_predictions.csv.gz",index=False,
                compression={"method":"gzip","compresslevel":6,"mtime":0})
    return tables
