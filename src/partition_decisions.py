"""Workflow-level summaries for the five NORMAN scaffold partitions."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src.conformal_risk import BifactorCrossFitCQR, conformal_quantile
from src.norman_reference import THRESHOLD_M, blocks_for_workflow, eligible_workflows


DECISION_METHODS = ("CalPanel_NegControl", "2D_Linear_SingleEst_m0", "Static_10x")
COVERAGE_METHODS = ("Homoscedastic_CP", "1D_Linear_SingleEst", "1D_Linear_MultiEst", "2D_Linear_MultiEst_m0")
GROUP_KEYS = ["partition_seed", "method"]
COUNTS = ["n_records", "n_at_or_above", "n_below", "n_at_or_above_cleared", "n_below_cleared", "n_retained"]
_CONFIG = None


def _partition_blocks(data, workflows, wi, partition):
    if partition == 0:
        for fi, test, _, _, fit, cal in blocks_for_workflow(data, workflows, wi):
            yield test, fit, cal, 20000 + 10 * wi + fi
        return
    held = workflows[wi]
    source = data[data.Workflow_ID != held]
    target = data[data.Workflow_ID == held]
    folds = np.array_split(np.random.default_rng(20262000 + partition).permutation(
        sorted(data.murcko_scaffold.unique())), 5)
    rng = np.random.default_rng(50000 + partition * 100 + wi)
    calibration = rng.choice(sorted(source.Workflow_ID.unique()), 8, replace=False)
    for fi, scaffolds in enumerate(folds):
        test = target[target.murcko_scaffold.isin(scaffolds)].reset_index(drop=True)
        if test.empty:
            continue
        source_rows = ~source.murcko_scaffold.isin(scaffolds) & ~source.ik14.isin(test.ik14.unique())
        fit = source[source_rows & ~source.Workflow_ID.isin(calibration)].reset_index(drop=True)
        cal = source[source_rows & source.Workflow_ID.isin(calibration)].reset_index(drop=True)
        yield test, fit, cal, 80000 + partition * 1000 + wi * 10 + fi


def _configure(data, workflows, features, extended_features, alpha, include_other_methods):
    global _CONFIG
    _CONFIG = data, workflows, features, extended_features, alpha, include_other_methods


def _workflow_statistics(partition, method, workflow, reference, upper):
    covered = upper >= reference
    record = dict(partition_seed=partition, method=method, Workflow_ID=workflow,
                  coverage=covered.mean(), median_ratio=np.median(upper / reference))
    if method in DECISION_METHODS:
        high = reference >= THRESHOLD_M
        clear = upper < THRESHOLD_M
        record.update(zip(COUNTS, (len(upper), high.sum(), (~high).sum(), (high & clear).sum(),
                                   (~high & clear).sum(), (~clear).sum())))
    return record


def _ordered_table(data):
    data = data.sort_values(["method", "partition_seed"]).reset_index(drop=True)
    return data.astype({name: "Int64" for name in COUNTS})


def _evaluate_workflow(task):
    partition, wi = task
    data, workflows, features, extended_features, alpha, include_other_methods = _CONFIG
    estimates = {m: [] for m in DECISION_METHODS}
    if include_other_methods:
        estimates.update({m: [] for m in COVERAGE_METHODS})
    references = []
    for test, fit, cal, seed in _partition_blocks(data, workflows, wi, partition):
        log_rf = test.log_rf.to_numpy()
        references.append(test.eval_conc_M.to_numpy())
        panel = conformal_quantile(cal.eval_conc_M.to_numpy(), alpha)
        estimates["CalPanel_NegControl"].append(np.full(len(test), panel))
        estimates["Static_10x"].append(10 * 10**log_rf)
        fits = [("2D_Linear_SingleEst_m0", "2D_ScaffoldCrossFit", features)]
        if include_other_methods:
            pad = conformal_quantile(cal.target_underest.to_numpy(), alpha)
            estimates["Homoscedastic_CP"].append(10**(log_rf + pad))
            fits.extend([("1D_Linear_SingleEst", "1D_Full", features),
                         ("1D_Linear_MultiEst", "1D_Full", extended_features),
                         ("2D_Linear_MultiEst_m0", "2D_ScaffoldCrossFit", extended_features)])
        for method, mode, inputs in fits:
            model = BifactorCrossFitCQR(alpha=alpha, learner="Linear", mode=mode, base_quantile=.82, seed=seed)
            model.fit(fit, cal, inputs, "target_underest", "Workflow_ID", "Compound", "murcko_scaffold", [0])
            estimates[method].append(10**(log_rf + model.predict_zero_anchor(test, inputs)))
    reference = np.concatenate(references)
    if len(reference) != int((data.Workflow_ID == workflows[wi]).sum()):
        raise ValueError("Partition did not cover each eligible workflow record")
    return [_workflow_statistics(partition, method, workflows[wi], reference, np.concatenate(arrays))
            for method, arrays in estimates.items()]


def partition_statistics(data, features, extended_features, jobs, primary_predictions=None, alpha=.10):
    """Recompute all five decision partitions, or reuse primary predictions in the full workflow."""
    workflows = eligible_workflows(data)
    data = data[data.Workflow_ID.isin(workflows)].reset_index(drop=True)
    full = primary_predictions is not None
    config = (data, workflows, features, extended_features, alpha, full)
    tasks = [(partition, wi) for partition in range(int(full), 5) for wi in range(len(workflows))]
    records = []
    if full:
        primary = primary_predictions[primary_predictions.anchor_m.eq(0) &
                                      primary_predictions.method.isin(DECISION_METHODS + COVERAGE_METHODS)]
        for (method, workflow), group in primary.groupby(["method", "Workflow_ID"]):
            records.append(_workflow_statistics(0, method, workflow, group.true_M.to_numpy(), group.ucl_M.to_numpy()))
    if jobs == 1:
        _configure(*config)
        for task in tasks:
            records.extend(_evaluate_workflow(task))
    else:
        with ProcessPoolExecutor(max_workers=jobs, initializer=_configure, initargs=config) as executor:
            for group in executor.map(_evaluate_workflow, tasks):
                records.extend(group)
    by_workflow = pd.DataFrame.from_records(records)
    rows = []
    for (partition, method), group in by_workflow.groupby(GROUP_KEYS):
        coverage = group.coverage
        row = dict(partition_seed=partition, method=method, macro_coverage_pct=100 * coverage.mean(),
                   p10_workflow_coverage_pct=100 * coverage.quantile(.10),
                   worst_workflow_coverage_pct=100 * coverage.min(),
                   workflows_ge_85pct=100 * (coverage >= .85).mean(), median_UCL_over_True=group.median_ratio.median())
        if method in DECISION_METHODS:
            row.update({key: int(group[key].sum()) for key in COUNTS})
            if row["n_at_or_above_cleared"] + row["n_below_cleared"] + row["n_retained"] != row["n_records"]:
                raise ValueError("Clearance and retention counts do not exhaust this partition")
            row.update(threshold_M=THRESHOLD_M,
                       false_clearance_pct=100 * row["n_at_or_above_cleared"] / row["n_at_or_above"],
                       below_threshold_clearance_pct=100 * row["n_below_cleared"] / row["n_below"],
                       review_pct=100 * row["n_retained"] / row["n_records"])
        rows.append(row)
    return _ordered_table(pd.DataFrame(rows))


def refresh_decision_rows(current, fresh):
    """Retain other methods and cross-check the existing coverage and bound-size summaries."""
    old = current[current.method.isin(DECISION_METHODS)].set_index(GROUP_KEYS)
    new = fresh.set_index(GROUP_KEYS)
    columns = ["macro_coverage_pct", "p10_workflow_coverage_pct", "worst_workflow_coverage_pct",
               "workflows_ge_85pct", "median_UCL_over_True"]
    if not np.allclose(old[columns], new.loc[old.index, columns], rtol=1e-9, atol=1e-9):
        raise ValueError("Recalculated partition statistics disagree with the archived values")
    return _ordered_table(pd.concat([current[~current.method.isin(DECISION_METHODS)], fresh], ignore_index=True))
