"""Build manuscript tables and the machine-readable supplement from the analysis outputs."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
import gzip
import re
import pandas as pd


def markdown_table(headings, rows):
    def clean(x):
        return str(x).replace("|", "/")
    def line(row):
        return "| " + " | ".join(clean(v) for v in row) + " |"
    return "\n".join([line(headings), line(["---"]*len(headings)), *(line(row) for row in rows)])


def publication_tables(root):
    def read(name):
        return pd.read_csv(root / "results" / "tables" / (name + ".csv"))
    def percent(x):
        return "—" if pd.isna(x) else f"{100*x:.1f}"
    def num(x):
        return f"{x:.2f}"
    tables = {}
    results = read("exp2_reference_sensitivity")
    refs = results.set_index(["fit_reference", "score_reference", "method"])
    main = read("exp2_double_ood_summary").set_index("method")
    paired = read("exp2_perturbation_consistency").set_index("method")
    curves = read("exp2_regulatory_screening_curve")
    threshold = curves[(curves.threshold_M-1.2e-6).abs()<1e-15].set_index("method")
    action = read("exp2_tail_and_action_matched_audit").set_index("method")
    models = {"panel":"Panel quantile","cqr1":"Upstream estimate only","cqr8":"Eight-input model","static5":"Fixed 5×","static10":"Fixed 10×"}
    rows=[]
    for id in ("panel","1D_Linear_SingleEst","cqr1","cqr8","CovMatched_Static","static5","static10"):
        if id in models:
            z = refs.loc["S8c","S8c",id]
            row=[models[id],percent(z.macro_coverage),num(z.median_workflow_median_upper_over_reference),num(z.median_upper_a_over_b),percent(z.tail_false_clearance)]
            row.append(percent(1 - z.n_cleared / z.n_rows))
        else:
            name={"1D_Linear_SingleEst":"One-dimensional linear","CovMatched_Static":"Source-matched multiplier"}[id]
            row=[name,percent(main.loc[id,"macro_coverage"]),num(main.loc[id,"median_UCL_over_True"]), num(paired.loc[id,"median_UCL_Sa_over_Sb"]) if id in paired.index else "—",percent(threshold.loc[id,"empirical_false_clearance_rate"])]
            operating = threshold.loc[id]
            cleared = (operating.n_true_exceedances * operating.empirical_false_clearance_rate
                       + operating.n_true_compliant * operating.compliant_screening_filtering_pct / 100)
            row.append(percent(1 - cleared / (operating.n_true_exceedances + operating.n_true_compliant)))
        rows.append(row)
    budget = action.loc["SourceCal_BudgetMatched_Static_90"]
    rows.append(["Budget-matched multiplier", f"{budget.macro_coverage_pct:.1f}", num(budget.median_UCL_over_True),
                 "—", f"{budget.exceedance_fcr_pct:.1f}", f"{budget.flagged_for_review_pct:.1f}"])
    tables["NORMAN"]=markdown_table(["Method","Coverage (%)","Bound/reference","High/low","False clearance (%)","Retained (%)"],rows)
    rows=[]
    for fit,score in [("S8c","S8c"),("S8c","S2a"),("S2a","S2a")]:
        for id in ["cqr8","panel","static10"] if fit==score else ["cqr8"]:
            z=refs.loc[fit,score,id]
            rows.append([fit,score,models[id],percent(z.macro_coverage),f"{z.n_tail_cleared:.0f}/{z.n_tail:.0f}",percent(z.tail_false_clearance)])
    tables["REF"]=markdown_table(["Fit","Score","Method","Coverage (%)","Cleared / tail","False clearance (%)"],rows)
    rows=[]
    for id,label in models.items():
        z=refs.loc["S8c","S8c",id]
        rows.append([label,f"{z.mean_log_pinball_90:.4f}",num(z.median_upper_a_over_b),percent(z.below_threshold_clearance),percent(1-z.n_cleared/z.n_rows)])
    tables["LOSS"]=markdown_table(["Method","Log loss","High/low","Below threshold cleared (%)","All retained (%)"],rows)
    methods={"Draw_Matched_No_Anchor":"Matched unanchored","Location_Anchor_CP":"Location shift","Affine_Anchor_CP":"Affine projection","Location_Scale_Anchor_CP":"Location–scale"}
    rows=[]
    kd=read("exp1_kruve_summary")
    for regime,sub in kd[kd.anchor_m.eq(10)].groupby("regime"):
        for id,label in methods.items():
            z=sub[sub.method.eq(id)].iloc[0]
            rows.append(["Study" if regime.startswith("Cross") else "Study + scaffold",label,percent(z.mean_coverage),percent(z.worst_study_coverage),num(z.median_width_log10)])
    tables["KRUVE"]=markdown_table(["Holdout","Adjustment","Mean (%)","Minimum (%)","Width (log₁₀)"],rows)
    z=read("exp1_kruve_panels")
    z=z[z.regime.eq("Cross_Study_LOLO_Paired") & z.anchor_m.eq(10)]
    rows=[]
    for id,name in methods.items():
        v=z.loc[z.method.eq(id),"coverage"]
        rows.append([name,len(v),int((v<.80).sum()),percent(v.min()),percent(v.median()),percent(v.max())])
    tables["PANEL"]=markdown_table(["Method","Draws","Below 80%","Minimum (%)","Median (%)","Maximum (%)"],rows)
    ranks=read("exp3b_blindspot_triage_summary")
    rank_names={"Random_Baseline":"Random","Polarity_Mass_Rule":"Polarity/mass","RPLC_Window_Only":"Window","Window_KruveResponse_NoQC":"Window + response","Window_plus_KruveResponse_NonOracle":"Window + response","Full_NonOracle_6QC":"Window + QC","Full_NonOracle_6QC_Interact":"Window + QC"}
    rows=[]
    for z in ranks.itertuples():
        if z.method in rank_names:
            rows.append(["Shared list" if z.split.startswith("Watchlist") else "New scaffolds",rank_names[z.method],f"{z.ap:.3f}",percent(z.recall_at_2),percent(z.recall_at_3),percent(z.recall_at_5),percent(z.precision_at_5_all_runs)])
    tables["RANK"]=markdown_table(["Test","Method","AP","R@2 (%)","R@3 (%)","R@5 (%)","P@5 (%)"],rows)
    tail=read("exp2_tail_scaffold_loso")
    rows=[[r["compounds_in_tail"],int(r["n_exceedance_rows"]),f'{r["loso_excl_2D_Linear_SingleEst_m0_fcr_pct"]:.1f}',f'{r["loso_excl_CalPanel_NegControl_fcr_pct"]:.1f}'] for _,r in tail.iterrows()]
    tables["DELETE"]=markdown_table(["Compounds in removed group","Rows removed","Eight-input false clearance (%)","Panel false clearance (%)"],rows)
    w=read("exp4_wong_external_validation")
    w=w[w.protocol.str.startswith("E2")]
    rank_names["Full_NonOracle_20QC_Interact"]="Window + 20 QC"
    rows=[[rank_names[r.method],f"{r.ap:.3f}",f"{r.recall_k1_pct:.1f}",f"{r.recall_k2_pct:.1f}",f"{r.recall_k3_pct:.1f}"] for r in w.itertuples() if r.method in rank_names]
    tables["WONG"]=markdown_table(["Method","AP","Recall@10 (%)","Recall@20 (%)","Recall@40 (%)"],rows)
    return tables


TABLE_CAPTIONS={"NORMAN":"Table 1.","KRUVE":"Table 2.","RANK":"Table 3.","REF":"Table S1.","LOSS":"Table S2.","DELETE":"Table S3.","PANEL":"Table S4.","WONG":"Table S5."}


def replace_tables(text, tables):
    for name,table in tables.items():
        caption=TABLE_CAPTIONS[name]
        pattern=r"(?m)^(\*\*"+re.escape(caption)+r"[^\n]*\*\*\n\n)(?:TABLE_"+name+r"(?=\n)|(?:\|[^\n]*\n)+)"
        text=re.sub(pattern,lambda m:m[1]+table+"\n",text)
    return text


def build_supporting_data(root):
    tables=root/"results"/"tables"
    selections={
        "Water_reference_cells.csv":("exp2_reference_cells.csv","The 246 distinct chemical/sample references, ratio and threshold flags; molar units. Source: Malm et al., DOI 10.1021/acs.analchem.4c02902, Tables S2a and S8c."),
        "Water_reference_comparison.csv":("exp2_reference_sensitivity.csv","Fit and score references, model, coverage, high/low ratio, quantile loss, clearance counts and denominators."),
        "Water_strata.csv":("exp2_reference_strata.csv","Coverage and upper-bound ratios by fortification tier, reference concentration range, and molecular scaffold."),
        "Water_cluster_resampling.csv":("exp2_reference_cluster_percentiles.csv","Fixed-prediction contrasts from workflow resampling alone or joint workflow and scaffold resampling, as indicated by cluster_axes."),
        "Water_tail_deletion.csv":("exp2_reference_tail_deletion.csv","Chemical-group deletion results with both reference definitions."),
        "Water_scale_stress.csv":("exp2_proportional_stress.csv","Mathematical proportional change to upstream estimate and scoring reference with fixed trained model."),
        "Water_partitions.csv":("exp2_partition_stability_seeds.csv","Five partitions varying both scaffold assignments and source-workflow fitting/calibration sets. S8c decision counts at 1.20 µM are given for the eight-input model, panel quantile and fixed tenfold multiplier. Percent denominators for false clearance, below-threshold clearance and review are n_at_or_above, n_below and n_records, respectively. Blank decision fields indicate a method assessed only for coverage and bound size."),
        "Water_action_comparisons.csv":("exp2_tail_and_action_matched_audit.csv","Fixed, source-matched, and explicitly retrospective test-matched screening policies."),
        "Water_grouped_workflows.csv":("exp2_malm2026_version_sensitivity.csv","Related workflows, 2026 interpretation and exclusion sensitivity."),
        "Water_learner_comparison.csv":("ablation2_surrogate_subsets.csv","Feature staircase, including the learner and evaluation design for each row."),
        "Response_split_definitions.json":("exp1_kruve_split_definitions.json","Archived rows and held-out split definitions for the response experiment."),
        "Response_scales.csv":("exp1_kruve_source_scales.csv","Source fields, references, polarity, conditions, publication identifiers and extraction-code links for all 23 publications."),
        "Response_methods.csv":("exp1_kruve_summary.csv","Publication-average and minimum coverages, log widths and paired transfer methods."),
        "Response_relative_sources.csv":("exp1_kruve_relative_scale_subset.csv","Sensitivity restricted to publications that explicitly normalized to a reference compound."),
        "Response_condition_groups.csv":("exp1_kruve_within_condition.csv","Transfer within target instrument and polarity combinations."),
        "Response_panels.csv":("exp1_kruve_panels.csv","Anchor identities, selected rows, individual panel parameters and scores; publication weights are equal when aggregating."),
        "Response_contrasts.csv":("exp1_kruve_paired_bootstrap.csv","Paired conditional publication-resampling contrasts."),
        "Reporting_eligibility.csv":("exp3a_blindspot_workflow_decomp.csv","Matched water processing outcomes."),
        "Reporting_reconstruction.csv":("exp3a_malm2026_reprocessed_decomp_sensitivity.csv","Reconstruction under alternative handling of unobservable opposite-tier runs."),
        "Water_ranking.csv":("exp3b_blindspot_triage_summary.csv","Water reporting ranks by actual K. Missing value means the budget was not evaluated."),
        "Water_ranking_panels.csv":("exp3b_panel_metrics.csv","Ranking scores at each partition and fold."),
        "Produce_ranking.csv":("exp4_wong_external_validation.csv","External transfer and within-produce reporting results with review-budget labels."),
        "Produce_markers.csv":("exp4_wong_marker_sensitivity.csv","Sensitivity to ambiguous x/s reporting markers."),
        "Produce_partitions.csv":("exp4_wong_partition_stability.csv","Five-seed sensitivity of within-produce rankings.")}
    files={}
    guide=["Data supporting Testing Sample Response in Upper Concentration Bounds for Suspect Screening by High-Resolution Mass Spectrometry","", "Molar concentrations and upper bounds are in mol/L. Compound/structure and workflow/sample keys link the water tables. Blank fields indicate an inapplicable statistic. Reference, measured response and binary reporting are separate outcomes.","","Source measurements: Malm et al. (10.1021/acs.analchem.4c02902; 10.3390/molecules31050875), Liigand et al. (10.1016/j.aca.2020.11.049; 10.1038/s41598-020-62573-z), Wong et al. (10.1021/acs.jafc.5c00264; data 10.23719/d-9tbw). Upstream workbooks and original datasets are available from their source archives.",""]
    for target,(source,definition) in selections.items():
        files[target]=(tables/source).read_bytes()
        guide.append(f"{target} — {definition}")
    predictions=root/"results"/"audits"/"norman_reference_predictions.csv.gz"
    files["Water_predictions.csv"]=gzip.decompress(predictions.read_bytes())
    guide += ["Water_predictions.csv — One held-out record per workflow, sample and compound. eval_conc_M is S8c; design_conc_M is S2a. cqr8, cqr1, panel, static5 and static10 refer to eight-input, single-input, signal-free, fixed fivefold and fixed tenfold upper bounds. Suffix S2a or S8c identifies the fitting reference. The numerical reference and upstream point estimate are in M (log_rf is base-10 log molar).","", "Coverage and clearance columns in fractional units range from 0 to 1; suffix pct denotes percentage points. Quantile loss uses decimal logarithms. At 1.20 µM, a reference at the boundary is an exceedance and a bound at the boundary retains the record. Ranking tables distinguish within-run top-K recall from all-run precision. A run is a workflow/sample cell or a laboratory/matrix/tier/replicate combination, as applicable. All source records retain their own reference scales."]
    fold=pd.read_csv(tables/"exp1_kruve_fold_predictions.csv", usecols=["curated_row_number","predicted_log_response","held_out_study","regime","split","role"])
    files["Response_fold_predictions.csv"]=fold.to_csv(index=False).encode("utf8")
    guide += ["Response_fold_predictions.csv — Predicted log responses by curated row and split. Run the bundled curation code on the original archive and join on row number in the resulting kruve_reported_response.csv (first data row = 2). Together with the intercept, slope and half-width in Response_panels.csv these fields reconstruct the intervals. Raw archive response values are retrieved from the source."]
    files["File_guide.txt"]=("\n".join(guide)+"\n").encode("utf8")
    dest=root/"manuscript"/"Supporting_Data.zip"
    with ZipFile(dest,"w",ZIP_DEFLATED) as archive:
        for name,blob in sorted(files.items()):
            entry=ZipInfo(name,(1980,1,1,0,0,0))
            entry.create_system=0
            entry.compress_type=ZIP_DEFLATED
            archive.writestr(entry,blob)
