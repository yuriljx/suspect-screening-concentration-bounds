# Testing Sample Response in Upper Concentration Bounds for Suspect Screening by High-Resolution Mass Spectrometry

This archive reproduces the finite-panel concentration-bound benchmark, the study-specific response calibration comparison, and the closed-list reporting analyses.

## Installation and inputs

The analyses were tested with Python 3.10.11. Install the pinned dependencies and retrieve the source data in an active Python 3.10 environment.

```sh
python -m pip install -r requirements.txt
python fetch_raw_data.py
```

The archive includes the Wong structure crosswalk, with the source of each resolved structure. The fetcher retrieves the other five files. Data curation checks the byte count and SHA-256 of all six files against `data/FILE_MANIFEST.csv`. If a host is unavailable, the source links in the manifest identify the files to place in `data/raw/`.

- [Malm et al., 2024](https://doi.org/10.1021/acs.analchem.4c02902) supplies the NORMAN trial tables and participant template. Table S2a supplies preparation values and Table S8c the evaluation values used in the ring trial.
- [Kruve collection](https://github.com/kruvelab/Ionization_Efficiency_Collection) supplies source-reported values on study-specific scales. The positive-ion [Liigand study](https://doi.org/10.1038/s41598-020-62573-z) provides the single-condition reference used for the auxiliary ranking covariate.
- [Wong et al., 2025](https://doi.org/10.1021/acs.jafc.5c00264) and [EPA data archive](https://doi.org/10.23719/d-9tbw) supply the pesticide listings and reporting cells. The included crosswalk links the source listing to public chemical records. Source data and structure records retain their respective terms. The MIT license applies to the original software.

## Reproduction

```sh
python run_all.py
```

The runner executes the tests, prepares the data, evaluates concentration bounds and study-specific responses, ranks unreported compounds, and generates the sensitivity analyses, figures, and tables. The scripts fix the random seeds. Numerical results may show small floating-point differences across platforms.

Individual analyses can be run from the archive root after `python scripts/01_curate_and_verify_data.py`.

```sh
python scripts/03_run_malm_qnta_crc_exp.py --references-only --jobs 4
python scripts/03_run_malm_qnta_crc_exp.py --partition-decisions-only --jobs 4
python scripts/03_run_malm_qnta_crc_exp.py --example
python scripts/04_run_blindspot_triage_exp.py --write-predictions
python scripts/10_run_wong_external_validation.py --write-predictions
```

The partition analysis writes decision counts and rates for the eight-input model, the calibration-panel quantile, and the fixed tenfold multiplier at 1.20 µM across five scaffold partitions to `results/tables/exp2_partition_decisions.csv`. The NORMAN ranking script produces the grid read by the Wong ranking script. The single-record example fits one archive fold and prints an upper bound from the observable inputs of a held-out record. `--workflow` and `--fold` select a different archive fit. For a separate input CSV, use `--example-input path/to/records.csv`. The required fields are `RandFor-IE` (positive mol/L point estimate), `matrix` (HPLC, tap or surface), `logP`, `bpKa`, `apKa`, `mz`, `tpsa`, and `murcko_scaffold`. Missing pKa values follow the benchmark defaults. The example expects a target scaffold absent from the selected source fold. Its estimates are calibrated to the archive panel.

## Outputs

- NORMAN workflow and scaffold tests, paired reference definitions, coverage, dilution, threshold counts and quantitative comparisons use `results/tables/exp2_*.csv`. Paired reference predictions are exported to `results/audits/norman_reference_predictions.csv.gz`.
- The Kruve scale crosswalk, fold predictions, split definitions, individual anchor panels and matched comparisons use `results/tables/exp1_kruve_*`.
- Paired NORMAN reporting counts and two-tier reconstructions use `exp3a_*.csv`. NORMAN ranking results by panel and method use `exp3b_panel_metrics.csv` and `exp3b_blindspot_triage_summary.csv`. Each Top-K column records its actual K. A blank indicates an unevaluated budget.
- Wong E1 and E2 comparisons, lab/fold results, marker sensitivity and split sensitivity use `exp4_wong_*.csv`. E1 budgets are 25/50/100 and E2 budgets are 10/20/40. The Liigand-based source-disjoint predictions for both datasets are in `exp3_source_response_predictions.csv` and `exp4_source_response_predictions.csv`.
- The two ranking commands above write candidate scores with test-fold identifiers in `results/predictions/`. Recall@K is averaged over runs with at least one unreported candidate. Precision@K includes every tested run and uses the smaller of K and the candidate count. NORMAN scores are averaged across the applicable QC panels or held-out scaffold panels.
- Ablation tables use `results/tables/ablation*.csv`. Main and supplementary figure outputs are under `results/figures/` and the table-of-contents graphic is under `manuscript/`. A full run writes the formatted tables to `results/tables/publication_tables.md` and the machine-readable supplement to `manuscript/Supporting_Data.zip`.
