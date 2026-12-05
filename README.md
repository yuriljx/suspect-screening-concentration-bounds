# Sharing Compound-Specific Residuals within a Coordinated Laboratory Network Narrows Upper Concentration Bounds in High-Resolution Mass Spectrometry Screening

This repository reproduces a retrospective evaluation of compound-specific concentration errors across laboratory workflows. It tests whether residuals from other workflows narrow upper concentration bounds, how often those bounds cover the reference, and which threshold exceedances are missed at a fixed number of confirmations. The NORMAN collaborative trial is the primary dataset. Two PFAS experiments, Swiss groundwater samples, and a literature response collection test transfer to other analytical settings.

## Reproduce the results

In a Python 3.10 environment, run these commands from the repository root. The reference environment used Python 3.10.11 and the package versions in `requirements.txt`.

```sh
python -m pip install -r requirements.txt
python fetch_raw_data.py
python run_all.py
```

The fetcher verifies the size and SHA-256 digest of each of the six input files, including any already present in `data/raw/`. If an upstream host is unavailable, use the cited source to obtain the file under the name in `data/FILE_MANIFEST.csv`, then rerun the fetcher. Once the inputs and dependencies are installed, the analyses run offline. The complete run includes repeated out-of-sample model fits and computationally intensive resampling.

To run only the primary network and transfer analyses, execute `python scripts/01_curate_and_verify_data.py` followed by `python scripts/12_run_voi_network_and_boundary_suite.py`. The test suite can be run separately with `python -m unittest discover -s tests -v`.

## Outputs

| Location | Contents |
| --- | --- |
| `results/tables/exp6a_norman_voi_main_rf.csv` | Main NORMAN comparison of upper bounds, empirical coverage and confirmation workload |
| `results/tables/exp6b_norman_per_lab_coverage_rf.csv` | Coverage by workflow for each information-sharing strategy |
| `results/tables/exp6q_deployment_and_calibration_source_audit.csv` | Donor counts, reagent-water libraries, concentration schedules and PFAS starting calibrations |
| `results/tables/publication_tables.md` | Formatted main and supplementary tables |
| `results/figures/` and `manuscript/` | Figures, graphical abstract and `Supporting_Data.zip` |

The supporting-data archive contains 31 summary CSVs and an English file guide. In NORMAN, Table S2a supplies the compound-by-tier reference (`design_conc_M`, schedules Sa and Sb). Table S8c supplies the evaluation reference used in the published error calculations (`eval_conc_M`, source field "Spiked concentration"). Individual NORMAN reference cells and predictions and individual Kruve compound/condition residuals are regenerated in `results/tables/exp2_reference_cells.csv`, `results/audits/norman_reference_predictions.csv.gz` and `results/audits/kruve_condition_group_residuals.csv`.

## Data sources and terms

- **NORMAN collaborative trial.** Malm et al. provide the participant and centrally reprocessed master tables and the reporting template. The two Figshare deposits specify CC BY-NC 4.0. Workflow grouping and the dilution comparison also use the 2026 follow-up. [Master tables](https://doi.org/10.1021/acs.analchem.4c02902.s001) · [Reporting template](https://doi.org/10.1021/acs.analchem.4c02902.s002) · [License](https://creativecommons.org/licenses/by-nc/4.0/) · [Follow-up article](https://doi.org/10.3390/molecules31050875)
- **Mass-labeled PFAS.** Pu et al. measured PFAS in solvent, drinking water and sewage sludge. The EPA catalog lists the ScienceHub data terms, including the stated U.S. public-domain default for EPA-produced data. [Data](https://doi.org/10.23719/d-5dvh) · [Article](https://doi.org/10.1007/s00216-025-05796-1) · [EPA terms](https://pasteur.epa.gov/license/sciencehub-license.html)
- **Native PFAS.** Pu et al. provide the independent native-standard benchmark in the supplementary ZIP for the 2024 article. Springer lists CC BY 4.0 for the article, with exceptions for separately credited material. [Article and supplementary file](https://doi.org/10.1007/s00216-023-05117-4)
- **Swiss groundwater.** Kruve, Kiefer and Hollender provide the groundwater benchmark in their public repository. [Data](https://github.com/kruvelab/semi-quantification-water-micropollutants/tree/60de66714545fda9486f5bcbdb2432348f5d80fe) · [Article](https://doi.org/10.1007/s00216-020-03109-2)
- **Literature response collection.** Liigand et al. compile literature responses on source-specific scales. [Data](https://github.com/kruvelab/Ionization_Efficiency_Collection/tree/a85b9acb89b0a3e50d31775837f1001939643d98) · [Article](https://doi.org/10.1016/j.aca.2020.11.049)

The MIT license covers the original Python code. Input files retain their upstream terms. The two Kruve repositories have no explicit repository license at the linked revisions. The supporting-data archive supplies calculated summary tables with no separate license assigned.
