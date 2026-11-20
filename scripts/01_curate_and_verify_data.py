"""Verify source files and derive eligibility tables and molecular descriptors for the three benchmarks."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["LOKY_MAX_CPU_COUNT"] = "4"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from src.data_curation import (
    RDKIT_PHYSCHEM_COLS,
    build_master_eligibility_grid,
    compute_molecular_table,
    largest_fragment_mol,
    read_xlsx_raw_grid,
    read_xlsx_sheet,
    verify_raw_files,
)

UNIFIED_MASS_TOL_DA = 0.025


def _lookup_s1_reference_mass(s1_by_name: dict[str, tuple], s1_by_cas: dict[str, tuple], wr: pd.Series) -> tuple[float, str]:
    """Read the neutral monoisotopic mass from the native pesticide listing in Table S1."""
    nm = str(wr["s1_name"]).strip()
    cas_raw = str(wr["cas"]).strip().split()[0] if pd.notna(wr["cas"]) else ""
    rec = s1_by_name.get(nm) or (s1_by_cas.get(cas_raw) if cas_raw and cas_raw != "Not" else None)
    if rec is None:
        raise ValueError(f"Entry #{wr['number']} ({nm}, CAS={cas_raw}) not found in raw Wong Table S1 Native Pesticide Listing!")
    s1_nm, s1_form, s1_cas, s1_mono, s1_add, s1_add_mz = rec
    if s1_mono:
        return float(s1_mono), f"TableS1_MonoisotopicMass({s1_nm})"
    if s1_add_mz:
        add_mz = float(s1_add_mz)
        if "NH4" in s1_add:
            return add_mz - 18.0338255, f"TableS1_AdductMinusNH4({s1_nm},{s1_form})"
        if "+H" in s1_add.replace(" ", ""):
            return add_mz - 1.0072765, f"TableS1_AdductMinusH({s1_nm},{s1_form})"
    raise ValueError(f"No valid reference mass in raw Table S1 for #{wr['number']} ({nm})")


def main() -> None:
    raw_dir = ROOT / "data" / "raw"
    proc_dir = ROOT / "data" / "processed"
    tab_dir = ROOT / "results" / "tables"
    audit_dir = ROOT / "results" / "audits"
    proc_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    verify_raw_files(ROOT / "data" / "FILE_MANIFEST.csv", raw_dir, {
        "kruve_20200805_entire_dataset.csv", "malm2024_ac4c02902_si_001.xlsx", "malm2024_ac4c02902_si_002.xlsx",
        "wong2025_jf5c00264_si_002.xlsx", "wong2025_jf5c00264_si_007.xlsx", "wong2025_pesticide_smiles_curated.csv",
    })

    df_k = pd.read_csv(raw_dir / "kruve_20200805_entire_dataset.csv", encoding="latin1", low_memory=False)
    df_k["reported_log_response"] = pd.to_numeric(df_k["logRF_original"], errors="coerce")
    for col in ["organic_pc", "viscosity", "surface_tension", "polarity_index", "pH.aq.", "NH4", "logP", "apKa1", "bpKa1"]:
        df_k[col] = pd.to_numeric(df_k[col], errors="coerce")
    df_k = df_k.dropna(subset=["reported_log_response", "SMILES", "publication"]).copy()
    df_k["SMILES_clean"] = df_k["SMILES"].astype(str).str.strip()

    k_mol_df = compute_molecular_table(df_k["SMILES_clean"].unique().tolist(), n_fp_bits=64)
    df_k_merged = df_k.merge(k_mol_df, left_on="SMILES_clean", right_on="raw_smiles", how="inner")
    df_k_merged["is_pos"] = df_k_merged["ESI_mode"].astype(str).str.contains("pos|\\+", case=False, regex=True).astype(float)
    df_k_merged["is_mecn"] = df_k_merged["organic_modifier"].astype(str).str.contains("MeCN|ACN", case=False, regex=True).astype(float)
    df_k_merged["is_meoh"] = df_k_merged["organic_modifier"].astype(str).str.contains("MeOH", case=False, regex=True).astype(float)
    df_k_merged.to_csv(proc_dir / "kruve_reported_response.csv", index=False)
    n_k_pos = int((df_k_merged["is_pos"] == 1.0).sum())
    n_k_neg = int((df_k_merged["is_pos"] == 0.0).sum())

    xlsx_s1 = raw_dir / "malm2024_ac4c02902_si_001.xlsx"
    df_s1b = read_xlsx_sheet(xlsx_s1, "Table S1b", header_row_idx=2)
    df_s2a = read_xlsx_sheet(xlsx_s1, "Table S2a", header_row_idx=1)
    df_s2b = read_xlsx_sheet(xlsx_s1, "Table S2b", header_row_idx=1)
    df_s4 = read_xlsx_sheet(xlsx_s1, "Table S4", header_row_idx=1)
    df_s5 = read_xlsx_sheet(xlsx_s1, "Table S5", header_row_idx=1)
    df_s8a = read_xlsx_sheet(xlsx_s1, "Table S8a", header_row_idx=1)
    df_s8b = read_xlsx_sheet(xlsx_s1, "Table S8b", header_row_idx=1)
    df_s8c = read_xlsx_sheet(xlsx_s1, "Table S8c", header_row_idx=1)

    n_institutions_s4 = int(df_s4.dropna(how="all")["Abbreviation"].dropna().nunique())
    n_datasets_s5 = int(df_s5.dropna(how="all")["Dataset"].dropna().nunique())
    all_workflow_ids = [f"L{i}" for i in range(1, 42)]
    all_samples = sorted(df_s2b.dropna(how="all")["Sample"].dropna().unique().tolist())

    comp_df = df_s1b[df_s1b["Kind of compound"].isin(["Suspect", "Calibrant", "ILIS"])].copy()
    comp_df["SMILES_clean"] = comp_df["Standardized SMILES"].astype(str).str.strip().str.replace("\xa0", "", regex=False)
    for src_c, dst_c in [
        ("logPa", "logP"),
        ("pKa (strongest basic)a", "bpKa"),
        ("pKa (strongest acidic)a", "apKa"),
        ("m/z", "mz"),
    ]:
        comp_df[dst_c] = pd.to_numeric(comp_df[src_c], errors="coerce")

    m_mol_df = compute_molecular_table(comp_df["SMILES_clean"].unique().tolist(), n_fp_bits=64)
    comp_curated = comp_df.merge(m_mol_df, left_on="SMILES_clean", right_on="raw_smiles", how="left")
    comp_curated.to_csv(proc_dir / "malm2024_compounds_rdkit.csv", index=False)

    # Table S6b identifies the three storage-unstable suspects excluded across samples.
    all_45_suspects = sorted(comp_curated[comp_curated["Kind of compound"] == "Suspect"]["Compound"].dropna().unique().tolist())
    s2a_clean = df_s2a.dropna(subset=["Compound"]).copy()
    s2a_clean["Sa_M"] = pd.to_numeric(s2a_clean["Concentration sample Sa (M)"], errors="coerce")
    s2a_clean["Sb_M"] = pd.to_numeric(s2a_clean["Concentration sample Sb (M)"], errors="coerce")
    ilis_in_s2a = sorted(set(s2a_clean["Compound"]) - set(all_45_suspects))
    globally_excluded_unstable = ["Ampicillin", "Dazomet", "Simvastatin"]
    stable_42_suspects = [c for c in all_45_suspects if c not in set(globally_excluded_unstable)]
    assert len(all_45_suspects) == 45 and len(ilis_in_s2a) == 3 and len(stable_42_suspects) == 42

    # S2a lists preparation concentrations by fortification tier. S8c lists evaluation concentrations by sample.
    design_conc_map: dict[tuple[str, str], float] = {}
    for _, r in s2a_clean.iterrows():
        cname = str(r["Compound"])
        for smp in all_samples:
            design_conc_map[(smp, cname)] = float(r["Sa_M"]) if smp.endswith("a") else float(r["Sb_M"])

    s2a_42 = s2a_clean[s2a_clean["Compound"].isin(stable_42_suspects)].copy()
    nominal_sa_sb_ratios = (s2a_42["Sa_M"] / s2a_42["Sb_M"]).to_numpy(dtype=float)

    df_s8c["eval_conc_M"] = pd.to_numeric(df_s8c["Spiked concentration (M)"], errors="coerce")
    df_s8c["pred_M"] = pd.to_numeric(df_s8c["Predicted concentration (M)"], errors="coerce")
    df_s8c["log_err"] = pd.to_numeric(df_s8c["log error"], errors="coerce")

    if df_s8c.duplicated(subset=["Result set", "Laboratory", "Sample", "Compound", "Quantification approach"]).any():
        raise ValueError("Conflicting duplicate rows found in Table S8c!")
    conc_nunique = df_s8c.groupby(["Sample", "Compound"])["eval_conc_M"].nunique()
    if (conc_nunique > 1).any():
        raise ValueError(f"Conflicting eval_conc_M within (Sample, Compound): {conc_nunique[conc_nunique > 1].to_dict()}")
    eval_conc_map: dict[tuple[str, str], float] = df_s8c.groupby(["Sample", "Compound"])["eval_conc_M"].first().to_dict()

    eval_sa_sb_list = [
        eval_conc_map[(f"{mat}a", c)] / eval_conc_map[(f"{mat}b", c)]
        for mat in ("S1", "S2", "S3")
        for c in stable_42_suspects
        if (f"{mat}a", c) in eval_conc_map and (f"{mat}b", c) in eval_conc_map
    ]
    eval_sa_sb_arr = np.asarray(eval_sa_sb_list, dtype=float)

    import re as _re

    def _parse_s1b_wf_count(v: object) -> int:
        m_v = _re.match(r"^(\d+)", str(v).strip())
        return int(m_v.group(1)) if m_v else 0

    col_s1b_rep = [c for c in df_s1b.columns if "Detected by n laboratories reported" in c][0]
    col_s1b_reproc = [c for c in df_s1b.columns if "Detected by n laboratories reprocessed" in c][0]
    s1b_susp_dedup = (
        df_s1b[(df_s1b["Kind of compound"] == "Suspect") & (df_s1b["Compound"].isin(stable_42_suspects))]
        .drop_duplicates(subset=["Compound"])
        .set_index("Compound")
    )

    susp_meta_cols = ["Compound", "Chemical class", "logP", "bpKa", "apKa", "mz", "canon_smiles", "inchikey", "ik14", "murcko_scaffold"] + RDKIT_PHYSCHEM_COLS + [
        f"mfp_{b}" for b in range(64)
    ]
    susp_meta = comp_curated[comp_curated["Kind of compound"] == "Suspect"][susp_meta_cols].drop_duplicates(subset=["Compound"])

    confirmed_runs_map = {
        "Reported": set(zip(df_s8a["Laboratory"].dropna(), df_s8a["Sample"].dropna())),
        "Reprocessed": set(zip(df_s8b["Laboratory"].dropna(), df_s8b["Sample"].dropna())),
    }

    grid_stats = {}
    flow_rows = [
        {"benchmark": "NORMAN (Malm 2024)", "stage": "1. Participating Institutions (Table S4)", "count": n_institutions_s4, "notes": "37 participating laboratories (4 submitted 2 distinct workflows)"},
        {"benchmark": "NORMAN (Malm 2024)", "stage": "2. Anonymized Workflow IDs (L1-L41)", "count": len(all_workflow_ids), "notes": f"41 workflow IDs in S8; {n_datasets_s5} unlinked instrument dataset codes in S5"},
        {"benchmark": "NORMAN (Malm 2024)", "stage": "3. Fortified Entries (Table S2a)", "count": int(len(s2a_clean)), "notes": f"45 target suspects + 3 ILIS; nominal Sa/Sb spike ratio = {float(np.median(nominal_sa_sb_ratios)):.1f}x across 126 matrix-suspect pairs (S8c eval_conc_M median = {float(np.median(eval_sa_sb_arr)):.2f}x, P10-P90 = {float(np.quantile(eval_sa_sb_arr, 0.10)):.2f}x-{float(np.quantile(eval_sa_sb_arr, 0.90)):.2f}x)"},
        {"benchmark": "NORMAN (Malm 2024)", "stage": "4. Stable Master Suspect Panel (After S6b)", "count": len(stable_42_suspects), "notes": "42 compounds across 23 scaffold labels (22 cyclic + 1 ACYCLIC); Ampicillin, Dazomet, Simvastatin excluded globally (Table S6b)"},
    ]

    wide_by_rset: dict[str, pd.DataFrame] = {}
    for rset in ["Reported", "Reprocessed"]:
        sub = df_s8c[df_s8c["Result set"] == rset].copy()
        piv = sub.pivot_table(
            index=["Laboratory", "Sample", "Compound"],
            columns="Quantification approach",
            values="pred_M",
            aggfunc="first",
        ).reset_index()
        piv["Workflow_ID"] = piv["Laboratory"]
        piv["design_conc_M"] = [design_conc_map.get((s, c), np.nan) for s, c in zip(piv["Sample"], piv["Compound"])]
        piv["eval_conc_M"] = [eval_conc_map.get((s, c), np.nan) for s, c in zip(piv["Sample"], piv["Compound"])]
        piv["spiked_M"] = piv["eval_conc_M"]
        wide = piv.merge(susp_meta, on="Compound", how="left")
        wide["Result_set"] = rset
        wide["is_low_conc"] = wide["Sample"].str.endswith("b").astype(float)
        wide["is_tap"] = wide["Sample"].str.startswith("S2").astype(float)
        wide["is_surface"] = wide["Sample"].str.startswith("S3").astype(float)
        wide.to_csv(proc_dir / f"malm2024_qnta_{rset.lower()}.csv", index=False)
        wide_by_rset[rset] = wide

        full_grid = build_master_eligibility_grid(
            all_candidate_workflows=all_workflow_ids,
            all_samples=all_samples,
            stable_suspects=stable_42_suspects,
            confirmed_active_runs=confirmed_runs_map[rset],
            quant_rows_df=sub,
            design_conc_map=design_conc_map,
            eval_conc_map=eval_conc_map,
        ).merge(susp_meta, on="Compound", how="left")
        full_grid["Result_set"] = rset
        full_grid["spiked_M"] = full_grid["eval_conc_M"]
        full_grid["is_low_conc"] = full_grid["Sample"].str.endswith("b").astype(float)
        full_grid["is_tap"] = full_grid["Sample"].str.startswith("S2").astype(float)
        full_grid["is_surface"] = full_grid["Sample"].str.startswith("S3").astype(float)
        full_grid.to_csv(proc_dir / f"malm2024_master_grid_all41_{rset.lower()}.csv", index=False)

        elig_grid = full_grid[full_grid["run_eligible"] == 1].copy().reset_index(drop=True)
        elig_grid["detected"] = elig_grid["reported_any"].astype(int)
        elig_grid["missed"] = elig_grid["unreported"].astype(int)
        elig_grid.to_csv(proc_dir / f"malm2024_spiked_grid_{rset.lower()}.csv", index=False)

        status_counts = full_grid["cell_status"].value_counts().to_dict()
        n_el_wf = int(elig_grid["Workflow_ID"].nunique())
        n_el_runs = int(len(confirmed_runs_map[rset]))
        rf_valid_wide = wide.dropna(subset=["RandFor-IE", "eval_conc_M"])
        wf_rf_cnts = rf_valid_wide["Workflow_ID"].value_counts()
        min_wf_thr = 40 if rset == "Reported" else 35
        elig_rf_wfs = sorted([w for w, c in wf_rf_cnts.items() if c >= min_wf_thr])
        rf_eval_sub = rf_valid_wide[rf_valid_wide["Workflow_ID"].isin(elig_rf_wfs)]
        n_rf_wf_ge40 = int((wf_rf_cnts >= 40).sum())
        n_rf_comp = int(rf_eval_sub["Compound"].nunique())
        n_rf_scaf = int(rf_eval_sub["murcko_scaffold"].nunique())
        no_rf_comps = sorted(set(stable_42_suspects) - set(rf_eval_sub["Compound"].unique()))

        grid_stats[rset] = {
            "eligible_workflows": n_el_wf,
            "eligible_workflow_sample_runs": n_el_runs,
            "ineligible_workflow_sample_runs": int(41 * 6 - n_el_runs),
            "stable_suspect_compounds": len(stable_42_suspects),
            "eligible_spiked_cells": int(len(elig_grid)),
            "ineligible_cells_excluded": int(status_counts.get("WORKFLOW_OR_RUN_INELIGIBLE", 0)),
            "active_run_zero_reported_cells": int(status_counts.get("ACTIVE_RUN_ZERO_REPORTED", 0)),
            "reported_any_cells": int(elig_grid["detected"].sum()),
            "reported_with_RandFor_IE_cells": int(status_counts.get("ELIGIBLE_REPORTED_RF", 0)),
            "abstained_no_RandFor_IE_cells": int(status_counts.get("ELIGIBLE_REPORTED_ABSTAINED_NO_RF", 0)),
            "unreported_cells": int(elig_grid["missed"].sum()),
            "unreported_rate_pct": round(float(elig_grid["missed"].mean() * 100.0), 2),
            "qnta_workflows_ge40_rf_rows": n_rf_wf_ge40,
            "rf_evaluable_compounds": n_rf_comp,
            "rf_evaluable_scaffolds": n_rf_scaf,
            "compounds_without_RandFor_IE": no_rf_comps,
        }
        flow_rows.extend(
            [
                {"benchmark": f"NORMAN ({rset})", "stage": "5. Active Workflows and Sample Runs", "count": n_el_runs, "notes": f"{n_el_wf} active workflow IDs ({41*6 - n_el_runs} runs non-participating or lacking raw files)"},
                {"benchmark": f"NORMAN ({rset})", "stage": "6. Eligible Master Fortified Cells", "count": int(len(elig_grid)), "notes": f"{n_el_runs} active runs x 42 stable suspects (0 active runs with zero quantified entries)"},
                {"benchmark": f"NORMAN ({rset})", "stage": "7. Quantified with RandFor-IE (Evaluable Subset)", "count": int(len(rf_eval_sub)), "notes": f"{len(elig_rf_wfs)} workflows x {n_rf_comp} compounds ({n_rf_scaf} scaffold labels; {', '.join(no_rf_comps)} lacks RandFor-IE); S8c abstentions = {int(status_counts.get('ELIGIBLE_REPORTED_ABSTAINED_NO_RF', 0))}; Absent from S8c = {int(elig_grid['missed'].sum())}"},
            ]
        )

    qual_quant_rows = []
    w_rep = wide_by_rset["Reported"]
    w_reproc = wide_by_rset["Reprocessed"]
    for cname in stable_42_suspects:
        s1b_r = s1b_susp_dedup.loc[cname]
        q_rep = _parse_s1b_wf_count(s1b_r[col_s1b_rep])
        q_reproc = _parse_s1b_wf_count(s1b_r[col_s1b_reproc])
        n_s8c_rep = int(w_rep[w_rep["Compound"] == cname]["Workflow_ID"].nunique())
        n_rf_rep = int(w_rep[(w_rep["Compound"] == cname) & w_rep["RandFor-IE"].notna()]["Workflow_ID"].nunique())
        n_s8c_reproc = int(w_reproc[w_reproc["Compound"] == cname]["Workflow_ID"].nunique())
        n_rf_reproc = int(w_reproc[(w_reproc["Compound"] == cname) & w_reproc["RandFor-IE"].notna()]["Workflow_ID"].nunique())
        qual_quant_rows.append(
            {
                "Compound": cname,
                "s1b_qual_workflows_reported": q_rep,
                "s8c_quant_workflows_reported": n_s8c_rep,
                "s8c_rf_workflows_reported": n_rf_rep,
                "s1b_qual_workflows_reprocessed": q_reproc,
                "s8c_quant_workflows_reprocessed": n_s8c_reproc,
                "s8c_rf_workflows_reprocessed": n_rf_reproc,
                "reprocessed_qual_minus_quant_workflows": q_reproc - n_s8c_reproc,
            }
        )
    pd.DataFrame(qual_quant_rows).sort_values(
        ["reprocessed_qual_minus_quant_workflows", "Compound"], ascending=[False, True]
    ).reset_index(drop=True).to_csv(tab_dir / "norman_s1b_vs_s8c_qual_quant_audit.csv", index=False)

    k_pub_stats = df_k_merged.groupby("publication").agg(n_rows=("reported_log_response", "count"), n_ik14=("ik14", "nunique"))
    n_k_ge40 = int((k_pub_stats["n_rows"] >= 40).sum())
    n_k_paired = int(((k_pub_stats["n_rows"] >= 40) & (k_pub_stats["n_ik14"] >= 25)).sum())
    flow_rows.extend(
        [
            {"benchmark": "Kruve IE Archive", "stage": "1. Clean Experimental Measurements", "count": int(len(df_k_merged)), "notes": f"{n_k_pos:,} ESI(+) and {n_k_neg:,} ESI(-) rows; {df_k_merged['ik14'].nunique():,} unique InChIKey14 across {df_k_merged['murcko_scaffold'].nunique()} Murcko scaffold labels"},
            {"benchmark": "Kruve IE Archive", "stage": "2. Source Literature Study Groups", "count": int(df_k_merged["publication"].nunique()), "notes": f"Spanning {df_k_merged['instrument_model'].nunique()} reported MS instrument models"},
            {"benchmark": "Kruve IE Archive", "stage": "3. Target Studies (n >= 40 Rows)", "count": n_k_ge40, "notes": f"{n_k_paired} paired multi-compound studies (threshold >=25 unique InChIKey14; observed range 30-637); Bedner (5) & Henriksen (14) reported separately"},
        ]
    )

    from rdkit import Chem
    from rdkit.Chem import Descriptors

    g_s1 = read_xlsx_raw_grid(raw_dir / "wong2025_jf5c00264_si_002.xlsx", "Native Pesticide Listing")
    s1_by_name: dict[str, tuple] = {}
    s1_by_cas: dict[str, tuple] = {}
    for r in g_s1[1:]:
        if len(r) >= 7 and r[0].strip():
            rec = (r[0].strip(), r[1].strip(), r[3].strip(), r[4].strip(), r[5].strip(), r[6].strip())
            if rec[0] not in s1_by_name or (not s1_by_name[rec[0]][1] and rec[1]):
                s1_by_name[rec[0]] = rec
            cas_tok = rec[2].split()[0] if rec[2] else ""
            if cas_tok and cas_tok != "Not" and (cas_tok not in s1_by_cas or (not s1_by_cas[cas_tok][1] and rec[1])):
                s1_by_cas[cas_tok] = rec

    w_smi_df = pd.read_csv(raw_dir / "wong2025_pesticide_smiles_curated.csv")
    assert len(w_smi_df) == 1087, f"Expected 1,087 numbered entries in Wong Table S6, got {len(w_smi_df)}"
    n_name_variants_10_vs_100 = int((w_smi_df["name_10ppb"].astype(str).str.strip() != w_smi_df["name_100ppb"].astype(str).str.strip()).sum())

    w_ex = w_smi_df[w_smi_df["mass_verified"] == False].copy()
    ex_cas_not_avail = int(w_ex["cas"].fillna("").astype(str).str.contains("Not available", case=False).sum())
    ex_cas_blank = int((w_ex["cas"].isna() | (w_ex["cas"].astype(str).str.strip() == "")).sum())
    ex_cas_unmatched = int(len(w_ex) - ex_cas_not_avail - ex_cas_blank)
    assert len(w_ex) == 87 and ex_cas_not_avail == 77 and ex_cas_blank == 1 and ex_cas_unmatched == 9

    w_ver = w_smi_df[w_smi_df["mass_verified"] == True].copy().reset_index(drop=True)
    max_s1_mass_diff = 0.0
    n_salt_stripped = 0
    s1_special_notes = 0
    for _, wr in w_ver.iterrows():
        sm = str(wr["raw_smiles"])
        if "." in sm:
            n_salt_stripped += 1
        mf = Chem.MolFromSmiles(sm)
        mp = largest_fragment_mol(sm)
        target_m, src_tag = _lookup_s1_reference_mass(s1_by_name, s1_by_cas, wr)
        if "AdductMinus" in src_tag:
            s1_special_notes += 1
        d_min = min(
            abs(Descriptors.ExactMolWt(mf) - target_m),
            abs(Descriptors.ExactMolWt(mp) - target_m),
            abs(Descriptors.ExactMolWt(mp) - 1.0072765 - target_m),
            abs(Descriptors.ExactMolWt(mp) + 1.0072765 - target_m),
        )
        max_s1_mass_diff = max(max_s1_mass_diff, float(d_min))
        if d_min >= UNIFIED_MASS_TOL_DA:
            raise ValueError(f"Direct Table S1 mass verification failed (< {UNIFIED_MASS_TOL_DA} Da) on Wong #{wr['number']} ({wr['s1_name']}): diff={d_min:.5f} Da")

    w_mol_tbl = compute_molecular_table(w_ver["raw_smiles"].unique().tolist(), n_fp_bits=64)
    w_ver_curated = w_ver.rename(columns={"mw": "source_mw"}).merge(
        w_mol_tbl, on="raw_smiles", how="inner", validate="many_to_one"
    ).reset_index(drop=True)
    w_ver_curated.to_csv(proc_dir / "wong2025_pesticides_rdkit.csv", index=False)

    dup_ik_counts = w_ver_curated["ik14"].value_counts()
    n_dup_ik14_groups = int((dup_ik_counts > 1).sum())
    n_dup_ik14_entries = int(dup_ik_counts[dup_ik_counts > 1].sum())

    g_w10 = read_xlsx_raw_grid(raw_dir / "wong2025_jf5c00264_si_007.xlsx", "03_False Negative Pest 10 ppb ")
    g_w100 = read_xlsx_raw_grid(raw_dir / "wong2025_jf5c00264_si_007.xlsx", "04_False Negative Pest 100 ppb ")
    w_matrices = ["Apple", "Banana", "Broccoli", "Carrot", "Grape", "Lettuce", "Orange", "Potato", "Strawberry", "Tomato"]
    w_labs = ["Lab_1", "Lab_2", "Lab_3"]
    w_col_meta = [(4 + m_i * 6 + l_i * 2 + (dup - 1), mat, lab, dup) for m_i, mat in enumerate(w_matrices) for l_i, lab in enumerate(w_labs) for dup in (1, 2)]

    ver_num_set = set(w_ver_curated["number"].astype(int))
    w_cells = []
    strata_counts = {
        ("Included_1000", 10): {"det_1": 0, "blank_unrep": 0, "xs_excluded": 0},
        ("Included_1000", 100): {"det_1": 0, "blank_unrep": 0, "xs_excluded": 0},
        ("Excluded_87_NoVerifiedStructure", 10): {"det_1": 0, "blank_unrep": 0, "xs_excluded": 0},
        ("Excluded_87_NoVerifiedStructure", 100): {"det_1": 0, "blank_unrep": 0, "xs_excluded": 0},
    }
    w_unnumbered_rows_skipped = 0
    for conc_ppb, grid_w, s_row, e_row in [(10, g_w10, 7, 1094), (100, g_w100, 8, 1096)]:
        for r_i in range(s_row, e_row):
            r = grid_w[r_i]
            if not r[2].strip().isdigit():
                w_unnumbered_rows_skipped += 1
                continue
            p_num = int(r[2].strip())
            in_ver = p_num in ver_num_set
            st_key = ("Included_1000" if in_ver else "Excluded_87_NoVerifiedStructure", conc_ppb)
            for c_idx, mat, lab, dup in w_col_meta:
                v_str = r[c_idx].strip() if c_idx < len(r) else ""
                if v_str == "1":
                    strata_counts[st_key]["det_1"] += 1
                elif v_str == "":
                    strata_counts[st_key]["blank_unrep"] += 1
                else:
                    strata_counts[st_key]["xs_excluded"] += 1
                    continue
                if in_ver:
                    w_cells.append(
                        {
                            "number": p_num,
                            "conc_ppb": conc_ppb,
                            "matrix": mat,
                            "lab": lab,
                            "dup": dup,
                            "run_id": f"{lab}_{mat}_{conc_ppb}ppb_r{dup}",
                            "unreported": 0 if v_str == "1" else 1,
                        }
                    )
    w_cells_df = pd.DataFrame(w_cells)
    w_cells_df.to_csv(proc_dir / "wong2025_fortified_cells_clean.csv", index=False)

    inc_audit_rows = []
    for (stratum, conc_ppb), cts in strata_counts.items():
        clean_n = cts["det_1"] + cts["blank_unrep"]
        inc_audit_rows.append(
            {
                "stratum": stratum,
                "n_entries": 1000 if stratum == "Included_1000" else 87,
                "conc_ug_kg": conc_ppb,
                "confirmed_detect_1_cells": cts["det_1"],
                "blank_unreported_cells": cts["blank_unrep"],
                "unconfirmed_xs_excluded_cells": cts["xs_excluded"],
                "clean_binary_cells": clean_n,
                "unreported_rate_pct": round(cts["blank_unrep"] / max(clean_n, 1) * 100.0, 2),
            }
        )
    pd.DataFrame(inc_audit_rows).to_csv(tab_dir / "wong2025_inclusion_and_isomer_audit.csv", index=False)

    w_ambig_ver1000 = strata_counts[("Included_1000", 10)]["xs_excluded"] + strata_counts[("Included_1000", 100)]["xs_excluded"]
    w_ambig_ex87 = strata_counts[("Excluded_87_NoVerifiedStructure", 10)]["xs_excluded"] + strata_counts[("Excluded_87_NoVerifiedStructure", 100)]["xs_excluded"]
    ex87_10_pct = round(strata_counts[("Excluded_87_NoVerifiedStructure", 10)]["blank_unrep"] / (strata_counts[("Excluded_87_NoVerifiedStructure", 10)]["det_1"] + strata_counts[("Excluded_87_NoVerifiedStructure", 10)]["blank_unrep"]) * 100.0, 2)
    ex87_100_pct = round(strata_counts[("Excluded_87_NoVerifiedStructure", 100)]["blank_unrep"] / (strata_counts[("Excluded_87_NoVerifiedStructure", 100)]["det_1"] + strata_counts[("Excluded_87_NoVerifiedStructure", 100)]["blank_unrep"]) * 100.0, 2)

    flow_rows.extend(
        [
            {"benchmark": "Wong Produce nDATA (2025)", "stage": "1. Numbered Fortified Entries (Table S6)", "count": 1087, "notes": f"3 laboratories (FDA, CFIA, CDFA) x 10 produce matrices x 2 tiers (10 & 100 ug/kg) x 2 duplicates; 1 unnumbered adduct row excluded; {n_name_variants_10_vs_100} cross-tier name variants matched by index"},
            {"benchmark": "Wong Produce nDATA (2025)", "stage": "2. Mass-Verified Entries (<0.025 Da vs Table S1)", "count": int(len(w_ver_curated)), "notes": f"986 unique InChIKey14 ({n_dup_ik14_groups} isomer pairs) across {w_ver_curated['murcko_scaffold'].nunique()} scaffold labels; 87 entries without verified structure excluded (77 CAS='Not available', 1 blank CAS, 9 unmatched CAS; excluded non-reporting = {ex87_10_pct:.2f}% / {ex87_100_pct:.2f}%)"},
            {"benchmark": "Wong Produce nDATA (2025)", "stage": "3. Clean Binary Fortified Cells (Included 1,000)", "count": int(len(w_cells_df)), "notes": f"Out of 120,000 cells ({w_ambig_ver1000} unconfirmed 'x'/'s' cells [0.028%] excluded; 6,151 unreported = {w_cells_df['unreported'].mean()*100:.2f}% overall: 6.78% at 10 ug/kg, 3.47% at 100 ug/kg)"},
        ]
    )
    pd.DataFrame(flow_rows).to_csv(tab_dir / "cohort_and_eligibility_flow.csv", index=False)

    audit_payload = {
        "kruve_response": {
            "clean_rows": int(len(df_k_merged)),
            "esi_pos_rows": n_k_pos,
            "esi_neg_rows": n_k_neg,
            "unique_raw_smiles": int(df_k_merged["SMILES_clean"].nunique()),
            "unique_ik14": int(df_k_merged["ik14"].nunique()),
            "unique_murcko_scaffolds": int(df_k_merged["murcko_scaffold"].nunique()),
            "unique_study_groups": int(df_k_merged["publication"].nunique()),
            "unique_instrument_models": int(df_k_merged["instrument_model"].nunique()),
            "target_studies_ge40_rows": n_k_ge40,
            "paired_target_studies_ge30_ik14": n_k_paired,
        },
        "malm2024_norman": {
            "participating_institutions_table_s4": n_institutions_s4,
            "anonymized_workflow_ids": 41,
            "table_s5_instrument_datasets": n_datasets_s5,
            "raw_s8c_rows": int(len(df_s8c)),
            "spiked_entries_s2a": int(len(s2a_clean)),
            "suspects_s1b": len(all_45_suspects),
            "ilis_s2a": ilis_in_s2a,
            "globally_excluded_unstable_s6b": globally_excluded_unstable,
            "stable_evaluated_suspects": len(stable_42_suspects),
            "unique_stable_suspect_scaffolds": int(susp_meta[susp_meta["Compound"].isin(stable_42_suspects)]["murcko_scaffold"].nunique()),
            "crosswalk_audit_note": "Table S4 (37 institutions), Table S5 (41 anonymized dataset codes DS_AF..DS_WL), and Table S8a-c (41 anonymized workflow IDs L1..L41) are intentionally unlinked in the public SI. Evaluation units are held-out workflow IDs (L1..L41).",
            "grids": grid_stats,
        },
        "wong2025_external_ndata": {
            "total_numbered_pesticides_s6": 1087,
            "unnumbered_duplicate_adduct_rows_skipped": w_unnumbered_rows_skipped,
            "cross_tier_name_variants_matched_by_number": n_name_variants_10_vs_100,
            "mass_verified_pesticides": int(len(w_ver_curated)),
            "direct_s1_mass_tolerance_da": UNIFIED_MASS_TOL_DA,
            "max_observed_s1_mass_diff_da": round(max_s1_mass_diff, 6),
            "s1_adduct_derived_reference_mass_entries": s1_special_notes,
            "salt_stripped_entries": n_salt_stripped,
            "duplicate_ik14_isomer_groups": n_dup_ik14_groups,
            "duplicate_ik14_total_entries": n_dup_ik14_entries,
            "excluded_no_verified_structure_total": int(len(w_ex)),
            "excluded_breakdown": {
                "cas_not_available": ex_cas_not_avail,
                "cas_blank": ex_cas_blank,
                "cas_present_unmatched_mass": ex_cas_unmatched,
            },
            "unique_ik14": int(w_ver_curated["ik14"].nunique()),
            "unique_murcko_scaffolds": int(w_ver_curated["murcko_scaffold"].nunique()),
            "clean_fortified_cells": int(len(w_cells_df)),
            "ambiguous_xs_cells_excluded_ver1000": int(w_ambig_ver1000),
            "ambiguous_xs_cells_excluded_ex87": int(w_ambig_ex87),
            "unreported_rate_overall_pct": round(float(w_cells_df["unreported"].mean() * 100.0), 2),
            "unreported_rate_10ppb_pct": round(float(w_cells_df[w_cells_df["conc_ppb"] == 10]["unreported"].mean() * 100.0), 2),
            "unreported_rate_100ppb_pct": round(float(w_cells_df[w_cells_df["conc_ppb"] == 100]["unreported"].mean() * 100.0), 2),
            "excluded_87_unreported_rate_10ppb_pct": ex87_10_pct,
            "excluded_87_unreported_rate_100ppb_pct": ex87_100_pct,
        },
    }
    (audit_dir / "data_curation_audit.json").write_text(json.dumps(audit_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Benchmark records and eligibility counts:", json.dumps(audit_payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
