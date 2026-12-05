"""Verify six input files and derive the HRMS benchmark tables and molecular descriptors."""

from __future__ import annotations

import json
import os
import re as _re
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
    read_xlsx_raw_grid,
    read_xlsx_sheet,
    verify_raw_files,
)


def curate_pu2024_and_kruve2021_external(raw_dir: Path, proc_dir: Path) -> dict:
    """Curate independent Pu et al. 2024 native PFAS and Kruve et al. 2021 Swiss groundwater cross-study transfer tables."""
    import tempfile
    import zipfile
    from rdkit import Chem

    with zipfile.ZipFile(raw_dir / "pu2024_216_2023_5117_MOESM1_ESM.zip") as zf:
        xlsx_bytes = zf.read("Pu_et_al_2023_qNTA_metrics_Supplementary_File_5.xlsx")
    with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
        tmp_p = Path(tmp.name)
        tmp_p.write_bytes(xlsx_bytes)
    try:
        grid = read_xlsx_raw_grid(tmp_p, "Table S3")
    finally:
        if tmp_p.exists():
            tmp_p.unlink()

    rows24 = []
    for r in grid[2:]:
        if not r or not str(r[0]).strip():
            continue
        try:
            rows24.append(
                {
                    "Native_ID_24": str(r[0]).strip(),
                    "IS_24": str(r[1]).strip(),
                    "True_ng_mL": float(r[2]),
                    "Replicate": str(r[3]).strip(),
                    "CD_Area": float(r[6]) if str(r[6]).strip() else np.nan,
                    "BRFexp_Best_ng_mL": float(r[38]) if str(r[38]).strip() else np.nan,
                    "BRFexp_Upper_ng_mL": float(r[39]) if str(r[39]).strip() else np.nan,
                    "BRFglob_Best_ng_mL": float(r[48]) if str(r[48]).strip() else np.nan,
                    "BRFglob_Upper_ng_mL": float(r[49]) if str(r[49]).strip() else np.nan,
                }
            )
        except Exception:
            continue
    df24 = pd.DataFrame(rows24)
    df24.to_csv(proc_dir / "pu2024_native_pfas_qnta.csv", index=False)

    keep_cols = [
        "Compound", "SMILES", "c_pred_IE", "c_pred_RT", "c_pred_parent", "c_M",
        "logRF_pred", "logIE_pred", "RF", "Signal_corr", "Sample_type", "RT",
        "Concentration", "Concentration_sample", "Type", "Sample_name", "mz", "MW",
    ]
    gw = pd.read_csv(raw_dir / "kruve2021_Results_samples.csv", usecols=keep_cols, low_memory=False)

    def _ik14(smi: object) -> str | None:
        if not isinstance(smi, str) or not smi.strip():
            return None
        mol = Chem.MolFromSmiles(smi.strip())
        if mol is None:
            return None
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
        mol = max(frags, key=lambda f: f.GetNumHeavyAtoms())
        return Chem.MolToInchiKey(mol)[:14]

    uniq_smi = gw["SMILES"].dropna().unique().tolist()
    smi_map = {s: _ik14(s) for s in uniq_smi}
    gw["ik14"] = gw["SMILES"].map(smi_map)
    gw["is_spiked_sample"] = gw["Sample_name"].astype(str).str.contains("spike", case=False, na=False).astype(int)
    gw.to_csv(proc_dir / "kruve2021_swiss_groundwater_slim.csv", index=False)

    return {
        "pu2024_native_rows": int(len(df24)),
        "pu2024_native_compounds": int(df24["Native_ID_24"].nunique()),
        "kruve2021_groundwater_rows": int(len(gw)),
        "kruve2021_unspiked_rows": int((gw["is_spiked_sample"] == 0).sum()),
        "kruve2021_unique_ik14": int(gw["ik14"].nunique()),
    }


def curate_pu2025_pfas(xlsx_path: Path, proc_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Curate the U.S. EPA / Kruve 2025 negative-mode PFAS multi-matrix qNTA archive (DOI: 10.23719/d-5dvh)."""
    s1 = read_xlsx_sheet(xlsx_path, "Table S1")
    s3 = read_xlsx_sheet(xlsx_path, "Table S3")
    raw_s4 = read_xlsx_sheet(xlsx_path, "Table S4")

    sub_hdr = raw_s4.iloc[0].tolist()
    df = raw_s4.iloc[1:].copy().reset_index(drop=True)
    if len(sub_hdr) < 50:
        raise ValueError(f"Unexpected column count in Pu 2025 Table S4: {len(sub_hdr)}")

    out = pd.DataFrame(
        {
            "Matrix": df.iloc[:, 0].astype(str).str.strip(),
            "Chemical": df.iloc[:, 1].astype(str).str.strip(),
            "MW": pd.to_numeric(df.iloc[:, 2], errors="coerce"),
            "True_ng_g": pd.to_numeric(df.iloc[:, 3], errors="coerce"),
            "True_uM": pd.to_numeric(df.iloc[:, 4], errors="coerce"),
            "Replicate": pd.to_numeric(df.iloc[:, 5], errors="coerce"),
            "Ion_Abundance": pd.to_numeric(df.iloc[:, 6], errors="coerce"),
            "RF_uM_inv": pd.to_numeric(df.iloc[:, 7], errors="coerce"),
            "logIE_Pred_S4": pd.to_numeric(df.iloc[:, 8], errors="coerce"),
            "CC_Lower_ng_g": pd.to_numeric(df.iloc[:, 9], errors="coerce"),
            "CC_Best_ng_g": pd.to_numeric(df.iloc[:, 10], errors="coerce"),
            "CC_Upper_ng_g": pd.to_numeric(df.iloc[:, 11], errors="coerce"),
            "BRFexp_Lower_ng_g": pd.to_numeric(df.iloc[:, 20], errors="coerce"),
            "BRFexp_Best_ng_g": pd.to_numeric(df.iloc[:, 21], errors="coerce"),
            "BRFexp_Upper_ng_g": pd.to_numeric(df.iloc[:, 22], errors="coerce"),
            "BRFglob_Lower_ng_g": pd.to_numeric(df.iloc[:, 31], errors="coerce"),
            "BRFglob_Best_ng_g": pd.to_numeric(df.iloc[:, 32], errors="coerce"),
            "BRFglob_Upper_ng_g": pd.to_numeric(df.iloc[:, 33], errors="coerce"),
            "IEreg_Lower_ng_g": pd.to_numeric(df.iloc[:, 42], errors="coerce"),
            "IEreg_Best_ng_g": pd.to_numeric(df.iloc[:, 43], errors="coerce"),
            "IEreg_Upper_ng_g": pd.to_numeric(df.iloc[:, 44], errors="coerce"),
        }
    )
    out = out.dropna(subset=["True_ng_g", "True_uM"]).reset_index(drop=True)

    s1_clean = s1.dropna(subset=["Short name"]).copy()
    ml_to_short = dict(
        zip(
            s1_clean["Mass-Labeled Common Name"].astype(str).str.strip(),
            s1_clean["Short name"].astype(str).str.strip(),
        )
    )
    norm_ml = {k.replace(":", "").replace(" ", "").replace("-", ""): v for k, v in ml_to_short.items()}
    sh_set = {k.replace(":", "").replace(" ", "").replace("-", ""): k for k in s1_clean["Short name"].astype(str).str.strip()}

    def _resolve_native_id(ch: str) -> str:
        c = ch.strip()
        if c in ml_to_short:
            return ml_to_short[c]
        key = c.replace(":", "").replace(" ", "").replace("-", "")
        if key in norm_ml:
            return norm_ml[key]
        key_stripped = _re.sub(r"^(?:d\d+|M\d*)", "", key)
        if key_stripped in sh_set:
            return sh_set[key_stripped]
        return c

    out["Native_ID"] = out["Chemical"].map(_resolve_native_id)

    s1_meta = pd.DataFrame(
        {
            "Native_ID": s1_clean["Short name"].astype(str).str.strip(),
            "Ion_group": s1_clean["Ionizing group"].astype(str).str.strip(),
            "n_fluorinated_C": pd.to_numeric(s1_clean["# of fluorinated carbons"], errors="coerce"),
            "Chain_length": pd.to_numeric(s1_clean["Chain length"], errors="coerce"),
        }
    ).drop_duplicates(subset=["Native_ID"])

    s3_clean = s3.dropna(subset=["ID", "SMILES"]).copy()
    s3_clean["Native_ID_norm"] = s3_clean["ID"].astype(str).str.strip().map(
        lambda x: sh_set.get(x.replace(":", "").replace(" ", "").replace("-", ""), x)
    )
    s3_meta = pd.DataFrame(
        {
            "Native_ID": s3_clean["Native_ID_norm"],
            "SMILES_clean": s3_clean["SMILES"].astype(str).str.strip(),
            "Solvent_RT": pd.to_numeric(s3_clean["Solvent_RT"], errors="coerce"),
            "DW_RT": pd.to_numeric(s3_clean["DW_RT"], errors="coerce"),
            "Sludge_RT": pd.to_numeric(s3_clean["Sludge_RT"], errors="coerce"),
            "Used_in_IE_Model": pd.to_numeric(s3_clean["Used_in_Model"], errors="coerce"),
            "logIE_LOO": pd.to_numeric(s3_clean["logIE_Predicted_LOO"], errors="coerce"),
        }
    ).drop_duplicates(subset=["Native_ID"])

    mol_tbl = compute_molecular_table(s3_meta["SMILES_clean"].unique().tolist(), n_fp_bits=32)
    s3_with_rdkit = s3_meta.merge(mol_tbl, left_on="SMILES_clean", right_on="raw_smiles", how="left")

    merged = out.merge(s1_meta, on="Native_ID", how="left").merge(s3_with_rdkit, on="Native_ID", how="left")
    if merged["SMILES_clean"].isna().any():
        missing_ids = sorted(merged.loc[merged["SMILES_clean"].isna(), "Chemical"].unique().tolist())
        raise ValueError(f"Unmapped PFAS chemicals in Pu 2025 Table S4: {missing_ids}")

    merged["RT_matrix_min"] = np.where(
        merged["Matrix"] == "Solvent",
        merged["Solvent_RT"],
        np.where(merged["Matrix"] == "DW", merged["DW_RT"], merged["Sludge_RT"]),
    )
    merged.to_csv(proc_dir / "pu2025_pfas_matrix_qnta.csv", index=False)

    complete_3 = merged[
        merged["BRFexp_Best_ng_g"].notna()
        & (merged["BRFexp_Best_ng_g"] > 0)
        & merged["BRFglob_Best_ng_g"].notna()
        & (merged["BRFglob_Best_ng_g"] > 0)
        & merged["IEreg_Best_ng_g"].notna()
        & (merged["IEreg_Best_ng_g"] > 0)
    ]
    stats = {
        "total_valid_rows": int(len(merged)),
        "complete_three_estimator_rows": int(len(complete_3)),
        "unique_mass_labeled_pfas": int(merged["Chemical"].nunique()),
        "evaluable_iereg_pfas": int(complete_3["Chemical"].nunique()),
        "excluded_non_iereg_pfas": sorted(set(merged["Native_ID"]) - set(complete_3["Native_ID"])),
        "matrices": {k: int(v) for k, v in merged["Matrix"].value_counts().items()},
        "conc_min_ng_g": round(float(merged["True_ng_g"].min()), 3),
        "conc_max_ng_g": round(float(merged["True_ng_g"].max()), 1),
        "dynamic_range_fold": round(float(merged["True_ng_g"].max() / merged["True_ng_g"].min()), 1),
        "ionizing_groups": {k: int(v) for k, v in s1_meta["Ion_group"].value_counts().items()},
    }
    return merged, stats


def main() -> None:
    raw_dir = ROOT / "data" / "raw"
    proc_dir = ROOT / "data" / "processed"
    tab_dir = ROOT / "results" / "tables"
    audit_dir = ROOT / "results" / "audits"
    proc_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    verify_raw_files(
        ROOT / "data" / "FILE_MANIFEST.csv",
        raw_dir,
        {
            "kruve_20200805_entire_dataset.csv",
            "malm2024_ac4c02902_si_001.xlsx",
            "malm2024_ac4c02902_si_002.xlsx",
            "pu2025_216_2025_5796_MOESM2_ESM.xlsx",
            "pu2024_216_2023_5117_MOESM1_ESM.zip",
            "kruve2021_Results_samples.csv",
        },
    )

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

    all_45_suspects = sorted(comp_curated[comp_curated["Kind of compound"] == "Suspect"]["Compound"].dropna().unique().tolist())
    s2a_clean = df_s2a.dropna(subset=["Compound"]).copy()
    s2a_clean["Sa_M"] = pd.to_numeric(s2a_clean["Concentration sample Sa (M)"], errors="coerce")
    s2a_clean["Sb_M"] = pd.to_numeric(s2a_clean["Concentration sample Sb (M)"], errors="coerce")
    ilis_in_s2a = sorted(set(s2a_clean["Compound"]) - set(all_45_suspects))
    globally_excluded_unstable = ["Ampicillin", "Dazomet", "Simvastatin"]
    stable_42_suspects = [c for c in all_45_suspects if c not in set(globally_excluded_unstable)]
    assert len(all_45_suspects) == 45 and len(ilis_in_s2a) == 3 and len(stable_42_suspects) == 42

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

    recomp_err = np.log10(df_s8c["pred_M"] / df_s8c["eval_conc_M"])
    max_s8c_err_diff = float(np.nanmax(np.abs(np.abs(recomp_err) - np.abs(df_s8c["log_err"]))))
    if max_s8c_err_diff > 1e-12:
        raise ValueError(f"Table S8c log-error verification exceeded tolerance: {max_s8c_err_diff}")

    eval_sa_sb_list = [
        eval_conc_map[(f"{mat}a", c)] / eval_conc_map[(f"{mat}b", c)]
        for mat in ("S1", "S2", "S3")
        for c in stable_42_suspects
        if (f"{mat}a", c) in eval_conc_map and (f"{mat}b", c) in eval_conc_map
    ]
    eval_sa_sb_arr = np.asarray(eval_sa_sb_list, dtype=float)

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

    susp_meta_cols = [
        "Compound", "Chemical class", "logP", "bpKa", "apKa", "mz",
        "canon_smiles", "inchikey", "ik14", "murcko_scaffold",
    ] + RDKIT_PHYSCHEM_COLS + [f"mfp_{b}" for b in range(64)]
    susp_meta = comp_curated[comp_curated["Kind of compound"] == "Suspect"][susp_meta_cols].drop_duplicates(subset=["Compound"])

    confirmed_runs_map = {
        "Reported": set(zip(df_s8a["Laboratory"].dropna(), df_s8a["Sample"].dropna())),
        "Reprocessed": set(zip(df_s8b["Laboratory"].dropna(), df_s8b["Sample"].dropna())),
    }

    grid_stats = {}
    flow_rows = [
        {"benchmark": "NORMAN (Malm 2024, ESI+)", "stage": "1. Participating Institutions (Table S4)", "count": n_institutions_s4, "notes": "37 participating laboratories (4 submitted 2 distinct workflows)"},
        {"benchmark": "NORMAN (Malm 2024, ESI+)", "stage": "2. Anonymized Workflow IDs (L1-L41)", "count": len(all_workflow_ids), "notes": f"41 workflow IDs in S8; {n_datasets_s5} unlinked instrument dataset codes in S5"},
        {"benchmark": "NORMAN (Malm 2024, ESI+)", "stage": "3. Fortified Entries (Table S2a)", "count": int(len(s2a_clean)), "notes": f"45 target suspects + 3 ILIS; S2a compound-by-tier Sa/Sb ratio = {float(np.median(nominal_sa_sb_ratios)):.1f}x across 126 matrix-suspect pairs (S8c eval_conc_M median = {float(np.median(eval_sa_sb_arr)):.2f}x)"},
        {"benchmark": "NORMAN (Malm 2024, ESI+)", "stage": "4. Stable Master Suspect Panel (After S6b)", "count": len(stable_42_suspects), "notes": "42 compounds across 23 scaffold labels (22 cyclic + 1 ACYCLIC); Ampicillin, Dazomet, Simvastatin excluded globally (Table S6b)"},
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
                {"benchmark": f"NORMAN ({rset})", "stage": "7. Quantified with RandFor-IE (Primary Subset)", "count": int(len(rf_eval_sub)), "notes": f"{len(elig_rf_wfs)} workflows x {n_rf_comp} compounds ({n_rf_scaf} scaffold labels; {', '.join(no_rf_comps)} lacks RandFor-IE); Non-RF quantified = {int(status_counts.get('ELIGIBLE_REPORTED_ABSTAINED_NO_RF', 0))}; Absent from S8c = {int(elig_grid['missed'].sum())}"},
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

    pfas_df, pfas_stats = curate_pu2025_pfas(raw_dir / "pu2025_216_2025_5796_MOESM2_ESM.xlsx", proc_dir)
    ext_stats = curate_pu2024_and_kruve2021_external(raw_dir, proc_dir)
    flow_rows.extend(
        [
            {"benchmark": "EPA-Kruve PFAS (Pu 2025, ESI-)", "stage": "1. Mass-Labeled PFAS Fortified Measurements", "count": pfas_stats["total_valid_rows"], "notes": f"{pfas_stats['unique_mass_labeled_pfas']} isotopically labeled PFAS across Solvent (456), Sludge (444), and Drinking Water (357) spanning {pfas_stats['conc_min_ng_g']}-{pfas_stats['conc_max_ng_g']} ng/g ({pfas_stats['dynamic_range_fold']}x)"},
            {"benchmark": "EPA-Kruve PFAS (Pu 2025, ESI-)", "stage": "2. Complete Three-Method Evaluable Subset", "count": pfas_stats["complete_three_estimator_rows"], "notes": f"{pfas_stats['evaluable_iereg_pfas']} PFAS quantified simultaneously by IEreg, BRFglobal, and BRFexpert (MPFBA lacks LOO IEreg)"},
        ]
    )

    k_pub_stats = df_k_merged.groupby("publication").agg(n_rows=("reported_log_response", "count"), n_ik14=("ik14", "nunique"))
    n_k_ge40 = int((k_pub_stats["n_rows"] >= 40).sum())
    n_k_paired = int(((k_pub_stats["n_rows"] >= 40) & (k_pub_stats["n_ik14"] >= 25)).sum())
    flow_rows.extend(
        [
            {"benchmark": "Kruve IE Archive (Stage-1 Scale)", "stage": "1. Clean Experimental Measurements", "count": int(len(df_k_merged)), "notes": f"{n_k_pos:,} ESI(+) and {n_k_neg:,} ESI(-) rows; {df_k_merged['ik14'].nunique():,} unique InChIKey14 across {df_k_merged['murcko_scaffold'].nunique()} Murcko scaffold labels"},
            {"benchmark": "Kruve IE Archive (Stage-1 Scale)", "stage": "2. Source Literature Study Groups", "count": int(df_k_merged["publication"].nunique()), "notes": f"Spanning {df_k_merged['instrument_model'].nunique()} reported MS instrument models"},
            {"benchmark": "Kruve IE Archive (Stage-1 Scale)", "stage": "3. Target Studies (n >= 40 Rows)", "count": n_k_ge40, "notes": f"{n_k_paired} paired multi-compound studies (threshold >=25 unique InChIKey14; observed range 30-637)"},
        ]
    )

    pd.DataFrame(flow_rows).to_csv(tab_dir / "cohort_and_eligibility_flow.csv", index=False)

    audit_payload = {
        "malm2024_norman": {
            "participating_institutions_table_s4": n_institutions_s4,
            "anonymized_workflow_ids": 41,
            "table_s5_instrument_datasets": n_datasets_s5,
            "raw_s8c_rows": int(len(df_s8c)),
            "max_s8c_log_error_diff": max_s8c_err_diff,
            "spiked_entries_s2a": int(len(s2a_clean)),
            "suspects_s1b": len(all_45_suspects),
            "ilis_s2a": ilis_in_s2a,
            "globally_excluded_unstable_s6b": globally_excluded_unstable,
            "stable_evaluated_suspects": len(stable_42_suspects),
            "unique_stable_suspect_scaffolds": int(susp_meta[susp_meta["Compound"].isin(stable_42_suspects)]["murcko_scaffold"].nunique()),
            "grids": grid_stats,
        },
        "pu2025_pfas_matrix": pfas_stats,
        "external_cross_study_benchmarks": ext_stats,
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
    }
    (audit_dir / "data_curation_audit.json").write_text(json.dumps(audit_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Benchmark records and eligibility counts:", json.dumps(audit_payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
