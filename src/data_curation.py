"""Data ingestion, SHA-256 verification, eligibility grid construction, and RDKit descriptors."""

from __future__ import annotations

import hashlib
import warnings
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore", category=UserWarning)

def compile_motifs(expressions: Dict[str, Tuple[str, ...]]) -> Dict[str, Tuple[Chem.Mol, ...]]:
    """Fail at startup if a named substructure query cannot be parsed."""
    motifs = {}
    for name, alternatives in expressions.items():
        queries = tuple(Chem.MolFromSmarts(smarts) for smarts in alternatives)
        if not queries or any(query is None for query in queries):
            raise ValueError(f"Invalid SMARTS for {name}: {alternatives}")
        motifs[name] = queries
    return motifs


_SMARTS_PATTERNS = compile_motifs({
    "basic_amine": ("[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(N=O)]",),
    "arom_nitrogen": ("[n]",),
    "carboxylic_acid": ("[CX3](=O)[OX2H1]",),
    "phenol_or_enol": ("[OX2H1]-[c]", "[OX2H1]-[CX3]=[CX3]"),
    "sulfonamide_or_sulfonic": ("[SX4](=O)(=O)[NX3,OX2H]",),
    # Count carbonyls (including esters) and non-acyl ether oxygens.
    "carbonyl_ester_ether": ("[CX3]=[OX1]", "[OX2;!$([O]-[CX3]=[OX1])]([#6])[#6]"),
    # Triazine isomers and azoles with adjacent or separated heteroatoms.
    "triazine_or_azole": ("n1nnccc1", "n1ncncc1", "n1cncnc1", "n1[n,o,s]aaa1", "n1a[n,o,s]aa1"),
    "benzothiazole_or_thiazole": ("c1ncsc1",),
    "phosphate_or_phosphonate": ("[PX4](=O)([OX2])[OX2]",),
})


def sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_raw_files(manifest_file: Path, raw_dir: Path, expected_names: Set[str]) -> None:
    """Verify archived input bytes before curation without rewriting the reference manifest."""
    records = pd.read_csv(manifest_file, dtype={"sha256": str}).set_index("filename", verify_integrity=True)
    if set(records.index) != expected_names:
        raise ValueError("Raw manifest file names differ from the expected input set.")
    for name, record in records.iterrows():
        source = raw_dir / name
        if source.stat().st_size != int(record["size_bytes"]) or sha256_of_file(source) != record["sha256"]:
            raise ValueError(f"Raw file size or SHA-256 differs from the reference manifest: {name}")


def read_xlsx_sheet(xlsx_file: Path, sheet_name: str, header_row_idx: int = 1) -> pd.DataFrame:
    """Zero-dependency deterministic XLSX sheet reader via standard XML zip parsing."""
    ns = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(xlsx_file, "r") as z:
        sst: List[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall("main:si", ns):
                sst.append("".join([t.text or "" for t in si.findall(".//main:t", ns)]))
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        rid_map = {r.attrib["Id"]: r.attrib["Target"] for r in rels}
        target: Optional[str] = None
        for sh in wb.findall(".//main:sheet", ns):
            if sh.attrib["name"] == sheet_name:
                t = rid_map[sh.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]]
                target = t if t.startswith("xl/") else "xl/" + t.lstrip("/")
                break
        if target is None:
            raise KeyError(f"Sheet '{sheet_name}' not found in {xlsx_file.name}")

        def col_to_idx(cell_ref: str) -> int:
            letters = "".join([ch for ch in cell_ref if ch.isalpha()])
            idx = 0
            for ch in letters:
                idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
            return idx - 1

        rows: List[List[Optional[str]]] = []
        with z.open(target) as f:
            for _, elem in ET.iterparse(f, events=("end",)):
                if elem.tag.endswith("}row"):
                    row_dict: Dict[int, Optional[str]] = {}
                    max_c = -1
                    for c in elem:
                        if not c.tag.endswith("}c"):
                            continue
                        c_idx = col_to_idx(c.attrib.get("r", "A1"))
                        max_c = max(max_c, c_idx)
                        ctype = c.attrib.get("t", "")
                        v_el = c.find("main:v", ns)
                        is_el = c.find("main:is", ns)
                        val: Optional[str] = None
                        if v_el is not None and v_el.text is not None:
                            val = sst[int(v_el.text)] if ctype == "s" else v_el.text
                        elif is_el is not None:
                            val = "".join([x.text or "" for x in is_el.findall(".//main:t", ns)])
                        row_dict[c_idx] = val
                    if max_c >= 0:
                        rows.append([row_dict.get(i, None) for i in range(max_c + 1)])
                    elem.clear()

        hdr_raw = rows[header_row_idx]
        hdr: List[str] = []
        seen: Dict[str, int] = {}
        for i, h in enumerate(hdr_raw):
            name = " ".join(str(h).split()).strip() if h is not None and str(h).strip() else f"col_{i}"
            if name in seen:
                seen[name] += 1
                name = f"{name}_{seen[name]}"
            else:
                seen[name] = 0
            hdr.append(name)
        data = rows[header_row_idx + 1 :]
        norm_data = [r[: len(hdr)] + [None] * max(0, len(hdr) - len(r)) for r in data]
        return pd.DataFrame(norm_data, columns=hdr)


def read_xlsx_raw_grid(xlsx_file: Path, sheet_name: str) -> List[List[str]]:
    """Read an XLSX worksheet as a 0-based 2D string grid preserving exact Excel row/column coordinates."""
    ns = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(xlsx_file, "r") as z:
        sst: List[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall("main:si", ns):
                sst.append("".join([t.text or "" for t in si.findall(".//main:t", ns)]))
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        rid_map = {r.attrib["Id"]: r.attrib["Target"] for r in rels}
        target: Optional[str] = None
        for sh in wb.findall(".//main:sheet", ns):
            if sh.attrib["name"] == sheet_name:
                t = rid_map[sh.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]]
                target = t if t.startswith("xl/") else "xl/" + t.lstrip("/")
                break
        if target is None:
            raise KeyError(f"Sheet '{sheet_name}' not found in {xlsx_file.name}")

        def col_to_idx(cell_ref: str) -> int:
            letters = "".join([ch for ch in cell_ref if ch.isalpha()])
            idx = 0
            for ch in letters:
                idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
            return idx - 1

        parsed_rows: Dict[int, Dict[int, str]] = {}
        max_r, max_c = 0, 0
        with z.open(target) as f:
            for _, elem in ET.iterparse(f, events=("end",)):
                if elem.tag.endswith("}row"):
                    r_idx = int(elem.attrib.get("r", "1")) - 1
                    max_r = max(max_r, r_idx)
                    r_dict: Dict[int, str] = {}
                    for c in elem:
                        if not c.tag.endswith("}c"):
                            continue
                        c_idx = col_to_idx(c.attrib.get("r", "A1"))
                        max_c = max(max_c, c_idx)
                        ctype = c.attrib.get("t", "")
                        v_el = c.find("main:v", ns)
                        is_el = c.find("main:is", ns)
                        val = ""
                        if v_el is not None and v_el.text is not None:
                            val = sst[int(v_el.text)] if ctype == "s" else v_el.text
                        elif is_el is not None:
                            val = "".join([x.text or "" for x in is_el.findall(".//main:t", ns)])
                        r_dict[c_idx] = str(val)
                    parsed_rows[r_idx] = r_dict
                    elem.clear()
        return [[parsed_rows.get(r_i, {}).get(c_i, "") for c_i in range(max_c + 1)] for r_i in range(max_r + 1)]


def build_master_eligibility_grid(
    all_candidate_workflows: Sequence[str],
    all_samples: Sequence[str],
    stable_suspects: Sequence[str],
    confirmed_active_runs: Set[Tuple[str, str]],
    quant_rows_df: pd.DataFrame,
    design_conc_map: Dict[Tuple[str, str], float],
    eval_conc_map: Dict[Tuple[str, str], float],
) -> pd.DataFrame:
    """Construct workflow x sample x compound eligibility grid from master protocol tables."""
    if len(quant_rows_df) > 0:
        dup_mask = quant_rows_df.duplicated(subset=["Laboratory", "Sample", "Compound", "Quantification approach"], keep=False)
        if dup_mask.any():
            raise ValueError(f"Duplicate quantitative records detected: {int(dup_mask.sum())} conflicting rows.")

    valid_q = quant_rows_df.copy()
    valid_q["pred_M"] = pd.to_numeric(valid_q["pred_M"], errors="coerce")
    valid_q = valid_q[np.isfinite(valid_q["pred_M"]) & (valid_q["pred_M"] > 0)].copy()

    any_reported = set(zip(valid_q["Laboratory"], valid_q["Sample"], valid_q["Compound"]))
    rf_sub = valid_q[valid_q["Quantification approach"] == "RandFor-IE"]
    rf_map = dict(zip(zip(rf_sub["Laboratory"], rf_sub["Sample"], rf_sub["Compound"]), rf_sub["pred_M"]))
    runs_with_any_output = set(zip(valid_q["Laboratory"], valid_q["Sample"]))

    records = []
    for wf in all_candidate_workflows:
        for smp in all_samples:
            run_eligible = (wf, smp) in confirmed_active_runs
            run_has_output = (wf, smp) in runs_with_any_output
            for comp in stable_suspects:
                if not run_eligible:
                    status = "WORKFLOW_OR_RUN_INELIGIBLE"
                    rep_flag = np.nan
                    unrep_flag = np.nan
                    rf_val = np.nan
                else:
                    in_any = (wf, smp, comp) in any_reported
                    rf_val = rf_map.get((wf, smp, comp), np.nan)
                    if in_any and np.isfinite(rf_val):
                        status = "ELIGIBLE_REPORTED_RF"
                        rep_flag = 1
                        unrep_flag = 0
                    elif in_any:
                        status = "ELIGIBLE_REPORTED_ABSTAINED_NO_RF"
                        rep_flag = 1
                        unrep_flag = 0
                    elif not run_has_output:
                        status = "ACTIVE_RUN_ZERO_REPORTED"
                        rep_flag = 0
                        unrep_flag = 1
                    else:
                        status = "ELIGIBLE_UNREPORTED"
                        rep_flag = 0
                        unrep_flag = 1

                records.append(
                    {
                        "Workflow_ID": wf,
                        "Laboratory": wf,
                        "Sample": smp,
                        "Compound": comp,
                        "run_eligible": int(run_eligible),
                        "cell_status": status,
                        "reported_any": rep_flag,
                        "unreported": unrep_flag,
                        "design_conc_M": design_conc_map.get((smp, comp), np.nan),
                        "eval_conc_M": eval_conc_map.get((smp, comp), np.nan),
                        "pred_RandFor_IE_M": rf_val,
                    }
                )
    return pd.DataFrame(records)


def largest_fragment_mol(smiles: str) -> Optional[Chem.Mol]:
    """Keep the fragment with most heavy atoms (first on a tie), preserving input charge."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    s = smiles.strip().replace("\xa0", "")
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        return None
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if len(frags) > 1:
        mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    return mol


def compute_molecular_table(unique_smiles: List[str], n_fp_bits: int = 64) -> pd.DataFrame:
    """Compute canonical identity (InChIKey14, Murcko scaffold), 28 LC-MS descriptors, and Morgan FP."""
    morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_fp_bits)
    records = []
    for raw_smi in unique_smiles:
        mol = largest_fragment_mol(raw_smi)
        if mol is None:
            continue
        canon_smi = Chem.MolToSmiles(mol, canonical=True)
        ik = Chem.MolToInchiKey(mol)
        if not ik or len(ik) < 14:
            raise ValueError(f"RDKit InChIKey generation unavailable or failed for SMILES: {raw_smi}")
        ik14 = ik[:14]
        try:
            scaf_mol = MurckoScaffold.GetScaffoldForMol(mol)
            scaf_smi = Chem.MolToSmiles(scaf_mol, canonical=True) if scaf_mol and scaf_mol.GetNumHeavyAtoms() > 0 else "ACYCLIC"
        except Exception:
            scaf_smi = "ACYCLIC"

        heavy = max(1, mol.GetNumHeavyAtoms())
        hetero = Lipinski.NumHeteroatoms(mol)
        atoms = [a.GetSymbol() for a in mol.GetAtoms()]
        halogens = sum(1 for sym in atoms if sym in ("F", "Cl", "Br", "I"))
        sulfurs = sum(1 for sym in atoms if sym == "S")
        phosphorus = sum(1 for sym in atoms if sym == "P")

        row: Dict[str, object] = {
            "raw_smiles": raw_smi,
            "canon_smiles": canon_smi,
            "inchikey": ik,
            "ik14": ik14,
            "murcko_scaffold": scaf_smi,
            "mw": Descriptors.MolWt(mol),
            "exact_mw": Descriptors.ExactMolWt(mol),
            "rdkit_clogp": Crippen.MolLogP(mol),
            "rdkit_mr": Crippen.MolMR(mol),
            "tpsa": rdMolDescriptors.CalcTPSA(mol),
            "hbd": Lipinski.NumHDonors(mol),
            "hba": Lipinski.NumHAcceptors(mol),
            "rot_bonds": Lipinski.NumRotatableBonds(mol),
            "fsp3": rdMolDescriptors.CalcFractionCSP3(mol),
            "ring_count": Lipinski.RingCount(mol),
            "arom_rings": rdMolDescriptors.CalcNumAromaticRings(mol),
            "heavy_atoms": float(heavy),
            "hetero_atoms": float(hetero),
            "hetero_ratio": float(hetero) / float(heavy),
            "formal_charge": float(Chem.GetFormalCharge(mol)),
            "amide_bonds": float(rdMolDescriptors.CalcNumAmideBonds(mol)),
            "halogen_count": float(halogens),
            "sulfur_count": float(sulfurs),
            "phosphorus_count": float(phosphorus),
        }
        for pname, alternatives in _SMARTS_PATTERNS.items():
            sites = {tuple(sorted(match)) for query in alternatives for match in mol.GetSubstructMatches(query)}
            row[f"fg_{pname}"] = float(len(sites))

        fp_arr = morgan_gen.GetFingerprintAsNumPy(mol)
        for b in range(n_fp_bits):
            row[f"mfp_{b}"] = float(fp_arr[b])
        records.append(row)

    return pd.DataFrame(records)


RDKIT_PHYSCHEM_COLS: List[str] = [
    "mw",
    "exact_mw",
    "rdkit_clogp",
    "rdkit_mr",
    "tpsa",
    "hbd",
    "hba",
    "rot_bonds",
    "fsp3",
    "ring_count",
    "arom_rings",
    "heavy_atoms",
    "hetero_atoms",
    "hetero_ratio",
    "formal_charge",
    "amide_bonds",
    "halogen_count",
    "sulfur_count",
    "phosphorus_count",
    "fg_basic_amine",
    "fg_arom_nitrogen",
    "fg_carboxylic_acid",
    "fg_phenol_or_enol",
    "fg_sulfonamide_or_sulfonic",
    "fg_carbonyl_ester_ether",
    "fg_triazine_or_azole",
    "fg_benzothiazole_or_thiazole",
    "fg_phosphate_or_phosphonate",
]
