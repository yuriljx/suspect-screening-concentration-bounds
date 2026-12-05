"""Retrieve public benchmark inputs and verify their byte counts and SHA-256 checksums."""

from __future__ import annotations

import csv
import hashlib
import urllib.request
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent

UPSTREAM_URL_CANDIDATES: dict[str, list[str]] = {
    "kruve_20200805_entire_dataset.csv": [
        "https://raw.githubusercontent.com/kruvelab/Ionization_Efficiency_Collection/a85b9acb89b0a3e50d31775837f1001939643d98/data/20200805_entire_dataset.csv",
    ],
    "malm2024_ac4c02902_si_001.xlsx": [
        "https://pure.uva.nl/ws/files/230184510/ac4c02902_si_001.xlsx",
        "https://ndownloader.figshare.com/files/49556895",
        "https://pmc.ncbi.nlm.nih.gov/articles/instance/11483430/bin/ac4c02902_si_001.xlsx",
    ],
    "malm2024_ac4c02902_si_002.xlsx": [
        "https://pure.uva.nl/ws/files/230184512/ac4c02902_si_002.xlsx",
        "https://ndownloader.figshare.com/files/49556898",
        "https://pmc.ncbi.nlm.nih.gov/articles/instance/11483430/bin/ac4c02902_si_002.xlsx",
    ],
    "pu2025_216_2025_5796_MOESM2_ESM.xlsx": [
        "https://pasteur.epa.gov/uploads/10.23719/d-5dvh/216_2025_5796_MOESM2_ESM.xlsx",
        "https://static-content.springer.com/esm/art%3A10.1007%2Fs00216-025-05796-1/MediaObjects/216_2025_5796_MOESM2_ESM.xlsx",
    ],
    "pu2024_216_2023_5117_MOESM1_ESM.zip": [
        "https://static-content.springer.com/esm/art%3A10.1007%2Fs00216-023-05117-4/MediaObjects/216_2023_5117_MOESM1_ESM.zip",
        "https://pmc.ncbi.nlm.nih.gov/articles/instance/10850229/bin/216_2023_5117_MOESM1_ESM.zip",
    ],
    "kruve2021_Results_samples.csv": [
        "https://raw.githubusercontent.com/kruvelab/semi-quantification-water-micropollutants/60de66714545fda9486f5bcbdb2432348f5d80fe/Results_samples.csv",
        "https://raw.githubusercontent.com/kruvelab/semi-quantification-water-micropollutants/main/Results_samples.csv",
    ],
}

MANUAL_LANDING_PAGES: dict[str, str] = {
    "kruve_20200805_entire_dataset.csv": "https://github.com/kruvelab/Ionization_Efficiency_Collection",
    "malm2024_ac4c02902_si_001.xlsx": "https://dare.uva.nl/id/1cfcd697-104d-4ddd-984e-9edf2f7dc0e8 (or DOI: 10.1021/acs.analchem.4c02902)",
    "malm2024_ac4c02902_si_002.xlsx": "https://dare.uva.nl/id/1cfcd697-104d-4ddd-984e-9edf2f7dc0e8 (or DOI: 10.1021/acs.analchem.4c02902)",
    "pu2025_216_2025_5796_MOESM2_ESM.xlsx": "https://doi.org/10.23719/d-5dvh (or DOI: 10.1007/s00216-025-05796-1)",
    "pu2024_216_2023_5117_MOESM1_ESM.zip": "https://doi.org/10.1007/s00216-023-05117-4 (PMC10850229)",
    "kruve2021_Results_samples.csv": "https://github.com/kruvelab/semi-quantification-water-micropollutants (DOI: 10.1007/s00216-020-03109-2)",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_exact(path: Path, exp_bytes: int, exp_sha: str) -> bool:
    if not path.exists() or path.stat().st_size != exp_bytes:
        return False
    return sha256_file(path).lower() == exp_sha.lower()


def main() -> None:
    raw_dir = ROOT / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    with (ROOT / "data/FILE_MANIFEST.csv").open(encoding="utf-8-sig", newline="") as handle:
        manifest = list(csv.DictReader(handle))

    for row in manifest:
        fname = str(row["filename"])
        exp_bytes = int(row["size_bytes"])
        exp_sha = str(row["sha256"]).strip()
        fpath = raw_dir / fname

        if fpath.exists():
            if verify_exact(fpath, exp_bytes, exp_sha):
                print(f"Verified existing {fname} ({exp_bytes:,} bytes, SHA-256 OK)")
                continue
            print(f"Existing file does not match the manifest: {fname}")
        candidates = UPSTREAM_URL_CANDIDATES.get(fname, [])
        last_err = ""
        for url in candidates:
            with tempfile.NamedTemporaryFile(dir=raw_dir, prefix=f"{fname}.", suffix=".part", delete=False) as tmp:
                part_path = Path(tmp.name)
            try:
                print(f"Downloading {fname} from {url} ...")
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=120) as resp, part_path.open("wb") as out_f:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        out_f.write(chunk)
                if verify_exact(part_path, exp_bytes, exp_sha):
                    part_path.replace(fpath)
                    break
                got_sz = part_path.stat().st_size if part_path.exists() else 0
                last_err = f"downloaded {got_sz:,} bytes from {url}, expected {exp_bytes:,} bytes with SHA-256 {exp_sha}"
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc} ({url})"
            finally:
                if part_path.exists():
                    part_path.unlink()

        if not verify_exact(fpath, exp_bytes, exp_sha):
            landing = MANUAL_LANDING_PAGES.get(fname, str(row.get("source_url_or_doi", "")))
            raise RuntimeError(
                f"Could not automatically retrieve verified {fname} ({last_err}). "
                f"Please download it manually from {landing}, place it at {fpath} "
                f"(expected {exp_bytes:,} bytes, SHA-256 {exp_sha}), and re-run fetch_raw_data.py."
            )
        print(f"Verified {fname} ({exp_bytes:,} bytes, SHA-256 OK)")


if __name__ == "__main__":
    main()
