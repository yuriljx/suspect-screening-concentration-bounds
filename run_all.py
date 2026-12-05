"""Run all analyses from checksum-verified inputs."""
import os
import subprocess
import sys
from pathlib import Path
from scripts.publication_tables import TABLE_CAPTIONS, build_supporting_data, publication_tables

ROOT = Path(__file__).resolve().parent
SCRIPTS = ('01_curate_and_verify_data.py', '02_run_kruve_transfer_exp.py', '03_run_malm_qnta_crc_exp.py', '04_run_blindspot_triage_exp.py', '07_run_ablation_suite.py', '10_run_variance_shrinkage_pfas_suite.py', '12_run_voi_network_and_boundary_suite.py', '05_generate_figures_tables.py', '08_generate_toc_and_si_figures.py')

if __name__ == "__main__":
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(name, "1")
    subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-v"],
                   cwd=ROOT, env=env, check=True)
    for script in SCRIPTS:
        subprocess.run([sys.executable, "-B", str(ROOT / "scripts" / script)], cwd=ROOT, env=env, check=True)
    tables = publication_tables(ROOT)
    formatted = "\n\n".join(TABLE_CAPTIONS[key] + "\n\n" + table for key, table in tables.items())
    (ROOT / "results/tables/publication_tables.md").write_text(formatted + "\n", encoding="utf-8")
    build_supporting_data(ROOT)
