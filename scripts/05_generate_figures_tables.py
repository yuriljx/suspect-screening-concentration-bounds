"""Generate main-text Figures 1–5 at 600 DPI PNG and vector PDF from verified analytical tables."""

from __future__ import annotations

import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from PIL.PngImagePlugin import PngInfo

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8.2,
        "axes.titlesize": 8.9,
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 6.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

PALETTE = {
    "wf": "#3B82F6",
    "comp": "#F59E0B",
    "inter": "#DC2626",
    "within": "#94A3B8",
    "pos": "#0F766E",
    "best": "#047857",
    "null": "#64748B",
    "warn": "#B91C1C",
    "blue": "#1D4ED8",
    "amber": "#D97706",
}

PDF_CLEAN_META = {"Creator": "", "Producer": "", "CreationDate": None, "Title": "", "Author": ""}


def save_both_600(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.08, metadata=PDF_CLEAN_META)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=600, bbox_inches="tight", pad_inches=0.08)
    buf.seek(0)
    with Image.open(buf) as im:
        im.save(out_dir / f"{stem}.png", format="PNG", dpi=(600, 600), pnginfo=PngInfo())
    plt.close(fig)


def plot_fig1_variance_and_voi(tab_dir: Path, fig_dir: Path) -> None:
    """Figure 1: Sequential orthogonal error variance architecture (a) and 90% upper-bound fold-factor narrowing across 7 ESI+/ESI- strategies (b)."""
    vd = pd.read_csv(tab_dir / "exp5a_variance_decomposition_7paradigms.csv")
    v4 = pd.read_csv(tab_dir / "exp6c_norman_voi_4estimators.csv")
    dc = pd.read_csv(tab_dir / "exp6i_schedule_deconfounding_and_pfas_sharing.csv")

    keep = vd[
        (vd["cohort"] == "NORMAN_Reported_ESI+")
        | ((vd["cohort"] == "NORMAN_Reprocessed_ESI+") & (vd["estimator"].isin(["RandFor-IE", "MLR-IE"])))
        | (vd["cohort"] == "EPA_Kruve_PFAS_ESI-")
    ].copy().reset_index(drop=True)

    pretty_labels = []
    for r in keep.itertuples():
        est_clean = r.estimator.replace(" (ESI-)", "")
        if r.cohort == "NORMAN_Reported_ESI+":
            pretty_labels.append(f"NORMAN Rep.: {est_clean}")
        elif r.cohort == "NORMAN_Reprocessed_ESI+":
            pretty_labels.append(f"NORMAN Reproc.: {est_clean}")
        else:
            pretty_labels.append(f"PFAS (ESI−): {est_clean}")

    wf_sh = keep["group_a_marg_pct"].to_numpy(float)
    comp_seq = keep["group_b_seq_pct"].to_numpy(float) if "group_b_seq_pct" in keep.columns else np.maximum(keep["additive_pct"].to_numpy(float) - wf_sh, 0.0)
    inter_sh = keep["interaction_pct"].to_numpy(float)
    within_sh = keep["within_pct"].to_numpy(float)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.9, 3.95), gridspec_kw={"width_ratios": [1.16, 1.18]})

    y1 = np.arange(len(keep))[::-1]
    h1 = 0.58
    ax1.barh(y1, wf_sh, height=h1, color=PALETTE["wf"], alpha=0.88, label="Workflow / matrix")
    ax1.barh(y1, comp_seq, left=wf_sh, height=h1, color=PALETTE["comp"], alpha=0.88, label="Compound (workflow-adjusted)")
    ax1.barh(y1, inter_sh, left=wf_sh + comp_seq, height=h1, color=PALETTE["inter"], alpha=0.88, label="Workflow (matrix) × compound")
    ax1.barh(y1, within_sh, left=wf_sh + comp_seq + inter_sh, height=h1, color=PALETTE["within"], alpha=0.80, label="Within-cell (dilution)")

    for yi, wv, cv, iv in zip(y1, wf_sh, comp_seq, inter_sh):
        if iv >= 13.0:
            ax1.text(wv + cv + iv / 2.0, yi, f"{iv:.0f}%", ha="center", va="center", fontsize=6.2, fontweight="bold", color="white")
        if cv >= 19.0:
            ax1.text(wv + cv / 2.0, yi, f"{cv:.0f}%", ha="center", va="center", fontsize=6.2, fontweight="bold", color="#1E293B")
        if wv >= 16.0:
            ax1.text(wv / 2.0, yi, f"{wv:.0f}%", ha="center", va="center", fontsize=6.2, fontweight="bold", color="white")

    ax1.set_yticks(y1)
    ax1.set_yticklabels(pretty_labels, fontsize=6.9)
    ax1.set_xlim(0, 100)
    ax1.set_ylim(-0.65, len(keep) - 0.15)
    ax1.set_xlabel(r"Share of $\log_{10}$ error sum of squares (%)")
    r2_min = float(keep["marginal_conc_r2_pct"].min())
    r2_max = float(keep["marginal_conc_r2_pct"].max())
    ax1.set_title(f"a  Error variance architecture (Marg. conc. R² = {r2_min:.1f}–{r2_max:.1f}%)", loc="left", fontweight="bold")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, frameon=False, fontsize=6.4)

    fold_rows = []
    for est_nm, lbl_e in [
        ("RandFor-IE", "NORMAN: RandFor-IE"),
        ("MLR-IE", "NORMAN: MLR-IE"),
        ("Structural similarity", "NORMAN: Struct. sim."),
        ("Close eluting", "NORMAN: Close eluting"),
    ]:
        sub_e = v4[v4["estimator"] == est_nm].set_index("scenario_id")
        fold_rows.append((lbl_e, float(sub_e.loc["no_info_fixed", "fold_factor_around_corrected"]), float(sub_e.loc["shared_all_cross", "fold_factor_around_corrected"])))
    for est_nm, lbl_p in [
        ("Kruve IEreg", "PFAS (ESI−): IEreg"),
        ("EPA BRFglobal", "PFAS (ESI−): BRFglobal"),
        ("EPA BRFexpert", "PFAS (ESI−): BRFexpert"),
    ]:
        rp = dc[(dc["regime_id"] == "pfas_orthogonal_ladder") & (dc["estimator"] == est_nm)].iloc[0]
        fold_rows.append((lbl_p, float(rp["fold_factor_raw_90"]), float(rp["fold_factor_shared_90"])))

    y2 = np.arange(len(fold_rows))[::-1]
    hb = 0.34
    raw_f = np.array([r[1] for r in fold_rows], dtype=float)
    shr_f = np.array([r[2] for r in fold_rows], dtype=float)
    rel_drop = (shr_f - raw_f) / raw_f * 100.0

    ax2.axvline(1.0, color="#334155", linestyle="--", linewidth=0.9)
    ax2.barh(y2 + hb / 2, raw_f, height=hb, color=PALETTE["null"], alpha=0.84, label="Constant factor (no extra info)")
    ax2.barh(y2 - hb / 2, shr_f, height=hb, color=PALETTE["best"], alpha=0.90, label="Cross-matrix shared compound residual")
    ax2.set_xscale("log")

    for yi, rf_v, sf_v, rd_v in zip(y2, raw_f, shr_f, rel_drop):
        ax2.text(rf_v * 1.07, yi + hb / 2, f"{rf_v:.2f}×", va="center", fontsize=6.2, color="#334155")
        ax2.text(sf_v * 1.07, yi - hb / 2, f"{sf_v:.2f}× ({rd_v:.0f}%)", va="center", fontsize=6.3, fontweight="bold", color=PALETTE["best"])

    ax2.set_yticks(y2)
    ax2.set_yticklabels([r[0] for r in fold_rows], fontsize=7.0)
    ax2.set_xlim(1.0, 56.0)
    ax2.set_ylim(-0.75, len(fold_rows) - 0.15)
    ax2.set_xlabel("90% upper-bound fold factor (log scale)")
    ax2.set_title("b  Cross-matrix sharing narrows 90% upper bounds", loc="left", fontweight="bold")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=1, frameon=False, fontsize=6.5)

    fig.subplots_adjust(bottom=0.23, wspace=0.40)
    save_both_600(fig, fig_dir, "fig1_voi_overview_and_variance")


def plot_fig2_deconfounding_and_pfas(tab_dir: Path, fig_dir: Path) -> None:
    """Figure 2: NORMAN VOI & schedule deconfounding (a) and orthogonal multi-matrix PFAS actual-bound triage (b)."""
    voi = pd.read_csv(tab_dir / "exp6a_norman_voi_main_rf.csv").set_index("scenario_id")
    dc = pd.read_csv(tab_dir / "exp6i_schedule_deconfounding_and_pfas_sharing.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.9, 3.95), gridspec_kw={"width_ratios": [1.15, 1.11]})

    unc_rf = dc[(dc["regime_id"] == "norman_uncoupled_schedules") & (dc["estimator"] == "RandFor-IE")].iloc[0]
    unc_mlr = dc[(dc["regime_id"] == "norman_uncoupled_schedules") & (dc["estimator"] == "MLR-IE")].iloc[0]
    cnt_rf = dc[(dc["regime_id"] == "norman_counter_scheduled_wetlab") & (dc["estimator"] == "RandFor-IE")].iloc[0]
    cnt_mlr = dc[(dc["regime_id"] == "norman_counter_scheduled_wetlab") & (dc["estimator"] == "MLR-IE")].iloc[0]

    rows_a = [
        ("Workflow offset (all ~40 comp.)", float(voi.loc["lab_offset_oracle", "delta_fcr_1p2uM_pp"]), float(voi.loc["lab_offset_oracle", "ci_low_1p2uM_pp"]), float(voi.loc["lab_offset_oracle", "ci_high_1p2uM_pp"]), PALETTE["null"]),
        ("Workflow offset (10 in-run QC)", float(voi.loc["lab_offset_10qc", "delta_fcr_1p2uM_pp"]), float(voi.loc["lab_offset_10qc", "ci_low_1p2uM_pp"]), float(voi.loc["lab_offset_10qc", "ci_high_1p2uM_pp"]), PALETTE["null"]),
        ("Within-workflow descriptor ridge", float(voi.loc["lab_ridge_struct", "delta_fcr_1p2uM_pp"]), float(voi.loc["lab_ridge_struct", "ci_low_1p2uM_pp"]), float(voi.loc["lab_ridge_struct", "ci_high_1p2uM_pp"]), PALETTE["null"]),
        ("Shared compound (grouped, 1.2 µM)", float(voi.loc["shared_all_cross", "delta_fcr_1p2uM_pp"]), float(voi.loc["shared_all_cross", "ci_low_1p2uM_pp"]), float(voi.loc["shared_all_cross", "ci_high_1p2uM_pp"]), PALETTE["pos"]),
        ("Shared + 10 in-run QC (1.2 µM)", float(voi.loc["shared_plus_10qc", "delta_fcr_1p2uM_pp"]), float(voi.loc["shared_plus_10qc", "ci_low_1p2uM_pp"]), float(voi.loc["shared_plus_10qc", "ci_high_1p2uM_pp"]), PALETTE["best"]),
        ("Decoupled perms: RandFor-IE", float(unc_rf["delta_fcr_pp"]), float(unc_rf["ci_low_pp"]), float(unc_rf["ci_high_pp"]), "#0284C7"),
        ("Decoupled perms: MLR-IE", float(unc_mlr["delta_fcr_pp"]), float(unc_mlr["ci_low_pp"]), float(unc_mlr["ci_high_pp"]), "#1D4ED8"),
        ("Counter-sched. (point rank, 55%): RandFor-IE", float(cnt_rf["delta_fcr_pp"]), float(cnt_rf["ci_low_pp"]), float(cnt_rf["ci_high_pp"]), PALETTE["amber"]),
        ("Counter-sched. (point rank, 55%): MLR-IE", float(cnt_mlr["delta_fcr_pp"]), float(cnt_mlr["ci_low_pp"]), float(cnt_mlr["ci_high_pp"]), PALETTE["warn"]),
    ]

    ya = np.arange(len(rows_a))[::-1]
    ax1.axvline(0.0, color="#334155", linestyle="--", linewidth=0.95)
    for yi, (lbl_i, dv, lv, hv, col_i) in zip(ya, rows_a):
        ax1.errorbar(
            dv, yi, xerr=[[max(dv - lv, 0.0)], [max(hv - dv, 0.0)]],
            fmt="o", color=col_i, markersize=4.6, elinewidth=1.2, capsize=2.2, zorder=4
        )
        tx = hv + 0.50 if dv >= -4.2 else dv + 0.55
        va_m = "center" if dv >= -4.2 else "bottom"
        yo = 0.0 if dv >= -4.2 else 0.14
        ax1.text(tx, yi + yo, f"{dv:+.1f} pp", va=va_m, ha="left", fontsize=6.1, fontweight="bold" if (hv < 0.0) else "normal", color=col_i)

    ax1.text(
        -22.4, -0.88,
        "Shared panel (Sched. R² = 0.394): signal-free donor conc. FCR = 0.0%;\ndecoupled perms retain 47–91% of gain (joint 95% ranges cross 0)",
        fontsize=5.9, color="#334155",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.6),
    )
    ax1.set_yticks(ya)
    ax1.set_yticklabels([r[0] for r in rows_a], fontsize=6.7)
    ax1.set_xlim(-23.0, 18.0)
    ax1.set_ylim(-1.40, len(rows_a) - 0.25)
    ax1.set_xlabel("Equal-workload ΔFCR vs. constant factor (pp)")
    ax1.set_title("a  NORMAN triage & schedule deconfounding", loc="left", fontweight="bold")

    pf_specs = [
        ("Kruve IEreg", "25 ng/g", "IEreg @ 25 ng/g"),
        ("Kruve IEreg", "50 ng/g", "IEreg @ 50 ng/g"),
        ("EPA BRFglobal", "25 ng/g", "BRFglobal @ 25 ng/g"),
        ("EPA BRFglobal", "50 ng/g", "BRFglobal @ 50 ng/g"),
        ("EPA BRFexpert", "25 ng/g", "BRFexpert @ 25 ng/g"),
        ("EPA BRFexpert", "50 ng/g", "BRFexpert @ 50 ng/g"),
    ]
    yb = np.arange(len(pf_specs))[::-1]
    hp = 0.33
    raw_pf, shr_pf, d_pf, lo_pf, hi_pf, sf_pf = [], [], [], [], [], []
    for est_nm, thr_s, _ in pf_specs:
        rp = dc[(dc["regime_id"] == "pfas_orthogonal_ladder") & (dc["estimator"] == est_nm) & (dc["threshold_label"] == thr_s)].iloc[0]
        raw_pf.append(float(rp["raw_fcr_pct"]))
        shr_pf.append(float(rp["shared_fcr_pct"]))
        d_pf.append(float(rp["delta_fcr_pp"]))
        lo_pf.append(float(rp["ci_low_pp"]))
        hi_pf.append(float(rp["ci_high_pp"]))
        sf_pf.append(float(rp["donor_conc_negctrl_fcr_pct"]))

    ax2.barh(yb + hp / 2, raw_pf, height=hp, color=PALETTE["null"], alpha=0.85, label="Raw point ranking (matched quota)")
    ax2.barh(yb - hp / 2, shr_pf, height=hp, color=PALETTE["best"], alpha=0.90, label="Shared bound clearance (U ≥ T)")
    for yi, rv, sv, dv, lv, hv in zip(yb, raw_pf, shr_pf, d_pf, lo_pf, hi_pf):
        ax2.text(rv + 0.22, yi + hp / 2, f"{rv:.1f}%", va="center", fontsize=6.1, color="#334155")
        sig_star = "*" if hv < 0.0 else ""
        col_txt = PALETTE["best"] if hv < 0.0 else "#475569"
        ax2.text(sv + 0.22, yi - hp / 2, f"{sv:.1f}% ({dv:+.1f} pp{sig_star})", va="center", fontsize=6.1, fontweight="bold" if hv < 0.0 else "normal", color=col_txt)

    ax2.text(
        0.25, -1.08,
        f"Matrix-matched RFs, co-diluted (Chem. R² = 0.004–0.007; sig.-free {min(sf_pf):.0f}–{max(sf_pf):.0f}%):\nBRF cut batch misses (5/6 CIs < 0); IEreg U ≥ T = 0.0 pp (DW cov. 68.7%)",
        fontsize=5.8, color="#065F46",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#ECFDF5", edgecolor="#6EE7B7", lw=0.6),
    )
    ax2.set_yticks(yb)
    ax2.set_yticklabels([s[2] for s in pf_specs], fontsize=6.9)
    ax2.set_xlim(0, 12.8)
    ax2.set_ylim(-1.45, len(pf_specs) - 0.20)
    ax2.set_xlabel("Batch-quota missed exceedances, FCR (%)")
    ax2.set_title("b  Co-diluted multi-matrix PFAS (actual U ≥ T)", loc="left", fontweight="bold")
    ax2.legend(loc="upper right", frameon=False, fontsize=6.1)

    fig.tight_layout(w_pad=1.6)
    save_both_600(fig, fig_dir, "fig2_network_sharing_dose_response")


def plot_fig3_per_workflow_coverage_and_qc_rescue(tab_dir: Path, fig_dir: Path) -> None:
    """Figure 3: Per-workflow empirical coverage across m = 0, 5, 10, 20 QC (a) and systematic offset alignment (b)."""
    pl = pd.read_csv(tab_dir / "exp6b_norman_per_lab_coverage_rf.csv")
    voi = pd.read_csv(tab_dir / "exp6a_norman_voi_main_rf.csv").set_index("scenario_id")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.65))

    order = [
        ("no_info_fixed", "Constant\nfactor", PALETTE["null"]),
        ("shared_all_cross", "Shared\nonly", PALETTE["warn"]),
        ("shared_plus_10qc", "Shared +\n10 sym. QC", PALETTE["amber"]),
        ("shared_plus_20qc", "Shared +\n20 sym. QC", "#0284C7"),
        ("shared_eb_10qc", "Shared +\n10 EB QC", PALETTE["best"]),
        ("shared_plus_oracle", "Shared +\nfull offset", "#0F766E"),
    ]
    rng_jit = np.random.default_rng(12)
    ax1.axhline(90.0, color="#334155", linestyle="--", linewidth=0.95, label="90% nominal target")

    for idx_o, (sid, lbl, col_o) in enumerate(order):
        sub_s = pl[pl["scenario_id"] == sid]["workflow_coverage_pct"].to_numpy(float)
        ax1.boxplot(
            [sub_s], positions=[idx_o], widths=0.44, patch_artist=True, showfliers=False,
            boxprops=dict(facecolor=col_o, alpha=0.25, edgecolor=col_o, linewidth=1.1),
            medianprops=dict(color=col_o, linewidth=1.5),
            whiskerprops=dict(color=col_o, linewidth=1.0),
            capprops=dict(color=col_o, linewidth=1.0),
        )
        jit = rng_jit.uniform(-0.13, 0.13, size=len(sub_s))
        ax1.scatter(np.full(len(sub_s), idx_o) + jit, sub_s, color=col_o, alpha=0.72, s=13, zorder=3)
        worst_draw = float(voi.loc[sid, "worst_workflow_coverage_pct"])
        ax1.text(idx_o, 44.5, f"Worst:\n{worst_draw:.1f}%", ha="center", va="top", fontsize=5.8, fontweight="bold", color=col_o)

    ax1.set_xticks(range(len(order)))
    ax1.set_xticklabels([lbl for _, lbl, _ in order], fontsize=6.6)
    ax1.set_ylim(34, 104)
    ax1.set_ylabel("Individual workflow coverage (%)")
    ax1.set_title("a  Coverage across 38 workflows (200 draws)", loc="left", fontweight="bold")
    ax1.legend(loc="lower right", frameon=False, fontsize=6.3)

    s_only = pl[pl["scenario_id"] == "shared_all_cross"].set_index("Workflow_ID")
    s_10qc = pl[pl["scenario_id"] == "shared_plus_10qc"].set_index("Workflow_ID")
    s_eb10 = pl[pl["scenario_id"] == "shared_eb_10qc"].set_index("Workflow_ID")
    wfs = s_only.index.tolist()
    x_off = s_only["lab_mean_log_offset"].to_numpy(float)
    y_only = s_only["workflow_coverage_pct"].to_numpy(float)
    y_10qc = s_10qc.loc[wfs, "workflow_coverage_pct"].to_numpy(float)
    y_eb10 = s_eb10.loc[wfs, "workflow_coverage_pct"].to_numpy(float)

    ax2.axhline(90.0, color="#334155", linestyle="--", linewidth=0.95)
    ax2.axvline(0.0, color="#CBD5E1", linestyle=":", linewidth=0.9)
    for xo, yo, yeb in zip(x_off, y_only, y_eb10):
        if abs(yeb - yo) >= 4.0:
            ax2.plot([xo, xo], [yo, yeb], color="#94A3B8", linewidth=0.8, alpha=0.72, zorder=2)
    ax2.scatter(x_off, y_only, color=PALETTE["warn"], marker="o", s=21, alpha=0.80, label="Shared compound residual only", zorder=3)
    ax2.scatter(x_off, y_10qc, color=PALETTE["amber"], marker="v", s=22, alpha=0.82, label="Shared + 10 symmetric QC", zorder=4)
    ax2.scatter(x_off, y_eb10, color=PALETTE["best"], marker="^", s=28, alpha=0.90, label="Shared + 10 donor-EB QC", zorder=5)

    if "L8" in s_only.index:
        lx8 = float(s_only.loc["L8", "lab_mean_log_offset"])
        ly8_0 = float(s_only.loc["L8", "workflow_coverage_pct"])
        ly8_s = float(s_10qc.loc["L8", "workflow_coverage_pct"])
        ly8_e = float(s_eb10.loc["L8", "workflow_coverage_pct"])
        ax2.annotate(
            f"L8 (+0.55 log)\n{ly8_0:.1f}% → {ly8_e:.1f}% (EB;\n{ly8_s:.1f}% sym.)",
            xy=(lx8, ly8_0),
            xytext=(lx8 - 0.42, 57.5),
            fontsize=5.9,
            fontweight="bold",
            color="#0F172A",
            arrowprops=dict(arrowstyle="->", color=PALETTE["warn"], lw=0.85),
        )
    if "L17" in s_only.index:
        lx17 = float(s_only.loc["L17", "lab_mean_log_offset"])
        ly17_s = float(s_10qc.loc["L17", "workflow_coverage_pct"])
        ly17_e = float(s_eb10.loc["L17", "workflow_coverage_pct"])
        ax2.annotate(
            f"L17 (−0.76 log)\nSym.: {ly17_s:.1f}% →\nEB: {ly17_e:.1f}%",
            xy=(lx17, ly17_s),
            xytext=(lx17 + 0.06, 51.0),
            fontsize=5.9,
            fontweight="bold",
            color=PALETTE["best"],
            arrowprops=dict(arrowstyle="->", color=PALETTE["amber"], lw=0.85),
        )

    ax2.set_xlim(-0.84, 0.66)
    ax2.set_ylim(38, 104)
    ax2.set_xlabel(r"Workflow systematic offset, mean $\log_{10}(C_{\mathrm{true}} / \hat{C}_{\mathrm{RF}})$")
    ax2.set_ylabel("Individual workflow coverage (%)")
    ax2.set_title("b  Donor-EB vs. symmetric 10-QC alignment", loc="left", fontweight="bold")
    ax2.legend(loc="lower center", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=6.0)

    fig.tight_layout(w_pad=1.7)
    save_both_600(fig, fig_dir, "fig3_per_workflow_coverage_and_qc_rescue")


def plot_fig4_kruve_boundary(tab_dir: Path, fig_dir: Path) -> None:
    """Figure 4: Four-level residual transferability gradient across operational distance (Table 4)."""
    grad = pd.read_csv(tab_dir / "exp6l_transfer_gradient_summary.csv")
    kb = pd.read_csv(tab_dir / "exp6e_kruve_residual_transfer_boundary.csv").set_index("stratum_id")
    ext = pd.read_csv(tab_dir / "exp6j_external_cross_study_boundary.csv").set_index("bridge_id")

    g_pfas_glob = grad[(grad["transfer_level"] == 1) & (grad["estimator_or_stratum"] == "EPA BRFglobal")].iloc[0]
    g_pfas_ie = grad[(grad["transfer_level"] == 1) & (grad["estimator_or_stratum"] == "Kruve IEreg")].iloc[0]
    g_norm_rf = grad[(grad["transfer_level"] == 2) & (grad["estimator_or_stratum"] == "RandFor-IE")].iloc[0]
    g_norm_mlr = grad[(grad["transfer_level"] == 2) & (grad["estimator_or_stratum"] == "MLR-IE")].iloc[0]

    plot_rows = [
        ("L1 Within-study matrix: PFAS BRFglobal", float(g_pfas_glob["residual_r"]), np.nan, np.nan, float(g_pfas_glob["rmse_baseline_centered_log10"]), float(g_pfas_glob["rmse_transferred_centered_log10"]), "L1"),
        ("L1 Within-study matrix: PFAS IEreg", float(g_pfas_ie["residual_r"]), np.nan, np.nan, float(g_pfas_ie["rmse_baseline_centered_log10"]), float(g_pfas_ie["rmse_transferred_centered_log10"]), "L1"),
        ("L2 Ring trial cross-lab: NORMAN RandFor-IE", float(g_norm_rf["residual_r"]), np.nan, np.nan, float(g_norm_rf["rmse_baseline_centered_log10"]), float(g_norm_rf["rmse_transferred_centered_log10"]), "L2"),
        ("L2 Ring trial cross-lab: NORMAN MLR-IE", float(g_norm_mlr["residual_r"]), np.nan, np.nan, float(g_norm_mlr["rmse_baseline_centered_log10"]), float(g_norm_mlr["rmse_transferred_centered_log10"]), "L2"),
        ("L2 Same study, diff. cond. (Kruve all 174)", float(kb.loc["same_pub_diff_cond", "residual_r"]), float(kb.loc["same_pub_diff_cond", "ci_low_r"]), float(kb.loc["same_pub_diff_cond", "ci_high_r"]), float(kb.loc["same_pub_diff_cond", "rmse_uncorrected_log10"]), float(kb.loc["same_pub_diff_cond", "rmse_raw_transfer_log10"]), "L2"),
        ("L2 Same study (54-comp. matched)", float(kb.loc["same_pub_common54", "residual_r"]), float(kb.loc["same_pub_common54", "ci_low_r"]), float(kb.loc["same_pub_common54", "ci_high_r"]), float(kb.loc["same_pub_common54", "rmse_uncorrected_log10"]), float(kb.loc["same_pub_common54", "rmse_raw_transfer_log10"]), "L2"),
        ("L3 Diff. study (all 4,810 pairs)", float(kb.loc["diff_pub_all", "residual_r"]), float(kb.loc["diff_pub_all", "ci_low_r"]), float(kb.loc["diff_pub_all", "ci_high_r"]), float(kb.loc["diff_pub_all", "rmse_uncorrected_log10"]), float(kb.loc["diff_pub_all", "rmse_raw_transfer_log10"]), "L3"),
        ("L3 Diff. study (same-scale logRF, 180)", float(kb.loc["diff_pub_same_scale_logrf", "residual_r"]), float(kb.loc["diff_pub_same_scale_logrf", "ci_low_r"]), float(kb.loc["diff_pub_same_scale_logrf", "ci_high_r"]), float(kb.loc["diff_pub_same_scale_logrf", "rmse_uncorrected_log10"]), float(kb.loc["diff_pub_same_scale_logrf", "rmse_raw_transfer_log10"]), "L3"),
        ("L3 Diff. study (matched pH + mod. + NH4)", float(kb.loc["diff_pub_matched_eluent", "residual_r"]), float(kb.loc["diff_pub_matched_eluent", "ci_low_r"]), float(kb.loc["diff_pub_matched_eluent", "ci_high_r"]), float(kb.loc["diff_pub_matched_eluent", "rmse_uncorrected_log10"]), float(kb.loc["diff_pub_matched_eluent", "rmse_raw_transfer_log10"]), "L3"),
        ("L4 Ext.: NORMAN → Swiss GW (unspiked, 97)", float(ext.loc["norman2024_to_swiss_gw2021_rf_unspiked", "residual_r"]), float(ext.loc["norman2024_to_swiss_gw2021_rf_unspiked", "ci_low_r"]), float(ext.loc["norman2024_to_swiss_gw2021_rf_unspiked", "ci_high_r"]), float(ext.loc["norman2024_to_swiss_gw2021_rf_unspiked", "rmse_uncorrected_log10"]), float(ext.loc["norman2024_to_swiss_gw2021_rf_unspiked", "rmse_direct_transfer_log10"]), "L4"),
        ("L4 Ext.: NORMAN → Swiss GW (pooled, 225)", float(ext.loc["norman2024_to_swiss_gw2021_rf_pooled", "residual_r"]), float(ext.loc["norman2024_to_swiss_gw2021_rf_pooled", "ci_low_r"]), float(ext.loc["norman2024_to_swiss_gw2021_rf_pooled", "ci_high_r"]), float(ext.loc["norman2024_to_swiss_gw2021_rf_pooled", "rmse_uncorrected_log10"]), float(ext.loc["norman2024_to_swiss_gw2021_rf_pooled", "rmse_direct_transfer_log10"]), "L4"),
        ("L4 Ext.: EPA 2024 → 2025 PFAS (BRFexpert)", float(ext.loc["epa_pu2024_native_to_pu2025_labeled_brfexp", "residual_r"]), float(ext.loc["epa_pu2024_native_to_pu2025_labeled_brfexp", "ci_low_r"]), float(ext.loc["epa_pu2024_native_to_pu2025_labeled_brfexp", "ci_high_r"]), float(ext.loc["epa_pu2024_native_to_pu2025_labeled_brfexp", "rmse_uncorrected_log10"]), float(ext.loc["epa_pu2024_native_to_pu2025_labeled_brfexp", "rmse_direct_transfer_log10"]), "L4"),
        ("L4 Ext.: EPA 2024 → 2025 PFAS (BRFglobal)", float(ext.loc["epa_pu2024_native_to_pu2025_labeled_brfglob", "residual_r"]), float(ext.loc["epa_pu2024_native_to_pu2025_labeled_brfglob", "ci_low_r"]), float(ext.loc["epa_pu2024_native_to_pu2025_labeled_brfglob", "ci_high_r"]), float(ext.loc["epa_pu2024_native_to_pu2025_labeled_brfglob", "rmse_uncorrected_log10"]), float(ext.loc["epa_pu2024_native_to_pu2025_labeled_brfglob", "rmse_direct_transfer_log10"]), "L4"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 4.45), gridspec_kw={"width_ratios": [1.18, 1.05]})

    y = np.arange(len(plot_rows))[::-1]
    r_val = np.array([row[1] for row in plot_rows], dtype=float)
    r_lo = np.array([row[2] for row in plot_rows], dtype=float)
    r_hi = np.array([row[3] for row in plot_rows], dtype=float)
    color_map = {"L1": "#047857", "L2": "#0F766E", "L3": PALETTE["amber"], "L4": PALETTE["warn"]}
    cols = [color_map[row[6]] for row in plot_rows]

    ax1.axvline(0.0, color="#334155", linestyle="--", linewidth=0.9)
    ax1.barh(y, r_val, height=0.56, color=cols, alpha=0.86)
    has_ci = ~np.isnan(r_lo)
    xerr = np.vstack([np.maximum(r_val[has_ci] - r_lo[has_ci], 0.0), np.maximum(r_hi[has_ci] - r_val[has_ci], 0.0)])
    ax1.errorbar(r_val[has_ci], y[has_ci], xerr=xerr, fmt="none", ecolor="#0F172A", elinewidth=0.95, capsize=2.0)
    for yi, rv, hv in zip(y, r_val, r_hi):
        hi_eff = hv if not np.isnan(hv) else rv
        tx = max(rv, hi_eff, 0.0) + 0.025
        ax1.text(tx, yi, f"r = {rv:.2f}", va="center", fontsize=6.0, fontweight="bold", color="#0F172A")

    ax1.set_yticks(y)
    ax1.set_yticklabels([row[0] for row in plot_rows], fontsize=6.5)
    ax1.set_xlim(-0.82, 1.24)
    ax1.set_ylim(-0.85, len(plot_rows) - 0.25)
    ax1.set_xlabel("Same-compound residual correlation (r)")
    ax1.set_title("a  Residual correlation across 4 distance levels", loc="left", fontweight="bold")

    u0_v = np.array([row[4] for row in plot_rows], dtype=float)
    u1_v = np.array([row[5] for row in plot_rows], dtype=float)
    pct_chg = (u1_v / u0_v - 1.0) * 100.0

    ax2.axvline(0.0, color="#334155", linestyle="--", linewidth=0.95)
    ax2.barh(y, pct_chg, height=0.56, color=cols, alpha=0.86)
    for yi, pc, u0, u1, kd in zip(y, pct_chg, u0_v, u1_v, [r[6] for r in plot_rows]):
        if pc < 0:
            ax2.text(pc - 5.5, yi, f"{pc:+.0f}% ({u0:.2f}→{u1:.2f})", va="center", ha="right", fontsize=5.8, fontweight="bold", color=color_map[kd])
        else:
            ax2.text(pc + 3.5, yi, f"{pc:+.0f}% ({u0:.2f}→{u1:.2f})", va="center", ha="left", fontsize=5.8, fontweight="bold", color=color_map[kd])

    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.set_xlim(-160, 295)
    ax2.set_ylim(-0.85, len(plot_rows) - 0.25)
    ax2.set_xlabel("Change in centered RMSE upon direct transfer (%)")
    ax2.set_title("b  Direct-transfer centered RMSE change (%)", loc="left", fontweight="bold")

    fig.tight_layout(w_pad=1.2)
    save_both_600(fig, fig_dir, "fig4_kruve_within_vs_cross_study_boundary")


def plot_fig5_design_rules(tab_dir: Path, fig_dir: Path) -> None:
    """Figure 5: Standalone design rules — Wilks (1941) single-batch tolerance bound (a) and summed-concentration bias (b)."""
    wk = pd.read_csv(tab_dir / "exp6f_wilks_and_split_calibrant_rules.csv")
    sb = pd.read_csv(tab_dir / "exp6g_summed_concentration_bias.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.7, 3.6))

    m_all = wk["m_calibrants"].to_numpy(int)
    p_max90 = wk["max_rule_prob_batch_ge90_pct"].to_numpy(float)
    sc_valid = wk[wk["split_conformal_prob_batch_ge90_pct"].notna()]
    m22_row = wk.loc[wk["m_calibrants"] == 22].iloc[0]
    m22_mult = float(m22_row["norman_median_max_multiplier"])
    m22_p_raw = float(m22_row["paired_m22_rf_raw_mult"]) if "paired_m22_rf_raw_mult" in m22_row and pd.notna(m22_row["paired_m22_rf_raw_mult"]) else 26.2
    m22_p_shr = float(m22_row["paired_m22_rf_shared_mult"]) if "paired_m22_rf_shared_mult" in m22_row and pd.notna(m22_row["paired_m22_rf_shared_mult"]) else 9.8
    m22_red = (1.0 - m22_p_shr / m22_p_raw) * 100.0

    ax1.axhline(90.0, color="#334155", linestyle="--", linewidth=0.95, label="90% batch assurance target")
    ax1.axvline(22, color=PALETTE["best"], linestyle=":", linewidth=1.2)
    ax1.plot(m_all, p_max90, "-o", color=PALETTE["best"], linewidth=1.65, markersize=4.4, label=r"Sample maximum $R_{(m)}$ (Wilks rule)")
    ax1.plot(
        sc_valid["m_calibrants"], sc_valid["split_conformal_prob_batch_ge90_pct"],
        "--s", color=PALETTE["warn"], linewidth=1.45, markersize=4.0,
        label=r"Split conformal $k = \lceil 0.90(m+1) \rceil$ (marginal)",
    )
    ax1.annotate(
        f"Wilks (90%, 90%): m ≥ 22 ({m22_mult:.1f}× standalone;\nmatched m = 22: {m22_p_raw:.1f}× → {m22_p_shr:.1f}× with network, −{m22_red:.0f}%)",
        xy=(22, 90.15),
        xytext=(27, 78.5),
        fontsize=5.9,
        fontweight="bold",
        color=PALETTE["best"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["best"], lw=0.9),
    )

    ax1.set_xlim(3, 103)
    ax1.set_ylim(38, 104)
    ax1.set_xlabel("In-run calibrant standards per batch (m)")
    ax1.set_ylabel("Theoretical P(batch coverage ≥ 90%) (%)")
    ax1.set_title("a  Single-batch tolerance rule (Wilks 1941)", loc="left", fontweight="bold")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=6.2)

    keep_sb = sb.copy().reset_index(drop=True)
    lbl_sb = []
    for r in keep_sb.itertuples():
        if r.cohort.startswith("NORMAN"):
            lbl_sb.append(f"NORMAN (mol): {r.estimator.replace('Structural similarity', 'Struct. sim.')}")
        else:
            lbl_sb.append(f"PFAS (ng/g): {r.estimator.replace('Kruve ', '').replace('EPA ', '')}")

    ys = np.arange(len(keep_sb))[::-1]
    hs = 0.34
    rec_v = keep_sb["per_record_median_est_over_true"].to_numpy(float)
    sum_v = keep_sb["sample_sum_median_est_over_true"].to_numpy(float)
    over_pct = keep_sb["share_of_sums_overestimated_pct"].to_numpy(float)

    ax2.axvline(1.0, color="#334155", linestyle="--", linewidth=0.95)
    ax2.barh(ys + hs / 2, rec_v, height=hs, color=PALETTE["blue"], alpha=0.84, label=r"Per-record median ($\hat{C} / C_{\mathrm{true}}$)")
    ax2.barh(ys - hs / 2, sum_v, height=hs, color=PALETTE["warn"], alpha=0.88, label=r"Quantified-subtotal median ($\sum\hat{C} / \sum C_{\mathrm{true}}$)")
    ax2.set_xscale("log")
    for yi, rv, sv, op in zip(ys, rec_v, sum_v, over_pct):
        ax2.text(sv * 1.12, yi - hs / 2, f"{sv:.2f}× ({op:.0f}% > true)", va="center", fontsize=6.1, fontweight="bold", color=PALETTE["warn"])
        ax2.text(rv * 1.12, yi + hs / 2, f"{rv:.2f}×", va="center", fontsize=6.0, color=PALETTE["blue"])

    ax2.set_yticks(ys)
    ax2.set_yticklabels(lbl_sb, fontsize=6.9)
    ax2.set_xlim(0.25, 240.0)
    ax2.set_ylim(-1.72, len(keep_sb) - 0.15)
    ax2.set_xlabel("Estimated / true ratio (log scale)")
    ax2.set_title("b  Upward bias in quantified sample subtotals", loc="left", fontweight="bold")
    ax2.legend(loc="lower right", frameon=False, fontsize=6.0)

    fig.tight_layout(w_pad=1.8)
    save_both_600(fig, fig_dir, "fig5_design_rules_wilks_and_sumbias")


def main() -> None:
    tab_dir = ROOT / "results" / "tables"
    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_fig1_variance_and_voi(tab_dir, fig_dir)
    plot_fig2_deconfounding_and_pfas(tab_dir, fig_dir)
    plot_fig3_per_workflow_coverage_and_qc_rescue(tab_dir, fig_dir)
    plot_fig4_kruve_boundary(tab_dir, fig_dir)
    plot_fig5_design_rules(tab_dir, fig_dir)
    print(f"Generated main Figures 1–5 (600 DPI PNG and vector PDF) in: {fig_dir}")


if __name__ == "__main__":
    main()
