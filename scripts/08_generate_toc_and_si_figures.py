"""Generate the table-of-contents graphic and supplementary Figures S1–S3."""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from PIL.PngImagePlugin import PngInfo

ROOT = Path(__file__).resolve().parents[1]
PDF_CLEAN_META = {"Creator": "", "Producer": "", "CreationDate": None, "Title": "", "Author": ""}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def _save_clean(fig: plt.Figure, pdf_path: Path, png_path: Path, dpi: int = 300, tight: bool = True) -> None:
    kw = {"bbox_inches": "tight", "pad_inches": 0.08} if tight else {}
    fig.savefig(pdf_path, metadata=PDF_CLEAN_META, **kw)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, **kw)
    buf.seek(0)
    with Image.open(buf) as im:
        im.save(png_path, format="PNG", dpi=(dpi, dpi), pnginfo=PngInfo())
    plt.close(fig)


def generate_toc_graphic(ms_dir: Path) -> None:
    """Draw the signal, calibration, and dilution schematic at its final print size."""
    fig = plt.figure(figsize=(3.25, 1.75), dpi=600)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 325)
    ax.set_ylim(0, 175)
    ax.axis("off")

    bg = FancyBboxPatch((2, 2), 321, 171, boxstyle="round,pad=0,rounding_size=6", facecolor="#FAFBFD", edgecolor="#CBD5E1", linewidth=0.9)
    ax.add_patch(bg)

    ax.text(
        162.5,
        158,
        "Upper concentration bounds in suspect screening",
        ha="center",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color="#0F172A",
    )

    b1 = FancyBboxPatch((7, 12), 94, 132, boxstyle="round,pad=0,rounding_size=5", facecolor="#EFF6FF", edgecolor="#3B82F6", linewidth=0.95)
    ax.add_patch(b1)
    ax.text(54, 131, "1. Sample", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#1E3A8A")
    ax.text(54, 110, "RandFor-IE", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#1D4ED8")

    px = np.linspace(16, 92, 120)
    py = 44 + 34 * np.exp(-0.5 * ((px - 45) / 6.2) ** 2) + 17 * np.exp(-0.5 * ((px - 72) / 4.8) ** 2)
    ax.plot(px, py, color="#2563EB", linewidth=1.35)
    ax.fill_between(px, 44, py, color="#93C5FD", alpha=0.50)
    ax.plot([14, 94], [44, 44], color="#64748B", linewidth=0.75)
    ax.text(54, 26, "Measured signal", ha="center", va="center", fontsize=7.0, color="#1E293B")

    ax.annotate("", xy=(112, 78), xytext=(102, 78), arrowprops=dict(arrowstyle="-|>,head_width=0.24,head_length=0.34", lw=1.1, color="#475569"))

    b2 = FancyBboxPatch((113, 12), 99, 132, boxstyle="round,pad=0,rounding_size=5", facecolor="#FEF2F2", edgecolor="#DC2626", linewidth=1.0)
    ax.add_patch(b2)
    ax.text(162.5, 131, "2. Calibration", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#991B1B")

    gx0, gy0, cw, ch = 127, 56, 22, 16
    for ri in range(3):
        for ci in range(3):
            is_test = (ri == 0 and ci == 2)
            is_cal = (ri == 1 and ci < 2)
            fc = "#DC2626" if is_test else ("#FDBA74" if is_cal else "#E2E8F0")
            ec = "#7F1D1D" if is_test else "#94A3B8"
            rect = FancyBboxPatch(
                (gx0 + ci * (cw + 3), gy0 + ri * (ch + 3)),
                cw,
                ch,
                boxstyle="round,pad=0,rounding_size=2",
                facecolor=fc,
                edgecolor=ec,
                linewidth=0.7,
            )
            ax.add_patch(rect)

    ax.text(162.5, 40, "Held-out workflow", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#B91C1C")
    ax.text(162.5, 23, "and scaffold", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#334155")

    ax.annotate("", xy=(223, 78), xytext=(213, 78), arrowprops=dict(arrowstyle="-|>,head_width=0.24,head_length=0.34", lw=1.1, color="#475569"))

    b3 = FancyBboxPatch((224, 12), 94, 132, boxstyle="round,pad=0,rounding_size=5", facecolor="#ECFDF5", edgecolor="#059669", linewidth=0.95)
    ax.add_patch(b3)
    ax.text(271, 131, "3. Dilution", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#065F46")

    # The dilution panel uses schematic coordinates to illustrate the two responses.
    sx = np.array([235, 307])
    ax.plot(sx, [76, 76], color="#64748B", linestyle="--", linewidth=1.4)
    ax.plot(sx, [60, 102], color="#DC2626", linestyle="-", linewidth=1.65)
    ax.scatter([235, 307], [60, 102], color="#DC2626", s=16, zorder=4)
    ax.plot([233, 309], [52, 52], color="#94A3B8", linewidth=0.7)

    ax.text(271, 39, "Sample bound", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#991B1B")
    ax.text(271, 23, "Panel quantile", ha="center", va="center", fontsize=7.0, color="#475569")

    for txt_obj in ax.texts:
        assert txt_obj.get_fontsize() >= 6.8, f"TOC font too small: {txt_obj.get_text()} ({txt_obj.get_fontsize()} pt)"

    _save_clean(fig, ms_dir / "TOC_Graphic.pdf", ms_dir / "TOC_Graphic.png", dpi=600, tight=False)
    with Image.open(ms_dir / "TOC_Graphic.png") as toc:
        toc.convert("RGB").save(ms_dir / "TOC_Graphic.tif", compression="tiff_lzw", dpi=(600, 600))


def generate_si_figure1(tab_dir: Path, fig_dir: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 8.3,
            "axes.titlesize": 8.9,
            "axes.labelsize": 8.2,
            "xtick.labelsize": 7.3,
            "ytick.labelsize": 7.6,
            "legend.fontsize": 6.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    ab2 = pd.read_csv(tab_dir / "ablation2_surrogate_subsets.csv")
    ab3a = pd.read_csv(tab_dir / "ablation3a_anchor_mechanisms.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.9, 3.3))

    lbl_map2 = {
        "0_Homoscedastic_NoCovariates": "No covariates\n(constant pad)",
        "1_LogRF_Magnitude_Only": "Upstream\nestimate only",
        "2_LogRF_plus_Matrix_PhysChem": "Eight-input\nmodel",
        "3_plus_MLR_InSilico": "+MLR-IE\n(in silico)",
        "4_plus_CloseEluting_Local": "+Close-eluting\n(local)",
        "5_plus_StructSim_Local": "+Structural sim.\n(local)",
        "6_Full_Observable_All4_Primary": "16-input\nauxiliary",
        "7_KnownTier_Oracle_Sensitivity": "Known tier\n(oracle)",
    }
    d_dood = ab2[ab2["regime"] == "Strict_Double_OOD"].set_index("surrogate_configuration")
    d_wl = ab2[ab2["regime"] == "Shared_Watchlist_LOLO"].set_index("surrogate_configuration")
    keys2 = [k for k in d_dood.index]
    pretty2 = [lbl_map2.get(k, "Known tier\n(oracle)" if "Oracle" in k else k) for k in keys2]
    y2 = np.arange(len(keys2))
    h2 = 0.36

    b_dood = ax1.barh(y2 + h2 / 2, [float(d_dood.loc[k, "median_UCL_over_True"]) for k in keys2], h2, color="#2980B9", alpha=0.88, label="Double holdout (linear)")
    b_wl = ax1.barh(y2 - h2 / 2, [float(d_wl.loc[k, "median_UCL_over_True"]) for k in keys2], h2, color="#16A085", alpha=0.88, label="Shared list (trees)")
    for b in list(b_dood) + list(b_wl):
        w = b.get_width()
        ax1.text(w + 0.22, b.get_y() + b.get_height() / 2.0, f"{w:.2f}×", va="center", fontsize=6.2)
    ax1.set_yticks(y2)
    ax1.set_yticklabels(pretty2, fontsize=6.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 15.2)
    ax1.set_xlabel("Typical bound/reference ratio")
    ax1.set_title("a  Covariate staircase and oracle check", loc="left", fontweight="bold")
    ax1.legend(frameon=False, loc="lower right", fontsize=6.7)

    mech_lbls = {
        "1_No_Anchor_m0": "Matched unanchored",
        "2_Scale_Only_Anchor": "Scale only",
        "3_Location_Only_Anchor": "Location only",
        "4_Unshrunk_Raw_LocScale_nu0": "Location–scale, raw",
        "5_EB_Shrinkage_LocScale_nu5": "Location–scale, shrunk",
    }
    selected = ab3a.set_index("anchor_mechanism").loc[list(mech_lbls)]
    y = np.arange(len(selected))[::-1]
    coverage = selected.worst_study_coverage.to_numpy() * 100
    ax2.axvline(90, color="#77858B", linestyle="--", linewidth=.9)
    ax2.scatter(coverage, y, color="#174A69", s=29, zorder=3)
    for index, (_, row) in enumerate(selected.iterrows()):
        dx_pt = -8.5 if coverage[index] >= 81 else 5.5
        ha_pt = "right" if coverage[index] >= 81 else "left"
        ax2.annotate(f"{coverage[index]:.0f}", (coverage[index], y[index]), xytext=(dx_pt, 0), textcoords="offset points", ha=ha_pt, va="center", fontsize=7.1)
        ax2.text(1.07, y[index], f"{row.median_width_log10:.2f}", transform=ax2.get_yaxis_transform(),
                 ha="center", va="center", fontsize=7.4)
    ax2.text(1.07, 1.01, "Width", transform=ax2.transAxes, ha="center", va="bottom", fontsize=7.3)
    ax2.set(yticks=y, yticklabels=list(mech_lbls.values()), xlim=(-2, 102),
            xticks=[0, 25, 50, 75, 100], ylim=(-.5, len(y) - .45))
    ax2.tick_params(axis="y", length=0, labelsize=7.1)
    ax2.spines["left"].set_visible(False)
    ax2.set_xlabel("Lowest study-average coverage (%)")
    ax2.set_title("b  Target adjustment, five anchor compounds", loc="left", fontweight="bold", fontsize=8.8)
    ax2.text(.5, -.21, "Ten draws per study. Width is the median study-average\ninterval span across 11 studies (base-10 log units).",
             transform=ax2.transAxes, ha="center", va="top", fontsize=6.8)
    fig.tight_layout(w_pad=1.9)
    _save_clean(fig, fig_dir / "figS1_covariate_staircase_and_mechanisms.pdf", fig_dir / "figS1_covariate_staircase_and_mechanisms.png", dpi=450, tight=True)


def generate_si_figures(tab_dir: Path, fig_dir: Path) -> None:
    generate_si_figure1(tab_dir, fig_dir)


    m_df = pd.read_csv(tab_dir / "exp3a_blindspot_concentration_matrix_decomp.csv")
    t_df = pd.read_csv(tab_dir / "exp3b_blindspot_triage_summary.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.05))

    matrices = [("HPLC_Water", "HPLC Grade\nWater (S1)"), ("Surface_Water", "Surface\nWater (S3)"), ("Tap_Water", "Drinking Tap\nWater (S2)")]
    xm = np.arange(len(matrices))
    wm = 0.35
    loq_pct, pers_pct = [], []
    for mk, _ in matrices:
        sub = m_df[m_df["matrix"] == mk].set_index("category")
        loq_pct.append(float(sub.loc["Reported_High_Only_Unreported_Low", "pct_within_matrix"]))
        pers_pct.append(float(sub.loc["Unreported_Both_Tiers", "pct_within_matrix"]))

    bm1 = ax1.bar(xm - wm / 2, loq_pct, wm, color="#E67E22", alpha=0.88, label="In S8c at Sa only (absent at Sb)")
    bm2 = ax1.bar(xm + wm / 2, pers_pct, wm, color="#C0392B", alpha=0.88, label="Absent from S8c at both Sa & Sb")
    for b in list(bm1) + list(bm2):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2.0, h + 0.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.7)
    ax1.set_xticks(xm)
    ax1.set_xticklabels([lbl for _, lbl in matrices], fontsize=7.5)
    ax1.set_ylim(0, 11.4)
    ax1.set_ylabel("Share of 1,680 workflow × compound pairs (%)")
    ax1.set_title("a  Reporting by water and tier", loc="left", fontweight="bold")
    ax1.legend(frameon=False, loc="upper left", fontsize=6.5)

    wl_sub = t_df[t_df["split"] == "Watchlist_Unseen_Workflow_LOLO_40Wfs"].set_index("method")
    ks = [3, 5, 10]
    curves = [
        ("Random_Baseline", "Random", "#7F8C8D", "--", "o"),
        ("Polarity_Mass_Rule", "Polarity/mass", "#E67E22", "-.", "s"),
        ("Structure_Only_ML", "Structure-only ML", "#8E44AD", ":", "^"),
        ("Window_KruveResponse_NoQC", "Window + response", "#16A085", "-", "D"),
        ("Full_NonOracle_6QC", "Window + QC", "#C0392B", "-", "o"),
    ]
    for mk, lbl, col, ls, marker in curves:
        if mk not in wl_sub.index:
            continue
        r = wl_sub.loc[mk]
        vals = [float(r["recall_at_3"]) * 100.0, float(r["recall_at_5"]) * 100.0, float(r["recall_at_10"]) * 100.0]
        ax2.plot(ks, vals, linestyle=ls, marker=marker, color=col, linewidth=1.55, markersize=4.3, label=lbl)

    ax2.set_xticks(ks)
    ax2.set_xticklabels(["Top-3", "Top-5", "Top-10"])
    ax2.set_ylim(0, 96)
    ax2.set_xlabel("Candidate review budget per run (out of 36 non-QC)")
    ax2.set_ylabel("S8c-absent fortified suspects in Top-K (%)")
    ax2.set_title("b  Shared-list ranking", loc="left", fontweight="bold")
    ax2.legend(frameon=False, loc="upper left", fontsize=6.5)

    fig.tight_layout(w_pad=1.8)
    _save_clean(fig, fig_dir / "figS2_matrix_concentration_blindspots.pdf", fig_dir / "figS2_matrix_concentration_blindspots.png", dpi=450, tight=True)

    w_mat = pd.read_csv(tab_dir / "exp4_wong_matrix_tier_summary.csv").sort_values("unreported_pct_10ppb", ascending=True)
    w_val = pd.read_csv(tab_dir / "exp4_wong_external_validation.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.9, 3.35))

    ym = np.arange(len(w_mat))
    hm = 0.36
    b_10 = ax1.barh(ym + hm / 2, w_mat["unreported_pct_10ppb"], hm, color="#C0392B", alpha=0.88, label="10 μg/kg fortification")
    b_100 = ax1.barh(ym - hm / 2, w_mat["unreported_pct_100ppb"], hm, color="#2980B9", alpha=0.86, label="100 μg/kg fortification")
    for b in b_10:
        w = b.get_width()
        ax1.text(w + 0.16, b.get_y() + b.get_height() / 2.0, f"{w:.1f}%", va="center", fontsize=6.2, color="#7F1D1D")
    ax1.set_yticks(ym)
    ax1.set_yticklabels(w_mat["matrix"], fontsize=7.2)
    ax1.set_xlim(0, 10.6)
    ax1.set_xlabel("Table-absent fortified cells (1,000 verified entries, %)")
    ax1.set_title("a  Reporting by produce matrix", loc="left", fontweight="bold")
    ax1.legend(frameon=False, loc="lower right", fontsize=6.5)

    e2 = w_val[w_val["protocol"] == "E2_WithinWong_Lab_x_UnseenScaffold_DoubleOOD"].set_index("method")
    w_order = [
        ("Random_Baseline", "Random"),
        ("Polarity_Mass_Rule", "Polarity/\nmass"),
        ("Monotone_PhysChem_QSAR", "PhysChem\nmodel"),
        ("RPLC_Window_Only", "Window"),
        ("Window_plus_MorganFP32_Overfit", "Window +\nFP32"),
        ("Window_plus_KruveResponse_NonOracle", "Window +\nresponse"),
        ("Full_NonOracle_20QC_Interact", "Window +\n20 QC"),
    ]
    xw = np.arange(len(w_order))
    ww = 0.36
    r10_v = [float(e2.loc[k, "recall_k1_pct"]) for k, _ in w_order]
    r20_v = [float(e2.loc[k, "recall_k2_pct"]) for k, _ in w_order]

    bw1 = ax2.bar(xw - ww / 2, r10_v, ww, color="#2980B9", alpha=0.88, label="Top-10 recall (%)")
    bw2 = ax2.bar(xw + ww / 2, r20_v, ww, color="#16A085", alpha=0.88, label="Top-20 recall (%)")
    for bars, dx in ((bw1, -1.8), (bw2, 0)):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2.0, h + 0.6),
                         xytext=(dx, 0), textcoords="offset points", ha="center", va="bottom", fontsize=6.2)

    ax2.set_xticks(xw)
    ax2.set_xticklabels([lbl for _, lbl in w_order], fontsize=6.4)
    ax2.set_ylim(0, max(47, max(r20_v) + 7))
    ax2.set_ylabel("Closed-panel table-absent entries in Top-K (%)")
    ax2.set_title("b  Held-out laboratory and scaffold", loc="left", fontweight="bold")
    ax2.legend(frameon=False, loc="upper left", fontsize=6.5)

    fig.tight_layout(w_pad=1.85)
    _save_clean(fig, fig_dir / "figS3_wong_external_validation.pdf", fig_dir / "figS3_wong_external_validation.png", dpi=450, tight=True)


def main() -> None:
    ms_dir = ROOT / "manuscript"
    tab_dir = ROOT / "results" / "tables"
    fig_dir = ROOT / "results" / "figures"
    ms_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    generate_toc_graphic(ms_dir)
    generate_si_figures(tab_dir, fig_dir)
    print("Generated the table-of-contents graphic and Figures S1–S3.")


if __name__ == "__main__":
    main()
