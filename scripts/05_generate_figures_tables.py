"""Generate Figures 1–5 from the analysis tables."""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, StrMethodFormatter
import numpy as np
import pandas as pd
from PIL import Image
from PIL.PngImagePlugin import PngInfo

ROOT = Path(__file__).resolve().parents[1]

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8.3,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.3,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.7,
        "legend.fontsize": 6.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

PALETTE = {
    "neg": "#64748B",
    "naive": "#7F8C8D",
    "static5": "#95A5A6",
    "covmatch": "#D97706",
    "homo": "#E67E22",
    "tree1d": "#8E44AD",
    "lin1d": "#D35400",
    "multi_zero": "#2980B9",
    "loc_only": "#3498DB",
    "anc6": "#16A085",
    "model": "#C0392B",
}

PDF_CLEAN_META = {"Creator": "", "Producer": "", "CreationDate": None, "Title": "", "Author": ""}


def save_both(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.08, metadata=PDF_CLEAN_META)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=450, bbox_inches="tight", pad_inches=0.08)
    buf.seek(0)
    with Image.open(buf) as im:
        im.save(out_dir / f"{stem}.png", format="PNG", dpi=(450, 450), pnginfo=PngInfo())
    plt.close(fig)


def plot_fig1_norman_qnta(tab_dir: Path, fig_dir: Path) -> None:
    per_wf = pd.read_csv(tab_dir / "exp2_double_ood_per_lab.csv")
    summ = pd.read_csv(tab_dir / "exp2_double_ood_summary.csv")

    order = [
        ("Static_5x", "Fixed 5×", PALETTE["static5"]),
        ("1D_Linear_SingleEst", "One-dimensional linear", PALETTE["lin1d"]),
        ("CovMatched_Static", "Source-matched multiplier", PALETTE["covmatch"]),
        ("CalPanel_NegControl", "Panel quantile", PALETTE["neg"]),
        ("Static_10x", "Fixed 10×", PALETTE["naive"]),
        ("2D_Linear_SingleEst_m0", "Eight-input model", PALETTE["model"]),
    ]
    present = [(k, lbl, col) for k, lbl, col in order if k in set(per_wf["method"])]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.35))

    box_data = [per_wf[per_wf["method"] == k]["coverage"].to_numpy() * 100.0 for k, _, _ in present]
    bp = ax1.boxplot(box_data, vert=False, widths=0.54, patch_artist=True, showfliers=True, flierprops={"markersize": 2.5, "alpha": 0.6})
    for patch, (k, _, col) in zip(bp["boxes"], present):
        patch.set_facecolor(col)
        patch.set_alpha(0.88 if k == "2D_Linear_SingleEst_m0" else 0.72)

    ax1.axvline(90.0, color="#2C3E50", linestyle="--", linewidth=1.1, label="90% target")
    ax1.axvline(85.0, color="#E74C3C", linestyle=":", linewidth=1.0, label="85% workflow floor")
    ax1.set_yticks(range(1, len(present) + 1))
    ax1.set_yticklabels([lbl for _, lbl, _ in present])
    for tick_lbl, (k, _, _) in zip(ax1.get_yticklabels(), present):
        if k == "2D_Linear_SingleEst_m0":
            tick_lbl.set_fontweight("bold")
    ax1.set_xlim(43, 103)
    ax1.set_xlabel("Per-workflow empirical coverage (%)")
    ax1.set_title("a  Coverage across 39 workflows", loc="left", fontweight="bold")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper left", fontsize=6.6)

    label_offsets = {
        "Static_5x": (8, -3),
        "1D_Linear_SingleEst": (-36, -13),
        "CalPanel_NegControl": (-60, 6),
        "CovMatched_Static": (-44, -15),
        "Static_10x": (-42, 6),
        "2D_Linear_SingleEst_m0": (-72, -10),
    }
    s_idx = summ.set_index("method")
    for k, lbl, col in present:
        if k not in s_idx.index:
            continue
        r = s_idx.loc[k]
        x_val = float(r["median_UCL_over_True"])
        y_val = float(r["p10_workflow_coverage"]) * 100.0
        mk = "D" if k == "2D_Linear_SingleEst_m0" else ("X" if k == "CalPanel_NegControl" else "o")
        sz = 68 if k == "2D_Linear_SingleEst_m0" else 46
        ax2.scatter(x_val, y_val, color=col, marker=mk, s=sz, edgecolor="black", linewidth=0.75, zorder=5 if k == "2D_Linear_SingleEst_m0" else 4)
        dx, dy = label_offsets.get(k, (5, 3))
        arr = {"arrowstyle": "-", "color": "#94A3B8", "lw": 0.75, "shrinkA": 0, "shrinkB": 3} if abs(dx) >= 50 else None
        ax2.annotate(lbl, (x_val, y_val), xytext=(dx, dy), textcoords="offset points", fontsize=6.6, fontweight="bold" if k == "2D_Linear_SingleEst_m0" else "normal", arrowprops=arr)

    ax2.axhline(85.0, color="#E74C3C", linestyle=":", linewidth=1.0)
    ax2.set_xscale("log")
    ax2.set_xlim(2.7, 20.5)
    ax2.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax2.xaxis.set_minor_formatter(FuncFormatter(lambda x, _: f"{x:g}" if x in (3, 4, 6, 20) else ""))
    ax2.tick_params(axis="x", which="minor", width=0.75)
    ax2.set_ylim(75.0, 91.2)
    ax2.set_xlabel("Typical bound/reference ratio (log scale)")
    ax2.set_ylabel("10th-percentile workflow coverage (%)")
    ax2.set_title("b  Bound size and lower-tail coverage", loc="left", fontweight="bold")

    fig.tight_layout(w_pad=1.8)
    save_both(fig, fig_dir, "fig1_norman_double_ood_qnta")


def plot_fig2_threshold_screening(tab_dir: Path, fig_dir: Path) -> None:
    df = pd.read_csv(tab_dir / "exp2_regulatory_screening_curve.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.9, 3.25))

    methods = [
        ("CalPanel_NegControl", "Panel quantile", PALETTE["neg"], ":"),
        ("Static_10x", "Fixed 10×", PALETTE["naive"], "-."),
        ("2D_Linear_SingleEst_m0", "Eight inputs, 90%", PALETTE["model"], "-"),
        ("2D_Linear_SingleEst_m0_95UCL", "Eight inputs, 95%", PALETTE["multi_zero"], "--"),
    ]
    for m_key, lbl, col, ls in methods:
        sub = df[df["method"] == m_key].sort_values("threshold_M")
        if len(sub) == 0:
            continue
        th_nM = sub["threshold_M"].to_numpy() * 1e9
        fcr = sub["empirical_false_clearance_rate"].to_numpy() * 100.0
        mk = "D" if m_key.startswith("2D_") else ("X" if "NegControl" in m_key else "o")
        ax1.plot(th_nM, fcr, linestyle=ls, marker=mk, markersize=3.1, color=col, linewidth=1.45, label=lbl)
        if m_key in ("2D_Linear_SingleEst_m0", "CalPanel_NegControl"):
            lo = sub["fcr_cluster_ci95_low"].to_numpy() * 100.0
            hi = sub["fcr_cluster_ci95_high"].to_numpy() * 100.0
            ax1.fill_between(th_nM, lo, hi, color=col, alpha=0.12)
        ax2.plot(th_nM, sub["compliant_screening_filtering_pct"], linestyle=ls, marker=mk, markersize=3.1, color=col, linewidth=1.45, label=lbl)

    ax1.axhline(10.0, color="#2C3E50", linestyle="--", linewidth=0.85, label="_nolegend_")
    ax1.set_xscale("log")
    ax1.set_ylim(-2, 68)
    ax1.set_xlabel("Illustrative molar threshold τ (nM, log scale)")
    ax1.set_ylabel("Exceedance-conditional false clearance (%)")
    ax1.set_title("a  Above-threshold samples", loc="left", fontweight="bold")
    ax1.legend(frameon=False, loc="upper left", fontsize=7.1)

    ax2.set_xscale("log")
    for ax in (ax1, ax2):
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.xaxis.set_minor_formatter(FuncFormatter(lambda x, _: f"{x:g}" if x in (50, 200, 500) else ""))
        ax.tick_params(axis="x", which="minor", width=0.75)
    ax2.set_ylim(-2, 86)
    ax2.set_xlabel("Illustrative molar threshold τ (nM, log scale)")
    ax2.set_ylabel("Below-threshold entries cleared (%)")
    ax2.set_title("b  Below-threshold samples", loc="left", fontweight="bold")

    fig.tight_layout(w_pad=1.8)
    save_both(fig, fig_dir, "fig2_retrospective_threshold_screening")


def plot_fig3_kruve_paired(tab_dir: Path, fig_dir: Path) -> None:
    data = pd.read_csv(tab_dir / "exp1_kruve_summary.csv")
    methods = ["Draw_Matched_No_Anchor", "Location_Anchor_CP", "Affine_Anchor_CP", "Location_Scale_Anchor_CP"]
    labels = ["Matched unanchored", "Location", "Affine", "Location–scale"]
    regimes = [
        ("Cross_Study_LOLO_Paired", "a  Held-out publication (11 studies)"),
        ("Double_OOD_Study_x_Scaffold_Paired", "b  Held-out publication and scaffold (8 studies)"),
    ]
    markers = [
        ("mean_coverage", "o", "#174A69", "Mean of study averages", 0.12),
        ("worst_study_coverage", "s", "#218280", "Lowest study average", 0.),
        ("lowest_observed_panel_coverage", "v", "#A34629", "Lowest individual panel", -0.12),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.75, 3.05), sharey=True)
    for ax, (regime, title) in zip(axes, regimes):
        selected = data[(data.regime == regime) & (data.anchor_m == 10)].set_index("method").loc[methods]
        y = np.arange(len(selected))[::-1]
        ax.axvline(90, color="#5E6974", linestyle="--", linewidth=.9, label="90% target", zorder=1)
        for metric, marker, color, label, offset in markers:
            ax.scatter(100 * selected[metric], y + offset, marker=marker, color=color, s=26, label=label, zorder=3)
        for row, (_, entry) in zip(y, selected.iterrows()):
            ax.plot([100 * entry.lowest_observed_panel_coverage, 100 * entry.mean_coverage], [row, row],
                    color="#D2D9DE", linewidth=.8, zorder=0)
            ax.text(1.06, row, f"{entry.median_width_log10:.2f}", transform=ax.get_yaxis_transform(),
                    ha="center", va="center", fontsize=8.)
        ax.text(1.06, 1.01, "Width", transform=ax.transAxes, ha="center", va="bottom", fontsize=7.3)
        ax.set(yticks=y, yticklabels=labels, xticks=[0, 25, 50, 75, 100], xlim=(-2, 102), ylim=(-.46, 3.5))
        ax.set_xlabel("Reported-response coverage (%)")
        ax.set_title(title, loc="left", fontweight="bold", fontsize=8.6, pad=12)
        ax.tick_params(axis="y", length=0, labelsize=8.)
        ax.spines["left"].set_visible(False)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles[1:] + handles[:1], names[1:] + names[:1], loc="lower center", ncol=4,
               frameon=False, columnspacing=1.3, fontsize=7.2, bbox_to_anchor=(.5, .10))
    fig.text(.5, .06, "Ten compounds per draw, ten draws per split. Width is the median study-average interval span (base-10 log units).",
             ha="center", fontsize=7.2)
    fig.subplots_adjust(left=.17, right=.94, top=.82, bottom=.32, wspace=.32)
    save_both(fig, fig_dir, "fig3_kruve_paired_transfer")


def plot_fig4_nonreporting(tab_dir: Path, fig_dir: Path) -> None:
    wf = pd.read_csv(tab_dir / "exp3a_blindspot_workflow_decomp.csv")
    triage = pd.read_csv(tab_dir / "exp3b_blindspot_triage_summary.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.9, 3.2))

    label_map = {
        "Both_Reported": "Present in both\nS8c tables",
        "Reported_Only": "Participant S8c only\n(absent in Reprocessed)",
        "Neither_Reported": "Absent in both\nS8c tables",
        "Reprocessed_Only": "Reprocessed S8c only\n(absent in Participant)",
    }
    wf_sorted = wf.sort_values("pct_of_shared_cells", ascending=True)
    y_lbls = [label_map.get(k, k) for k in wf_sorted["workflow_state"]]
    bar_cols = ["#95A5A6", "#C0392B", "#E67E22", "#2ECC71"]
    bars = ax1.barh(y_lbls, wf_sorted["pct_of_shared_cells"], color=bar_cols[: len(wf_sorted)], height=0.55)
    for b in bars:
        w = b.get_width()
        ax1.text(w + 1.0, b.get_y() + b.get_height() / 2.0, f"{w:.1f}%", va="center", fontsize=7.3)
    ax1.set_xlim(0, 76)
    ax1.set_xlabel("Share of 8,862 matched master-grid cells (%)")
    ax1.set_title("a  Quantification in paired workflows", loc="left", fontweight="bold")

    ood = triage[triage["split"] == "Unseen_Scaffold_SingleModel_HeldOutPanel"].set_index("method")
    m_order = [
        ("Random_Baseline", "Random"),
        ("Polarity_Mass_Rule", "Polarity/\nmass"),
        ("Monotone_PhysChem_QSAR", "PhysChem\nmodel"),
        ("RPLC_Window_Only", "Window"),
        ("Window_plus_KruveResponse_NonOracle", "Window +\nresponse"),
        ("Full_NonOracle_6QC_Interact", "Window +\nQC"),
    ]
    x = np.arange(len(m_order))
    width = 0.36
    ap_vals = [float(ood.loc[k, "ap"]) * 100.0 for k, _ in m_order]
    r2_vals = [float(ood.loc[k, "recall_at_2"]) * 100.0 for k, _ in m_order]

    b1 = ax2.bar(x - width / 2, ap_vals, width, color=PALETTE["model"], alpha=0.88, label="Cross-run AP (%)")
    b2 = ax2.bar(x + width / 2, r2_vals, width, color=PALETTE["anc6"], alpha=0.86, label="Within-run Recall@Top-2 (%)")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2.0, h + 0.9, f"{h:.0f}", ha="center", va="bottom", fontsize=6.2)

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in m_order], fontsize=6.6)
    ax2.set_ylim(0, 62)
    ax2.set_ylabel("Closed-panel S8c absence ranking (%)")
    ax2.set_title("b  Ranking absent entries", loc="left", fontweight="bold")
    ax2.legend(frameon=False, loc="upper left", fontsize=6.6)

    fig.tight_layout(w_pad=1.8)
    save_both(fig, fig_dir, "fig4_nonreporting_decomposition_and_ranking")


def plot_fig5_ablations(tab_dir: Path, fig_dir: Path) -> None:
    ab1 = pd.read_csv(tab_dir / "ablation1_2d_factorial.csv")
    ab3 = pd.read_csv(tab_dir / "ablation3b_prior_df_sensitivity.csv")
    ab4 = pd.read_csv(tab_dir / "ablation4_alpha_and_reprocessed.csv")
    ab5 = pd.read_csv(tab_dir / "ablation5_blindspot_feature_blocks.csv")

    fig, axes = plt.subplots(2, 2, figsize=(8.0, 5.75))
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    bars_a = [
        ("1D_Full", "Tree", "MultiEst", "1D tree\n(16 inputs)"),
        ("1D_Full", "Linear", "SingleEst", "1D linear\n(8 inputs)"),
        ("1D_Full", "Linear", "MultiEst", "1D linear\n(16 inputs)"),
        ("2D_ScaffoldCrossFit", "Linear", "SingleEst", "Eight-input\nmodel"),
        ("2D_ScaffoldCrossFit", "Linear", "MultiEst", "16-input\nauxiliary"),
    ]
    x_a = np.arange(len(bars_a))
    w_a = 0.36
    mac_v, ge85_v = [], []
    for cg, lrn, fs, _ in bars_a:
        r = ab1[(ab1["cal_geometry"] == cg) & (ab1["learner"] == lrn) & (ab1["feature_set"] == fs)].iloc[0]
        mac_v.append(float(r["macro_coverage"]) * 100.0)
        ge85_v.append(float(r["frac_workflows_ge_85pct"]) * 100.0)

    ba1 = ax_a.bar(x_a - w_a / 2, mac_v, w_a, color="#34495E", alpha=0.86, label="Mean workflow coverage (%)")
    ba2 = ax_a.bar(x_a + w_a / 2, ge85_v, w_a, color=PALETTE["model"], alpha=0.86, label="Workflows ≥ 85% (%)")
    ax_a.axhline(90.0, color="#2C3E50", linestyle="--", linewidth=0.9, zorder=1)
    for b in list(ba1) + list(ba2):
        h = b.get_height()
        if 84.0 <= h < 90.0:
            ax_a.text(
                b.get_x() + b.get_width() / 2.0,
                h - 3.0,
                f"{h:.0f}",
                ha="center",
                va="top",
                fontsize=6.1,
                fontweight="bold",
                color="white",
                zorder=4,
            )
        else:
            ax_a.text(
                b.get_x() + b.get_width() / 2.0,
                h + 1.3,
                f"{h:.0f}",
                ha="center",
                va="bottom",
                fontsize=6.1,
                zorder=4,
            )
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels([lbl for _, _, _, lbl in bars_a], fontsize=6.6)
    ax_a.set_ylim(0, 115)
    ax_a.set_ylabel("Percentage (%)")
    ax_a.set_title("a  1D vs. 2D cross-fit geometry and inputs", loc="left", fontweight="bold")
    ax_a.legend(frameon=False, loc="upper left", fontsize=6.5)

    conds = [
        ("Reported_39Wfs", 80.0, "80%\ntarget"),
        ("Reported_39Wfs", 90.0, "90%\ntarget"),
        ("Reported_39Wfs", 95.0, "95%\ntarget"),
        ("Reprocessed_36Wfs", 90.0, "Reproc.\n(2024)"),
        ("Reprocessed_Malm2026_BothTiers", 90.0, "Reproc.\n(2026)"),
    ]
    x_b = np.arange(len(conds))
    w_b = 0.36
    h_rat, s_rat = [], []
    for wf_k, nom_k, _ in conds:
        rh = ab4[(ab4["dataset_workflow"] == wf_k) & (ab4["nominal_target_pct"] == nom_k) & (ab4["method"] == "Homoscedastic_CP")].iloc[0]
        rs = ab4[(ab4["dataset_workflow"] == wf_k) & (ab4["nominal_target_pct"] == nom_k) & (ab4["method"] == "2D_Linear_SingleEst_m0")].iloc[0]
        h_rat.append(float(rh["median_UCL_over_True"]))
        s_rat.append(float(rs["median_UCL_over_True"]))

    bb1 = ax_b.bar(x_b - w_b / 2, h_rat, w_b, color=PALETTE["homo"], alpha=0.85, label="No covariates (constant pad)")
    bb2 = ax_b.bar(x_b + w_b / 2, s_rat, w_b, color=PALETTE["model"], alpha=0.90, label="Eight-input model")
    for b in list(bb1) + list(bb2):
        h = b.get_height()
        ax_b.text(b.get_x() + b.get_width() / 2.0, h + 0.5, f"{h:.1f}×", ha="center", va="bottom", fontsize=6.1)
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([lbl for _, _, lbl in conds], fontsize=6.7)
    ax_b.set_ylim(0, 34.5)
    ax_b.set_ylabel("Typical bound/reference ratio")
    ax_b.set_title("b  Nominal targets and reprocessed data", loc="left", fontweight="bold")
    ax_b.legend(frameon=False, loc="upper left", fontsize=6.5)

    ab3_s = ab3.sort_values("prior_df_nu0")
    x_c = ab3_s["prior_df_nu0"].to_numpy(float)
    w_cov_pct = ab3_s["worst_study_coverage"].to_numpy() * 100.0
    wid_log = ab3_s["median_width_log10"].to_numpy()

    l1 = ax_c.plot(x_c, w_cov_pct, "-D", color=PALETTE["model"], linewidth=1.7, markersize=4.6, label="Lowest study average (%)")
    ax_c.set_ylabel("Lowest study-average coverage (%)", color=PALETTE["model"])
    ax_c.tick_params(axis="y", labelcolor=PALETTE["model"])
    ax_c.margins(y=0.25)
    ax_c.set_xticks([0, 5, 10, 15, 20, 25, 32])
    ax_c.set_xlabel(r"Prior degrees of freedom ($\nu_0$)", fontsize=9.2)

    ax_c2 = ax_c.twinx()
    ax_c2.spines["top"].set_visible(False)
    l2 = ax_c2.plot(x_c, wid_log, "--s", color=PALETTE["anc6"], linewidth=1.5, markersize=4.3, label="Median PI width (base 10)")
    ax_c2.set_ylabel(r"Median PI width (log-response units)", color=PALETTE["anc6"], fontsize=8.1)
    ax_c2.tick_params(axis="y", labelcolor=PALETTE["anc6"])
    ax_c2.margins(y=0.35)

    lines_c = l1 + l2
    ax_c.legend(lines_c, [ln.get_label() for ln in lines_c], frameon=False, loc="upper right", fontsize=6.5)
    ax_c.set_title("c  Five-compound panels: prior sensitivity", loc="left", fontweight="bold")

    b_select = [
        ("B1_Monotone_PhysChem_QSAR", "B1:\nPhysChem"),
        ("B2_RPLC_MS_Window_Only", "B2:\nWindow"),
        ("B3_Window_plus_MorganFP32_OverfitTest", "B3:\n+ FP32"),
        ("B4_Window_plus_KruveResponse_NonOracle", "B4:\n+ response"),
        ("B5_Full_NonOracle_6QC_Interact", "B5:\n+ QC"),
        ("B6_Oracle_KnownTier_Sensitivity", "B6: + Tier\n(oracle)"),
    ]
    ab5_idx = ab5.set_index("feature_block")
    x_d = np.arange(len(b_select))
    w_d = 0.36
    ap_v = [float(ab5_idx.loc[k, "ood_ap"]) * 100.0 for k, _ in b_select]
    r2_v = [float(ab5_idx.loc[k, "ood_recall_top2_of_8"]) * 100.0 for k, _ in b_select]

    bd1 = ax_d.bar(x_d - w_d / 2, ap_v, w_d, color=PALETTE["model"], alpha=0.88, label="Cross-run AP (%)")
    bd2 = ax_d.bar(x_d + w_d / 2, r2_v, w_d, color=PALETTE["anc6"], alpha=0.85, label="Within-run Recall@Top-2 (%)")
    for b in list(bd1) + list(bd2):
        h = b.get_height()
        ax_d.text(b.get_x() + b.get_width() / 2.0, h + 0.9, f"{h:.0f}", ha="center", va="bottom", fontsize=6.2)
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels([lbl for _, lbl in b_select], fontsize=6.3)
    ax_d.set_ylim(0, 68)
    ax_d.set_ylabel("Closed-panel absence score (%)")
    ax_d.set_title("d  Ranking feature blocks and oracle check", loc="left", fontweight="bold")
    ax_d.legend(frameon=False, loc="upper left", fontsize=6.5)

    fig.tight_layout(h_pad=2.0, w_pad=1.85)
    save_both(fig, fig_dir, "fig5_ablation_and_sensitivity")


def main() -> None:
    tab_dir = ROOT / "results" / "tables"
    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_fig1_norman_qnta(tab_dir, fig_dir)
    plot_fig2_threshold_screening(tab_dir, fig_dir)
    plot_fig3_kruve_paired(tab_dir, fig_dir)
    plot_fig4_nonreporting(tab_dir, fig_dir)
    plot_fig5_ablations(tab_dir, fig_dir)
    print("Figures 1–5 (PDF and 450 dpi PNG):", fig_dir)


if __name__ == "__main__":
    main()
