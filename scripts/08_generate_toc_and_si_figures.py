"""Generate the Elsevier Graphical Abstract (600 DPI PNG/TIFF/PDF) and supplementary Figures S1–S3 (600 DPI)."""

from __future__ import annotations

import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import FancyBboxPatch, Polygon
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from PIL.PngImagePlugin import PngInfo

PDF_CLEAN_META = {"Creator": "", "Producer": "", "CreationDate": None, "Title": "", "Author": ""}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def _save_clean(fig: plt.Figure, pdf_path: Path, png_path: Path, dpi: int = 600, tight: bool = True) -> None:
    kw = {"bbox_inches": "tight", "pad_inches": 0.08} if tight else {}
    fig.savefig(pdf_path, metadata=PDF_CLEAN_META, **kw)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, **kw)
    buf.seek(0)
    with Image.open(buf) as im:
        im.save(png_path, format="PNG", dpi=(dpi, dpi), pnginfo=PngInfo())
    plt.close(fig)


def generate_graphical_abstract(ms_dir: Path) -> None:
    """Draw the 3-stage Elsevier Graphical Abstract (6.9 x 2.45 in @ 600 DPI = 4140 x 1470 px)."""
    tab_dir = ROOT / "results" / "tables"
    voi = pd.read_csv(tab_dir / "exp6a_norman_voi_main_rf.csv").set_index("scenario_id")
    wk = pd.read_csv(tab_dir / "exp6f_wilks_and_split_calibrant_rules.csv").set_index("m_calibrants")
    mp = pd.read_csv(tab_dir / "exp6o_norman_matched_patroon_pipeline.csv")
    mp_rf = mp[mp["estimator"] == "RandFor-IE"].set_index(["pipeline", "arm"])
    u_rc = float(mp_rf.loc[("Reported", "constant"), "median_u_over_true"])
    u_ps = float(mp_rf.loc[("patRoon", "shared"), "median_u_over_true"])
    b9090_0 = float(voi.loc["no_info_fixed", "bound_over_raw_90_90_lowo"])
    b9090_s = float(voi.loc["shared_all_cross", "bound_over_raw_90_90_lowo"])
    m22_raw = float(wk.loc[22, "paired_m22_rf_raw_mult"])
    m22_shr = float(wk.loc[22, "paired_m22_rf_shared_mult"])

    fig = plt.figure(figsize=(6.9, 2.45), dpi=600)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 690)
    ax.set_ylim(0, 245)
    ax.axis("off")

    bg = FancyBboxPatch((3, 3), 684, 239, boxstyle="round,pad=0,rounding_size=8", facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.1)
    ax.add_patch(bg)

    b1 = FancyBboxPatch((12, 12), 208, 221, boxstyle="round,pad=0,rounding_size=6", facecolor="#EFF6FF", edgecolor="#2563EB", linewidth=1.1)
    ax.add_patch(b1)
    ax.text(116, 217, "1. Error Variance Architecture", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#1E3A8A")
    for lx, ly, lc, ll in [(24, 196, "#3B82F6", "Workflow"), (118, 196, "#F59E0B", "Compound"), (24, 181, "#DC2626", "Interaction"), (118, 181, "#94A3B8", "Within-cell")]:
        ax.add_patch(plt.Rectangle((lx, ly - 3.5), 7, 7, facecolor=lc, edgecolor="none"))
        ax.text(lx + 9.5, ly, ll, ha="left", va="center", fontsize=6.6, color="#334155")

    bars_spec = [
        (146, "ESI+ RandFor-IE", 9, 34, 44, 13),
        (110, "ESI+ Close eluting", 6, 30, 60, 4),
        (74, "ESI− PFAS IEreg", 1, 75, 20, 4),
    ]
    for y_pos, nm, wf_p, cp_p, in_p, wi_p in bars_spec:
        ax.text(24, y_pos + 13, nm, ha="left", va="center", fontsize=6.8, fontweight="bold", color="#1E293B")
        x0 = 24.0
        scale = 1.84
        for seg_p, seg_c in [(wf_p, "#3B82F6"), (cp_p, "#F59E0B"), (in_p, "#DC2626"), (wi_p, "#94A3B8")]:
            w_s = seg_p * scale
            ax.add_patch(plt.Rectangle((x0, y_pos - 4), w_s, 12, facecolor=seg_c, edgecolor="white", linewidth=0.4))
            x0 += w_s
    ax.text(116, 44, "78–96% Compound + Interaction (8/9)", ha="center", va="center", fontsize=6.6, fontweight="bold", color="#B91C1C")
    ax.text(116, 25, "Lab-only QC/ridge: −1.0 to +1.0 pp ΔFCR", ha="center", va="center", fontsize=6.5, color="#1E293B")

    for x_arr in (222.5, 451.5):
        ax.add_patch(
            Polygon(
                [
                    (x_arr, 120.2),
                    (x_arr + 9.0, 120.2),
                    (x_arr + 9.0, 116.5),
                    (x_arr + 16.0, 122.0),
                    (x_arr + 9.0, 127.5),
                    (x_arr + 9.0, 123.8),
                    (x_arr, 123.8),
                ],
                closed=True,
                facecolor="#334155",
                edgecolor="none",
            )
        )

    b2 = FancyBboxPatch((241, 12), 208, 221, boxstyle="round,pad=0,rounding_size=6", facecolor="#ECFDF5", edgecolor="#059669", linewidth=1.1)
    ax.add_patch(b2)
    ax.text(345, 217, "2. Coordinated Network & PFAS", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#065F46")

    p2a = FancyBboxPatch((246, 128), 198, 72, boxstyle="round,pad=0,rounding_size=4", facecolor="#FFFFFF", edgecolor="#6EE7B7", linewidth=0.9)
    ax.add_patch(p2a)
    ax.text(345, 185, "NORMAN Interlaboratory Sharing", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#065F46")
    ax.text(345, 164, f"90% fold: 6.15×→3.85×; 90/90 {b9090_0:.1f}×→{b9090_s:.1f}×", ha="center", va="center", fontsize=6.5, color="#334155")
    ax.text(345, 143, f"Common (5,065): U/true {u_rc:.2f}×→{u_ps:.2f}×", ha="center", va="center", fontsize=6.5, fontweight="bold", color="#047857")

    p2b = FancyBboxPatch((246, 46), 198, 72, boxstyle="round,pad=0,rounding_size=4", facecolor="#FFFFFF", edgecolor="#6EE7B7", linewidth=0.9)
    ax.add_patch(p2b)
    ax.text(345, 103, "PFAS Conformalized Bounds (ESI−)", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#065F46")
    ax.text(345, 82, "Expert bounds: coverage 91.1% → 97.2%", ha="center", va="center", fontsize=6.5, color="#334155")
    ax.text(345, 61, "Median bound/truth: 1.59× (point: 3.38×)", ha="center", va="center", fontsize=6.5, fontweight="bold", color="#047857")
    ax.text(345, 26, "+ in-run QC: worst workflow up (12/12 IE)", ha="center", va="center", fontsize=6.5, fontweight="bold", color="#065F46")

    b3 = FancyBboxPatch((470, 12), 208, 221, boxstyle="round,pad=0,rounding_size=6", facecolor="#FEF2F2", edgecolor="#DC2626", linewidth=1.1)
    ax.add_patch(b3)
    ax.text(574, 217, "3. Boundary & Design Rules", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#991B1B")

    m22_red_pct = (1.0 - m22_shr / m22_raw) * 100.0
    items = [
        (174, 50, "Transfer Error (Centered RMSE)", "Within −5 to −46%; across +22 to +196%"),
        (116, 50, "Wilks Rule & Matched m = 22 Hybrid", f"m = 22: {m22_raw:.1f}× → {m22_shr:.1f}× with network (−{m22_red_pct:.0f}%)"),
        (52, 60, "Upward Bias in Quantified Subtotals", "Quantified subtotals: 1.1–24× true (6/7)\nRandFor-IE: 2.11× (full 1.50×); Close: 24.1×"),
    ]
    for yc, h_card, title_t, sub_t in items:
        card = FancyBboxPatch((475, yc - h_card / 2), 198, h_card, boxstyle="round,pad=0,rounding_size=4", facecolor="#FFFFFF", edgecolor="#FCA5A5", linewidth=0.9)
        ax.add_patch(card)
        ax.text(574, yc + (10 if h_card < 55 else 14), title_t, ha="center", va="center", fontsize=6.9, fontweight="bold", color="#991B1B")
        ax.text(574, yc - (9 if h_card < 55 else 9), sub_t, ha="center", va="center", fontsize=6.5, color="#1E293B")

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    for txt_obj in ax.texts:
        if not txt_obj.get_text().strip():
            continue
        assert txt_obj.get_fontsize() >= 6.5, f"Graphical Abstract font too small: {txt_obj.get_text()}"
        bb_data = txt_obj.get_window_extent(renderer=renderer).transformed(inv)
        xc = 0.5 * (bb_data.x0 + bb_data.x1)
        yc_t = 0.5 * (bb_data.y0 + bb_data.y1)
        if yc_t < 228:
            if xc < 230:
                assert bb_data.x0 >= 16.0 and bb_data.x1 <= 216.0, f"Box 1 overflow: {txt_obj.get_text()} ({bb_data.x0:.1f}..{bb_data.x1:.1f})"
            elif xc < 460:
                if yc_t > 38:
                    assert bb_data.x0 >= 251.0 and bb_data.x1 <= 439.0, f"Box 2 inner card overflow: {txt_obj.get_text()} ({bb_data.x0:.1f}..{bb_data.x1:.1f})"
                else:
                    assert bb_data.x0 >= 246.0 and bb_data.x1 <= 444.0, f"Box 2 bottom overflow: {txt_obj.get_text()} ({bb_data.x0:.1f}..{bb_data.x1:.1f})"
            else:
                assert bb_data.x0 >= 480.0 and bb_data.x1 <= 668.0, f"Box 3 inner card overflow: {txt_obj.get_text()} ({bb_data.x0:.1f}..{bb_data.x1:.1f})"

    _save_clean(fig, ms_dir / "Graphical_Abstract.pdf", ms_dir / "Graphical_Abstract.png", dpi=600, tight=False)
    with Image.open(ms_dir / "Graphical_Abstract.png") as ga:
        ga.convert("RGB").save(ms_dir / "Graphical_Abstract.tif", compression="tiff_lzw", dpi=(600, 600))


def generate_si_figures(tab_dir: Path, fig_dir: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 8.2,
            "axes.titlesize": 8.9,
            "axes.labelsize": 8.1,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 6.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    pf_eq = pd.read_csv(tab_dir / "exp6h_pfas_equal_coverage_audit.csv")
    fb = pd.read_csv(tab_dir / "exp5f_norman_full_grid_fallback_routing.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.55))
    pf975 = pf_eq[pf_eq["nominal_level_pct"] == 97.5].set_index("estimator")
    ests_p = ["IEreg", "BRFglobal", "BRFexpert"]
    xp = np.arange(len(ests_p))
    wp = 0.20
    b1 = ax1.bar(xp - 1.5 * wp, [pf975.loc[e, "published_ucl_median_bound_over_true"] for e in ests_p], wp, color="#64748B", alpha=0.86, label="Published 97.5% UCL (raw)")
    b2 = ax1.bar(xp - 0.5 * wp, [pf975.loc[e, "published_rescaled_to_matched_cov_median_ratio"] for e in ests_p], wp, color="#0284C7", alpha=0.86, label="Published rescaled (matched cov.)")
    b3 = ax1.bar(xp + 0.5 * wp, [pf975.loc[e, "dood_conformal_median_bound_over_true"] for e in ests_p], wp, color="#D97706", alpha=0.88, label="Conformal on point est. (α = 0.025)")
    b4 = ax1.bar(xp + 1.5 * wp, [pf975.loc[e, "recal_pub_ucl_median_bound_over_true"] for e in ests_p], wp, color="#047857", alpha=0.92, label="Conformal on pub. UCL (α = 0.025)")
    for b in list(b1) + list(b2) + list(b3) + list(b4):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2.0, h + 0.07, f"{h:.2f}×", ha="center", va="bottom", fontsize=5.7)
    ax1.set_xticks(xp)
    ax1.set_xticklabels(
        [
            f"IEreg\n(recal. {pf975.loc['IEreg', 'recal_pub_ucl_cov_pct']:.1f}%)",
            f"BRFglobal\n(recal. {pf975.loc['BRFglobal', 'recal_pub_ucl_cov_pct']:.1f}%)",
            f"BRFexpert\n(recal. {pf975.loc['BRFexpert', 'recal_pub_ucl_cov_pct']:.1f}%)",
        ],
        fontsize=7.0,
    )
    ax1.set_ylim(0, 5.25)
    ax1.set_ylabel("Median upper bound / true concentration")
    ax1.set_title("a  PFAS bounds & conformal recalibration (n = 1,200)", loc="left", fontweight="bold")
    ax1.legend(frameon=False, loc="upper right", fontsize=5.9)

    lbl_clean = {
        "All rescued non-RandFor-IE records": "All rescued\n(n = 501)",
        "Fallback via Structural similarity": "Struct. sim.\n(n = 451)",
        "Fallback via Close eluting": "Close eluting\n(n = 13)",
        "Fallback via Parent - TP": "Parent–TP\n(n = 29)",
    }
    sub_fb = fb[fb["stratum"].isin(lbl_clean.keys())].copy()
    xf = np.arange(len(sub_fb))
    wf = 0.34
    bn = ax2.bar(xf - wf / 2, sub_fb["naive_rf_mult_cov_pct"], wf, color="#B91C1C", alpha=0.86, label="Naive RandFor-IE mult.")
    bp = ax2.bar(xf + wf / 2, sub_fb["paradigm_cal_cov_pct"], wf, color="#0F766E", alpha=0.90, label="Paradigm-specific mult.")
    ax2.axhline(90.0, color="#334155", linestyle="--", linewidth=0.9)
    for b, mult_v in zip(bp, sub_fb["paradigm_cal_med_ratio"]):
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2.0, h + 1.0, f"{h:.1f}%\n({mult_v:.0f}×)", ha="center", va="bottom", fontsize=6.0)
    for b in bn:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2.0, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.0)
    ax2.set_xticks(xf)
    ax2.set_xticklabels([lbl_clean[s] for s in sub_fb["stratum"]], fontsize=7.1)
    ax2.set_ylim(52, 111)
    ax2.set_ylabel("Held-out record coverage (%)")
    ax2.set_title("b  Fallback routing for non-RandFor-IE entries", loc="left", fontweight="bold")
    ax2.legend(frameon=False, loc="lower right", fontsize=6.3)

    fig.tight_layout(w_pad=1.8)
    _save_clean(fig, fig_dir / "figS1_pfas_equal_coverage_and_fallback.pdf", fig_dir / "figS1_pfas_equal_coverage_and_fallback.png", dpi=600, tight=True)

    sh = pd.read_csv(tab_dir / "exp5b_shrinkage_attenuation_law.csv")
    df_n = pd.read_csv(ROOT / "data" / "processed" / "malm2024_qnta_reported.csv", low_memory=False)
    wm = pd.read_csv(tab_dir / "exp5c_workload_matched_contrasts.csv").set_index("method_id")
    voi = pd.read_csv(tab_dir / "exp6a_norman_voi_main_rf.csv").set_index("scenario_id")

    from src.network_transfer_and_bounds import _prepare_norman_cohort
    rf_clean = _prepare_norman_cohort(df_n, "RandFor-IE", clean_hygiene=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.5))
    ests = sh["estimator"].tolist()
    short_map = {"RandFor-IE": "RandFor-IE", "Structural similarity": "Struct. sim.", "MLR-IE": "MLR-IE", "Close eluting": "Close eluting"}
    x = np.arange(len(ests))
    w = 0.20
    ax1.axhline(90.0, color="#334155", linestyle="--", linewidth=0.95, label="90% target")
    ax1.bar(x - 1.5 * w, sh["shrinkage_cov_high_Sa_pct"], width=w, color="#B91C1C", alpha=0.90, label="Post-hoc CQR: High tier (Sa)")
    ax1.bar(x - 0.5 * w, sh["shrinkage_cov_low_Sb_pct"], width=w, color="#FCA5A5", edgecolor="#B91C1C", linewidth=0.6, label="Post-hoc CQR: Low tier (Sb)")
    ax1.bar(x + 0.5 * w, sh["scale_equiv_cov_high_Sa_pct"], width=w, color="#0F766E", alpha=0.90, label="Constant mult.: High tier (Sa)")
    ax1.bar(x + 1.5 * w, sh["scale_equiv_cov_low_Sb_pct"], width=w, color="#99F6E4", edgecolor="#0F766E", linewidth=0.6, label="Constant mult.: Low tier (Sb)")
    for xi, r in zip(x, sh.itertuples()):
        ax1.text(xi, 67.2, f"γ = {r.ols_empirical_gamma:.2f}", ha="center", va="center", fontsize=6.5,
                 bbox=dict(boxstyle="round,pad=0.16", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.5))
    ax1.set_xticks(x)
    ax1.set_xticklabels([short_map.get(e, e) for e in ests], fontsize=7.2)
    ax1.set_ylim(64, 117)
    ax1.set_ylabel("Empirical coverage (%)")
    ax1.set_title("a  Regression dilution skews high vs. low tiers", loc="left", fontweight="bold")
    ax1.legend(loc="upper center", ncol=2, frameon=False, fontsize=6.0, columnspacing=0.8)

    c_rf = rf_clean["est"].to_numpy(float)
    ref = rf_clean["ref_M"].to_numpy(float)
    high = ref >= 1.20e-6
    ks_grid = np.geomspace(1.4, 20.0, 180)
    ret_curve = [float(np.mean(k * c_rf >= 1.20e-6)) * 100.0 for k in ks_grid]
    fcr_curve = [float(np.mean((k * c_rf < 1.20e-6)[high])) * 100.0 for k in ks_grid]
    ax2.plot(ret_curve, fcr_curve, color="#64748B", linewidth=1.65, label=r"Constant multiplier frontier ($k \times \hat{C}_{\mathrm{RF}}$)")

    rc8 = wm.loc["cqr8_S8c"]
    r_pn = wm.loc["panel_S8c"]
    r_sh = voi.loc["shared_all_cross"]
    r_sq = voi.loc["shared_plus_10qc"]

    ax2.scatter(r_pn["retained_pct"], r_pn["candidate_fcr_pct"], color="#64748B", marker="X", s=50, edgecolor="black", lw=0.6, zorder=5)
    ax2.annotate("Panel quantile (+48.1 pp)", (r_pn["retained_pct"], r_pn["candidate_fcr_pct"]), xytext=(-90, -3), textcoords="offset points", fontsize=6.3)

    ax2.scatter(rc8["retained_pct"], rc8["candidate_fcr_pct"], color="#B91C1C", marker="D", s=50, edgecolor="black", lw=0.6, zorder=5)
    ax2.annotate("Eight-input CQR (+3.65 pp)", (rc8["retained_pct"], rc8["candidate_fcr_pct"]), xytext=(6, 7), textcoords="offset points", fontsize=6.4, fontweight="bold", color="#B91C1C")

    ax2.scatter(r_sh["workload_1p2uM_pct"], r_sh["fcr_1p2uM_pct"], color="#0F766E", marker="o", s=52, edgecolor="black", lw=0.6, zorder=5)
    ax2.annotate(f"Shared compound ({r_sh['delta_fcr_1p2uM_pp']:+.1f} pp)", (r_sh["workload_1p2uM_pct"], r_sh["fcr_1p2uM_pct"]), xytext=(6, -11), textcoords="offset points", fontsize=6.4, fontweight="bold", color="#0F766E")

    ax2.scatter(r_sq["workload_1p2uM_pct"], r_sq["fcr_1p2uM_pct"], color="#047857", marker="*", s=85, edgecolor="black", lw=0.6, zorder=6)
    ax2.annotate(f"Shared + 10 QC ({r_sq['delta_fcr_1p2uM_pct' if 'delta_fcr_1p2uM_pct' in r_sq else 'delta_fcr_1p2uM_pp']:+.1f} pp)", (r_sq["workload_1p2uM_pct"], r_sq["fcr_1p2uM_pct"]), xytext=(-95, -4), textcoords="offset points", fontsize=6.4, fontweight="bold", color="#047857")

    ax2.set_xlim(25, 76)
    ax2.set_ylim(0, 63)
    ax2.set_xlabel("Records retained for confirmatory LC–MS/MS (%)")
    ax2.set_ylabel("False-clearance rate ≥ 1.20 µM (%)")
    ax2.set_title("b  Negative controls vs. network sharing (1.2 µM)", loc="left", fontweight="bold")
    ax2.legend(loc="upper left", frameon=False, fontsize=6.4)

    fig.tight_layout(w_pad=1.8)
    _save_clean(fig, fig_dir / "figS2_cqr_dilution_negative_control.pdf", fig_dir / "figS2_cqr_dilution_negative_control.png", dpi=600, tight=True)

    m_df = pd.read_csv(tab_dir / "exp3a_blindspot_concentration_matrix_decomp.csv")
    t_df = pd.read_csv(tab_dir / "exp3b_blindspot_triage_summary.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.25))

    matrices = [("HPLC_Water", "HPLC Grade\nWater (S1)"), ("Surface_Water", "Surface\nWater (S3)"), ("Tap_Water", "Drinking Tap\nWater (S2)")]
    xm = np.arange(len(matrices))
    wm_b = 0.35
    loq_pct, pers_pct = [], []
    for mk, _ in matrices:
        sub = m_df[m_df["matrix"] == mk].set_index("category")
        loq_pct.append(float(sub.loc["Reported_High_Only_Unreported_Low", "pct_within_matrix"]))
        pers_pct.append(float(sub.loc["Unreported_Both_Tiers", "pct_within_matrix"]))

    bm1 = ax1.bar(xm - wm_b / 2, loq_pct, wm_b, color="#D97706", alpha=0.88, label="In [1]-S8c at Sa only (absent at Sb)")
    bm2 = ax1.bar(xm + wm_b / 2, pers_pct, wm_b, color="#B91C1C", alpha=0.88, label="Absent from [1]-S8c at both Sa & Sb")
    for b in list(bm1) + list(bm2):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2.0, h + 0.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.6)
    ax1.set_xticks(xm)
    ax1.set_xticklabels([lbl for _, lbl in matrices], fontsize=7.4)
    ax1.set_ylim(0, 11.4)
    ax1.set_ylabel("Share of 1,680 workflow × compound pairs (%)")
    ax1.set_title("a  Reporting absence by water and tier", loc="left", fontweight="bold")
    ax1.legend(frameon=False, loc="upper left", fontsize=6.4)

    wl_sub = t_df[t_df["split"] == "Watchlist_Unseen_Workflow_LOLO_40Wfs"].set_index("method")
    ks = [3, 5, 10]
    curves = [
        ("Random_Baseline", "Random", "#64748B", "--", "o"),
        ("Polarity_Mass_Rule", "Polarity / mass", "#D97706", "-.", "s"),
        ("Structure_Only_ML", "Structure-only ML", "#7C3AED", ":", "^"),
        ("Window_KruveResponse_NoQC", "Window + response", "#0F766E", "-", "D"),
        ("Full_NonOracle_6QC", "Window + run QC", "#B91C1C", "-", "o"),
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
    ax2.set_ylabel("[1]-S8c-absent fortified suspects in Top-K (%)")
    ax2.set_title("b  Shared-list absence ranking", loc="left", fontweight="bold")
    ax2.legend(frameon=False, loc="upper left", fontsize=6.4)
    fig.tight_layout(w_pad=1.8)
    _save_clean(fig, fig_dir / "figS3_matrix_concentration_blindspots.pdf", fig_dir / "figS3_matrix_concentration_blindspots.png", dpi=600, tight=True)


def main() -> None:
    ms_dir = ROOT / "manuscript"
    tab_dir = ROOT / "results" / "tables"
    fig_dir = ROOT / "results" / "figures"
    ms_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    generate_graphical_abstract(ms_dir)
    generate_si_figures(tab_dir, fig_dir)
    print("Generated 600 DPI Graphical Abstract and Figures S1–S3.")


if __name__ == "__main__":
    main()
