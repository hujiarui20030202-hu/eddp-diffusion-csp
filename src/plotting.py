"""Publication-grade figure generator for the EDDP vs Diffusion CSP Benchmark (Cambridge MPhil ATOMISTIC).

Generates 4 figures (both 300 DPI PNG and vector PDF) in results/figures/:
  1. fig1_convergence_curves:    Delta H_min(N) convergence vs sampling budget N (bootstrap mean + IQR across 5 systems)
  2. fig2_time_vs_hitrate:       (a) Wall-clock time breakdown (amortized vs marginal); (b) Hit rate & unique polymorphs
  3. fig3_symprec_degradation:   (a) Space-group degradation rate (0.1 -> 0.01 A); (b) High-symmetry retention
  4. fig4_eddp_al_and_uncertainty: (a) Multi-round Active Learning RMSE curves; (b) Ensemble uncertainty vs true error
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = PROJECT_ROOT / "results" / "paper_bench"
FIG_DIR = PROJECT_ROOT / "results" / "figures"

# Colorblind-safe Okabe-Ito palette
COLORS = {
    "rss_mace": "#0072B2",      # Blue
    "rss_eddp": "#D55E00",      # Vermilion
    "diff_rel": "#009E73",      # Bluish Green
    "diff_raw": "#CC79A7",      # Reddish Purple
}

LABELS = {
    "rss_mace": "RSS (PyXtal) + MACE-MP-0",
    "rss_eddp": "RSS + Active-Learning EDDP",
    "diff_rel": "Chemeleon-DNG + MACE Relax",
    "diff_raw": "Chemeleon-DNG (Raw)",
}

SYS_TITLES = {
    "Ti2O4_0GPa": r"$\mathrm{Ti}_2\mathrm{O}_4$ (0 GPa, Ambient)",
    "Ti2O4_30GPa": r"$\mathrm{Ti}_2\mathrm{O}_4$ (30 GPa, High-$P$ OOD)",
    "C4_0GPa": r"$\mathrm{C}_4$ (0 GPa, Small Cell)",
    "C12_0GPa_Transfer": r"$\mathrm{C}_{12}$ (Zero-Shot Transfer)",
    "B12_0GPa": r"$\mathrm{B}_{12}$ (0 GPa, Complex Boron)",
}

SYS_SHORT = {
    "Ti2O4_0GPa": "Ti2O4\n(0 GPa)",
    "Ti2O4_30GPa": "Ti2O4\n(30 GPa)",
    "C4_0GPa": "C4\n(0 GPa)",
    "C12_0GPa_Transfer": "C12\n(Transfer)",
    "B12_0GPa": "B12\n(0 GPa)",
}


def setup_pub_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "savefig.dpi": 300,
        }
    )


def load_all_results() -> dict[str, dict]:
    order = ["Ti2O4_0GPa", "Ti2O4_30GPa", "C4_0GPa", "C12_0GPa_Transfer", "B12_0GPa"]
    data = {}
    for name in order:
        p = BENCH_DIR / f"{name}.json"
        if p.exists():
            data[name] = json.loads(p.read_text())
    return data


def bootstrap_min_curve(h_list: list[float | None], h_ref: float, n_boot: int = 200, seed: int = 42):
    """Compute bootstrap median and IQR of running minimum Delta H (meV/atom) vs N."""
    arr = np.array([h if (h is not None and np.isfinite(h)) else np.inf for h in h_list], dtype=np.float64)
    n = len(arr)
    rng = np.random.default_rng(seed)
    curves = np.empty((n_boot, n), dtype=np.float64)
    for b in range(n_boot):
        perm = rng.permutation(arr)
        curves[b] = (np.minimum.accumulate(perm) - h_ref) * 1000.0
    # Replace inf with NaN for clean plotting
    curves[~np.isfinite(curves)] = np.nan
    med = np.nanmedian(curves, axis=0)
    q25 = np.nanpercentile(curves, 25, axis=0)
    q75 = np.nanpercentile(curves, 75, axis=0)
    return np.arange(1, n + 1), med, q25, q75


def plot_fig1_convergence(data: dict[str, dict]):
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6), constrained_layout=True)
    axes_flat = axes.ravel()

    sys_names = list(data.keys())
    for idx, name in enumerate(sys_names):
        ax = axes_flat[idx]
        d = data[name]

        # Build exact EDDP running-best curve merging verified top-k screen_idx AND prefix_best_h
        n_scr = d["n_eddp_screen"]
        eddp_curve = np.full(n_scr, np.inf, dtype=np.float64)
        pref = d["rss_eddp"].get("prefix_best_h", [])
        for i, hv in enumerate(pref[:n_scr]):
            if hv is not None and np.isfinite(hv):
                eddp_curve[i] = min(eddp_curve[i], hv)
        for r in d["rss_eddp"]["records"]:
            if r["valid"] and r["h_pa"] is not None:
                si = min(max(int(r["screen_idx"]), 0), n_scr - 1)
                eddp_curve[si] = min(eddp_curve[si], float(r["h_pa"]))
        eddp_curve = np.minimum.accumulate(eddp_curve)

        # True global minimum across ALL evaluated verified structures (prevents negative Delta H)
        finite_eddp = eddp_curve[np.isfinite(eddp_curve)]
        h_ref = min(
            d["h_global_min_ev_at"],
            float(finite_eddp.min()) if len(finite_eddp) else d["h_global_min_ev_at"],
        )

        # 1. RSS + MACE
        x, med, q25, q75 = bootstrap_min_curve([r["h_pa"] for r in d["rss_mace"]["records"]], h_ref)
        ax.plot(x, med, color=COLORS["rss_mace"], lw=2.0, label=LABELS["rss_mace"])
        ax.fill_between(x, q25, q75, color=COLORS["rss_mace"], alpha=0.16)

        # 2. Diffusion Raw
        x_dr, med_dr, q25_dr, q75_dr = bootstrap_min_curve([r["h_pa"] for r in d["diffusion_raw"]["records"]], h_ref)
        ax.plot(x_dr, med_dr, color=COLORS["diff_raw"], lw=1.7, ls="--", label=LABELS["diff_raw"])
        ax.fill_between(x_dr, q25_dr, q75_dr, color=COLORS["diff_raw"], alpha=0.12)

        # 3. Diffusion Relaxed
        x_d, med_d, q25_d, q75_d = bootstrap_min_curve([r["h_pa"] for r in d["diffusion_relaxed"]["records"]], h_ref)
        ax.plot(x_d, med_d, color=COLORS["diff_rel"], lw=2.0, label=LABELS["diff_rel"])
        ax.fill_between(x_d, q25_d, q75_d, color=COLORS["diff_rel"], alpha=0.16)

        # 4. RSS + EDDP (merged prefix + top-k verified trajectory)
        y_eddp = np.where(np.isfinite(eddp_curve), (eddp_curve - h_ref) * 1000.0, np.nan)
        x_e = np.arange(1, n_scr + 1)
        ax.plot(x_e, y_eddp, color=COLORS["rss_eddp"], lw=2.1, label=LABELS["rss_eddp"])

        ax.axhline(50.0, color="#666666", lw=0.9, ls=":", alpha=0.8)
        ax.set_title(SYS_TITLES.get(name, name))
        ax.set_xlabel("Sampling Budget $N$ (structures)")
        ax.set_ylabel(r"$\Delta H_{\min}(N)$ above best (meV/atom)")
        finite_vals = []
        for arr in (med, med_d, med_dr, y_eddp):
            v = arr[np.isfinite(arr)]
            if len(v):
                finite_vals.append(np.nanpercentile(v, 80))
        y_top = min(max(finite_vals) * 1.22 if finite_vals else 600.0, 950.0)
        y_top = max(y_top, 140.0)
        ax.set_ylim(-15.0, y_top)

    # Panel 6: Clean legend + key findings scorecard
    ax_leg = axes_flat[5]
    ax_leg.axis("off")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    ax_leg.legend(
        handles,
        labels,
        loc="upper left",
        frameon=True,
        facecolor="#F8F9FA",
        edgecolor="#CCCCCC",
        fontsize=9.5,
        title="Methods (Shading = 25–75% Bootstrap IQR)",
        title_fontsize=9.5,
    )

    lines = ["Best Discovered H_min (eV/atom):"]
    for name in sys_names:
        d = data[name]
        pref_vals = [v for v in d["rss_eddp"].get("prefix_best_h", []) if v is not None and np.isfinite(v)]
        eddp_best = min([d["rss_eddp"]["h_min"]] + pref_vals) if d["rss_eddp"]["h_min"] is not None else 1e9
        best_m = min(
            [
                ("RSS+MACE", d["rss_mace"]["h_min"]),
                ("RSS+EDDP", eddp_best),
                ("Diff+MACE", d["diffusion_relaxed"]["h_min"]),
            ],
            key=lambda kv: kv[1] if kv[1] is not None else 1e9,
        )
        lines.append(f"• {name}: {best_m[1]:.4f} ({best_m[0]})")
    ax_leg.text(
        0.02,
        0.42,
        "\n".join(lines),
        transform=ax_leg.transAxes,
        fontsize=9.0,
        va="top",
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#F4F6F8", edgecolor="#D0D7DE"),
    )

    fig.suptitle(
        "Discovery Convergence Across Test Systems: Random Search + MLIP/EDDP vs. Diffusion CSP",
        fontsize=13,
        fontweight="bold",
    )
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig1_convergence_curves.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_time_and_hitrate(data: dict[str, dict]):
    sys_names = list(data.keys())
    n_sys = len(sys_names)
    x = np.arange(n_sys)
    w = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), constrained_layout=True)

    # --- Panel (a): Wall-clock time decomposition ---
    rss_t = [data[s]["rss_mace"]["wall_time_s"] for s in sys_names]
    diff_gen = [data[s]["diffusion_relaxed"]["gen_time_s"] for s in sys_names]
    diff_rel = [data[s]["diffusion_relaxed"]["relax_time_s"] for s in sys_names]
    eddp_al = [data[s]["rss_eddp"]["al_time_s"] for s in sys_names]
    eddp_scr = [data[s]["rss_eddp"]["screen_time_s"] for s in sys_names]
    eddp_ver = [data[s]["rss_eddp"]["verify_time_s"] for s in sys_names]

    ax1.bar(x - w, rss_t, w, color=COLORS["rss_mace"], label="RSS + MACE-MP-0")
    ax1.bar(x, diff_gen, w, color=COLORS["diff_raw"], label="Chemeleon-DNG Gen")
    ax1.bar(x, diff_rel, w, bottom=diff_gen, color=COLORS["diff_rel"], label="Chemeleon Post-Relax")
    ax1.bar(x + w, eddp_al, w, color="#E69F00", label="EDDP Active Learning")
    ax1.bar(x + w, eddp_scr, w, bottom=eddp_al, color=COLORS["rss_eddp"], label="EDDP Screen (120–150)")
    ax1.bar(
        x + w,
        eddp_ver,
        w,
        bottom=np.array(eddp_al) + np.array(eddp_scr),
        color="#8C2D04",
        label="EDDP Top-25 Verify",
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([SYS_SHORT[s] for s in sys_names])
    ax1.set_ylabel("Wall-Clock Time on Apple M3 (s)")
    ax1.set_ylim(0, 385)
    ax1.set_title("(a) Computational Cost Breakdown (Amortized vs. Search)")
    ax1.legend(ncol=2, fontsize=8, frameon=True, loc="upper left")

    # --- Panel (b): Near-ground-state Hit Rate (<= 50 meV/at) + Unique Low-E Polymorphs annotation ---
    w2 = 0.20
    hr_rss = [data[s]["rss_mace"]["hit_rate_50mev"] * 100.0 for s in sys_names]
    hr_eddp = [data[s]["rss_eddp"]["hit_rate_50mev_top_k"] * 100.0 for s in sys_names]
    hr_draw = [data[s]["diffusion_raw"]["hit_rate_50mev"] * 100.0 for s in sys_names]
    hr_drel = [data[s]["diffusion_relaxed"]["hit_rate_50mev"] * 100.0 for s in sys_names]

    b1 = ax2.bar(x - 1.5 * w2, hr_rss, w2, color=COLORS["rss_mace"], label="RSS + MACE")
    b2 = ax2.bar(x - 0.5 * w2, hr_eddp, w2, color=COLORS["rss_eddp"], label="RSS + EDDP (Top-25)")
    b3 = ax2.bar(x + 0.5 * w2, hr_draw, w2, color=COLORS["diff_raw"], label="Diffusion (Raw)")
    b4 = ax2.bar(x + 1.5 * w2, hr_drel, w2, color=COLORS["diff_rel"], label="Diffusion + MACE")

    # Annotate unique low-E polymorph counts (<= 100 meV/at) above relaxed bars
    uniq_rss = [data[s]["rss_mace"]["unique_low_e_100mev"] for s in sys_names]
    uniq_eddp = [data[s]["rss_eddp"]["unique_low_e_100mev"] for s in sys_names]
    uniq_drel = [data[s]["diffusion_relaxed"]["unique_low_e_100mev"] for s in sys_names]
    for bars, u_list in [(b1, uniq_rss), (b2, uniq_eddp), (b4, uniq_drel)]:
        for bar, u in zip(bars, u_list):
            h_bar = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                h_bar + 1.5,
                f"u={u}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#222222",
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels([SYS_SHORT[s] for s in sys_names])
    ax2.set_ylabel(r"Hit Rate within 50 meV/atom of $H_{\mathrm{min}}$ (%)")
    ax2.set_ylim(0, max(max(hr_rss + hr_eddp + hr_draw + hr_drel) * 1.22, 30.0))
    ax2.set_title("(b) Low-Energy Hit Rate & Unique Polymorphs ($u$, $\\leq$100 meV/at)")
    ax2.legend(fontsize=8, frameon=True, loc="upper right")

    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig2_time_vs_hitrate.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_symprec_degradation(data: dict[str, dict]):
    sys_names = list(data.keys())
    x = np.arange(len(sys_names))
    w = 0.20

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), constrained_layout=True)

    # Panel (a): Space-group degradation rate when tightening symprec 0.1 -> 0.01 A
    deg_draw = [data[s]["diffusion_raw"]["sg_degrade_rate"] * 100.0 for s in sys_names]
    deg_drel = [data[s]["diffusion_relaxed"]["sg_degrade_rate"] * 100.0 for s in sys_names]
    deg_eddp = [data[s]["rss_eddp"]["sg_degrade_rate"] * 100.0 for s in sys_names]
    deg_rss = [data[s]["rss_mace"]["sg_degrade_rate"] * 100.0 for s in sys_names]

    ax1.bar(x - 1.5 * w, deg_draw, w, color=COLORS["diff_raw"], label="Chemeleon-DNG (Raw)")
    ax1.bar(x - 0.5 * w, deg_drel, w, color=COLORS["diff_rel"], label="Chemeleon + MACE Relax")
    ax1.bar(x + 0.5 * w, deg_eddp, w, color=COLORS["rss_eddp"], label="RSS + EDDP (Verified)")
    ax1.bar(x + 1.5 * w, deg_rss, w, color=COLORS["rss_mace"], label="RSS + MACE-MP-0")

    ax1.set_xticks(x)
    ax1.set_xticklabels([SYS_SHORT[s] for s in sys_names])
    ax1.set_ylabel("Space-Group Degradation Rate (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title(r"(a) Symmetry Degradation Rate ($\mathtt{symprec}$: $0.1 \to 0.01\,\mathrm{\AA}$)")
    ax1.legend(fontsize=8, frameon=True, loc="upper right")

    # Panel (b): Pooled average high-symmetry retention (SG > 2) at symprec = 0.1 vs 0.01 A
    methods = [
        ("diffusion_raw", "Diffusion\n(Raw)", COLORS["diff_raw"]),
        ("diffusion_relaxed", "Diffusion\n+ MACE", COLORS["diff_rel"]),
        ("rss_eddp", "RSS + EDDP\n(Verified)", COLORS["rss_eddp"]),
        ("rss_mace", "RSS\n+ MACE", COLORS["rss_mace"]),
    ]
    xm = np.arange(len(methods))
    w_m = 0.34
    h01_means = [np.mean([data[s][k]["high_sym_01_rate"] * 100.0 for s in sys_names]) for k, _, _ in methods]
    h001_means = [np.mean([data[s][k]["high_sym_001_rate"] * 100.0 for s in sys_names]) for k, _, _ in methods]
    cols = [c for _, _, c in methods]

    from matplotlib.patches import Patch

    b_lo = ax2.bar(xm - w_m / 2, h01_means, w_m, color=cols, alpha=0.45, edgecolor=cols, lw=1.5, hatch="//")
    b_hi = ax2.bar(xm + w_m / 2, h001_means, w_m, color=cols, alpha=0.95, edgecolor="#222222", lw=0.8)

    for bars in (b_lo, b_hi):
        for bar in bars:
            v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5)

    ax2.set_xticks(xm)
    ax2.set_xticklabels([lbl for _, lbl, _ in methods])
    ax2.set_ylabel("Non-Triclinic Structures (SG > 2, %)")
    ax2.set_ylim(0, 112)
    ax2.set_title("(b) High-Symmetry Retention Across All 5 Systems")
    legend_handles = [
        Patch(facecolor="#BBBBBB", edgecolor="#555555", hatch="//", alpha=0.65, label=r"$\mathtt{symprec}=0.1\,\mathrm{\AA}$"),
        Patch(facecolor="#555555", edgecolor="#222222", alpha=0.95, label=r"$\mathtt{symprec}=0.01\,\mathrm{\AA}$"),
    ]
    ax2.legend(handles=legend_handles, fontsize=8.5, frameon=True, loc="upper left")

    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig3_symprec_degradation.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_eddp_al_and_uncertainty(data: dict[str, dict]):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), constrained_layout=True)

    # Panel (a): Multi-round Active Learning low-E validation RMSE vs AL round
    al_systems = [
        ("Ti2O4_0GPa", r"$\mathrm{Ti}_2\mathrm{O}_4$ (0 GPa)", "#0072B2", "o"),
        ("Ti2O4_30GPa", r"$\mathrm{Ti}_2\mathrm{O}_4$ (30 GPa)", "#D55E00", "s"),
        ("C4_0GPa", r"$\mathrm{C}_4+\mathrm{C}_8$ (Carbon)", "#009E73", "^"),
        ("B12_0GPa", r"$\mathrm{B}_6+\mathrm{B}_{12}$ (Boron)", "#CC79A7", "D"),
    ]
    for key, lbl, col, mk in al_systems:
        if key not in data:
            continue
        hist = data[key]["rss_eddp"]["al_meta"]["history"]
        rounds = [h["round"] for h in hist]
        val_rmse = [h.get("low_e_val_rmse_mev", h["val_rmse_mev"]) for h in hist]
        ho_rmse = [h["holdout_rmse_mev"] for h in hist]
        ax1.plot(rounds, val_rmse, color=col, marker=mk, lw=2.2, ms=6.5, label=f"{lbl} (Val Low-E)")
        ax1.plot(rounds, ho_rmse, color=col, marker=mk, lw=1.2, ms=4.5, ls="--", alpha=0.65, label=f"{lbl} (Holdout)")

    ax1.axhline(20.0, color="#B2182B", lw=1.5, ls=":", label="Target Accuracy (20 meV/at)")
    ax1.set_yscale("log")
    ax1.set_ylim(10.0, 3500.0)
    ax1.set_yticks([10, 20, 50, 100, 200, 500, 1000, 2000])
    ax1.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xticks([0, 1, 2, 3])
    ax1.set_xticklabels(["Round 0\n(Init)", "Round 1\n(+AL)", "Round 2\n(+AL)", "Round 3\n(+AL)"])
    ax1.set_ylabel("Energy RMSE (meV/atom, log scale)")
    ax1.set_title("(a) Multi-Round Active-Learning EDDP Convergence")
    ax1.legend(ncol=2, fontsize=7.4, frameon=True, loc="upper right")

    # Panel (b): Ensemble uncertainty (std) vs True Absolute Error across held-out & screened structures
    all_stds = []
    all_errs = []
    sys_palette = {
        "Ti2O4_0GPa": ("#0072B2", "o", r"$\mathrm{Ti}_2\mathrm{O}_4$ (0 GPa)"),
        "Ti2O4_30GPa": ("#D55E00", "s", r"$\mathrm{Ti}_2\mathrm{O}_4$ (30 GPa)"),
        "C4_0GPa": ("#009E73", "^", r"$\mathrm{C}_4$"),
        "C12_0GPa_Transfer": ("#E69F00", "P", r"$\mathrm{C}_{12}$ (Transfer)"),
        "B12_0GPa": ("#CC79A7", "D", r"$\mathrm{B}_{12}$"),
    }

    for key, (col, mk, lbl) in sys_palette.items():
        if key not in data:
            continue
        pts = list(data[key]["rss_eddp"]["al_meta"].get("uncertainty_calibration", []))
        pts += list(data[key]["rss_eddp"].get("screen_calibration", []))
        xs = [p["std_mev"] for p in pts if np.isfinite(p["std_mev"]) and np.isfinite(p["abs_err_mev"]) and p["abs_err_mev"] < 800]
        ys = [p["abs_err_mev"] for p in pts if np.isfinite(p["std_mev"]) and np.isfinite(p["abs_err_mev"]) and p["abs_err_mev"] < 800]
        if xs:
            ax2.scatter(xs, ys, c=col, marker=mk, s=26, alpha=0.68, edgecolors="none", label=lbl)
            all_stds.extend(xs)
            all_errs.extend(ys)

    if len(all_stds) >= 5:
        s_arr = np.asarray(all_stds)
        e_arr = np.asarray(all_errs)
        rho, _ = spearmanr(s_arr, e_arr)
        r_p, _ = pearsonr(s_arr, e_arr)

        # Quantile-binned median trendline
        bins = np.quantile(s_arr, np.linspace(0.0, 1.0, 7))
        bx, by = [], []
        for i in range(len(bins) - 1):
            m = (s_arr >= bins[i]) & (s_arr <= bins[i + 1])
            if m.sum() >= 3:
                bx.append(float(np.median(s_arr[m])))
                by.append(float(np.median(e_arr[m])))
        if bx:
            ax2.plot(bx, by, color="#111111", lw=2.2, marker="o", ms=5, label="Binned Median Error")

        # y = x calibration reference
        lim = max(np.percentile(s_arr, 98), np.percentile(e_arr, 98)) * 1.08
        diag = np.linspace(0, min(lim, 400), 100)
        ax2.plot(diag, diag, color="#666666", lw=1.0, ls="--", label=r"$|E_{\mathrm{err}}| = \sigma_{\mathrm{EDDP}}$")

        ax2.text(
            0.04,
            0.94,
            f"Spearman $\\rho = {rho:.2f}$\nPearson $r = {r_p:.2f}$\n$N = {len(s_arr)}$ structures",
            transform=ax2.transAxes,
            va="top",
            fontsize=9.0,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor="#CCCCCC"),
        )

    ax2.set_xlabel(r"EDDP Ensemble Uncertainty $\sigma_{\mathrm{EDDP}}$ (meV/atom)")
    ax2.set_ylabel(r"True Absolute Error $|E_{\mathrm{EDDP}} - E_{\mathrm{Oracle}}|$ (meV/atom)")
    ax2.set_title("(b) Epistemic Uncertainty Calibration Across Test Systems")
    ax2.legend(fontsize=7.8, frameon=True, loc="lower right")

    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig4_eddp_al_and_uncertainty.{ext}", bbox_inches="tight")
    plt.close(fig)


def main():
    setup_pub_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = load_all_results()
    if not data:
        raise RuntimeError(f"No benchmark JSON files found in {BENCH_DIR}")
    print(f"Loaded {len(data)} systems: {list(data.keys())}")
    plot_fig1_convergence(data)
    plot_fig2_time_and_hitrate(data)
    plot_fig3_symprec_degradation(data)
    plot_fig4_eddp_al_and_uncertainty(data)
    print(f"Generated 4 publication figures (PNG + PDF) in {FIG_DIR}")


if __name__ == "__main__":
    main()
