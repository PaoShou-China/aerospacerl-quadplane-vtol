"""Generate all 5 data publication figures (Fig. 3--7) from v2 evaluation JSONs
and per-run ``learning_curve.csv`` files — OR generate clean vector placeholder
PDFs when ``--placeholder`` is passed (before GPU 5-seed retraining).

Zero hardcoded external paths; zero fabricated numbers.
Unified output filenames in ``--fig-dir`` (no duplicate ``fig5_*``):
  - ``fig3_pareto_ablation.pdf``
  - ``fig4_trajectory_3d.pdf``
  - ``fig5_state_control_curves.pdf``
  - ``fig6_robustness_sweeps.pdf``
  - ``fig7_training_convergence.pdf``
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np

EXP_DIR = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = EXP_DIR / "results_v2"
DEFAULT_FIG_DIR = EXP_DIR.parent / "manuscript" / "images" / "figures"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.2,
    "axes.titlesize": 8.6,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 6.9,
    "axes.linewidth": 0.75,
    "grid.linewidth": 0.45,
    "grid.alpha": 0.38,
    "lines.linewidth": 1.35,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})

COL = {
    "aeroalloc_rl":         "#143256",  # deep navy (ours)
    "dp_alloc":             "#2A6088",  # steel blue (M1)
    "active_set_wls":       "#3F7D58",  # muted pine (active-set WLS)
    "se3_pusher":           "#6B7280",  # slate gray (classical SE3)
    "residual_ppo":         "#B4432C",  # muted brick/rust
    "matched_residual_ppo": "#D97724",  # warm amber
    "hist_residual_ppo":    "#8C4A27",  # umber
    "energy_ppo":           "#0F766E",  # deep teal
    "bc_ppo":               "#C28228",  # muted ochre
    "ppo_scratch":          "#6E5A9E",  # muted purple
    "ablation_no_gate":     "#8E5A82",  # muted plum
    "ablation_no_hist":     "#3B8280",  # muted cyan-teal
    "ablation_se3_base":    "#9A6340",  # muted bronze
    "ablation_no_ocp_rew":  "#A16207",  # dark gold
}

LBL = {
    "aeroalloc_rl":         "AeroAlloc-RL (Ours)",
    "dp_alloc":             "DP-Alloc",
    "active_set_wls":       "Active-Set WLS",
    "se3_pusher":           "SE(3)+Pusher",
    "residual_ppo":         "Residual-PPO",
    "matched_residual_ppo": r"Matched-$\alpha$ Res.-PPO",
    "hist_residual_ppo":    "History Res.-PPO",
    "energy_ppo":           "Energy-Aware PPO",
    "bc_ppo":               "BC-Stable+PPO",
    "ppo_scratch":          "PPO-Scratch",
    "ablation_no_gate":     r"w/o $\sigma$-Gate",
    "ablation_no_hist":     "w/o History",
    "ablation_se3_base":    "w/o DP-Alloc (SE(3) Base)",
    "ablation_no_ocp_rew":  "w/o OCP Reward",
}

MRK = {
    "aeroalloc_rl": "*",
    "dp_alloc": "^",
    "active_set_wls": "P",
    "se3_pusher": "s",
    "residual_ppo": "o",
    "matched_residual_ppo": "h",
    "hist_residual_ppo": "X",
    "energy_ppo": "d",
    "bc_ppo": "v",
    "ppo_scratch": "D",
    "ablation_no_gate": "^",
    "ablation_no_hist": "s",
    "ablation_se3_base": "o",
    "ablation_no_ocp_rew": "v",
}


def _clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.38)


def _save_placeholder(path: Path, width_in: float, height_in: float, title: str, subtitle: str):
    fig, ax = plt.subplots(figsize=(width_in, height_in))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_facecolor("#F8FAFC")
    for sp in ax.spines.values():
        sp.set_edgecolor("#94A3B8")
        sp.set_linestyle("--")
        sp.set_linewidth(0.9)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(0.5, 0.58, title, ha="center", va="center", fontsize=9.0, fontweight="bold", color="#334155")
    ax.text(
        0.5, 0.40,
        f"[TBD — Pending GPU v2 5-Seed Retraining]\n{subtitle}\n"
        r"Auto-populated by $\mathrm{run\_retrain\_all.py}$ into $\mathrm{experiments/results\_v2/}$",
        ha="center", va="center", fontsize=7.3, color="#64748B", linespacing=1.35,
    )
    fig.tight_layout(pad=0.25)
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved placeholder {path.name}", flush=True)


def make_all_placeholders(fig_dir: Path):
    fig_dir.mkdir(parents=True, exist_ok=True)
    _save_placeholder(
        fig_dir / "fig3_pareto_ablation.pdf", 7.1, 1.55,
        "Fig. 3: E2 Success\u2013Energy Pareto Frontier & E3 Ablation Breakdown",
        "(a) Held-out SR (%) vs. real battery energy E_bat (J); (b) Hover effort u_3^2 and roughness ||du||_2 from zero baseline.",
    )
    _save_placeholder(
        fig_dir / "fig4_trajectory_3d.pdf", 7.1, 1.50,
        "Fig. 4: Paired OOD Storm Trajectories with Target Waypoints",
        "(a) Equal-aspect East\u2013North path showing WP1\u2013WP4 and 15 m capture spheres; (b) Altitude profile p_z(t).",
    )
    _save_placeholder(
        fig_dir / "fig5_state_control_curves.pdf", 7.1, 1.85,
        "Fig. 5: Paired 40 Hz State and Control Waveforms (E5 OOD Storm)",
        "2x3 grid: speed ||v_b|| vs. V_0 = 8.5 m/s, pitch theta, roll phi, collective u_3 in [0, 1], pusher u_7, mean 0.5(|delta_a|+|delta_e|).",
    )
    _save_placeholder(
        fig_dir / "fig6_robustness_sweeps.pdf", 7.1, 1.55,
        "Fig. 6: E4 Robustness Sweeps & E5 Compound OOD / Hover Transition",
        "(a) Dryden 0\u20131.0 sweep with +/-1 SD; (b) Steady wind 0\u20138 m/s with +/-1 SD; (c) Energy across mismatch, OOD, and v_x = 0.",
    )
    _save_placeholder(
        fig_dir / "fig7_training_convergence.pdf", 7.1, 1.50,
        "Fig. 7: Five-Seed Online Learning Convergence (E2, Realistic+DR)",
        "(a) Main comparison baselines; (b) Controlled ablations (incl. w/o History, w/o M1, w/o Gate, w/o OCP Reward).",
    )


def _load_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _get_ms(entry, key, scale=1.0):
    if not entry:
        return None, 0.0
    m = entry.get("mean", {}).get(key)
    s = entry.get("std", {}).get(key, 0.0)
    if m is None:
        return None, 0.0
    return float(m) * scale, float(s or 0.0) * scale


# =====================================================================
# FIG. 3: E2 PARETO FRONTIER (SR vs BATTERY ENERGY) + E3 ABLATION
# =====================================================================
def make_fig3(e2: dict, fig_dir: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.50), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(left=0.072, right=0.928, top=0.71, bottom=0.19, wspace=0.35)

    order = [
        "se3_pusher", "active_set_wls", "dp_alloc", "ppo_scratch", "bc_ppo",
        "residual_ppo", "energy_ppo", "matched_residual_ppo", "hist_residual_ppo", "aeroalloc_rl",
    ]
    use_batt = any(
        (m in e2 and e2[m].get("mean", {}).get("battery_energy_j") is not None)
        for m in order
    )
    x_key = "battery_energy_j" if use_batt else "power_idx"
    x_lbl = r"Real battery energy $E_{\mathrm{bat}}$ (J) ($\downarrow$ better)" if use_batt else r"Power index $P_{\mathrm{idx}}$ ($\downarrow$ better)"

    pts = {}
    for m in order:
        if m not in e2:
            continue
        x, xe = _get_ms(e2[m], x_key)
        y, ye = _get_ms(e2[m], "success_rate", 100.0)
        if x is None or y is None:
            continue
        pts[m] = (x, y)
        ms = 9.5 if m == "aeroalloc_rl" else 5.4
        ax1.errorbar(
            x, y, xerr=xe, yerr=ye, fmt=MRK[m], color=COL[m],
            markersize=ms, elinewidth=0.95, capsize=2.2,
            zorder=6 if m == "aeroalloc_rl" else 3,
            markeredgecolor="white" if m == "aeroalloc_rl" else COL[m],
            markeredgewidth=0.5, label=LBL[m],
        )

    # Compact legend placed cleanly in bottom-right / top-bar to avoid arrow/text overlap
    if "aeroalloc_rl" in pts and "residual_ppo" in pts:
        ax_x, ax_y = pts["aeroalloc_rl"]
        rx, _ = pts["residual_ppo"]
        if rx > 0:
            delta_res = (ax_x - rx) / rx * 100.0
            metric_tag = r"$E_{\mathrm{bat}}$" if use_batt else r"$P_{\mathrm{idx}}$"
            lines = [f"vs. Res.-PPO: {delta_res:+.1f}% {metric_tag}"]
            if "energy_ppo" in pts and pts["energy_ppo"][0] > 0:
                ex, _ = pts["energy_ppo"]
                lines.append(f"vs. Energy-PPO: {(ax_x - ex) / ex * 100.0:+.1f}% {metric_tag}")
            ax1.text(
                0.98, 0.05, "\n".join(lines),
                transform=ax1.transAxes, ha="right", va="bottom",
                fontsize=6.5, color=COL["aeroalloc_rl"], fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", fc="#F2F6FA", ec=COL["aeroalloc_rl"], lw=0.6),
            )

    if pts:
        xs = [v[0] for v in pts.values()]
        ys = [v[1] for v in pts.values()]
        xpad = max(0.08 * (max(xs) - min(xs)), 0.05 * max(abs(max(xs)), 1.0))
        ax1.set_xlim(max(0.0, min(xs) - xpad), max(xs) + xpad)
        ax1.set_ylim(max(0.0, min(ys) - 8.0), min(104.0, max(ys) + 4.5))
    ax1.set_xlabel(x_lbl)
    ax1.set_ylabel("Mission success rate (%)")
    ax1.set_title("(a) Success\u2013Energy Pareto Frontier", fontweight="bold", color="#143256", pad=5)
    _clean_ax(ax1)
    h_p, l_p = ax1.get_legend_handles_labels()
    fig.legend(
        h_p, l_p, loc="upper center", bbox_to_anchor=(0.31, 0.985),
        ncol=5, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        fontsize=5.4, columnspacing=0.52, handletextpad=0.25, handlelength=1.0,
    )

    # Panel (b): E3 ablation bar chart starting strictly at 0
    abl_keys = [
        k for k in ("aeroalloc_rl", "ablation_no_gate", "ablation_no_hist", "ablation_se3_base", "ablation_no_ocp_rew", "dp_alloc")
        if k in e2
    ]
    short = {
        "aeroalloc_rl": "Full\n(Ours)",
        "ablation_no_gate": "w/o\nGate",
        "ablation_no_hist": "w/o\nHist.",
        "ablation_se3_base": "w/o\nAlloc.",
        "ablation_no_ocp_rew": "w/o\nOCP",
        "dp_alloc": "Alloc.\nOnly",
    }
    x_pos = np.arange(len(abl_keys))
    w = 0.36
    qu2_m, qu2_s, du_m, du_s = [], [], [], []
    for k in abl_keys:
        qm, qs = _get_ms(e2[k], "quad_u2")
        dm, ds = _get_ms(e2[k], "du_norm")
        qu2_m.append(qm or 0.0)
        qu2_s.append(qs)
        du_m.append(dm or 0.0)
        du_s.append(ds)

    ax2_r = ax2.twinx()
    b1 = ax2.bar(
        x_pos - w / 2, qu2_m, w, yerr=qu2_s, color="#2A6088", alpha=0.88,
        capsize=1.8, error_kw={"lw": 0.75}, label=r"Hover effort $\overline{\tilde{u}_3^2}$",
    )
    b2 = ax2_r.bar(
        x_pos + w / 2, du_m, w, yerr=du_s, color="#B4432C", alpha=0.82,
        capsize=1.8, error_kw={"lw": 0.75}, label=r"Roughness $\|\Delta\mathbf{u}\|_2$",
    )
    if len(b1) > 0:
        b1[0].set_color("#143256")
        b1[0].set_alpha(1.0)

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([short[k] for k in abl_keys], fontsize=6.7)
    ax2.set_ylim(0.0, max(max(qu2_m, default=0.5) * 1.28, 0.1))
    ax2_r.set_ylim(0.0, max(max(du_m, default=0.2) * 1.35, 0.05))
    ax2.set_ylabel(r"Hover thrust effort $\overline{\tilde{u}_3^2}$ ($\downarrow$)", color="#143256")
    ax2_r.set_ylabel(r"Action step $\|\Delta\mathbf{u}\|_2$ ($\downarrow$)", color="#B4432C")
    ax2.spines["top"].set_visible(False)
    ax2_r.spines["top"].set_visible(False)
    ax2.grid(True, axis="y", linestyle="--", linewidth=0.45, alpha=0.38)
    ax2.set_title("(b) Controlled Ablation (Zero-Based Axes)", fontweight="bold", color="#143256", pad=5)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, 1.38), ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.2)

    fig.savefig(fig_dir / "fig3_pareto_ablation.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig3_pareto_ablation.pdf", flush=True)


def _unpack_traj(traj_dict: dict, method: str):
    item = traj_dict[method]
    if isinstance(item, dict) and "rows" in item:
        return np.asarray(item["rows"], dtype=float), item.get("waypoints"), float(item.get("capture_radius", 15.0))
    return np.asarray(item, dtype=float), None, 15.0


# =====================================================================
# FIG. 4: PAIRED TRAJECTORIES (EQUAL-ASPECT X-Y + 4 WAYPOINTS + ALTITUDE)
# =====================================================================
def make_fig4(traj_st: dict, fig_dir: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.45), gridspec_kw={"width_ratios": [1.08, 1.0]})
    fig.subplots_adjust(left=0.075, right=0.985, top=0.72, bottom=0.17, wspace=0.25)

    show = [
        ("se3_pusher",     "--", 1.10),
        ("active_set_wls", ":",  1.05),
        ("dp_alloc",       "-.", 1.20),
        ("residual_ppo",   ":",  1.30),
        ("energy_ppo",     "--", 1.20),
        ("aeroalloc_rl",   "-",  1.65),
    ]
    waypoints = None
    cap_r = 15.0
    start_pt = None
    for m, ls, lw in show:
        if m not in traj_st:
            continue
        arr, wp, cr = _unpack_traj(traj_st, m)
        if arr.size == 0:
            continue
        if waypoints is None and wp is not None:
            waypoints, cap_r = wp, cr
        if start_pt is None:
            start_pt = (arr[0, 1], arr[0, 2])
        ax1.plot(arr[:, 1], arr[:, 2], linestyle=ls, linewidth=lw, color=COL[m], label=LBL[m])
        ax2.plot(arr[:, 0], arr[:, 3], linestyle=ls, linewidth=lw, color=COL[m], label=LBL[m])

    if start_pt is not None:
        ax1.scatter([start_pt[0]], [start_pt[1]], s=34, c="#111827", marker="o", zorder=7, label="Start")
    if waypoints is not None:
        for idx, (wx, wy, wz) in enumerate(waypoints, 1):
            ax1.scatter([wx], [wy], s=42, c="#B91C1C", marker="^", zorder=7, label="Waypoints" if idx == 1 else None)
            circ = Circle((wx, wy), cap_r, fill=False, edgecolor="#B91C1C", linestyle=":", linewidth=0.75, alpha=0.65)
            ax1.add_patch(circ)
            ax1.text(wx + 2.5, wy + 2.5, f"WP{idx}", fontsize=6.4, fontweight="bold", color="#991B1B")
            ax2.axhline(wz, color="#CBD5E1", linestyle=":", linewidth=0.65, zorder=1)
            ax2.text(0.01, wz + 0.6, f"WP{idx}", transform=ax2.get_yaxis_transform(), fontsize=5.8, color="#64748B")

    ax1.set_aspect("equal", adjustable="datalim")
    ax1.set_xlabel("East position $p_x$ (m)")
    ax1.set_ylabel("North position $p_y$ (m)")
    ax1.set_title("(a) Paired Horizontal Path (Equal Aspect, OOD Storm)", fontweight="bold", color="#143256", pad=5)
    _clean_ax(ax1)

    ax2.set_xlabel("Flight time $t$ (s)")
    ax2.set_ylabel("Altitude $p_z$ (m)")
    ax2.set_title("(b) Paired Altitude Profile $p_z(t)$", fontweight="bold", color="#143256", pad=5)
    _clean_ax(ax2)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.99), ncol=4, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.6)
    fig.savefig(fig_dir / "fig4_trajectory_3d.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig4_trajectory_3d.pdf", flush=True)


# =====================================================================
# FIG. 5: CORE 2x3 STATE & CONTROL WAVEFORMS (E5 OOD STORM)
# =====================================================================
def make_fig5(traj_st: dict, fig_dir: Path):
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 2.78), sharex=True)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.83, bottom=0.13, hspace=0.30, wspace=0.32)

    show = [
        ("se3_pusher",   "--", 1.05),
        ("dp_alloc",     "-.", 1.15),
        ("residual_ppo", ":",  1.25),
        ("energy_ppo",   "--", 1.15),
        ("aeroalloc_rl", "-",  1.55),
    ]
    def _ma(x: np.ndarray, win: int = 10) -> np.ndarray:
        if len(x) < win or win <= 1:
            return x
        pad_l = win // 2
        pad_r = win - 1 - pad_l
        return np.convolve(np.pad(x, (pad_l, pad_r), mode="edge"), np.ones(win) / win, mode="valid")

    # v2 columns: [0:t, 1:x, 2:y, 3:z, 4:v, 5:vx, 6:roll, 7:pitch, 8:yaw, 9:col, 10:psh, 11:a4, 12:a5, 13:sig, 14:batt_j, 15:wp_idx]
    panels = [
        (axes[0, 0], "v",     r"Speed $\|\mathbf{v}_b\|$ (m/s)",                     "(a) Body-Frame Speed", False),
        (axes[0, 1], "pitch", r"Pitch $\theta$ (deg)",                               "(b) Pitch Angle", False),
        (axes[0, 2], "roll",  r"Roll $\phi$ (deg)",                                  "(c) Roll Angle", False),
        (axes[1, 0], "col",   r"Quad collective $\tilde{u}_3$ (0.25 s MA)",          "(d) Hover Collective", True),
        (axes[1, 1], "psh",   r"Pusher throttle $\tilde{u}_7$ (0.25 s MA)",          "(e) Pusher Throttle", True),
        (axes[1, 2], "surf",  r"$\frac{1}{2}(|\delta_a|\!+\!|\delta_e|)$ (0.25 s MA)", "(f) Control-Surface Activity", True),
    ]
    for ax, kind, ylab, title, smooth in panels:
        for m, ls, lw in show:
            if m not in traj_st:
                continue
            arr, _, _ = _unpack_traj(traj_st, m)
            if arr.size == 0:
                continue
            t = arr[:, 0]
            if arr.shape[1] >= 14:
                col_map = {"v": arr[:, 4], "pitch": arr[:, 7], "roll": arr[:, 6], "col": arr[:, 9], "psh": arr[:, 10], "surf": 0.5 * (np.abs(arr[:, 11]) + np.abs(arr[:, 12]))}
            else:
                col_map = {"v": arr[:, 4], "pitch": arr[:, 6], "roll": arr[:, 5], "col": arr[:, 7], "psh": arr[:, 8], "surf": 0.5 * (np.abs(arr[:, 9]) + np.abs(arr[:, 10]))}
            y = col_map[kind]
            if smooth:
                if m == "aeroalloc_rl":
                    ax.plot(t, y, linestyle="-", linewidth=0.35, color=COL[m], alpha=0.14, zorder=1)
                y = _ma(y, 10)
            ax.plot(t, y, linestyle=ls, linewidth=lw, color=COL[m], label=LBL[m])
        ax.set_ylabel(ylab, fontsize=7.6)
        ax.set_title(title, fontsize=8.1, fontweight="bold", color="#143256", pad=3)
        _clean_ax(ax)
    axes[0, 2].axhline(90.0, color="#B4432C", linestyle=":", linewidth=0.75, alpha=0.75)
    axes[0, 2].axhline(-90.0, color="#B4432C", linestyle=":", linewidth=0.75, alpha=0.75)

    # Transition reference V0 = 8.5 m/s positioned cleanly at right margin with white halo (never crosses data)
    axes[0, 0].axhline(8.5, color="#4B5563", linestyle=":", linewidth=0.8)
    axes[0, 0].text(
        0.985, 8.5, r"$V_0\!=\!8.5\;\mathrm{m/s}$",
        transform=axes[0, 0].get_yaxis_transform(),
        ha="right", va="bottom", fontsize=6.3, color="#374151",
        bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.85),
    )
    # Full [0, 1] range on throttle axes (no lower truncation of u_3!)
    axes[1, 0].set_ylim(-0.02, 1.05)
    axes[1, 1].set_ylim(-0.02, 1.05)
    axes[1, 2].set_ylim(-0.02, 1.05)
    for ax in axes[1, :]:
        ax.set_xlabel("Flight time $t$ (s)", fontsize=7.8)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.99), ncol=5, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.8)
    fig.savefig(fig_dir / "fig5_state_control_curves.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig5_state_control_curves.pdf", flush=True)


# =====================================================================
# FIG. 6: E4 & E5 ROBUSTNESS SWEEPS (WITH ERROR BARS, ZERO-BASED AXES)
# =====================================================================
def make_fig6(e2: dict, e4: dict, e5: dict, fig_dir: Path):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.1, 2.25), gridspec_kw={"width_ratios": [1.0, 1.0, 1.48]})
    fig.subplots_adjust(left=0.068, right=0.99, top=0.77, bottom=0.22, wspace=0.29)

    methods = [
        "se3_pusher", "active_set_wls", "dp_alloc", "ppo_scratch", "bc_ppo",
        "residual_ppo", "energy_ppo", "matched_residual_ppo", "aeroalloc_rl",
    ]
    dry_cases = [(0.0, e4.get("dryden_0.0")), (0.3, e4.get("dryden_0.3", e2)), (0.6, e4.get("dryden_0.6")), (1.0, e4.get("dryden_1.0"))]
    for m in methods:
        xs, ys, es = [], [], []
        for xv, reg in dry_cases:
            if reg and m in reg:
                mu, sd = _get_ms(reg[m], "success_rate", 100.0)
                if mu is not None:
                    xs.append(xv); ys.append(mu); es.append(sd)
        if xs:
            ax1.errorbar(
                xs, ys, yerr=es, marker=MRK[m], color=COL[m],
                lw=1.6 if m == "aeroalloc_rl" else 1.0,
                ms=5.8 if m == "aeroalloc_rl" else 3.5,
                capsize=1.8, elinewidth=0.7, label=LBL[m],
            )
    ax1.set_xlabel("Dryden turbulence scale")
    ax1.set_ylabel("Success rate (%)")
    ax1.set_ylim(0.0, 106.0)
    ax1.set_title("(a) Turbulence Sweep", fontsize=8.1, fontweight="bold", color="#143256")
    _clean_ax(ax1)

    wind_cases = [(0.0, e4.get("wind_0mps", e2)), (3.0, e4.get("wind_3mps")), (5.0, e4.get("wind_5mps")), (8.0, e4.get("wind_8mps"))]
    for m in methods:
        xs, ys, es = [], [], []
        for xv, reg in wind_cases:
            if reg and m in reg:
                mu, sd = _get_ms(reg[m], "success_rate", 100.0)
                if mu is not None:
                    xs.append(xv); ys.append(mu); es.append(sd)
        if xs:
            ax2.errorbar(
                xs, ys, yerr=es, marker=MRK[m], color=COL[m],
                lw=1.6 if m == "aeroalloc_rl" else 1.0,
                ms=5.8 if m == "aeroalloc_rl" else 3.5,
                capsize=1.8, elinewidth=0.7,
            )
    ax2.set_xlabel("Steady wind speed (m/s)")
    ax2.set_ylim(0.0, 106.0)
    ax2.set_title("(b) Steady Wind Sweep", fontsize=8.1, fontweight="bold", color="#143256")
    _clean_ax(ax2)

    stress_list = [
        ("Mass\n1.2x", e4.get("pm_mass_1.20")),
        ("Thr.\n0.8x", e4.get("pm_thrust_0.80")),
        ("CG\n1.2x", e4.get("pm_cg_1.20")),
        ("Storm", e5.get("ood_storm")),
        ("Fault", e5.get("ood_fault")),
        ("Deg.", e5.get("ood_degraded")),
        ("Hover\n$v_x$=0", e5.get("hover_transition")),
    ]
    stress_list = [(lbl, reg) for lbl, reg in stress_list if reg]
    bar_m = [m for m in ("residual_ppo", "energy_ppo", "matched_residual_ppo", "aeroalloc_rl") if any(m in reg for _, reg in stress_list)]
    use_batt = any(reg.get(m, {}).get("mean", {}).get("battery_energy_j") is not None for _, reg in stress_list for m in bar_m)
    mkey = "battery_energy_j" if use_batt else "power_idx"
    if stress_list and bar_m:
        x = np.arange(len(stress_list))
        bw = 0.78 / len(bar_m)
        ymax = 0.0
        for idx, m in enumerate(bar_m):
            vals, errs = [], []
            for _, reg in stress_list:
                mu, sd = _get_ms(reg.get(m), mkey)
                vals.append(mu or 0.0)
                errs.append(sd)
            ymax = max(ymax, max((v + e for v, e in zip(vals, errs)), default=0.0))
            ax3.bar(
                x + (idx - (len(bar_m) - 1) / 2.0) * bw, vals, bw * 0.92, yerr=errs,
                color=COL[m], capsize=1.3, error_kw={"lw": 0.6}, alpha=0.92,
            )
        ax3.set_xticks(x)
        ax3.set_xticklabels([c[0] for c in stress_list], fontsize=6.4)
        ax3.set_ylim(0.0, max(ymax * 1.15, 0.1))
    ax3.set_ylabel(r"Battery energy $E_{\mathrm{bat}}$ (J) ($\downarrow$)" if use_batt else r"Power index $P_{\mathrm{idx}}$ ($\downarrow$)")
    ax3.set_title("(c) Mismatch, OOD & Hover", fontsize=8.1, fontweight="bold", color="#143256")
    _clean_ax(ax3)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.995),
        ncol=5, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        fontsize=6.2, columnspacing=0.8, handlelength=1.4,
    )
    fig.savefig(fig_dir / "fig6_robustness_sweeps.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig6_robustness_sweeps.pdf", flush=True)


# =====================================================================
# FIG. 7: 5-SEED LEARNING CONVERGENCE FROM learning_curve.csv
# =====================================================================
def load_learning_curves(results_dir: Path) -> dict:
    """Load ``results_v2/EXP-*/<method>_seed*/learning_curve.csv`` files."""
    curves = {}  # method -> list of (transitions_m, sr_pct)
    for csv_p in sorted(results_dir.glob("EXP-*/*_seed*/learning_curve.csv")):
        run_name = csv_p.parent.name
        if "_seed" not in run_name:
            continue
        method = run_name.rsplit("_seed", 1)[0]
        xs, ys = [], []
        with csv_p.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                sr_s = row.get("success_rate", "").strip()
                tr_s = row.get("transitions", "").strip()
                if not sr_s or not tr_s:
                    continue
                xs.append(float(tr_s) / 1e6)
                val = float(sr_s)
                ys.append(val * 100.0 if val <= 1.0001 else val)
        if xs:
            curves.setdefault(method, []).append((np.asarray(xs), np.asarray(ys)))
    return curves


def _plot_curve_group(ax, curves: dict, methods: list[str], dp_ref: float | None, title: str):
    max_x = 0.0
    for m in methods:
        runs = curves.get(m, [])
        if not runs:
            continue
        hi = max(r[0].max() for r in runs)
        lo = min(r[0].min() for r in runs)
        max_x = max(max_x, hi)
        grid = np.linspace(lo, hi, min(120, max(10, int(max(len(r[0]) for r in runs)))))
        mat = np.vstack([np.interp(grid, r[0], r[1]) for r in runs])
        mu = mat.mean(axis=0)
        sd = mat.std(axis=0, ddof=1) if mat.shape[0] > 1 else np.zeros_like(mu)
        lw = 1.65 if m == "aeroalloc_rl" else 1.15
        ls = "-" if m == "aeroalloc_rl" else "--" if m.startswith("ablation_") else "-"
        ax.plot(grid, mu, color=COL[m], lw=lw, ls=ls, label=LBL[m])
        if mat.shape[0] > 1:
            ax.fill_between(grid, np.clip(mu - sd, 0.0, 100.0), np.clip(mu + sd, 0.0, 100.0), color=COL[m], alpha=0.14)
    if dp_ref is not None:
        ax.axhline(dp_ref, color=COL["dp_alloc"], ls=":", lw=1.05, label="DP-Alloc (M1, held-out)")
    if max_x > 0:
        ax.set_xlim(0.0, max_x * 1.01)
    ax.set_ylim(0.0, 104.0)
    ax.set_xlabel("Environment transitions (millions)")
    ax.set_title(title, fontsize=8.3, fontweight="bold", color="#143256", pad=28)
    _clean_ax(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.6, ncol=3, columnspacing=0.6, handlelength=1.2)


def make_fig7(results_dir: Path, e2: dict | None, fig_dir: Path):
    curves = load_learning_curves(results_dir)
    if not curves:
        _save_placeholder(
            fig_dir / "fig7_training_convergence.pdf", 7.1, 2.10,
            "Fig. 7: Five-Seed Online Learning Convergence (E2)",
            "No learning_curve.csv logs found yet in results directory.",
        )
        return
    dp_ref = None
    if e2 and "dp_alloc" in e2:
        dp_ref, _ = _get_ms(e2["dp_alloc"], "success_rate", 100.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.45), sharey=True)
    fig.subplots_adjust(left=0.072, right=0.985, top=0.76, bottom=0.17, wspace=0.14)
    main_show = ["ppo_scratch", "bc_ppo", "energy_ppo", "residual_ppo", "matched_residual_ppo", "hist_residual_ppo", "aeroalloc_rl"]
    abl_show = ["aeroalloc_rl", "ablation_no_gate", "ablation_no_hist", "ablation_se3_base", "ablation_no_ocp_rew"]
    _plot_curve_group(ax1, curves, main_show, dp_ref, "(a) Main Baselines vs. AeroAlloc-RL")
    _plot_curve_group(ax2, curves, abl_show, dp_ref, "(b) Controlled Ablations (incl. w/o History & w/o M1)")
    ax1.set_ylabel("Online training success (%)")
    fig.savefig(fig_dir / "fig7_training_convergence.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig7_training_convergence.pdf", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Generate v2 publication figures (Fig. 3--7).")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    ap.add_argument("--placeholder", action="store_true", help="Emit clean vector placeholder PDFs (no data).")
    args = ap.parse_args()

    args.fig_dir.mkdir(parents=True, exist_ok=True)
    if args.placeholder:
        make_all_placeholders(args.fig_dir)
        print("PLACEHOLDER_FIGURES_GENERATED", flush=True)
        return

    ev = args.results_dir / "eval_summary"
    e2 = _load_json(ev / "e2_e3_results.json")
    e4 = _load_json(ev / "e4_results.json")
    e5 = _load_json(ev / "e5_results.json")
    traj_st = _load_json(ev / "trajectories_ood_storm.json") or _load_json(ev / "trajectories_e2.json")

    if e2 is None:
        print(f"[WARN] {ev / 'e2_e3_results.json'} missing; emitting placeholders.", flush=True)
        make_all_placeholders(args.fig_dir)
        return

    make_fig3(e2, args.fig_dir)
    if traj_st:
        make_fig4(traj_st, args.fig_dir)
        make_fig5(traj_st, args.fig_dir)
    else:
        _save_placeholder(args.fig_dir / "fig4_trajectory_3d.pdf", 7.1, 2.05, "Fig. 4: Paired Trajectories", "Trajectory JSON not yet available.")
        _save_placeholder(args.fig_dir / "fig5_state_control_curves.pdf", 7.1, 2.65, "Fig. 5: State & Control Waveforms", "Trajectory JSON not yet available.")
    if e4 is not None and e5 is not None:
        make_fig6(e2, e4, e5, args.fig_dir)
    else:
        _save_placeholder(args.fig_dir / "fig6_robustness_sweeps.pdf", 7.1, 2.15, "Fig. 6: Robustness Sweeps", "E4/E5 JSON not yet available.")
    make_fig7(args.results_dir, e2, args.fig_dir)
    print("ALL_V2_FIGURES_GENERATED", flush=True)


if __name__ == "__main__":
    main()
