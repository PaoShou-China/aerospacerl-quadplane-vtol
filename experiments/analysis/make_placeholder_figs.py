"""Generate clean, exact-dimension IEEE TAES placeholder figures (Fig. 3–7)
using the unified `taes_style.py` visual identity so the full manuscript layout
can be visually inspected while 5-seed remote GPU training completes. Verified
classical baseline points (se3_pusher and dp_alloc_indi from 256-env remote GPU
runs) are plotted accurately; pending RL series are clearly labeled.
"""

from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from taes_style import (
    apply_taes_style,
    COLORS,
    METHOD_STYLES,
    SINGLE_COL_W,
    DOUBLE_COL_W,
    save_fig,
    draw_raincloud,
)

apply_taes_style()

FIG_DIR = Path(__file__).resolve().parents[2] / "manuscript" / "images" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _placeholder_stamp(ax, text="[Placeholder — Pending 5-Seed GPU Eval]", x=0.50, y=0.50):
    ax.text(
        x, y, text, transform=ax.transAxes,
        ha="center", va="center", fontsize=8.5, color=COLORS["classical"], style="italic",
        bbox=dict(
            boxstyle="square,pad=0.32",
            facecolor=COLORS["panel_bg"],
            edgecolor=COLORS["classical"],
            lw=0.7,
            ls="--",
            alpha=0.92,
        ),
        zorder=10,
    )


def make_fig3_placeholder():
    """Fig. 3 (Double-column, 7.10 x 2.35 in): Pareto Tradeoff & E3 Ablation."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(DOUBLE_COL_W, 2.35))

    st_cls = METHOD_STYLES["classical"]
    st_sec = METHOD_STYLES["secondary"]

    # Panel (a): Verified classical points + pending RL zone
    ax1.scatter(
        [0.6799], [87.50], marker=st_cls["marker"], s=42,
        color=st_cls["color"], label="SE(3)+Pusher (verified)", zorder=5,
    )
    ax1.scatter(
        [0.6326], [92.58], marker=st_sec["marker"], s=46,
        color=st_sec["color"], label="DP-Alloc+INDI M1 (verified)", zorder=5,
    )
    ax1.set_xlim(0.48, 0.74)
    ax1.set_ylim(75, 102)
    ax1.set_xlabel(r"Mean quadrotor thrust effort $\overline{u_3^2}$ ($\downarrow$)")
    ax1.set_ylabel(r"Held-out success rate (%) ($\uparrow$)")
    ax1.set_title("(a) Accuracy vs. Rotor Energy (E2)")
    ax1.legend(loc="lower left")
    _placeholder_stamp(ax1, "Learned Baselines & AeroAlloc-RL\n[Pending 5-Seed GPU Eval]", x=0.42, y=0.82)

    # Panel (b): E3 Ablation raincloud distribution (half-violin + jittered scatter + IQR/median)
    labels = ["AeroAlloc\n(Full)", "w/o\nGate", "w/o\nHistory", "w/o M1\n(SE3)", "M1 Only"]
    colors = [
        COLORS["proposed"],
        COLORS["rl_prior"],
        COLORS["rl_aux"],
        COLORS["rl_scratch"],
        COLORS["secondary"],
    ]
    # Schematic placeholder distributions (clearly stamped pending per-episode GPU data)
    rng = np.random.default_rng(42)
    ph_data = [
        np.clip(rng.normal(0.56, 0.032, 64), 0.45, 0.78),
        np.clip(rng.normal(0.60, 0.040, 64), 0.45, 0.80),
        np.clip(rng.normal(0.59, 0.038, 64), 0.45, 0.80),
        np.clip(rng.normal(0.66, 0.042, 64), 0.50, 0.82),
        np.clip(rng.normal(0.6326, 0.036, 64), 0.48, 0.80),
    ]
    draw_raincloud(ax2, ph_data, labels, colors, vertical=True, width=0.56, seed=42, scatter_size=7.0, scatter_alpha=0.35)
    ax2.set_ylim(0.44, 0.84)
    ax2.set_ylabel(r"Per-episode effort $u_3^2$ ($\downarrow$)")
    ax2.set_title("(b) Ablation Energy Distribution (E3)")
    ax2.grid(True, axis="y")
    ax2.grid(False, axis="x")
    _placeholder_stamp(ax2, "[PLACEHOLDER — PENDING PER-EPISODE DATA]", x=0.50, y=0.87)

    fig.tight_layout(pad=0.60, w_pad=1.15)
    save_fig(fig, FIG_DIR / "fig3_ablation_convergence.pdf")
    plt.close(fig)


def make_fig4_trajectory_placeholder():
    """Fig. 4 (Double-column, 7.10 x 2.40 in): (a) X-Y Waypoint Path + (b) Altitude Profile z(t)."""
    fig, (ax_xy, ax_z) = plt.subplots(
        1, 2, figsize=(DOUBLE_COL_W, 2.40), gridspec_kw={"width_ratios": [1.0, 1.30]},
    )

    theta = np.linspace(0, 2 * np.pi, 200)
    ax_xy.plot(
        120 * np.cos(theta), 120 * np.sin(theta),
        color=COLORS["classical"], ls=":", lw=1.0, label=r"Boundary ($R_{\max}=120$ m)",
    )
    wps = [(48, 22), (-18, 62), (-54, -26), (36, -50)]
    ax_xy.scatter([0], [0], marker="P", s=42, color=COLORS["text"], zorder=6, label="Spawn (0,0,15 m)")
    for idx, (wx, wy) in enumerate(wps, 1):
        ax_xy.plot(
            wx + 15 * np.cos(theta), wy + 15 * np.sin(theta),
            color=COLORS["secondary"], ls="--", lw=0.9, alpha=0.85,
        )
        ax_xy.scatter([wx], [wy], marker="*", s=50, color=COLORS["proposed"], zorder=6)
        dx, dy = (-12, -26) if idx == 3 else (8, 8)
        ax_xy.text(wx + dx, wy + dy, f"WP{idx}", fontsize=8.5, fontweight="bold", color=COLORS["proposed"])
    ax_xy.annotate(
        "", xy=(-64, 94), xytext=(-108, 94),
        arrowprops=dict(arrowstyle="-|>", color=COLORS["constraint"], lw=1.3),
    )
    ax_xy.text(-86, 104, r"Wind $\mathbf{w}$", fontsize=8.5, color=COLORS["constraint"], ha="center")
    ax_xy.set_xlim(-130, 130)
    ax_xy.set_ylim(-130, 130)
    ax_xy.set_aspect("equal")
    ax_xy.set_xlabel(r"East $p_x$ (m)")
    ax_xy.set_ylabel(r"North $p_y$ (m)")
    ax_xy.set_title("(a) Horizontal Waypoint Path (X–Y)")
    ax_xy.legend(loc="lower left", fontsize=8.0)
    _placeholder_stamp(ax_xy, "Paired 3D Trajectories\n[Pending E2/E5 Eval]", x=0.52, y=0.35)

    # Panel (b): Altitude z(t) & waypoint altitude bands
    ax_z.axhline(25.0, color=COLORS["target"], ls="--", lw=1.1, label="Min waypoint alt. (25 m)")
    ax_z.axhline(0.0, color=COLORS["constraint"], ls="-", lw=1.1, label="Ground contact (0 m)")
    ax_z.set_xlim(0, 26)
    ax_z.set_ylim(-3, 72)
    ax_z.set_xlabel(r"Time $t$ (s)")
    ax_z.set_ylabel(r"Altitude $p_z$ (m)")
    ax_z.set_title("(b) Altitude Tracking & Capture Timing")
    ax_z.legend(loc="upper right")
    _placeholder_stamp(ax_z, "Altitude Histories z(t)\n[Pending E2/E5 Eval]", y=0.52)

    fig.tight_layout(pad=0.65, w_pad=1.2)
    save_fig(fig, FIG_DIR / "fig4_trajectory_3d.pdf")
    plt.close(fig)


def make_fig5_state_control_placeholder():
    """Fig. 5 (Double-column, 7.10 x 3.35 in): Spacious 2x3 Core State & Control Comparison Curves."""
    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE_COL_W, 3.35), sharex=True)
    specs = [
        (0, 0, r"(a) Airspeed $V_a$ & $\sigma$", r"$V_a$ (m/s)", (0, 20), (3, 12, "Transition")),
        (0, 1, r"(b) Attitude $\phi, \theta$", r"Angle ($^\circ$)", (-65, 65), None),
        (0, 2, r"(c) Angle of Attack $\alpha$", r"$\alpha$ ($^\circ$)", (-22, 22), (-14, 14, "Linear AoA")),
        (1, 0, r"(d) Lift Collective $u_3$", r"Collective $u_3$", (0, 1.05), None),
        (1, 1, r"(e) Pusher Throttle $u_7$", r"Pusher $u_7$", (0, 1.05), None),
        (1, 2, r"(f) Surfaces $\delta_a, \delta_e$", r"Surface cmd.", (-1.05, 1.05), None),
    ]
    for r, c, title, ylabel, ylim, band in specs:
        ax = axes[r, c]
        ax.set_xlim(0, 26)
        ax.set_ylim(*ylim)
        ax.set_title(title, pad=4)
        ax.set_ylabel(ylabel)
        if r == 1:
            ax.set_xlabel(r"Time $t$ (s)")
        if band is not None:
            ax.axhspan(band[0], band[1], color=COLORS["rl_prior"], alpha=0.10, zorder=0)
            if r == 0 and c == 2:
                ax.axhline(14, color=COLORS["constraint"], ls="--", lw=1.1)
                ax.axhline(-14, color=COLORS["constraint"], ls="--", lw=1.1)
    _placeholder_stamp(axes[0, 1], "Paired State Curves\n[Pending E2/E5 Eval]")
    _placeholder_stamp(axes[1, 1], "Paired Control Curves\n[Pending E2/E5 Eval]")

    fig.tight_layout(pad=0.60, h_pad=0.85, w_pad=0.85)
    save_fig(fig, FIG_DIR / "fig5_state_control_curves.pdf")
    plt.close(fig)


def make_fig5_placeholder():
    """Fig. 6 (Double-column, 7.10 x 2.25 in): E4/E5 Wind, Mismatch & OOD Sweeps."""
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_COL_W, 2.25))

    st_cls = METHOD_STYLES["classical"]
    st_sec = METHOD_STYLES["secondary"]

    # Panel (a) Dryden sweep
    axes[0].set_xlim(-0.05, 1.05)
    axes[0].set_ylim(50, 102)
    axes[0].set_xlabel("Dryden turbulence scale")
    axes[0].set_ylabel("Success rate (%)")
    axes[0].set_title("(a) Dryden Gust (E4)")
    _placeholder_stamp(axes[0], "[Pending E4]")

    # Panel (b) Steady wind sweep (verified 0 & 5 m/s points for se3_pusher & dp_alloc_indi)
    axes[1].plot(
        [0, 5], [87.50, 79.69],
        color=st_cls["color"], ls=st_cls["linestyle"], lw=st_cls["linewidth"],
        marker=st_cls["marker"], ms=4.2, label="SE(3)+Pusher",
    )
    axes[1].plot(
        [0, 5], [92.58, 85.16],
        color=st_sec["color"], ls=st_sec["linestyle"], lw=st_sec["linewidth"],
        marker=st_sec["marker"], ms=4.2, label="DP-Alloc+INDI",
    )
    axes[1].set_xlim(-0.4, 8.4)
    axes[1].set_ylim(50, 102)
    axes[1].set_xlabel("Steady wind speed (m/s)")
    axes[1].set_title("(b) Steady Wind (E4)")
    axes[1].legend(loc="lower left", fontsize=8.0)
    _placeholder_stamp(axes[1], "[Pending 3/8 m/s & RL]", x=0.52, y=0.43)

    # Panel (c) Mismatch & OOD
    axes[2].set_xticks(range(5))
    axes[2].set_xticklabels(["Mass\n1.2×", "Thr.\n0.8×", "Lag\n2-st.", "OOD\nStorm", "OOD\nFault"])
    axes[2].set_ylim(50, 102)
    axes[2].set_title("(c) Mismatch & OOD (E4–E5)")
    _placeholder_stamp(axes[2], "[Pending E4–E5]")

    fig.tight_layout(pad=0.60, w_pad=0.90)
    save_fig(fig, FIG_DIR / "fig5_robustness_sweeps.pdf")
    plt.close(fig)


def make_fig6_placeholder():
    """Fig. 7 (Single-column, 3.45 x 2.15 in): 5-Seed Training Convergence (E2/E6)."""
    fig, ax = plt.subplots(1, 1, figsize=(SINGLE_COL_W, 2.15))
    ax.set_xlim(0, 500)
    ax.set_ylim(0, 102)
    ax.set_xlabel(r"PPO updates (1024 envs $\times$ 64 steps)")
    ax.set_ylabel("Episode success rate (%)")
    ax.set_title("Five-Seed Learning Convergence (E2)")
    _placeholder_stamp(ax, "5-Seed Mean ± 1 SD Curves\n[Pending Remote GPU Runs]")
    fig.tight_layout(pad=0.55)
    save_fig(fig, FIG_DIR / "fig6_training_convergence.pdf")
    plt.close(fig)


if __name__ == "__main__":
    make_fig3_placeholder()
    make_fig4_trajectory_placeholder()
    make_fig5_state_control_placeholder()
    make_fig5_placeholder()
    make_fig6_placeholder()
    print(f"Saved placeholder Fig 3-7 to {FIG_DIR}")
