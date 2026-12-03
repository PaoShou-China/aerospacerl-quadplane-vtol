"""Fallback matplotlib schematic generator aligned with `taes_style.py`:
  - fig1_quadplane_model.pdf: Quadplane-VTOL coordinate frames, actuators & authority migration
  - fig2_aeroalloc_framework.pdf: AeroAlloc-RL 3-zone closed-loop architecture diagram
Note: Production Fig. 1 & Fig. 2 are compiled from TikZ (`fig1_quadplane_model.tex` and
`fig2_aeroalloc_framework.tex`) using the exact same `taes_style.py` RGB palette.
"""

from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from taes_style import (
    apply_taes_style,
    COLORS,
    METHOD_STYLES,
    SINGLE_COL_W,
    DOUBLE_COL_W,
    save_fig,
)

apply_taes_style()

OUT_DIR = Path(__file__).resolve().parents[2] / "manuscript" / "images" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEEP_BLUE = COLORS["proposed"]
AERO_BLUE = COLORS["secondary"]
AMBER = COLORS["rl_prior"]
DARK_GRAY = COLORS["text"]
MID_GRAY = COLORS["classical"]
LIGHT_FILL = COLORS["panel_bg"]
TINT_BLUE = "#EAF2F8"
TINT_AMBER = "#FDF6EA"
MUTED_RED = COLORS["constraint"]
GRID_GRAY = COLORS["grid"]


def _arrow(ax, p0, p1, color=DARK_GRAY, lw=1.0, ls="-", rad=0.0, ms=10.0, zorder=5):
    arr = FancyArrowPatch(
        p0, p1,
        arrowstyle="-|>,head_length=0.45,head_width=0.22",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        mutation_scale=ms, zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def make_fig1():
    """Fig. 1: Quadplane VTOL geometry, forces/moments, and dynamic-pressure authority."""
    fig = plt.figure(figsize=(DOUBLE_COL_W, 2.85))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.22, 1.15, 1.08], wspace=0.24)

    # Panel (a): Top-down orthographic layout
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.18, 1.18)
    ax.set_aspect("equal")
    ax.axis("off")

    fuse = FancyBboxPatch(
        (-0.95, -0.08), 1.85, 0.16, boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor=LIGHT_FILL, edgecolor=DARK_GRAY, lw=0.9, zorder=2,
    )
    ax.add_patch(fuse)
    wing = Polygon(
        [(-0.18, -1.05), (0.20, -1.05), (0.20, 1.05), (-0.18, 1.05)],
        closed=True, facecolor=TINT_BLUE, edgecolor=DEEP_BLUE, lw=0.95, zorder=2,
    )
    ax.add_patch(wing)
    for sy in (-1, 1):
        ail = patches.Rectangle(
            (-0.18, sy * 0.55 if sy > 0 else -0.98), 0.11, 0.43,
            facecolor=TINT_AMBER, edgecolor=AMBER, lw=0.9, zorder=3,
        )
        ax.add_patch(ail)
    htail = patches.Rectangle((-0.98, -0.40), 0.22, 0.80, facecolor=TINT_BLUE, edgecolor=DEEP_BLUE, lw=0.9, zorder=2)
    ax.add_patch(htail)
    elev = patches.Rectangle((-0.98, -0.36), 0.08, 0.72, facecolor=TINT_AMBER, edgecolor=AMBER, lw=0.85, zorder=3)
    ax.add_patch(elev)
    for sy in (-0.52, 0.52):
        ax.plot([-0.68, 0.65], [sy, sy], color=DARK_GRAY, lw=1.8, zorder=2)
    rotors = [
        (0.60, 0.52, r"$T_1$"), (0.60, -0.52, r"$T_2$"),
        (-0.62, 0.52, r"$T_3$"), (-0.62, -0.52, r"$T_4$"),
    ]
    for rx, ry, lbl in rotors:
        circ = patches.Circle(
            (rx, ry), 0.23, facecolor=COLORS["bg"], edgecolor=AERO_BLUE,
            lw=1.0, ls="--", alpha=0.95, zorder=4,
        )
        ax.add_patch(circ)
        hub = patches.Circle((rx, ry), 0.04, facecolor=DEEP_BLUE, edgecolor=DEEP_BLUE, zorder=5)
        ax.add_patch(hub)
        ax.text(
            rx + (0.28 if rx > 0 else -0.30), ry + (0.18 if ry > 0 else -0.22),
            lbl, fontsize=8.5, color=DEEP_BLUE, ha="center", va="center",
        )
    ax.plot([0.92, 0.92], [-0.24, 0.24], color=MUTED_RED, lw=1.6, zorder=5)
    _arrow(ax, (0.94, 0.0), (1.36, 0.0), color=MUTED_RED, lw=1.4, ms=9)
    ax.text(1.22, 0.16, r"$T_p$", fontsize=8.5, color=MUTED_RED, ha="center")

    _arrow(ax, (0.0, 0.0), (0.55, 0.0), color=DARK_GRAY, lw=1.0, ms=7.5, zorder=6)
    _arrow(ax, (0.0, 0.0), (0.0, 0.45), color=DARK_GRAY, lw=1.0, ms=7.5, zorder=6)
    ax.plot(0, 0, "o", color=DARK_GRAY, ms=3.2, zorder=7)
    ax.text(0.45, -0.18, r"$+x_B$", fontsize=8.0, color=DARK_GRAY)
    ax.text(-0.32, 0.32, r"$+y_B$", fontsize=8.0, color=DARK_GRAY)
    ax.text(-0.10, -0.23, r"CG", fontsize=8.0, color=DARK_GRAY)
    ax.text(-0.62, 0.96, r"Aileron $\delta_a$", fontsize=8.0, color=AMBER, ha="center")
    ax.text(-1.12, -0.58, r"Tail $\delta_e$", fontsize=8.0, color=AMBER, ha="center")
    ax.set_title("(a) Airframe & Actuators", pad=4)

    # Panel (b): Side-view longitudinal forces
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_xlim(-1.25, 1.35)
    ax2.set_ylim(-0.95, 1.15)
    ax2.set_aspect("equal")
    ax2.axis("off")

    ax2.plot([-0.75, 0.72], [0.0, 0.0], color=DARK_GRAY, lw=2.5, solid_capstyle="round", zorder=3)
    wing_side = Polygon(
        [(-0.12, 0.0), (0.28, 0.04), (0.22, 0.11), (-0.14, 0.04)],
        closed=True, facecolor=TINT_BLUE, edgecolor=DEEP_BLUE, lw=0.9, zorder=4,
    )
    ax2.add_patch(wing_side)
    vtail = Polygon(
        [(-0.75, 0.0), (-0.58, 0.0), (-0.70, 0.28), (-0.78, 0.28)],
        closed=True, facecolor=TINT_AMBER, edgecolor=AMBER, lw=0.9, zorder=3,
    )
    ax2.add_patch(vtail)
    for rx in (-0.42, 0.42):
        ax2.plot([rx, rx], [0.0, 0.14], color=DARK_GRAY, lw=1.1, zorder=3)
        ax2.plot([rx - 0.16, rx + 0.16], [0.14, 0.14], color=AERO_BLUE, lw=1.5, zorder=4)

    _arrow(ax2, (0.0, 0.0), (0.0, 0.85), color=AERO_BLUE, lw=1.35, ms=8.5)
    ax2.text(0.06, 0.80, r"$T_q\,\mathbf{e}_3$", fontsize=8.5, color=AERO_BLUE)
    _arrow(ax2, (0.08, 0.08), (-0.15, 0.68), color=DEEP_BLUE, lw=1.25, ms=8.5)
    ax2.text(-0.54, 0.68, r"$L_w(\bar{q},\alpha)$", fontsize=8.5, color=DEEP_BLUE)
    _arrow(ax2, (0.0, 0.0), (-0.72, -0.18), color=MUTED_RED, lw=1.15, ms=8.0)
    ax2.text(-0.98, -0.30, r"$D_a + f_r$", fontsize=8.0, color=MUTED_RED)
    _arrow(ax2, (0.72, 0.0), (1.22, 0.0), color=MUTED_RED, lw=1.35, ms=8.5)
    ax2.text(1.02, 0.12, r"$T_p\,\mathbf{e}_1$", fontsize=8.5, color=MUTED_RED, ha="center")
    _arrow(ax2, (0.0, 0.0), (0.0, -0.78), color=DARK_GRAY, lw=1.2, ms=8.0)
    ax2.text(0.08, -0.75, r"$m\mathbf{g}$", fontsize=8.5, color=DARK_GRAY)
    _arrow(ax2, (0.0, 0.0), (0.85, -0.32), color=AMBER, lw=1.15, ls="--", ms=8.0)
    ax2.text(0.84, -0.48, r"$\mathbf{v}_a=R^\top(\mathbf{v}-\mathbf{w})$", fontsize=8.0, color=AMBER, ha="center")
    arc = patches.Arc((0.0, 0.0), 0.70, 0.70, angle=0, theta1=-21, theta2=0, color=AMBER, lw=0.9)
    ax2.add_patch(arc)
    ax2.text(0.44, -0.13, r"$\alpha$", fontsize=8.0, color=AMBER)
    ax2.set_title("(b) Coupled Wrench & Wind", pad=4)

    # Panel (c): Continuous dynamic-pressure authority migration sigma(q)
    ax3 = fig.add_subplot(gs[0, 2])
    v = np.linspace(0.0, 18.0, 300)
    q = 0.5 * 1.225 * v**2
    q0 = 0.5 * 1.225 * 8.5**2
    sigma = (q**2) / (q**2 + q0**2)
    rot_share = 1.0 - sigma

    ax3.axvspan(3.0, 12.0, color=AMBER, alpha=0.10, zorder=0)
    ax3.text(7.5, 0.92, "Transition", fontsize=8.0, color=AMBER, ha="center", va="top")

    st_p = METHOD_STYLES["proposed"]
    st_s = METHOD_STYLES["secondary"]
    ax3.plot(v, rot_share, color=st_s["color"], lw=st_s["linewidth"], ls="--", label=r"Rotor $1-\sigma$")
    ax3.plot(v, sigma, color=st_p["color"], lw=st_p["linewidth"], ls="-", label=r"Aero $\sigma(\bar{q})$")
    ax3.axvline(8.5, color=MID_GRAY, lw=0.8, ls=":")
    ax3.text(8.9, 0.50, r"$V_0$", fontsize=8.0, color=MID_GRAY)

    ax3.set_xlim(0, 18)
    ax3.set_ylim(-0.04, 1.06)
    ax3.set_xlabel(r"Airspeed $V_a$ (m/s)")
    ax3.set_ylabel("Authority weight")
    ax3.legend(loc="center right", fontsize=8.0, bbox_to_anchor=(1.0, 0.25))
    ax3.set_title("(c) Authority Shift", pad=4)

    fig.subplots_adjust(left=0.02, right=0.985, top=0.88, bottom=0.19)
    save_fig(fig, OUT_DIR / "fig1_quadplane_model.pdf")
    plt.close(fig)


def make_fig2():
    """Fig. 2: Overall 3-zone framework of AeroAlloc-RL."""
    fig, ax = plt.subplots(figsize=(DOUBLE_COL_W, 3.25))
    ax.set_xlim(0, 10.0)
    ax.set_ylim(0, 4.45)
    ax.axis("off")

    def box(x, y, w, h, title, body="", fc=COLORS["bg"], ec=DARK_GRAY, lw=0.95, title_color=DEEP_BLUE):
        p = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
            facecolor=fc, edgecolor=ec, lw=lw, zorder=3,
        )
        ax.add_patch(p)
        if body:
            ax.text(x + w / 2, y + h * 0.68, title, fontsize=8.5, fontweight="bold",
                    color=title_color, ha="center", va="center", zorder=4)
            ax.text(x + w / 2, y + h * 0.30, body, fontsize=8.0,
                    color=DARK_GRAY, ha="center", va="center", zorder=4)
        else:
            ax.text(x + w / 2, y + h / 2, title, fontsize=8.5, fontweight="bold",
                    color=title_color, ha="center", va="center", zorder=4)

    z_specs = [
        (0.08, 0.72, 2.22, 3.55, "A. POMDP Plant", LIGHT_FILL, MID_GRAY),
        (2.55, 0.72, 5.15, 3.55, "B. AeroAlloc-RL Controller (40 Hz Online)", TINT_BLUE, DEEP_BLUE),
        (7.95, 0.72, 1.97, 3.55, "C. Actuation", LIGHT_FILL, MID_GRAY),
    ]
    for zx, zy, zw, zh, zlbl, zfc, zec in z_specs:
        zp = FancyBboxPatch(
            (zx, zy), zw, zh, boxstyle="round,pad=0.03,rounding_size=0.10",
            facecolor=zfc, edgecolor=zec, lw=0.85, ls="--" if zec == MID_GRAY else "-", zorder=1,
        )
        ax.add_patch(zp)
        ax.text(zx + zw / 2, zy + zh - 0.20, zlbl, fontsize=8.5, fontweight="bold",
                color=zec, ha="center", va="center", zorder=2)

    box(0.24, 2.75, 1.90, 1.02, "6-DoF Quadplane", "SE(3) + Wing/Tail", fc=COLORS["bg"], ec=DARK_GRAY)
    box(0.24, 1.68, 1.90, 0.85, "Wind & 18-Param DR", "Dryden Gusts, Shear", fc=TINT_AMBER, ec=AMBER, title_color=AMBER)
    box(0.24, 0.88, 1.90, 0.62, "Delayed Obs.", r"$\mathbf{o}_t \in \mathbb{R}^{47}$", fc=COLORS["bg"], ec=DARK_GRAY)

    box(2.75, 2.78, 2.15, 1.02, "M1a: Lift Offload", r"$\sigma(\hat{\bar{q}}),\hat{L}_w\Rightarrow\mathbf{F}_q$",
        fc=COLORS["bg"], ec=AERO_BLUE, lw=1.0, title_color=DEEP_BLUE)
    box(5.15, 2.78, 2.35, 1.02, "M1b: Weighted QP", r"$\Rightarrow \mathbf{u}_{\mathrm{alloc},t} \in [-1,1]^8$",
        fc=COLORS["bg"], ec=AERO_BLUE, lw=1.0, title_color=DEEP_BLUE)

    box(2.75, 1.05, 1.55, 1.20, "M2a: History", r"$K=4$, $\mathbf{h}_t\in\mathbb{R}^{21}$",
        fc=COLORS["bg"], ec=DEEP_BLUE, lw=1.15, title_color=DEEP_BLUE)
    box(4.52, 1.05, 1.45, 1.20, "M2b: Actor", r"Beta $\pi_\theta$, $\mathbf{r}_{\theta,t}$",
        fc="#DCEAF5", ec=DEEP_BLUE, lw=1.25, title_color=DEEP_BLUE)
    box(6.18, 1.05, 1.32, 1.20, "Gate", r"$G(\hat{\bar{q}}_t)\mathbf{r}_{\theta,t}$",
        fc=TINT_AMBER, ec=AMBER, lw=1.25, title_color=AMBER)

    box(8.12, 2.55, 1.62, 1.15, "Box Clip", r"$\mathrm{clip}(\mathbf{u},-1,1)$",
        fc=COLORS["bg"], ec=DEEP_BLUE, lw=1.15, title_color=DEEP_BLUE)
    box(8.12, 1.15, 1.62, 1.12, "Actuators", "Rotors, Surf., Push", fc=COLORS["bg"], ec=DARK_GRAY)

    off_box = FancyBboxPatch(
        (2.55, 0.08), 5.15, 0.48, boxstyle="round,pad=0.03,rounding_size=0.08",
        facecolor=LIGHT_FILL, edgecolor=MID_GRAY, lw=0.8, ls=":", zorder=1,
    )
    ax.add_patch(off_box)
    ax.text(5.125, 0.32, "Offline PPO Training (18-Param DR)",
            fontsize=8.0, color=DARK_GRAY, ha="center", va="center", zorder=2)

    _arrow(ax, (1.19, 2.75), (1.19, 2.53), color=AMBER, lw=0.9)
    _arrow(ax, (1.19, 1.68), (1.19, 1.50), color=DARK_GRAY, lw=0.9)
    _arrow(ax, (2.14, 1.18), (2.75, 1.65), color=DEEP_BLUE, lw=1.15)
    _arrow(ax, (2.14, 1.25), (2.75, 3.25), color=AERO_BLUE, lw=1.15)
    _arrow(ax, (4.90, 3.29), (5.15, 3.29), color=AERO_BLUE, lw=1.15)
    _arrow(ax, (6.32, 2.78), (3.85, 2.25), color=AERO_BLUE, lw=0.9, ls="--")
    _arrow(ax, (6.32, 2.78), (6.84, 2.25), color=AMBER, lw=0.95, ls="--")
    _arrow(ax, (4.30, 1.65), (4.52, 1.65), color=DEEP_BLUE, lw=1.15)
    _arrow(ax, (5.97, 1.65), (6.18, 1.65), color=DEEP_BLUE, lw=1.15)
    _arrow(ax, (7.50, 3.29), (8.12, 3.29), color=AERO_BLUE, lw=1.15)
    _arrow(ax, (7.50, 1.65), (8.12, 2.95), color=AMBER, lw=1.15)
    _arrow(ax, (8.93, 2.55), (8.93, 2.27), color=DEEP_BLUE, lw=1.15)
    ax.plot([8.93, 8.93, 0.04, 0.04], [1.15, 0.56, 0.56, 3.21], color=DARK_GRAY, lw=0.95, ls="--", zorder=2)
    _arrow(ax, (0.04, 3.21), (0.24, 3.21), color=DARK_GRAY, lw=0.95, ls="--")
    _arrow(ax, (5.25, 0.56), (5.25, 1.05), color=MID_GRAY, lw=0.9, ls=":")

    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    save_fig(fig, OUT_DIR / "fig2_aeroalloc_framework.pdf")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    print(f"Saved fig1 & fig2 to {OUT_DIR}")
