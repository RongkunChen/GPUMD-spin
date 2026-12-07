#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Single-temperature FM magnetic-order slice -- SINGLE figure.

Plots ONE equilibrated (001) spin slice: S_z as coolwarm colour map, (S_x,S_y)
as black arrows.  This is the single-panel version (the original 6-temperature
2x3 grid `fig_FM_slice_balanced_T.png` is intentionally NOT reproduced here).

Usage:  python plot_fm_slice.py 300        # -> figures/fig_FM_slice_T300.png
        python plot_fm_slice.py 0          # ideal 0 K FM configuration

Input (built by pack_fm_slice.py):
  data/config_FM.npz            geometry: a_A, positions, cell_index, spins
  data/components_balanced_T<T>.npz   Sz, Sx, Sy (selected equilibrated frame)
No experimental data are read or overlaid.

Style: English, Times New Roman, 300 dpi, no title, no background grid.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
DATA, FIG = HERE / "data", HERE / "figures"
FIG.mkdir(parents=True, exist_ok=True)
S_MAG = 2.2
NCELL = 10
NORM = Normalize(vmin=-S_MAG, vmax=S_MAG)
CMAP = plt.get_cmap("coolwarm")
DPI = 300
plt.rcParams.update({
    "font.family": "Times New Roman", "mathtext.fontset": "stix",
    "axes.unicode_minus": False, "font.size": 10.5,
    "axes.linewidth": 0.9, "figure.dpi": 150, "savefig.dpi": DPI,
})


def load_geometry():
    cfg = np.load(DATA / "config_FM.npz")
    return (float(cfg["a_A"]), np.asarray(cfg["positions"], float),
            np.asarray(cfg["cell_index"], int))


def slice_001(d, POS, IDX, A_LAT):
    m = IDX[:, 2] == 0
    return dict(x=POS[m, 0]/A_LAT, y=POS[m, 1]/A_LAT,
                Sx=d["Sx"][m], Sy=d["Sy"][m], Sz=d["Sz"][m])


def colour_map(ax, sl):
    x, y, Sz = sl["x"], sl["y"], sl["Sz"]
    Z = np.full((2*NCELL, 2*NCELL), np.nan)
    for xx, yy, s in zip(x, y, Sz):
        p, q = int(round(2*xx)), int(round(2*yy))
        if 0 <= p < 2*NCELL and 0 <= q < 2*NCELL:
            Z[q, p] = s
    for j in range(NCELL):
        for i in range(NCELL):
            A_s, B_s = Z[2*j, 2*i], Z[2*j+1, 2*i+1]
            m = 0.5*(A_s + B_s)
            Z[2*j, 2*i+1] = m
            Z[2*j+1, 2*i] = m
    edges = np.linspace(-0.25, NCELL+0.25, 2*NCELL+1)
    return ax.pcolormesh(edges, edges, Z, cmap=CMAP, norm=NORM,
                         shading="flat", rasterized=True, zorder=1)


def black_arrows(ax, sl, scale=5.0):
    x, y, Sx, Sy = sl["x"], sl["y"], sl["Sx"], sl["Sy"]
    q = np.hypot(Sx, Sy) > 0.02
    if q.any():
        ax.quiver(x[q], y[q], Sx[q], Sy[q], color="black",
                  angles="xy", scale_units="xy", scale=scale,
                  width=0.0032, headwidth=4.0, headlength=4.8,
                  zorder=4, alpha=0.95)


def main(T):
    A_LAT, POS, IDX = load_geometry()
    d = np.load(DATA / ("components_balanced_T%d.npz" % T))
    sl = slice_001(d, POS, IDX, A_LAT)
    fig, ax = plt.subplots(figsize=(6.6, 6.1))
    colour_map(ax, sl)
    black_arrows(ax, sl)
    ax.set_xlim(-0.3, NCELL+0.3); ax.set_ylim(-0.3, NCELL+0.3)
    ax.set_aspect("equal")
    ax.set_xticks([0, 2, 4, 6, 8, 10]); ax.set_yticks([0, 2, 4, 6, 8, 10])
    ax.tick_params(labelsize=8)
    ax.set_xlabel("x / a", fontsize=10); ax.set_ylabel("y / a", fontsize=10)
    ax.text(0.02, 0.975, "%d K   $t$ = %.2f ps\n$|M|$ = %.3f $\\mu_B$" %
            (T, float(d["t_ps"]), float(np.linalg.norm(np.asarray(d["M"])))),
            transform=ax.transAxes, ha="left", va="top", fontsize=8.6,
            linespacing=1.2, color="0.12",
            bbox=dict(boxstyle="round,pad=0.20", fc="white",
                      ec="0.80", alpha=0.90), zorder=10)
    fig.subplots_adjust(bottom=0.20, top=0.965, left=0.10, right=0.975)
    key = [Line2D([], [], linestyle="none", marker="s", markersize=10,
                  markerfacecolor="0.55", markeredgecolor="none",
                  label=r"colour map: $S_z$"),
           Line2D([], [], linestyle="none", marker="$\\rightarrow$",
                  color="black", markersize=13,
                  label=r"black arrow: $(S_x,S_y)$")]
    fig.legend(handles=key, loc="lower center", ncol=2, fontsize=9.4,
               frameon=False, bbox_to_anchor=(0.5, 0.075))
    cax = fig.add_axes([0.30, 0.025, 0.40, 0.012])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CMAP),
                      cax=cax, orientation="horizontal")
    cb.set_label(r"$S_z$ ($\mu_B$)", fontsize=9.4)
    cb.ax.tick_params(labelsize=8)
    out = FIG / ("fig_FM_slice_T%d.png" % T)
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) < 2:
        raise SystemExit("usage: python plot_fm_slice.py <T_K>  (e.g. 300)")
    main(int(sys.argv[1]))
