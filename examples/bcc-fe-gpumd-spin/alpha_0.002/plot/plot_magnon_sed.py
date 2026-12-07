#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Single-temperature magnon SED heat map -- SINGLE figure, NO experimental data.

Plots ONE log10 SED heat map Phi(q,f) with the 0 K LSWT curve and the finite-T
fit curve overlaid.  This is the single-panel version (the original 2x2
combined `fig5_magnon_SED_2x2.png` is intentionally NOT reproduced here).

This script does NOT read any experimental CSV and does NOT overlay experimental
points: no digitize_exp.py / beautify_fig5.py dependency.

Usage:  python plot_magnon_sed.py 300        # -> figures/magnon_SED_T300.png
        python plot_magnon_sed.py 900
        python plot_magnon_sed.py 1200

Input (built by pack_sed.py):
  data/SED_T<T>.npz   keys: qpath, f_THz, Phi, f_fit_THz, f_LSWT_THz, ticks
Style: English, Times New Roman, 300 dpi, no title, no grid.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
DATA, FIG = HERE / "data", HERE / "figures"
FIG.mkdir(parents=True, exist_ok=True)
HSP = [r"$\Gamma$", "H", "N", r"$\Gamma$", "P", "H"]
FMAX, DPI = 140.0, 300
RED, LW_REF, LW_FIT = "#d62728", 3.2, 2.6
plt.rcParams.update({
    "font.family": "Times New Roman", "mathtext.fontset": "stix",
    "axes.unicode_minus": False, "font.size": 11,
    "axes.linewidth": 0.9, "figure.dpi": 150, "savefig.dpi": DPI,
})


def smooth_display(S):
    """Mild 3-point q smoothing for display only (raw NPZ untouched)."""
    out = S.copy()
    if S.shape[1] > 3:
        out[:, 1:-1] = 0.25*S[:, :-2] + 0.5*S[:, 1:-1] + 0.25*S[:, 2:]
    return out


def hsp(ax, ticks, xlabel=True):
    ax.set_xticks(ticks)
    ax.set_xticklabels(HSP, fontsize=11)
    for t in ticks:
        ax.axvline(t, color="0.80", lw=0.7, ls=":", zorder=1)
    ax.set_xlim(0, ticks[-1])
    if xlabel:
        ax.set_xlabel("Wave vector", fontsize=11.5)


def main(T):
    z = np.load(DATA / ("SED_T%d.npz" % T))
    f, Phi = z["f_THz"], z["Phi"]
    m = (f >= 0.5) & (f <= FMAX)
    xq = z["qpath"]
    logI = np.log10(np.clip(smooth_display(Phi[m]), 1e-30, None))
    f_fit, f0, ticks = z["f_fit_THz"], z["f_LSWT_THz"], z["ticks"]

    # shared colour scale from all available SED files (or this one only)
    vmin, vmax = -3.0, 0.0
    vals = []
    for p in DATA.glob("SED_T*.npz"):
        zz = np.load(p)
        mm = (zz["f_THz"] >= 0.5) & (zz["f_THz"] <= FMAX)
        vals.append(np.log10(np.clip(smooth_display(zz["Phi"][mm]),
                                     1e-30, None)).ravel())
    if vals:
        v = np.concatenate(vals)
        vmin, vmax = float(np.floor(np.percentile(v, 1))), \
                     float(np.ceil(np.percentile(v, 99.8)))

    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    ax.pcolormesh(xq, f[m], logI, norm=Normalize(vmin, vmax),
                  cmap="inferno", shading="auto", rasterized=True)
    ax.plot(xq, f0, color=RED, lw=LW_REF, ls="-", zorder=8,
            solid_capstyle="round")
    fl, = ax.plot(xq, f_fit, color="white", lw=LW_FIT,
                  ls=(0, (6, 3)), zorder=9, dash_capstyle="round")
    fl.set_path_effects([pe.Stroke(linewidth=4.2, foreground="0.12"),
                         pe.Normal()])
    hsp(ax, ticks)
    ax.set_ylim(0.5, FMAX)
    ax.set_ylabel("Frequency, f (THz)", fontsize=11.5)
    fig.text(0.012, 0.955, "T = %d K" % T, fontsize=12,
             fontweight="bold", ha="left", va="top")
    hf = Line2D([], [], color="white", lw=LW_FIT, ls=(0, (3, 2)),
                label="Fit at %d K" % T)
    hf.set_path_effects([pe.Stroke(linewidth=3.6, foreground="0.12"),
                         pe.Normal()])
    leg = ax.legend(handles=[Line2D([], [], color=RED, lw=LW_REF,
                                    label="0 K LSWT"), hf],
                    fontsize=9.8, framealpha=0.96, facecolor="0.16",
                    loc="upper right")
    for t in leg.get_texts():
        t.set_color("white")
    cb = fig.colorbar(ax.collections[0], ax=ax, pad=0.020, fraction=0.032)
    cb.set_ticks(np.arange(vmin, vmax+0.5, 1.0))
    cb.set_label(r"$\log_{10} I(\mathbf{q},\omega)$", fontsize=12, labelpad=6)
    cb.ax.tick_params(labelsize=9)
    fig.subplots_adjust(left=0.10, right=0.875, top=0.90, bottom=0.13)
    out = FIG / ("magnon_SED_T%d.png" % T)
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) < 2:
        raise SystemExit("usage: python plot_magnon_sed.py <T_K> (300/900/1200)")
    main(int(sys.argv[1]))
