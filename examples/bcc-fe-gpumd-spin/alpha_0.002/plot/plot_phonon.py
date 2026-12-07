#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Finite-temperature phonon dispersion -- SINGLE figure, NO experimental data.

Plots the computed FM phonon dispersions at 0/300/900/1200 K (a = 2.8665 A).
Experimental points are intentionally NOT read or overlaid: no digitize script
and no experimental CSV dependency.

Input (built by pack_phonon.py):
  data/dispersions.npz   keys: kpath, ticks, FM_0K, FM_T300, FM_T900, FM_T1200
Style: English, Times New Roman, 300 dpi, no title/grid, bold labels/ticks,
no legend frame.  50 K is computed but not plotted (per the original figure).
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA, FIG = HERE / "data", HERE / "figures"
FIG.mkdir(parents=True, exist_ok=True)
HSP = [r"$\Gamma$", "H", "N", r"$\Gamma$", "P", "H"]
COL = {0: "#202020", 300: "#2a9d5b", 900: "#e08a17", 1200: "#c0342b"}
TEMPS = (0, 300, 900, 1200)
FS_LABEL, FS_TICK, DPI = 13.5, 12, 300
plt.rcParams.update({
    "font.family": "Times New Roman", "mathtext.fontset": "stix",
    "axes.unicode_minus": False, "font.size": 12,
    "axes.linewidth": 1.2, "figure.dpi": 150, "savefig.dpi": DPI,
})


def style_axes(ax, ticks):
    ax.set_xticks(ticks)
    ax.set_xticklabels(HSP, fontsize=FS_TICK)
    ax.set_ylim(-3.0, 12.5)
    ax.set_yticks([0, 2, 4, 6, 8, 10, 12])
    ax.tick_params(labelsize=FS_TICK, width=1.2, length=5)
    for l in ax.get_xticklabels() + ax.get_yticklabels():
        l.set_fontweight("bold"); l.set_fontsize(FS_TICK)
    ax.set_xlabel("Wave vector", fontsize=FS_LABEL, fontweight="bold")
    ax.set_ylabel("Frequency, f (THz)", fontsize=FS_LABEL, fontweight="bold")


def main():
    z = np.load(DATA / "dispersions.npz")
    xp, ticks = z["kpath"], z["ticks"]
    fig, ax = plt.subplots(figsize=(9.2, 6.2))
    for T in TEMPS:
        F = np.sort(z["FM_0K" if T == 0 else "FM_T%d" % T], axis=1)
        ls, lw = ("--" if T == 0 else "-"), (2.2 if T == 0 else 1.8)
        for b in range(F.shape[1]):
            ax.plot(xp, F[:, b], color=COL[T], ls=ls, lw=lw,
                    alpha=0.95 if T == 0 else 0.9,
                    label="%d K" % T if b == 0 else None,
                    zorder=3 if T == 0 else 2)
    ax.axhline(0, color="0.5", lw=0.8, ls=":", zorder=1)
    style_axes(ax, ticks)
    ax.set_xlim(xp[0], xp[-1])
    ax.legend(fontsize=10.2, frameon=False, loc="lower right", ncol=2)
    fig.subplots_adjust(left=0.105, right=0.985, top=0.975, bottom=0.125)
    out = FIG / "fig1_phonon_T.png"
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
