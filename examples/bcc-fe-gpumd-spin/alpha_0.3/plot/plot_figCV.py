#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""figCV: C_V(T) from the unified 5 ps scan -- SINGLE figure, MD curves only.

This is the plotting script for figures/figCV.png.  It plots ONLY the computed
MD curves with +/-1 sigma error bands; it does NOT read or overlay any
experimental data (Minkiewicz/Desai CSVs are intentionally absent).

Run order (from this plot/ directory):
  1. python pack_cv.py          # builds data/cv_5ps.csv from ../runs/...
  2. python plot_figCV.py       # writes figures/figCV.png

Style: Times New Roman, dpi 300, no title/grid, bold labels/ticks,
colour-per-supercell, dashed+circle = only spin, solid+square = spin-lattice,
no legend frame, Exp. T_C = 1043 K dash-dot, 3R dashed.
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple

HERE = Path(__file__).resolve().parent
plt.rcParams.update({
    "font.family": "Times New Roman", "mathtext.fontset": "stix",
    "axes.unicode_minus": False, "font.size": 12, "axes.linewidth": 1.2,
    "figure.dpi": 150, "savefig.dpi": 300,
})
CLR = {"5x5x5": "#1f77b4", "10x10x10": "#d62728", "12x12x12": "#2ca02c"}
NATOMS = {"5x5x5": 250, "10x10x10": 2000, "12x12x12": 3456}
T_C = 1043.0
R_JMOLK = 8.314462618


def series(rows, proto, size):
    r = [x for x in rows if x["size"] == size and x["protocol"] == proto
         and x["ok"] == "True" and 0 < float(x["T_K"]) < 1600]
    return ([float(x["T_K"]) for x in r],
            [float(x["cv_J_per_molK"]) for x in r],
            [float(x["cv_stderr"]) for x in r])


def main():
    with open(HERE / "data" / "cv_5ps.csv", encoding="utf-8") as fh:
        cv = list(csv.DictReader(fh))
    fig, ax = plt.subplots(figsize=(9.4, 6.6))
    for size in CLR:
        for proto, ls, mk in [("only_spin", "--", "o"),
                              ("spin_lattice", "-", "s")]:
            t, c, s = series(cv, proto, size)
            if not t:
                continue
            ax.fill_between(t, [a - b for a, b in zip(c, s)],
                            [a + b for a, b in zip(c, s)],
                            color=CLR[size], alpha=0.17, lw=0, zorder=1)
            ax.plot(t, c, color=CLR[size], lw=3.0, ls=ls, zorder=3,
                    marker=mk, ms=8.5 if mk == "o" else 9.0,
                    mfc=CLR[size] if mk == "o" else "none",
                    mec=CLR[size], mew=2.1)
    ax.axhline(3 * R_JMOLK, color="0.55", ls="--", lw=1.5, zorder=2)
    ax.axvline(T_C, color="0.25", ls="-.", lw=2.0, zorder=2)
    ax.set_xlim(0, 1650); ax.set_ylim(0, 90)
    ax.set_xticks([0, 200, 400, 600, 800, 1000, 1200, 1400, 1600])
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.tick_params(labelsize=12, width=1.2, length=5)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight("bold"); lab.set_fontsize(12)
    ax.set_xlabel("Temperature, T (K)", fontsize=14, fontweight="bold")
    ax.set_ylabel(r"$C_V$ (J/(mol$\cdot$K))", fontsize=14, fontweight="bold")
    ax.grid(False)

    def sh(c):
        return (Line2D([], [], linestyle="none", marker="o", markersize=11,
                       markerfacecolor=c, markeredgecolor=c),
                Line2D([], [], linestyle="none", marker="s", markersize=11,
                       markerfacecolor="none", markeredgecolor=c,
                       markeredgewidth=2.0))
    hs = [sh(CLR[s]) for s in CLR]
    hp = [Line2D([], [], color="0.20", lw=3.0, ls="--", marker="o",
                 markersize=9, markerfacecolor="0.20", markeredgecolor="0.20"),
          Line2D([], [], color="0.20", lw=3.0, ls="-", marker="s",
                 markersize=9, markerfacecolor="none", markeredgecolor="0.20",
                 markeredgewidth=2.0),
          Line2D([], [], color="0.25", lw=2.0, ls="-."),
          Line2D([], [], color="0.55", lw=1.5, ls="--")]
    handles = [hs[0], hp[0], hp[3], hs[1], hp[1], hs[2], hp[2]]
    labels = [str(NATOMS["5x5x5"]), "only spin", "$3R$",
              str(NATOMS["10x10x10"]), "spin-lattice",
              str(NATOMS["12x12x12"]), r"Exp. $T_{\rm C}$ = 1043 K"]
    leg = ax.legend(handles, labels, ncol=3, loc="upper left",
                    bbox_to_anchor=(0.012, 0.985), frameon=False,
                    fontsize=10, handlelength=2.0, columnspacing=1.2,
                    labelspacing=0.45, borderpad=0.30,
                    handler_map={tuple: HandlerTuple(ndivide=None, pad=0.30)})
    for t in leg.get_texts():
        t.set_fontweight("bold")
    fig.subplots_adjust(left=0.105, right=0.985, top=0.965, bottom=0.115)
    out = HERE / "figures" / "figCV.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
