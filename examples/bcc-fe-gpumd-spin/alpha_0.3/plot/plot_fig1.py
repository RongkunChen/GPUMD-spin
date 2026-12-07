#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FIG1: unnormalised |M|(T) -- SINGLE figure, original-paper style.

Plots ALL 50 K-grid data points in the exact original-paper FIG1 style.
Ordinate = |M|0 = |sum_i S_i| / N (mu_B/atom, NOT normalised Mnorm); each point
is the mean of the LAST 50 frames of that run, +/-1 sigma over those frames.
No experimental data are read or overlaid.

Run order (from this plot/ directory):
  1. python pack_m_last50.py    # builds data/scan_5ps_last50.csv from ../runs/...
  2. python plot_fig1.py        # writes figures/FIG1.png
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


def main():
    with open(HERE / "data" / "scan_5ps_last50.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    fig, ax = plt.subplots(figsize=(9.4, 6.6))
    for size in CLR:
        for proto, ls, mk in [("spin_lattice", "-", "s"),
                              ("only_spin", "--", "o")]:
            r = [x for x in rows if x["size"] == size and x["protocol"] == proto
                 and x["ok"] == "True" and x["M_muB"]]
            t = [float(x["T"]) for x in r]
            m = [float(x["M_muB"]) for x in r]
            s = [float(x["M_muB_std"]) for x in r]
            ax.fill_between(t, [a-b for a, b in zip(m, s)],
                            [a+b for a, b in zip(m, s)],
                            color=CLR[size], alpha=0.17 if mk == "s" else 0.10,
                            lw=0, zorder=1)
            ax.plot(t, m, color=CLR[size], lw=3.0, ls=ls, zorder=3,
                    marker=mk, ms=9.0 if mk == "s" else 8.0,
                    mfc=CLR[size] if mk == "o" else "none",
                    mec=CLR[size], mew=2.1)
    ax.axvline(T_C, color="0.25", ls="-.", lw=2.0, zorder=2)
    ax.set_xlim(0, 1650); ax.set_ylim(0, 2.35)
    ax.set_xticks([0, 200, 400, 600, 800, 1000, 1200, 1400, 1600])
    ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
    ax.tick_params(labelsize=12, width=1.2, length=5)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight("bold"); lab.set_fontsize(12)
    ax.set_xlabel("Temperature, T (K)", fontsize=14, fontweight="bold")
    ax.set_ylabel(r"$|M|$ ($\mu_B$/atom)", fontsize=14, fontweight="bold")
    ax.grid(False)

    def sh(c):
        return (Line2D([], [], linestyle="none", marker="o", markersize=11,
                       markerfacecolor=c, markeredgecolor=c),
                Line2D([], [], linestyle="none", marker="s", markersize=11,
                       markerfacecolor="none", markeredgecolor=c,
                       markeredgewidth=2.0))
    hs = [sh(CLR[s]) for s in ("5x5x5", "10x10x10", "12x12x12")]
    ls_ = [str(NATOMS[s]) for s in ("5x5x5", "10x10x10", "12x12x12")]
    h2 = [Line2D([], [], color="0.20", lw=3.0, ls="--", marker="o",
                 markersize=9, markerfacecolor="0.20", markeredgecolor="0.20"),
          Line2D([], [], color="0.20", lw=3.0, ls="-", marker="s",
                 markersize=9, markerfacecolor="none", markeredgecolor="0.20",
                 markeredgewidth=2.0),
          Line2D([], [], color="0.25", lw=2.0, ls="-.")]
    h_all = [hs[0], h2[0], hs[1], h2[1], hs[2], h2[2]]
    l_all = [ls_[0], "only spin", ls_[1], "spin-lattice", ls_[2],
             r"Exp. $T_{\rm C}$ = 1043 K"]
    leg = ax.legend(h_all, l_all, ncol=3, loc="lower left",
                    bbox_to_anchor=(0.012, 0.015), frameon=False,
                    fontsize=11, handlelength=2.2, columnspacing=1.4,
                    labelspacing=0.55, borderpad=0.35,
                    handler_map={tuple: HandlerTuple(ndivide=None, pad=0.30)})
    for t in leg.get_texts():
        t.set_fontweight("bold")
    fig.subplots_adjust(left=0.105, right=0.985, top=0.965, bottom=0.115)
    out = HERE / "figures" / "FIG1.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
