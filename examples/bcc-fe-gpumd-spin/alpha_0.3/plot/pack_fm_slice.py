#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build data/components_balanced_T<T>.npz for plot_fm_slice.py.

For each temperature (0/50/300/600/900/1200 K) this reads the equilibrated
spin configuration dumped by GPUMD at the end of the corresponding
10x10x10 spin-lattice run and decomposes it into the components used by the
slice plot: Sz, Sx, Sy (lab frame) plus S_par/S_t1/S_t2 (field frame), M, u.

Input : ../runs/spin_lattice/10x10x10/T<T>/last.xyz   (produced by GPUMD)
        data/config_FM.npz                              (geometry, shipped)
Output: data/components_balanced_T<T>.npz

NOTE ON FRAME CHOICE: the published balanced figure selects an equilibrated
frame whose |M| matches the 5 ps plateau.  Here we use the dumped
configuration directly; if you have the equilibration analysis you may
substitute the representative frame.  The 0 K entry is the ideal FM state.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs" / "spin_lattice" / "10x10x10"
DATA = HERE / "data"
DATA.mkdir(parents=True, exist_ok=True)
TEMPS = (0, 50, 300, 600, 900, 1200)


def read_last_spin(path):
    """Read the spin column of a single-frame extended-XYZ (spin:R:3)."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    n = int(lines[0].strip())
    hdr = lines[1]
    assert "spin:R:3" in hdr, "last.xyz has no spin column"
    toks = hdr.split("Properties=")[1]
    # site order: species:S:1 pos:R:3 spin:R:3 -> 1 + 3 + 3 = 7 numbers/line
    spins = np.empty((n, 3), float)
    for i, ln in enumerate(lines[2:2+n]):
        p = ln.split()
        spins[i] = [float(p[4]), float(p[5]), float(p[6])]
    return spins


def decompose(S):
    Sz, Sx, Sy = S[:, 2].copy(), S[:, 0].copy(), S[:, 1].copy()
    M = S.mean(axis=0)
    m = float(np.linalg.norm(M))
    u = M/m if m > 0.3 else np.array([0.0, 0.0, 1.0])
    e = np.array([1.0, 0.0, 0.0])
    if abs(e @ u) > 0.95:
        e = np.array([0.0, 1.0, 0.0])
    xh = e - (e @ u)*u
    xh /= np.linalg.norm(xh)
    yh = np.cross(u, xh)
    return dict(Sz=Sz, Sx=Sx, Sy=Sy, S_par=S@u, S_t1=S@xh, S_t2=S@yh,
                M=M, u=u, xhat=xh, yhat=yh)


def main():
    cfg = np.load(DATA / "config_FM.npz")
    S0 = np.asarray(cfg["spins"], float)
    for T in TEMPS:
        if T == 0:
            S = S0.copy()
            t_ps = 0.0
        else:
            p = RUNS / ("T%d" % T) / "last.xyz"
            if not p.is_file():
                print("skip T=%d: missing %s (run GPUMD first)" % (T, p),
                      flush=True)
                continue
            S = read_last_spin(p)
            t_ps = 5.0
        d = decompose(S)
        d.update(T_K=T, t_ps=t_ps)
        np.savez_compressed(DATA / ("components_balanced_T%d.npz" % T), **d)
        print("wrote components_balanced_T%d.npz  |M|=%.3f" %
              (T, np.linalg.norm(d["M"])), flush=True)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


if __name__ == "__main__":
    main()
