#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build data/cv_5ps.csv and data/scan_5ps_last50.csv from the run outputs.

This is the DATA-PACKING script for FIG1 and figCV.  It reads the outputs that
GPUMD writes into ../runs/<size>_<proto>_T<K>/ (thermo.out, magnetization.out)
after you run the archived run.in files, then produces the two CSVs consumed by
plot_fig1.py and plot_figCV.py.

IMPORTANT: example3 ships only the run INPUTS (model.xyz/nep.txt/run.in).
You must first run GPUMD in each ../runs/... directory so that thermo.out and
magnetization.out exist; then run this script.

Magnetisation convention: magnetization.out column index 9 = |M|0 =
|sum_i S_i| / N (mu_B/atom, NOT the normalised Mnorm).  FIG1 uses the mean of
the LAST 50 frames of each run; figCV uses C_V = d<E>/dT on a 50 K grid.
"""
import csv
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs"
OUT = HERE / "data"
OUT.mkdir(parents=True, exist_ok=True)

NAT = {"5x5x5": 250, "10x10x10": 2000, "12x12x12": 3456}
TEMPS = list(range(0, 1601, 50))
PROTOS = ["spin_lattice", "only_spin"]
SIZES = ["5x5x5", "10x10x10", "12x12x12"]
F = 96485.33212                     # N_A * e  [J/(mol K)]


def read_thermo(path, protocol):
    """Return E_per_atom per frame; only-spin uses PE, spin-lattice KE+PE."""
    vals = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("#"):
            continue
        p = line.split()
        if len(p) < 3:
            continue
        try:
            pe = float(p[2])        # PE is always finite
        except ValueError:
            continue
        try:
            ke = float(p[1])
        except ValueError:
            ke = np.nan             # frozen-lattice writes "-nan(ind)"
        vals.append(pe if protocol == "only_spin"
                    else (ke + pe if np.isfinite(ke) else pe))
    return np.asarray(vals)


def read_mag(path):
    """Per-atom |M|0 per frame (magnetization.out 0-based column 9)."""
    vals = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("#"):
            continue
        p = line.split()
        if len(p) < 10:
            continue
        try:
            vals.append(float(p[9]))   # index 9 = |M|0; index 8 is Mz0 (signed)
        except ValueError:
            continue
    return np.asarray(vals)


def main():
    scan = []
    for proto in PROTOS:
        for size in SIZES:
            N = NAT[size]
            for T in TEMPS:
                d = RUNS / f"{size}_{proto}_T{T}"
                rec = dict(protocol=proto, size=size, T=T, n_atoms=N,
                           E_eV_per_atom="", E_stderr="",
                           M_muB="", M_muB_std="", ok=False)
                tp = d / "thermo.out"
                if tp.is_file():
                    E = read_thermo(tp, proto)
                    if len(E) >= 20:
                        E2 = E[len(E)//2:]               # equilibrated half
                        rec["E_eV_per_atom"] = float(E2.mean() / N)
                        nb = max(1, len(E2)//10)
                        bm = np.array([E2[i*10:(i+1)*10].mean()
                                       for i in range(nb)]) / N
                        rec["E_stderr"] = (float(bm.std(ddof=1)/np.sqrt(nb))
                                           if nb > 1 else float(E2.std(ddof=1)/N))
                        rec["ok"] = True
                mf = d / "magnetization.out"
                if mf.is_file():
                    mm = read_mag(mf)
                    if len(mm) >= 50:
                        last = mm[-50:]                  # last 50 frames
                        rec["M_muB"] = float(last.mean())
                        rec["M_muB_std"] = float(last.std(ddof=1))
                scan.append(rec)

    # scan_5ps_last50.csv (for plot_fig1.py)
    p1 = OUT / "scan_5ps_last50.csv"
    with open(p1, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(scan[0].keys()))
        w.writeheader(); w.writerows(scan)
    print(f"wrote {p1} ({len(scan)} rows)")

    # cv_5ps.csv by 50 K central difference (for plot_figCV.py)
    idx = {(r["protocol"], r["size"], int(r["T"])): r for r in scan}
    out = []
    for proto in PROTOS:
        for size in SIZES:
            E = [float(idx[(proto,size,T)]["E_eV_per_atom"])
                 if idx.get((proto,size,T)) and idx[(proto,size,T)]["E_eV_per_atom"] != ""
                 else np.nan for T in TEMPS]
            S = [float(idx[(proto,size,T)]["E_stderr"])
                 if idx.get((proto,size,T)) and idx[(proto,size,T)]["E_stderr"] != ""
                 else np.nan for T in TEMPS]
            h = 50.0
            for i, T in enumerate(TEMPS):
                cv = sig = np.nan
                if 0 < i < len(TEMPS)-1 and np.isfinite(E[i-1]) and np.isfinite(E[i+1]):
                    cv = F*(E[i+1]-E[i-1])/(2*h)
                    sig = F*np.hypot(S[i-1], S[i+1])/(2*h)
                out.append(dict(protocol=proto, size=size, T_K=T,
                                E_eV_per_atom=E[i], cv_J_per_molK=cv,
                                cv_stderr=sig, ok=bool(np.isfinite(cv))))
    p2 = OUT / "cv_5ps.csv"
    with open(p2, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader(); w.writerows(out)
    print(f"wrote {p2} ({sum(r['ok'] for r in out)} finite C_V)")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


if __name__ == "__main__":
    main()
