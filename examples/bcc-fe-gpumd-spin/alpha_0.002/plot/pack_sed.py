#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build data/SED_T<T>.npz + dispersion npz for plot_magnon_sed.py.

DATA-PACKING script for the magnon SED figure.  It runs the SED / dispersion
analysis on the trajectories produced by the archived magnon run.in files, and
writes the NPZ files that plot_magnon_sed.py reads.

Flow:
  1. Run GPUMD in ../runs/spin_lattice/10x10x10/magnon/alpha0002_T<T>/ so each
     produces traj.xyz (dump_xyz with spin).  Copy/rename each traj.xyz to
     ./runs/T<T>/traj.xyz, or edit TRAJ_ROOT below to point at your outputs.
  2. python pack_sed.py
  3. python plot_magnon_sed.py <T>

Uses the shared algorithms in _lib/ (common, step2_spectra, step3b_sed_fullpath,
step11_magnon_fix, step2_magnon).  The 0 K LSWT reference is read from
../../set_up/results/Kspin_FM.npz via GPUMD_RESULTS.

NO experimental data are read or produced by this script.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIB = HERE / "_lib"
SETUP_RESULTS = HERE.parent.parent / "set_up" / "results"
os.environ["GPUMD_RESULTS"] = str(SETUP_RESULTS)
sys.path.insert(0, str(LIB))

import numpy as np                                   # noqa: E402
import common as C                                   # noqa: E402
import step2_spectra as S2                           # noqa: E402
import step3b_sed_fullpath as S3                     # noqa: E402
import step11_magnon_fix as S11                      # noqa: E402

DATA = HERE / "data"
TRAJ_ROOT = HERE / "runs"        # expects runs/T300/traj.xyz, T900, T1200
DATA.mkdir(parents=True, exist_ok=True)
TEMPS = (300, 900, 1200)
A_LAT = S2.A_LAT
KB = 8.617333262e-5
CONV = 103.6427
K_H = 20


def lswt():
    """Recompute 0 K single-branch LSWT magnon dispersion."""
    kp = np.load(SETUP_RESULTS / "Kspin_FM.npz")
    qs = C.q_path()
    f0, off, kmin, real = S11.unfolded_branch(
        kp["K"], kp["B0"], kp["s"], qs, int(kp["ncell"]))
    x, ticks = C.path_axis(A_LAT)
    np.savez(DATA / "dispersion_0K_LSWT.npz", qpath=x, qfrac=qs,
             ticks=ticks, f_THz=f0, max_sector_offdiag=float(off.max()))
    return f0, x, ticks


def analyse_T(T, f0_101):
    fr = C.parse_extxyz(TRAJ_ROOT / ("T%d" % T) / "traj.xyz")
    spin = np.array([f["data"]["spin"] for f in fr], float)[-1024:]
    vel = np.array([f["data"]["vel"] for f in fr], float)[-1024:]
    assert len(spin) == 1024, (T, len(spin))
    sig = spin.copy()
    sig -= sig.mean(axis=0, keepdims=True)
    f, Phi = S3.sed_fullpath(sig, S2.P, S2.Q101, A_LAT, False)
    pk, raw, cen = S2.sed_diagnostics(f, Phi)
    J, f_fit, r2, nq = S2.fit_from_peaks(pk, f0_101)
    np.savez(DATA / ("SED_T%d.npz" % T), f_THz=f, Phi=Phi,
             qpath=S2.X101, qfrac=S2.Q101, ticks=S2.TICKS, T_K=T,
             sed_peak_THz=pk, f_fit_THz=f_fit[S2.SEL101],
             f_LSWT_THz=f0_101, window=1024, nfft=2048)
    np.savez(DATA / ("dispersion_T%d.npz" % T), qpath=S2.X501,
             qfrac=S2.Q501, ticks=S2.TICKS, f_THz=f_fit,
             f_sed_peak_THz=pk, J_shells=J, T_K=T)
    print("T=%d: peak(H)=%.2f THz  fit(H)=%.2f THz  R2=%.3f" %
          (T, pk[K_H], f_fit[100], r2), flush=True)


def main():
    f0, x, ticks = lswt()
    f0_101 = f0[S2.SEL101]
    for T in TEMPS:
        analyse_T(T, f0_101)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


if __name__ == "__main__":
    main()
