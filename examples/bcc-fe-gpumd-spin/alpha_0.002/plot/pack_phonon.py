#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build data/dispersions.npz for plot_phonon.py.

DATA-PACKING driver for the phonon-dispersion figure.  The real chain is the
three original analysis steps (kept verbatim in _lib/phonon_pack/):

  step1_0K.py   0 K finite-displacement forces -> 0K/FM/force_constants.npy
  step2_md.py   alpha=0.002 NVT+SLLG trajectories, dump forces -> FM_T*/frames.npz
  step3_fit.py  hiphive fit of 2nd/3rd IFCs -> dispersions.npz (kpath, FM_T*)

How to use (from this plot/ directory):
  1. Run GPUMD in ../runs/spin_lattice/10x10x10/phonon/0K/* and FM_T*/ so the
     force/trajectory outputs exist.
  2. Stage those outputs into the layout expected by _lib/phonon_pack/
     (see that directory's step scripts for the exact paths), or run the steps
     in their original project tree.
  3. python pack_phonon.py            # runs the three steps, copies the NPZ
  4. python plot_phonon.py            # writes figures/fig1_phonon_T.png

This driver only orchestrates and copies; all physics lives in _lib/phonon_pack.
NO experimental data are read or produced (the original step4_plots.py's
experimental match test is intentionally omitted).

Requires: numpy, scipy, ase, hiphive, phonopy, trainstation, and GPUMD.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACK = HERE / "_lib" / "phonon_pack"
DATA = HERE / "data"
DATA.mkdir(parents=True, exist_ok=True)
SETUP_RESULTS = HERE.parent.parent / "set_up" / "results"
os.environ["GPUMD_RESULTS"] = str(SETUP_RESULTS)
os.environ["GPUMD_RUNS"] = str(HERE.parent.parent)

STEPS = ["step1_0K.py", "step2_md.py", "step3_fit.py"]


def main():
    py = sys.executable
    for s in STEPS:
        print("=== running", s, "===", flush=True)
        rc = subprocess.run([py, s], cwd=str(PACK)).returncode
        if rc != 0:
            raise SystemExit("%s failed (rc=%d)" % (s, rc))
    src = PACK / "data" / "dispersions.npz"
    if not src.is_file():
        raise SystemExit("expected %s not found" % src)
    dst = DATA / "dispersions.npz"
    shutil.copyfile(src, dst)
    print("wrote", dst, flush=True)


if __name__ == "__main__":
    main()
