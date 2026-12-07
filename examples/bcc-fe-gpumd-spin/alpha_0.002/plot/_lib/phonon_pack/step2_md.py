"""NVT+SLLG trajectories at alpha=0.002, rebuilt at the EXPERIMENTAL
300 K lattice constant a = 2.8665 A.

Only the simulation CELL changes relative to ../step1_md.py.  Every
dynamical parameter (alpha, dt, tau_T in steps, number of steps, dump
interval, seeds, magnetic order) is identical, so the comparison isolates
the volume effect.  No data are reused, rescaled or filtered.

Outputs: md/FM_T<T>/{run.in, model.xyz, traj.xyz, thermo.out, stdout.txt,
         frames.npz}, data/md_summary.json
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
import common as C                       # noqa: E402
import ph.ph_common as P                 # noqa: E402

MD, DATA = OUT / "md", OUT / "data"
MD.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)

A_EXP = 2.8665
ALPHA = 0.002
DT_FS = 0.018
TAU_T_STEPS = 556     # 556 x 0.018 fs = 10.008 fs
N_STEPS = 66600       # 1.1988 ps
DUMP_EVERY = 111      # ~2 fs -> 600 frames
N_EQ_FRAMES = 200
TEMPS = (50, 300, 900, 1200)
SEEDS = {50: 20261601, 300: 20261602, 900: 20261603, 1200: 20261604}
KB = 8.617333262e-5


def initial_velocities(n, T, seed):
    rng = np.random.default_rng(seed)
    sig = np.sqrt(KB * T / (C.FE_MASS * 103.6427))
    v = rng.normal(scale=sig, size=(n, 3))
    v -= v.mean(axis=0)
    return v


def run_one(T):
    seed = SEEDS[T]
    out = MD / ("FM_T%d" % T)
    out.mkdir(parents=True, exist_ok=True)
    L, ideal, prim = P.supercell_geometry(A_EXP)
    n = len(ideal)
    vel = initial_velocities(n, T, seed)
    pos0 = P.wrap_positions(ideal, L)
    P.write_model(out, L, pos0, "FM", vel=vel)

    lines = [
        "potential nep.txt",
        "time_step %g 100" % DT_FS,
        "ensemble nvt_lan %g %g %d" % (T, T, TAU_T_STEPS),
        "spin_llg gamma=%g alpha=%g T=%g seed=%d scheme=geometric" %
        (C.GAMMA, ALPHA, T, seed),
        "dump_thermo 100",
        "dump_xyz %d traj.xyz velocity force potential unwrapped_position" %
        DUMP_EVERY,
        "seed %d" % seed,
        "run %d" % N_STEPS,
    ]
    rin = "\n".join(lines) + "\n"
    rc, txt = P.run_gpumd(out, rin, timeout=3600,
                          clean=("traj.xyz", "thermo.out", "stdout.txt"))
    p = out / "traj.xyz"
    if rc != 0 or not p.exists():
        raise RuntimeError("T=%d failed rc=%d:\n%s" % (T, rc, txt[-1500:]))

    fr = C.parse_extxyz(p)
    data = [f["data"] for f in fr
            if "forces" in f["data"] and "pos" in f["data"]]
    frames = data[-N_EQ_FRAMES:]
    if len(frames) < 50:
        raise RuntimeError("T=%d only %d usable frames" % (T, len(frames)))

    ref = pos0.copy()
    invL = np.linalg.inv(L)
    U, F, E = [], [], []
    for d in frames:
        u = np.asarray(d["pos"], float) - ref
        fr_ = u @ invL
        fr_ -= np.round(fr_)
        u = fr_ @ L
        u -= u.mean(axis=0, keepdims=True)
        U.append(u)
        F.append(np.asarray(d["forces"], float))
        if "energy_atom" in d:
            E.append(np.asarray(d["energy_atom"], float).sum())
    U, F = np.array(U), np.array(F)
    np.savez(out / "frames.npz", displacements=U, forces=F,
             ideal_positions=ideal, wrapped_reference=ref,
             cell=L, primitive=prim, potential_energy=np.array(E),
             order="FM", T_K=T, n_frames=len(U), seed=seed,
             a_A=A_EXP, alpha=ALPHA, dt_fs=DT_FS,
             tau_T_steps=TAU_T_STEPS)
    np.save(out / "ideal_positions.npy", ideal)

    xd = re.findall(r"discretisation x = .*?=\s*([\d.eE+-]+)", txt)
    thermo = np.loadtxt(out / "thermo.out", comments="#")
    tmeas = float(thermo[len(thermo) // 2:, 0].mean()) \
        if thermo.ndim == 2 and len(thermo) > 10 else None
    rec = dict(T_K=T, n_atoms=n, n_frames=len(U),
               n_total_frames=len(data), seed=seed,
               T_thermo_mean_K=tmeas,
               rms_disp_A=float(np.sqrt((U ** 2).sum(axis=2).mean())),
               max_force_eV_A=float(np.abs(F).max()),
               x_discretisation=float(xd[-1]) if xd else None,
               guard=("GUARD" in txt.upper() or
                      "Run stopped safely" in txt),
               alpha=ALPHA, dt_fs=DT_FS, tau_T_steps=TAU_T_STEPS,
               a_A=A_EXP)
    print("T=%4d  frames=%3d  |u|rms=%.3f A  T_thermo=%.1f K  x=%s  "
          "guard=%s" %
          (T, len(U), rec["rms_disp_A"], tmeas or 0,
           rec["x_discretisation"], rec["guard"]), flush=True)
    return rec


def main():
    out = dict(protocol=dict(
        description="NVT+SLLG at the EXPERIMENTAL 300 K lattice constant; "
                    "all dynamical parameters identical to ../step1_md.py",
        cell="1-atom bcc rhombohedral primitive x 8x8x8 = 512 atoms",
        magnetic_order="FM", a_A=A_EXP,
        alpha=ALPHA, dt_fs=DT_FS, tau_T_steps=TAU_T_STEPS,
        tau_T_fs=TAU_T_STEPS * DT_FS,
        n_steps=N_STEPS, dump_every=DUMP_EVERY,
        equilibrated_frames=N_EQ_FRAMES),
        runs=[])
    for T in TEMPS:
        t0 = time.time()
        r = run_one(T)
        r["elapsed_s"] = round(time.time() - t0, 1)
        out["runs"].append(r)
        (DATA / "md_summary.json").write_text(json.dumps(out, indent=1),
                                              encoding="utf-8")
    print("step2 done", flush=True)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
