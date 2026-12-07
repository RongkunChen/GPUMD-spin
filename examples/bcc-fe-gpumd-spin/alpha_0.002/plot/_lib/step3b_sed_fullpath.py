"""FIX #2 -- shorter Hann window + SED over the FULL high-symmetry path.

Changes vs the first delivery
-----------------------------
* The simulation cell is built from a 2x2x2 = 16-atom supercell of the
  2-atom conventional bcc cell, then replicated 5x5x5 -> 2000 atoms,
  box side 10a.  (Adopting the user's suggestion.)
* One run dumps `velocity`, one dumps `spin`; SED is computed in Python so
  that ANY wavevector can be projected -- not only the single-direction
  q grid that GPUMD's `compute_sed` supports.
* The q grid is the SAME Gamma-H-N-Gamma-P-H path as the 0 K dispersions
  (501 points, downsampled to 101), so SED and dispersion can be compared
  directly on one axis.
* Hann window shortened from 1000 to WINDOW_LEN=512 samples
  (1.024 ps at 2 fs sampling); zero-padding to NFFT=1024 only smooths the
  display, it does not change the true resolution df = 0.977 THz.

Outputs:
    sed_fullpath_<order>_<velocity|spin>.npz   real-trajectory SED
    sed_harmonic_<phonon|magnon>_<order>.npz   harmonic reference spectrum
    sed_fullpath_summary.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

import common as C
import step2_magnon as M

NREP = 5                  # 16 x 5^3 = 2000 atoms, box side 10a
WINDOW_LEN = 512          # shorter Hann window (was 1000)
NFFT = 1024               # zero padding for a smooth display
DT_SAMPLE_FS = 2.0
NQ = 101                  # full path, every 5th of the 501 q points
SEEDS = (20261121, 20261122)
T_KICK = 10.0
SPIN_KICK = 0.02
TWOPI = 2.0 * np.pi


# ---------------------------------------------------------------------------
# 2x2x2 = 16-atom building block, then 5x5x5 replication
# ---------------------------------------------------------------------------
def supercell_222(a, order, seed, channel):
    spins = C.spins_for(order, 2)         # (2,3): nu=0 / nu=1
    block = []
    for K in range(2):
        for J in range(2):
            for I in range(2):
                for nu in (0, 1):
                    pos = a * (np.array([I, J, K], float) + 0.5 * nu)
                    block.append(("Fe", pos, spins[nu].copy()))
    L = np.diag([2.0 * a * NREP] * 3)
    atoms, P = [], []
    for k in range(NREP):
        for j in range(NREP):
            for i in range(NREP):
                shift = 2.0 * a * np.array([i, j, k], float)
                for sym, p, sp in block:
                    P.append(p + shift)
                    atoms.append((sym, p + shift, sp.copy()))
    P = np.array(P)
    rng = np.random.default_rng(seed)
    if channel == "velocity":
        sig = np.sqrt(8.617333262e-5 * T_KICK / (C.FE_MASS * 103.6427))
        v = rng.normal(scale=sig, size=(len(P), 3))
        v -= v.mean(axis=0)
        sp = np.array([a_[2] for a_ in atoms])
    else:
        v = np.zeros((len(P), 3))
        sp = np.array([a_[2].copy() for a_ in atoms])
        mag = np.linalg.norm(sp, axis=1)
        if mag.max() > 0:
            sp[:, :2] += rng.normal(0.0, SPIN_KICK, size=(len(P), 2))
            sp *= (mag / np.linalg.norm(sp, axis=1))[:, None]
    out = [("Fe", P[i], sp[i], v[i]) for i in range(len(P))]
    return L, P, out


# ---------------------------------------------------------------------------
# trajectory runs
# ---------------------------------------------------------------------------
def run_traj(order, a, channel, seed):
    d = C.RUNS / "sed_fullpath" / order / ("%s_seed%d" % (channel, seed))
    L, P, atoms = supercell_222(a, order, seed, channel)
    C.prepare(d, L, atoms)
    if channel == "velocity":
        lines = ["potential nep.txt", "time_step 1 100", "ensemble nve",
                 "dump_xyz 2 traj.xyz velocity",
                 "seed %d" % seed,
                 "run %d" % (WINDOW_LEN * 2)]
    else:
        lines = ["potential nep.txt", "time_step 0.1 100", "ensemble nve"]
        if order != "NM":
            lines.append("spin_llg gamma=%g alpha=0 T=0 seed=%d scheme=midpoint" %
                         (C.GAMMA, seed))
        lines += ["dump_xyz 20 traj.xyz spin", "seed %d" % seed,
                  "run %d" % (WINDOW_LEN * 20)]
    run_in = "\n".join(lines) + "\n"
    p = d / "traj.xyz"
    cached = ((d / "run.in").exists() and
              (d / "run.in").read_text(encoding="utf-8") == run_in and
              p.exists() and p.stat().st_size > 10000 and
              (d / "stdout.txt").exists())
    if cached:
        txt = (d / "stdout.txt").read_text(encoding="utf-8", errors="replace")
        rc = 0
    else:
        rc, txt = C.run_gpumd(d, run_in, timeout=3600,
                              clean=("traj.xyz", "stdout.txt", "thermo.out"))
    guard = "GUARD" in txt.upper() or "Run stopped safely" in txt
    if rc != 0 or not p.exists():
        return None
    fr = C.parse_extxyz(p)
    # GPUMD writes the column name "vel" for the `velocity` dump property,
    # while the spin dump is literally called "spin".
    key = "vel" if channel == "velocity" else "spin"
    frames = [f["data"][key] for f in fr if key in f["data"]]
    if len(frames) < WINDOW_LEN // 2:
        return None
    sig = np.array(frames[:WINDOW_LEN])
    return dict(signal=sig, rc=rc, guard=guard, n_frames=len(sig),
                path=str(d))


# ---------------------------------------------------------------------------
# SED estimator for an arbitrary q set (same phase convention as compute_sed)
# ---------------------------------------------------------------------------
def sed_fullpath(signal, pos, q_frac, a, mass_weight):
    T, N, _ = signal.shape
    q_cart = TWOPI * q_frac / a                       # 1/A, cubic cell
    phase = np.exp(1j * (q_cart @ pos.T))             # (nq,N)
    wn = np.hanning(T)
    wn /= wn.mean()
    mw = np.sqrt(C.FE_MASS) if mass_weight else 1.0
    V = np.empty((len(q_frac), T, 3), complex)
    for c in range(3):
        V[:, :, c] = (signal[:, :, c] * mw @ phase.T).T
    F = np.fft.fft(V * wn[None, :, None], n=NFFT, axis=1)
    Phi = np.sum(np.abs(F) ** 2, axis=2).T            # (NFFT,nq)
    f = np.fft.fftfreq(NFFT, d=DT_SAMPLE_FS / 1000.0)
    half = NFFT // 2
    return f[:half], Phi[:half]


def harmonic_reference(f_branches, f_grid, width):
    """Ideal harmonic SED: a Lorentzian at every 0 K eigenfrequency."""
    S = np.zeros((len(f_grid), len(f_branches)))
    for iq, row in enumerate(f_branches):
        for fj in row:
            if fj > 0 and np.isfinite(fj):
                S[:, iq] += width ** 2 / ((f_grid - fj) ** 2 + width ** 2)
    return S


def main():
    eq = json.loads((C.RESULTS / "equilibrium.json").read_text(encoding="utf-8"))
    qs501 = C.q_path()
    sel = np.linspace(0, len(qs501) - 1, NQ).astype(int)
    qs = qs501[sel]
    x501, ticks = C.path_axis(2.8254)      # shape only; rescaled below
    summary = {}

    for order in C.ORDERS:
        a = eq[order]["a_eq"]
        x, ticks = C.path_axis(a)
        xq = x[sel]
        rec = dict(a_A=a, nq=NQ, window_len=WINDOW_LEN,
                   dt_sample_fs=DT_SAMPLE_FS,
                   df_THz=1000.0 / (WINDOW_LEN * DT_SAMPLE_FS),
                   q_frac=qs.tolist(), qpath=xq.tolist(),
                   ticks=ticks.tolist(), labels=HSP_LABELS_JSON())

        # ---- real trajectory SED -----------------------------------------
        for channel in ("velocity", "spin"):
            sigs, used, guards = [], [], []
            for seed in SEEDS:
                t0 = time.time()
                r = run_traj(order, a, channel, seed)
                if r is None:
                    print("  %-3s %-8s seed=%d  NO DATA" %
                          (order, channel, seed), flush=True)
                    continue
                sigs.append(r["signal"])
                used.append(seed)
                guards.append(r["guard"])
                print("  %-3s %-8s seed=%d  frames=%d guard=%s  %.1f s" %
                      (order, channel, seed, r["n_frames"], r["guard"],
                       time.time() - t0), flush=True)
            if sigs:
                _, P, _ = supercell_222(a, order, SEEDS[0], channel)
                S = None
                for s in sigs:
                    f, Phi = sed_fullpath(s, P, qs, a, channel == "velocity")
                    S = Phi if S is None else S + Phi
                S /= len(sigs)
                kind = "phonon" if channel == "velocity" else "magnon"
                np.savez(C.RESULTS / ("sed_fullpath_%s_%s.npz" % (order, channel)),
                         f_THz=f, Phi=S, qpath=xq, q_frac=qs,
                         ticks=ticks, n_seeds=len(sigs))
                rec["sed_" + channel] = dict(n_seeds=len(sigs), guard=guards,
                                             df_THz=1000.0 / (WINDOW_LEN * DT_SAMPLE_FS))
            else:
                rec["sed_" + channel] = dict(n_seeds=0)
        summary[order] = rec

        # ---- harmonic reference on the SAME path --------------------------
        fmax, nf = 140.0, 700
        fg = np.linspace(0.5, fmax, nf)
        width = 1000.0 / (WINDOW_LEN * DT_SAMPLE_FS)   # 1 bin
        Dch = np.load(C.RESULTS / ("Dq_full_%s.npy" % order))[sel]
        fph = np.array([np.sort(np.sqrt(np.abs(np.linalg.eigvalsh(D)) *
                                       C.NATURAL_TO_THZ) *
                                np.sign(np.linalg.eigvalsh(D)) / (2 * np.pi))
                        for D in Dch])
        Sph = harmonic_reference(fph, fg, width)
        np.savez(C.RESULTS / ("sed_harmonic_phonon_%s.npz" % order),
                 f_THz=fg, Phi=Sph, qpath=xq, q_frac=qs, ticks=ticks,
                 f_branches=fph)

        z = np.load(C.RESULTS / ("Kspin_%s.npz" % order))
        w, _, _ = M.frequencies(z["K"], z["B0"], z["s"], qs, z["ncell"])
        fmg = w * C.RADFS_TO_THZ
        Smg = harmonic_reference(fmg, fg, width)
        np.savez(C.RESULTS / ("sed_harmonic_magnon_%s.npz" % order),
                 f_THz=fg, Phi=Smg, qpath=xq, q_frac=qs, ticks=ticks,
                 f_branches=fmg)
        print("  %-3s harmonic reference: phonon H %s THz, magnon H %s THz" %
              (order, np.round(np.sort(fph[20]), 2),
               np.round(np.sort(fmg[20]), 2)), flush=True)

    C.save_json(C.RESULTS / "sed_fullpath_summary.json", summary)
    print("step3b done")


def HSP_LABELS_JSON():
    return ["G", "H", "N", "G", "P", "H"]


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
