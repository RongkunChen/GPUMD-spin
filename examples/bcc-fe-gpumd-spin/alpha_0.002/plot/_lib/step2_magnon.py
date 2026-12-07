"""Step 2 -- 0 K magnon dispersion of bcc Fe in NM / FM / AFM states.

r22 has no GPU-side `compute_magnon`, so the harmonic spin-wave matrix is
built explicitly from the same spin-NEP:

  1. `dump_xyz ... torque` single-point runs give B_i = -dE/dS_i [eV/muB].
  2. Fixed-length (rotation) displacements of the two basis spins in cell
     (0,0,0), central differences in the two transverse components, give
     the response Hessian K[(R,nu),alpha ; (0,mu),beta]  [eV/muB^2].
  3. Minimum-image Bloch transform + tangent-plane radial correction
     c = B_z/s (removes the Smag radial stiffness that a straight / rotated
     displacement mixes into dB_x/dS_x) + Hermitisation -> K(q).
  4. Linearised undamped LLG (gamma = 3.0385 muB/(eV fs)):
         u_dot = -gamma*s_nu*(K^yx u + K^yy v)
         v_dot = +gamma*s_nu*(K^xx u + K^xy v)
     eigenvalues +-i*omega -> 2 magnon branches for the 2-atom cell.

NM has NO local moments (s = 0): the classical LLG frequency collapses to
zero, so there are no magnons.  For NM we still report the spin stiffness
K(q) (exchange curvature), which is the quantity that would multiply gamma*s
if a moment were present.  That is NOT a magnon dispersion.
"""
import json
import shutil
import sys
from pathlib import Path
import time

import numpy as np

import common as C

NCELL = 10
H_VALUES = (0.020, 0.010)   # muB, rotation angle ~ h/|S| rad
TWOPI = 2.0 * np.pi


# ---------------------------------------------------------------------------
# single-point torque
# ---------------------------------------------------------------------------
def single_point(d, atoms, L):
    C.prepare(d, L, atoms)
    rc, txt = C.run_gpumd(d, "potential nep.txt\ntime_step 0.001 1\n"
                             "ensemble nve\ndump_xyz 1 torque.xyz torque\nrun 1\n",
                          timeout=900, clean=("torque.xyz", "stdout.txt", "thermo.out"))
    if rc != 0:
        raise RuntimeError("gpumd rc=%d in %s:\n%s" % (rc, d, txt[-2000:]))
    fr = C.parse_extxyz(d / "torque.xyz")
    if not fr or "torque" not in fr[0]["data"]:
        raise RuntimeError("no torque column in %s:\n%s" %
                           (d / "torque.xyz", txt[-1500:]))
    return fr[0]["data"]["torque"]


def rotated(atoms, target, beta, h, s_signed):
    """Rotate ONE spin by a transverse displacement of magnitude ~h, |S| fixed.

    s_signed is +|S| for a +z spin and -|S| for a -z spin (AFM sublattice).
    beta=0 rotates about y (Sx changes), beta=1 about x (Sy changes).
    """
    mod = [(a[0], a[1].copy(), a[2].copy()) +
           ((a[3].copy(),) if len(a) > 3 else ()) for a in atoms]
    sp = mod[target][2]
    s = np.linalg.norm(sp)
    ang = h / s
    if beta == 0:
        sp[0], sp[1], sp[2] = s_signed * np.sin(ang), 0.0, s_signed * np.cos(ang)
    else:
        sp[0], sp[1], sp[2] = 0.0, -s_signed * np.sin(ang), s_signed * np.cos(ang)
    return mod


def build_spin_hessian(order, a, h, d):
    L, P, S, idx = C.supercell(a, order, NCELL)
    atoms = [("Fe", P[i], S[i]) for i in range(len(P))]
    s_vec = C.signed_s(order)
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    B0 = single_point(d, atoms, L)
    print("   %-3s h=%.3f  B_z(basis) = %s eV/muB, max|B_perp| = %.2e" %
          (order, h, np.round(B0[:2, 2], 6), np.abs(B0[:, :2]).max()), flush=True)

    Kresp = np.zeros((2, 2, 2, NCELL ** 3, 2))  # mu,beta,alpha,R,nu
    for mu in (0, 1):
        target = mu   # cell (0,0,0) basis mu -> first two atoms
        s_signed = s_vec[mu]
        for beta in (0, 1):
            if s_signed == 0.0:
                # NM: no moment to rotate; a straight-line transverse
                # displacement still measures the exchange curvature
                # K = -dB/dS at S = 0 (this is NOT a magnon frequency).
                plus = [(a[0], a[1].copy(), a[2].copy()) for a in atoms]
                minus = [(a[0], a[1].copy(), a[2].copy()) for a in atoms]
                plus[target][2][beta] += h
                minus[target][2][beta] -= h
                dS = 2.0 * h
            else:
                plus = rotated(atoms, target, beta, +h, s_signed)
                minus = rotated(atoms, target, beta, -h, s_signed)
                dS = plus[target][2][beta] - minus[target][2][beta]
            Bp = single_point(d, plus, L)
            Bm = single_point(d, minus, L)
            dB = (Bp[:, :2] - Bm[:, :2]) / dS
            for p, (i, j, k, nu) in enumerate(idx):
                R = k * NCELL ** 2 + j * NCELL + i
                Kresp[mu, beta, :, R, nu] = -dB[p, :]
    print("   %-3s h=%.3f  Hessian built in %.1f s" %
          (order, h, time.time() - t0), flush=True)
    return Kresp, B0, L


# ---------------------------------------------------------------------------
# Bloch / LLG
# ---------------------------------------------------------------------------
def min_image_R(ncell):
    v = np.where(np.arange(ncell) > ncell // 2,
                 np.arange(ncell) - ncell, np.arange(ncell))
    return np.array([[i, j, k] for k in v for j in v for i in v], float)


def bloch(Kresp, B0, s_vec, q, ncell, radial=True, hermitise=True):
    """Return (Kq 4x4, A 4x4, Kperp_min) at one q."""
    Rs = min_image_R(ncell)
    phase = np.exp(-TWOPI * 1j * (Rs @ np.asarray(q, float)))
    Kq = np.zeros((4, 4), complex)
    for nu in (0, 1):
        for mu in (0, 1):
            for alpha in (0, 1):
                for beta in (0, 1):
                    Kq[nu * 2 + alpha, mu * 2 + beta] = \
                        Kresp[mu, beta, alpha, :, nu] @ phase
    c = np.zeros(2)
    for nu in (0, 1):
        if s_vec[nu] != 0:
            c[nu] = B0[nu, 2] / s_vec[nu]
    if radial:
        for nu in (0, 1):
            Kq[nu * 2, nu * 2] += c[nu]
            Kq[nu * 2 + 1, nu * 2 + 1] += c[nu]
    if hermitise:
        Kq = 0.5 * (Kq + Kq.conj().T)
    A = np.zeros((4, 4), complex)
    for nu in (0, 1):
        for mu in (0, 1):
            A[nu * 2 + 0, mu * 2 + 0] = -C.GAMMA * s_vec[nu] * Kq[nu * 2 + 1, mu * 2 + 0]
            A[nu * 2 + 0, mu * 2 + 1] = -C.GAMMA * s_vec[nu] * Kq[nu * 2 + 1, mu * 2 + 1]
            A[nu * 2 + 1, mu * 2 + 0] = +C.GAMMA * s_vec[nu] * Kq[nu * 2 + 0, mu * 2 + 0]
            A[nu * 2 + 1, mu * 2 + 1] = +C.GAMMA * s_vec[nu] * Kq[nu * 2 + 0, mu * 2 + 1]
    return Kq, A, float(np.linalg.eigvalsh(Kq).min().real), c


def stiffness_spectrum(Kresp, B0, s_vec, qs, ncell):
    """Eigenvalues of K_perp(q) [eV/muB^2] -- exchange curvature, no LLG."""
    out = []
    for q in qs:
        Kq, _, _, _ = bloch(Kresp, B0, s_vec, q, ncell)
        out.append(np.linalg.eigvalsh(Kq))
    return np.array(out)


def frequencies(Kresp, B0, s_vec, qs, ncell, radial=True):
    n = len(qs)
    w = np.zeros((n, 2))
    stab = np.zeros(n)
    kmin = np.zeros(n)
    for iq, q in enumerate(qs):
        Kq, A, km, _ = bloch(Kresp, B0, s_vec, q, ncell, radial=radial)
        e = np.linalg.eigvals(A)
        # A is 4x4 with eigenvalues in +- pairs: |Im lambda| sorted is
        # [w1,w1,w2,w2].  Taking [::2] gives BOTH branches (w1,w2); the
        # old [2:] silently dropped the Goldstone w1=0 branch.
        im = np.sort(np.abs(e.imag))
        w[iq] = im[::2][:2]
        stab[iq] = np.max(np.abs(e.real))
        kmin[iq] = km
    return w, stab, kmin


def main():
    eq = json.loads((C.RESULTS / "equilibrium.json").read_text(encoding="utf-8"))
    qs = C.q_path()
    summary = {}
    for order in C.ORDERS:
        a = eq[order]["a_eq"]
        s_vec = C.signed_s(order)
        rec = {}
        for h in H_VALUES:
            tag = ("h_%0.3f" % h).replace(".", "p")
            d = C.RUNS / "magnon" / order / tag
            K, B0, L = build_spin_hessian(order, a, h, d)
            np.savez(d / "hessian.npz", K=K, B0=B0, lattice=L,
                     h=h, ncell=NCELL, s=s_vec, a=a)
            w, stab, kmin = frequencies(K, B0, s_vec, qs, NCELL)
            f = w * C.RADFS_TO_THZ
            rec[tag] = f
            print("   %-3s h=%.3f  Gamma f = %s THz; range %.3f..%.3f THz; "
                  "max|Re lambda| = %.3e rad/fs" %
                  (order, h, np.round(f[0], 4), f.min(), f.max(), stab.max()),
                  flush=True)
        # radial-correction diagnostic on the smaller step
        d = C.RUNS / "magnon" / order / (("h_%0.3f" % H_VALUES[-1]).replace(".", "p"))
        z = np.load(d / "hessian.npz")
        K, B0 = z["K"], z["B0"]
        w_raw, _, _ = frequencies(K, B0, s_vec, qs[:1], NCELL, radial=False)
        rec["gamma_f_no_radial_correction_THz"] = \
            (w_raw[0] * C.RADFS_TO_THZ).tolist()

        w, stab, kmin = frequencies(K, B0, s_vec, qs, NCELL)
        f, mev = w * C.RADFS_TO_THZ, w * C.RADFS_TO_MEV
        x, ticks = C.path_axis(a)
        stable = kmin > 0
        cols = (["qpath_1_per_A"] + ["f%d_THz" % i for i in range(2)] +
                ["E%d_meV" % i for i in range(2)] +
                ["Kperp_min_eV_per_muB2", "max_abs_Re_lambda_radfs", "stable"])
        np.savetxt(C.RESULTS / ("magnon_%s.csv" % order),
                   np.column_stack([x, f, mev, kmin, stab, stable.astype(int)]),
                   delimiter=",", header=",".join(cols), comments="")
        np.savez(C.RESULTS / ("magnon_%s.npz" % order),
                 qpath=x, ticks=ticks, qfrac=qs, f_THz=f, E_meV=mev,
                 Kperp_min=kmin, stab=stab, stable=stable, s=s_vec)
        np.savez(C.RESULTS / ("Kspin_%s.npz" % order),
                 K=K, B0=B0, s=s_vec, ncell=NCELL, a=a, h=H_VALUES[-1])
        kq_eig = stiffness_spectrum(K, B0, s_vec, qs, NCELL)
        np.savez(C.RESULTS / ("spin_stiffness_%s.npz" % order),
                 qpath=x, qfrac=qs, Kq_eig=kq_eig)
        fd = np.abs(rec[("h_%0.3f" % H_VALUES[0]).replace(".", "p")] -
                    rec[("h_%0.3f" % H_VALUES[-1]).replace(".", "p")])
        rec.pop(("h_%0.3f" % H_VALUES[0]).replace(".", "p"))
        rec.pop(("h_%0.3f" % H_VALUES[-1]).replace(".", "p"))
        rec.update(dict(a_A=a, displacement_muB=H_VALUES[-1], ncell=NCELL,
                        fd_max_diff_THz=float(fd.max()),
                        gamma_f_THz=f[0].tolist(),
                        gamma_E_meV=mev[0].tolist(),
                        f_range_THz=[float(f.min()), float(f.max())],
                        stable_fraction=float(stable.mean()),
                        max_abs_Re_lambda_radfs=float(stab.max()),
                        has_moments=bool(np.any(s_vec != 0))))
        summary[order] = rec
        print("   %-3s FD step check max|df| = %.4g THz; stable fraction %.1f%%" %
              (order, rec["fd_max_diff_THz"], 100 * rec["stable_fraction"]), flush=True)

    C.save_json(C.RESULTS / "magnon_summary.json", summary)
    print("step2 done")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
