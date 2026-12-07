"""FIX: the magnon spectrum had the same band-folding artefact as the phonons.

Diagnosis
---------
`magnon_<order>.npz` came from the 2-atom CONVENTIONAL cubic cell, whose
reciprocal vector (0,0,1)*2pi/a = H folds H back onto Gamma.  Consequently
    Gamma = [0, 113.1] THz  AND  H = [0, 113.1] THz  (identical!),
i.e. a spurious ZERO-frequency branch at H, and two degenerate branches at
q_z = 0.5.  The bcc chemical primitive holds ONE spin -> ONE magnon branch.

Fix (exact for FM, no GPU runs needed)
--------------------------------------
The 4x4 linearised-LLG matrix A(q) is block-diagonalised by the sector
transform carrying the basis phase phi = k.t = pi (qx+qy+qz):

    T = 1/sqrt2 [[I, I], [e^{i phi} I, -e^{i phi} I]]
    A' = T^H A T = diag(A_+(q), A_-(q))       (offdiag ~ 5e-6 for FM)

A_+ is the CHEMICAL-primitive (1-spin) magnon block: its eigenvalue gives the
single physical branch, running Gamma = 0 -> H = 113.1 THz.  A_- is the
folded copy.

For G-type AFM the magnetic cell REALLY is the 2-atom simple-cubic cell (the
magnetic order breaks the bcc primitive translation), so the sector transform
does NOT block-diagonalise (offdiag ~ 1) and unfolding to one branch is not
legitimate.  AFM keeps its 2-branch formal spectrum, explicitly labelled.

Outputs:
    magnon_FM_folded.npz     old 2-branch folded spectrum (archive)
    magnon_FM.npz/.csv       NEW 1-branch unfolded spectrum
    magnon_NM.npz/.csv       1 branch, identically zero (no local moment)
    magnon_unfold_meta.json  diagnosis + validation
"""
import json
import sys
from pathlib import Path

import numpy as np

import common as C
import step2_magnon as M

I2 = np.eye(2)


def sector_transform(phi):
    T = np.zeros((4, 4), complex)
    T[:2, :2] = I2
    T[:2, 2:] = I2
    T[2:, :2] = np.exp(1j * phi) * I2
    T[2:, 2:] = -np.exp(1j * phi) * I2
    return T / np.sqrt(2.0)


def unfolded_branch(K, B0, s, qs, ncell):
    """Return (f_THz[nq], offdiag[nq], kmin[nq], max_Re[nq])."""
    f = np.zeros(len(qs))
    off = np.zeros(len(qs))
    kmin = np.zeros(len(qs))
    real = np.zeros(len(qs))
    for i, q in enumerate(qs):
        phi = np.pi * float(np.sum(q))
        _, A, km, _ = M.bloch(K, B0, s, np.asarray(q, float), ncell)
        T = sector_transform(phi)
        Ap = T.conj().T @ A @ T
        off[i] = max(np.abs(Ap[:2, 2:]).max(), np.abs(Ap[2:, :2]).max())
        e = np.linalg.eigvals(Ap[:2, :2])
        f[i] = np.max(np.abs(e.imag)) * C.RADFS_TO_THZ
        real[i] = np.max(np.abs(e.real)) * C.RADFS_TO_THZ
        kmin[i] = km
    return f, off, kmin, real


def harmonic_sed_refresh(f_unfold, order="FM"):
    """Refresh the harmonic magnon SED reference to the 1-branch spectrum."""
    p = C.RESULTS / ("sed_harmonic_magnon_%s.npz" % order)
    if not p.exists():
        return
    import step3b_sed_fullpath as S3
    z = np.load(p)
    fg, xq, qf, ticks = z["f_THz"], z["qpath"], z["q_frac"], z["ticks"]
    sel = np.linspace(0, 500, 101).astype(int)
    branches = f_unfold[sel][:, None]
    S = S3.harmonic_reference(branches, fg, 1000.0 / (S3.WINDOW_LEN * S3.DT_SAMPLE_FS))
    np.savez(p, f_THz=fg, Phi=S, qpath=xq, q_frac=qf, ticks=ticks,
             f_branches=branches)


def main():
    qs = C.q_path()
    x, ticks = C.path_axis(2.8254)
    meta = {"method": "sector transform T(phi=pi*sum(q)), A_+ block",
            "q_path": "Gamma-H-N-Gamma-P-H, chemical bcc BZ",
            "orders": {}}
    summary_path = C.RESULTS / "magnon_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    for order in ("NM", "FM"):
        zold = np.load(C.RESULTS / ("magnon_%s.npz" % order))
        np.savez(C.RESULTS / ("magnon_%s_folded.npz" % order),
                 qpath=zold["qpath"], ticks=zold["ticks"], qfrac=zold["qfrac"],
                 f_THz=zold["f_THz"], E_meV=zold["E_meV"],
                 Kperp_min=zold["Kperp_min"], stab=zold["stab"],
                 stable=zold["stable"], s=zold["s"])
        kp = np.load(C.RESULTS / ("Kspin_%s.npz" % order))
        f, off, kmin, real = unfolded_branch(
            kp["K"], kp["B0"], kp["s"], qs, int(kp["ncell"]))
        f = f.reshape(-1, 1)
        mev = f * C.MEV_PER_THZ
        stable = (kmin > 0) & (real < 0.5)
        np.savez(C.RESULTS / ("magnon_%s.npz" % order),
                 qpath=x, ticks=ticks, qfrac=qs, f_THz=f, E_meV=mev,
                 Kperp_min=kmin, stab=real, stable=stable, s=kp["s"])
        cols = (["qpath_1_per_A", "f0_THz", "E0_meV",
                 "Kperp_min_eV_per_muB2", "max_abs_Re_lambda_THz", "stable"])
        np.savetxt(C.RESULTS / ("magnon_%s.csv" % order),
                   np.column_stack([x, f, mev, kmin, real, stable.astype(int)]),
                   delimiter=",", header=",".join(cols), comments="")
        meta["orders"][order] = dict(
            n_branches=1, max_sector_offdiag=float(off.max()),
            Gamma_f_THz=float(f[0, 0]), H_f_THz=float(f[100, 0]),
            N_f_THz=float(f[200, 0]), P_f_THz=float(f[400, 0]),
            stable_fraction=float(stable.mean()))
        summary[order]["unfolded_magnon"] = dict(
            n_branches=1, max_sector_offdiag=float(off.max()),
            Gamma_f_THz=float(f[0, 0]), H_f_THz=float(f[100, 0]),
            f_range_THz=[float(f.min()), float(f.max())],
            note="H zero-frequency folded branch removed")
        print("%-3s  unfolded 1 branch: G=%.3f  H=%.3f  N=%.3f  P=%.3f THz  "
              "| max offdiag = %.2e" %
              (order, f[0, 0], f[100, 0], f[200, 0], f[400, 0], off.max()),
              flush=True)
        if order == "FM":
            harmonic_sed_refresh(f[:, 0], "FM")

    # AFM: keep 2 branches, mark explicitly
    meta["orders"]["AFM"] = dict(
        n_branches=2, unfolded=False,
        reason="G-type AFM breaks the bcc primitive translation; the 2-atom "
               "simple-cubic magnetic cell is the true primitive and its BZ "
               "is half the chemical BZ. Sector offdiag ~ 0.7-1.7 (not "
               "block-diagonal). All q have Kperp<0 -> no stable magnon.")
    summary["AFM"]["unfolded_magnon"] = dict(
        n_branches=2, unfolded=False,
        note="magnetic cell is the 2-atom cell; folded + unstable, formal only")
    C.save_json(C.RESULTS / "magnon_unfold_meta.json", meta)
    C.save_json(summary_path, summary)
    print("step11 done")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
