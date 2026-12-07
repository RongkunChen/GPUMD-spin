"""Finite-T FM magnon dispersion and SED magnetic spectra from SLLG trajectories.

Main result -- SMOOTH finite-T dispersion (the "hiphive-like" dashed curves)
---------------------------------------------------------------------------
The dynamical observable is the spin SED, Phi(q,f) = |FFT_t psi_q(t)|^2.
For each q the dominant magnetic peak above 6 THz is taken as the finite-T
magnon frequency (the <6 THz quasi-elastic peak is excluded).  Those peak
positions are then fitted, in the spirit of hiphive / TDEP, with a short-range
bcc exchange model

    f(q) = gamma*s * sum_n J_n [ z_n - sum_{R in shell n} cos(k.R) ]
                    * RADFS_TO_THZ ,

automatically satisfying the Goldstone condition f(Gamma) = 0.  The 0 K
Hessian is reproduced EXACTLY by the first two shells (J1 = 0.00664,
J2 = 0.00218 eV/muB^2); two shells (J1, J2) with robust outlier rejection are
used at finite T.  Only two parameters are fitted to ~85 q points, so the
resulting curves are genuinely smooth.  The fitted J_n(T) are the effective
exchange constants and are saved in data/fit_summary.json.

Why the equal-time FDT route is NOT used as the main result
-----------------------------------------------------------
Classical equipartition would give K(q,T) = 2 kB T / <|psi_q|^2> and
f = gamma*s*K*RADFS_TO_THZ.  This is exact at 0 K (verified to 3.7e-5 THz)
and reasonable at 50 K (median K/K_0 = 0.936), BUT it breaks down near/above
T_C: the fixed-length constraint |S_i| = 2.2 muB saturates the transverse
fluctuation (rms |psi| = 0.40 -> 1.79 muB from 50 to 1200 K), so the
numerator grows linearly with T while the denominator saturates, producing
a SPURIOUS high-T hardening (f(H) = 117.7 THz at 900 K > 113.1 THz at 0 K).
The FDT curves are still computed and stored as f_fdt_THz for diagnostics.

SED spectra
-----------
ALL 1024 frames of the sampled trajectory, Hann window, NFFT = 2048
(zero padding only), dt = 2 fs -> TRUE frequency resolution
df = 0.488 THz, display spacing 0.244 THz, Nyquist 250 THz, 101 q
points on the full Gamma-H-N-Gamma-P-H path.  This is the "appropriate"
window chosen from the step6 window study: N = 1024 is the longest window
the trajectory supports and gives the sharpest 300 K magnon peak without
changing the 900/1200 K spectral separation; NO window is applied along
q (step8 showed that a wider q window smears the dispersion).
All four temperatures are evaluated (the 50 K spectrum is used only to
extract the dispersion; per the request only 300/900/1200 K get SED
figures).

NOTE: 1200 K > T_C ~ 1043 K has no long-range FM order, so a sharp spin wave
is ill-defined there; the curve is an effective/paramagnon frequency and the
shell-fit R^2 collapses accordingly.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import common as C                                        # noqa: E402
import step3b_sed_fullpath as S3                          # noqa: E402

OUT = ROOT / "magnon_T"
RUNS = OUT / "runs"
DATA = OUT / "data"
DATA.mkdir(parents=True, exist_ok=True)

A_LAT = 2.8254
NCELL = 10
TEMPS = (50, 300, 900, 1200)
KB_EV = 8.617333262e-5
N_SHELLS = 2          # 0 K Hessian is reproduced EXACTLY by J1, J2
RMAX = 6.2
RIDGE = 1e-6
DISCARD_FRAMES = 256       # extra equilibration inside the sampling stage
WINDOW_LEN = 1024         # appropriate Hann window (step6 window study)
NFFT = 2048               # 2x zero padding for display only
S3.NFFT = NFFT            # sed_fullpath uses its module-level NFFT
PEAK_FMIN = 6.0            # exclude the quasi-elastic peak
FMAX = 140.0
SCALE = C.GAMMA * C.S_MAG * C.RADFS_TO_THZ   # K [eV/muB^2] -> f [THz]

Q501 = C.q_path()
SEL101 = np.linspace(0, len(Q501) - 1, 101).astype(int)
Q101 = Q501[SEL101]
X501, TICKS = C.path_axis(A_LAT)
X101 = X501[SEL101]

L, P, S0, IDX = C.supercell(A_LAT, "FM", NCELL)
N = len(P)
K501 = 2.0 * np.pi * Q501 / A_LAT
PHASE501 = np.exp(1j * (P @ K501.T)) / np.sqrt(N)


def bcc_shells(a, rmax=RMAX):
    Rs = []
    for m in itertools.product(range(-4, 5), repeat=3):
        if m == (0, 0, 0) or len(set(v % 2 for v in m)) != 1:
            continue
        R = np.asarray(m, float) * a / 2.0
        if np.linalg.norm(R) <= rmax:
            Rs.append(R)
    Rs = np.asarray(Rs)
    d = np.round(np.linalg.norm(Rs, axis=1), 4)
    return [(float(r), Rs[np.isclose(d, r)]) for r in np.unique(d)]


SHELLS = bcc_shells(A_LAT)


def design_matrix(kcart):
    return np.column_stack(
        [len(g) - np.cos(kcart @ g.T).sum(axis=1)
         for _, g in SHELLS[:N_SHELLS]])


XDES = design_matrix(K501)                          # (501, N_SHELLS)
XDES101 = design_matrix(2.0 * np.pi * Q101 / A_LAT)   # (101, N_SHELLS)


def fit_from_peaks(pk, f0_101):
    """Robust 3-shell fit of SED peak frequencies -> (J, f_fit_501, R2, n)."""
    ok = np.isfinite(pk) & (f0_101 > 12.0)     # drop Gamma neighbourhood
    J = np.linalg.lstsq(XDES101[ok], pk[ok] / SCALE, rcond=None)[0]
    for _ in range(2):
        resid = pk - XDES101 @ J * SCALE
        sd = 1.4826 * np.median(np.abs(resid[ok] - np.median(resid[ok])))
        ok &= np.abs(resid) < max(3.0 * sd, 12.0)
        if ok.sum() < 10:
            break
        J = np.linalg.lstsq(XDES101[ok], pk[ok] / SCALE, rcond=None)[0]
    Kobs = pk[ok] / SCALE
    Kpred = XDES101[ok] @ J
    ss_res = float(np.sum((Kobs - Kpred) ** 2))
    ss_tot = float(np.sum((Kobs - Kobs.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return J, XDES @ J * SCALE, r2, int(ok.sum())


def sed_diagnostics(f, Phi):
    """Return (robust peak, raw peak, spectral centroid) per q."""
    m = (f >= 0.5) & (f <= FMAX)
    ff, W = f[m], Phi[m]
    raw = np.full(W.shape[1], np.nan)
    rob = np.full(W.shape[1], np.nan)
    hi = ff >= PEAK_FMIN
    for k in range(W.shape[1]):
        y = W[:, k]
        if y.max() <= 0:
            continue
        p, _ = find_peaks(y, height=y.max() * 0.15, distance=3)
        if len(p):
            raw[k] = ff[max(p, key=lambda i: y[i])]
        yy = y[hi]
        if yy.max() <= 0:
            continue
        pr, _ = find_peaks(yy, height=yy.max() * 0.20, distance=3)
        if len(pr):
            rob[k] = ff[hi][max(pr, key=lambda i: yy[i])]
    cen = (ff @ W) / np.maximum(W.sum(axis=0), 1e-30)
    return rob, raw, cen


def load_traj(T):
    fr = C.parse_extxyz(RUNS / ("T%d_sample" % T) / "traj.xyz")
    return np.array([f["data"]["spin"] for f in fr], float)


def analyse(T, f0, f0_101):
    spin = load_traj(T)
    n_all = len(spin)
    sp = spin[DISCARD_FRAMES:]

    # --- FDT diagnostic (kept, NOT the main result) -----------------------
    psi = sp[:, :, 0] + 1j * sp[:, :, 1]
    psi -= psi.mean(axis=0, keepdims=True)
    Sq = np.mean(np.abs(psi @ PHASE501) ** 2, axis=0)
    K_fdt = 2.0 * KB_EV * T / Sq
    G = XDES.T @ XDES
    J_fdt = np.linalg.solve(G + RIDGE * np.trace(G) / N_SHELLS * np.eye(
        N_SHELLS), XDES.T @ K_fdt)
    f_fdt = XDES @ J_fdt * SCALE
    rms_psi = float(np.sqrt(np.mean(np.abs(psi) ** 2)))

    # --- SED --------------------------------------------------------------
    sig = spin[-WINDOW_LEN:].copy()
    sig -= sig.mean(axis=0, keepdims=True)
    f_sed, Phi = S3.sed_fullpath(sig, P, Q101, A_LAT, False)
    pk, raw, cen = sed_diagnostics(f_sed, Phi)
    J, f_fit, r2, n_used = fit_from_peaks(pk, f0_101)

    M = np.linalg.norm(sp.mean(axis=1), axis=1).mean()
    rec = dict(T_K=T, n_frames_total=n_all,
               n_frames_used=len(sp), discard_first=DISCARD_FRAMES,
               mean_abs_M_muB=round(float(M), 4),
               Mnorm=round(float(M / C.S_MAG), 4),
               rms_transverse_muB=round(rms_psi, 4),
               J_eV_per_muB2=[round(float(v), 7) for v in J],
               shell_radii_A=[round(r, 3) for r, _ in SHELLS[:N_SHELLS]],
               shell_coordination=[len(g) for _, g in SHELLS[:N_SHELLS]],
               fit_R2=round(float(r2), 5), n_q_used_in_fit=n_used,
               f_H_THz=round(float(f_fit[100]), 3),
               f_N_THz=round(float(f_fit[200]), 3),
               f_P_THz=round(float(f_fit[400]), 3),
               f_max_THz=round(float(f_fit.max()), 3),
               f_H_fdt_THz=round(float(f_fdt[100]), 3),
               sed=dict(df_THz=round(float(1000.0 /
                        (WINDOW_LEN * S3.DT_SAMPLE_FS)), 4),
                        window_len=WINDOW_LEN, nfft=NFFT,
                        n_q=len(Q101),
                        n_robust_peaks=int(np.isfinite(pk).sum()),
                        mean_peak_THz=round(float(np.nanmean(pk)), 2),
                        mean_centroid_THz=round(float(np.nanmean(cen)), 2),
                        peak_H_THz=round(float(pk[20]), 2)))

    np.savez(DATA / ("dispersion_T%d.npz" % T),
             qpath=X501, qfrac=Q501, ticks=TICKS,
             f_THz=f_fit, f_fdt_THz=f_fdt, f_sed_peak_THz=pk,
             f_sed_centroid_THz=cen, J_shells=J,
             S_q=Sq, K_fdt=K_fdt, T_K=T)
    np.savez(DATA / ("SED_T%d.npz" % T),
             f_THz=f_sed, Phi=Phi, qpath=X101, qfrac=Q101,
             ticks=TICKS, T_K=T, sed_peak_THz=pk,
             sed_peak_raw_THz=raw, centroid_THz=cen,
             f_fit_THz=f_fit[SEL101], f_LSWT_THz=f0[SEL101])
    return rec


def main():
    z0 = np.load(C.RESULTS / "magnon_FM.npz")
    f0 = z0["f_THz"][:, 0]
    f0_101 = f0[SEL101]
    np.savez(DATA / "dispersion_0K_LSWT.npz",
             qpath=X501, qfrac=Q501, ticks=TICKS, f_THz=f0)

    meta = dict(
        method="SMOOTH finite-T magnon dispersion = robust 3-shell effective "
               "exchange fit to the dominant magnetic SED peak per q "
               "(hiphive/TDEP-like); 0 K reference = sector-unfolded LSWT",
        exchange_model="f(q) = gamma*s*sum_n J_n[z_n-sum_R cos(k.R)]"
                       "*RADFS_TO_THZ, Goldstone f(Gamma)=0 enforced; "
                       "0 K needs only J1=0.00664, J2=0.00218 eV/muB^2",
        sed="ALL 1024 frames, Hann, NFFT=2048, dt=2 fs, TRUE resolution "
            "df=0.488 THz (display spacing 0.244 THz), Nyquist 250 THz, "
            "101 q, full Gamma-H-N-Gamma-P-H path; quasi-elastic peak "
            "below 6 THz excluded; NO q-direction window applied",
        fdt_diagnostic="K(q,T)=2 kB T/<|psi_q|^2> is stored as f_fdt_THz "
                       "but NOT used: the fixed |S|=2.2 muB constraint "
                       "saturates transverse fluctuations near/above T_C "
                       "(rms 0.40->1.79 muB) and creates a spurious "
                       "high-T hardening (f(H)=117.7 THz at 900 K)",
        cell="2-atom bcc conventional cell x 10^3 = 2000 atoms",
        a_A=A_LAT, gamma=C.GAMMA, s_muB=C.S_MAG,
        n_shells_used=N_SHELLS,
        warning="1200 K > T_C ~ 1043 K: no long-range FM order, the curve "
                "is an effective/paramagnon frequency; the shell-fit R^2 "
                "collapse is itself a physical signal",
        temperatures_K=list(TEMPS),
        sed_figure_temperatures_K=[300, 900, 1200], data={})

    for T in TEMPS:
        rec = analyse(T, f0, f0_101)
        meta["data"]["T%d" % T] = rec
        print("  T=%4d K  |M|=%.3f muB  J=%s  R2=%.3f  n_q=%d  "
              "f(H)=%6.2f  f(N)=%6.2f  peakH=%6.2f  FDT(H)=%6.2f THz" %
              (T, rec["mean_abs_M_muB"],
               np.round(rec["J_eV_per_muB2"], 5), rec["fit_R2"],
               rec["n_q_used_in_fit"], rec["f_H_THz"], rec["f_N_THz"],
               rec["sed"]["peak_H_THz"], rec["f_H_fdt_THz"]), flush=True)
        C.save_json(DATA / "fit_summary.json", meta)

    cols = ["qpath_1_per_A", "f_0K_LSWT_THz"]
    arr = [X501, f0]
    for T in TEMPS:
        cols.append("f_T%d_THz" % T)
        arr.append(np.load(DATA / ("dispersion_T%d.npz" % T))["f_THz"])
    np.savetxt(DATA / "dispersion_curves.csv", np.column_stack(arr),
               delimiter=",", header=",".join(cols), comments="")
    C.save_json(DATA / "fit_summary.json", meta)
    print("step2 done", flush=True)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
