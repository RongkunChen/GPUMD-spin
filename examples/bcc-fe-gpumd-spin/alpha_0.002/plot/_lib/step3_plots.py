"""Figures for finite-T FM magnon dispersion and SED magnetic spectra.

  fig1_magnon_dispersion_T.png : 0 K LSWT (THICK RED SOLID line) vs
      smooth finite-T dispersions (50/300/900/1200 K, DASHED lines) on
      the same Gamma-H-N-Gamma-P-H path.
  fig2/3/4_magnon_SED_T*.png  : SED magnetic spectrum at 300 / 900 /
      1200 K, each with the 0 K LSWT thick red line AND the dispersion
      fitted from that same SED spectrum (white dashed) overlaid.

English / Times New Roman / 300 dpi / no descriptive figure title.
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "magnon_T"
DATA = OUT / "data"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

TEMPS = (50, 300, 900, 1200)
SED_TEMPS = (300, 900, 1200)
HSP = [r"$\Gamma$", "H", "N", r"$\Gamma$", "P", "H"]
DPI = 300
RED = "#d62728"
CLR_T = {50: "#2c6fbb", 300: "#2a9d5b",
         900: "#e69f00", 1200: "#7b4ab5"}
LW_REF = 3.2
LW_FIT = 2.6           # ONE dash width for every fitted dispersion curve
FMAX = 140.0
# Raw-intensity floor used only to avoid log(0); the plotted quantity is
# log10(I).  The shared colour limits are derived from the DATA (see
# log_limits below) so that they stay correct when the Hann window length
# is changed.
SED_VMIN, SED_VMAX = 1.0e-30, 1.0e12

plt.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "font.size": 11,
    "axes.linewidth": 0.9,
    "figure.dpi": 150,
    "savefig.dpi": DPI,
})


def hsp_axis(ax, ticks, xlabel=True):
    ax.set_xticks(ticks)
    ax.set_xticklabels(HSP, fontsize=11)
    for t in ticks:
        ax.axvline(t, color="0.80", lw=0.7, ls=":", zorder=1)
    ax.set_xlim(0, ticks[-1])
    if xlabel:
        ax.set_xlabel("Wave vector", fontsize=11.5)


def fig_dispersion():
    z0 = np.load(DATA / "dispersion_0K_LSWT.npz")
    x, ticks, f0 = z0["qpath"], z0["ticks"], z0["f_THz"]
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    for T in TEMPS:
        z = np.load(DATA / ("dispersion_T%d.npz" % T))
        ax.plot(x, z["f_THz"], color=CLR_T[T], lw=LW_FIT, ls="--",
                label="%d K" % T, zorder=3, dash_capstyle="round")
    ax.plot(x, f0, color=RED, lw=LW_REF, ls="-", label="0 K LSWT",
            zorder=6)
    hsp_axis(ax, ticks)
    ax.set_ylabel("Frequency, f (THz)", fontsize=11.5)
    ax.set_ylim(-3, FMAX)
    ax.grid(alpha=0.20, lw=0.6)
    ax.legend(fontsize=10.2, framealpha=0.94, loc="upper right", ncol=2)
    fig.subplots_adjust(left=0.095, right=0.985, top=0.975, bottom=0.13)
    p = FIG / "fig1_magnon_dispersion_T.png"
    fig.savefig(p, dpi=DPI)
    plt.close(fig)
    return p


def smooth_display(S):
    """Mild 3-point q smoothing only for display (raw NPZ untouched)."""
    out = S.copy()
    if S.shape[1] > 3:
        out[:, 1:-1] = 0.25 * S[:, :-2] + 0.5 * S[:, 1:-1] + 0.25 * S[:, 2:]
    return out


def log_limits():
    """ONE shared log10 colour scale for all SED panels, derived from the
    three spectra themselves (robust to a change of Hann window length)."""
    vals = []
    for T in SED_TEMPS:
        z = np.load(DATA / ("SED_T%d.npz" % T))
        f, Phi = z["f_THz"], z["Phi"]
        m = (f >= 0.5) & (f <= FMAX)
        vals.append(np.log10(np.clip(smooth_display(Phi[m]),
                                     SED_VMIN, None)).ravel())
    v = np.concatenate(vals)
    return (float(np.floor(np.percentile(v, 1))),
            float(np.ceil(np.percentile(v, 99.8))))


LOG_VMIN, LOG_VMAX = log_limits()


def log_ticks():
    return np.arange(LOG_VMIN, LOG_VMAX + 0.5, 1.0)


def fig_sed(T, number):
    z = np.load(DATA / ("SED_T%d.npz" % T))
    f, Phi, xq, ticks = z["f_THz"], z["Phi"], z["qpath"], z["ticks"]
    # Dispersion fitted FROM THIS SED spectrum, plus the 0 K harmonic line.
    f_fit, f0 = z["f_fit_THz"], z["f_LSWT_THz"]

    m = (f >= 0.5) & (f <= FMAX)
    ff = f[m]
    # Explicit log transform of the SED intensity I(q,omega).
    S = np.clip(smooth_display(Phi[m]), SED_VMIN, None)
    logI = np.log10(S)

    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    ax.pcolormesh(xq, ff, logI,
                  norm=Normalize(vmin=LOG_VMIN, vmax=LOG_VMAX),
                  cmap="inferno", shading="auto", rasterized=True)
    ax.plot(xq, f0, color=RED, lw=LW_REF, ls="-", zorder=8,
            solid_capstyle="round")
    dash = (0, (6, 3))
    fit_line, = ax.plot(xq, f_fit, color="white", lw=LW_FIT, ls=dash,
                        zorder=9, dash_capstyle="round")
    fit_line.set_path_effects([pe.Stroke(linewidth=4.2, foreground="0.12"),
                               pe.Normal()])
    hsp_axis(ax, ticks)
    ax.set_ylim(0.5, FMAX)
    ax.set_ylabel("Frequency, f (THz)", fontsize=11.5)
    fig.text(0.012, 0.955, "T = %d K" % T, fontsize=12, fontweight="bold",
             ha="left", va="top")
    h_fit = Line2D([], [], color="white", lw=LW_FIT, ls=(0, (3, 2)),
                   label="Fit at %d K" % T)
    h_fit.set_path_effects([pe.Stroke(linewidth=3.6, foreground="0.12"),
                            pe.Normal()])
    handles = [Line2D([], [], color=RED, lw=LW_REF, label="0 K LSWT"),
               h_fit]
    leg = ax.legend(handles=handles, fontsize=9.8, framealpha=0.96,
                    facecolor="0.16", loc="upper right")
    for t in leg.get_texts():
        t.set_color("white")
    cb = fig.colorbar(ax.collections[0], ax=ax, pad=0.020, fraction=0.032)
    cb.set_ticks(log_ticks())
    cb.set_label(r"$\log_{10} I(\mathbf{q},\omega)$",
                 fontsize=12, labelpad=6)
    cb.ax.tick_params(labelsize=9)
    fig.subplots_adjust(left=0.10, right=0.875, top=0.90, bottom=0.13)
    p = FIG / ("fig%d_magnon_SED_T%d.png" % (number, T))
    fig.savefig(p, dpi=DPI)
    plt.close(fig)
    return p


def readme_text(meta, audit=None):
    L = [
        "# FM bcc Fe: finite-temperature magnon dispersion and SED spectra",
        "",
        "## What is computed",
        "",
        "1. **0 K reference**: linear spin-wave theory (LSWT) from the",
        "   spin-NEP Hessian, sector-unfolded to the ONE physical branch of",
        "   the bcc chemical primitive cell (Gamma = 0, H = 113.10 THz).",
        "   Drawn as a THICK RED SOLID line in every figure.",
        "2. **Finite-T dispersion** at 50 / 300 / 900 / 1200 K: smooth",
        "   DASHED curves obtained by fitting the dominant magnetic SED",
        "   peak at each q with a short-range effective exchange model",
        "   (the spin analogue of hiphive / TDEP). All four temperatures",
        "   share one figure.",
        "3. **SED magnetic spectra** at 300 / 900 / 1200 K: one heat-map",
        "   figure per temperature. Each shows TWO dispersion lines -- the",
        "   0 K LSWT thick red solid reference, and the dispersion FITTED",
        "   FROM THAT SAME SED SPECTRUM (white dashed line). The latter is",
        "   the same curve plotted in figure 1 for that temperature.",
        "",
        "## Method of the smooth finite-T curves",
        "",
        "For each temperature the magnetic SED Phi(q,f) is computed from the",
        "equilibrated SLLG trajectory. The dominant peak ABOVE 6 THz at each",
        "q is taken as the finite-T magnon frequency (the low-frequency",
        "quasi-elastic peak is excluded). Those peak positions are then",
        "fitted -- exactly as hiphive/TDEP fits effective force constants to",
        "finite-T trajectory data -- with a short-range bcc exchange model",
        "",
        "    f(q) = gamma*s * sum_n J_n [ z_n - sum_{R in shell n} cos(k.R) ]",
        "                  * RADFS_TO_THZ ,",
        "",
        "which enforces f(Gamma) = 0 (Goldstone). gamma = 3.0385 muB/(eV fs)",
        "and s = 2.2 muB are fixed, so there is NO free scaling parameter.",
        "The 0 K Hessian is reproduced EXACTLY by two shells (J1 = 0.00664,",
        "J2 = 0.00218 eV/muB^2); the same two shells with robust outlier",
        "rejection are used at finite T. Only two parameters are fitted to",
        "~85 q points, which is why the curves are genuinely smooth. The fitted",
        "J_n(T) are the effective exchange constants, saved in",
        "`data/fit_summary.json`.",
        "",
        "### Why the equal-time fluctuation (FDT) route is not the main result",
        "",
        "Classical equipartition would give K(q,T) = 2 kB T / <|psi_q|^2>",
        "with psi = S_x + i S_y. It is exact at 0 K (checked to 3.7e-5 THz)",
        "and good at 50 K (median K/K_0 = 0.936), but the fixed-length",
        "constraint |S_i| = 2.2 muB saturates the transverse fluctuation",
        "(rms |psi| = 0.40 -> 1.79 muB from 50 to 1200 K). The numerator",
        "then grows as T while the denominator saturates, giving a SPURIOUS",
        "hardening (f(H) = 117.7 THz at 900 K vs 113.1 THz at 0 K). These",
        "curves are kept as `f_fdt_THz` for diagnostics only.",
        "",
        "## Trajectories and SED estimator",
        "",
        "* 2000 atoms (2-atom bcc conventional cell x 10^3), fixed volume",
        "  a = 2.8254 A, nvt_lan + spin_llg (alpha = 0.3, geometric).",
        "* Stage A: 5 ps equilibration, only the last frame dumped.",
        "  Stage B: restart, 2.048 ps sampled every 2 fs = 1024 frames.",
        "* FDT diagnostic: frames 256-1024 (768 frames).",
        "* SED: ALL 1024 frames, Hann window, NFFT = 2048, dt = 2 fs ->",
        "  TRUE resolution df = 0.488 THz (display spacing 0.244 THz),",
        "  Nyquist = 250 THz, 101 q points on the full",
        "  Gamma-H-N-Gamma-P-H path (same estimator as",
        "  step3b_sed_fullpath). This window length was selected by the",
        "  step6 window study; NO window is applied along q (step8).",
        "* All four temperatures are evaluated; the 50 K SED is used only",
        "  to extract its dispersion. As requested, only 300 / 900 / 1200 K",
        "  get SED figures.",
        "",
        "## Figures",
        "",
        "| file | content |",
        "|---|---|",
        "| `fig1_magnon_dispersion_T.png` | 0 K LSWT thick red solid line "
        "vs 50/300/900/1200 K smooth dashed dispersions |",
        "| `fig2_magnon_SED_T300.png` | 300 K SED + 0 K LSWT + 300 K fit |",
        "| `fig3_magnon_SED_T900.png` | 900 K SED + 0 K LSWT + 900 K fit |",
        "| `fig4_magnon_SED_T1200.png` | 1200 K SED + 0 K LSWT + 1200 K fit |",
        "| `fig5_magnon_SED_2x2.png` | 2x2 combined figure: (1,1) "
        "dispersion vs T from the spin-lattice SLLG trajectories; "
        "(1,2) / (2,1) / (2,2) = 300 / 900 / 1200 K SED, one shared "
        "colourbar |",
        "",
        "`fig5_magnon_SED_2x2.png` is produced by `step5_combine.py` from",
        "the same NPZ files; the three heat-map panels share the single",
        "log10-intensity colourbar drawn at the right of the whole",
        "figure. Its four fitted dispersion dashed curves and the three",
        "SED white dashed fits all have the same line width (2.6).",
        "",
        "All figures: English, Times New Roman, 300 dpi, no descriptive",
        "title. The 0 K red line is a HARMONIC REFERENCE, not a fit to the",
        "finite-T peaks; the white dashed line IS the fit to those peaks.",
        "Both lines are also stored on the 101-q grid inside each",
        "`data/SED_T<T>.npz` (`f_LSWT_THz`, `f_fit_THz`), so the SED file",
        "is self-contained.",
        "",
        "## Logarithmic intensity scale",
        "",
        "The plotted quantity is the BASE-10 LOGARITHM of the SED",
        "intensity, log10 I(q,omega). The colour scale is LINEAR in that",
        "logarithm and is derived from the three spectra themselves",
        "(1st / 99.8th percentile, rounded outward to integers) by",
        "`log_limits()` in step3_plots.py, so it stays valid after a",
        "change of Hann window length. With the 1024-frame window the",
        "shared scale is %g to %g with 1-decade ticks. All three heat" %
        (LOG_VMIN, LOG_VMAX),
        "maps share that single scale, so intensities remain directly",
        "comparable between temperatures. The colourbar is labelled",
        "log10 I(q,omega) in LaTeX.",
        "",
        "Every fitted dispersion DASHED curve -- the four temperature",
        "curves of figure 1 (and panel (1,1) of the 2x2 figure) plus the",
        "three white SED fits -- uses the SAME line width (2.6).",
        "",
        "## Audit: where the white dashed line comes from",
        "",
        "Reproducible with `step4_audit.py`; numbers in",
        "`data/sed_fit_audit.json`.",
        "",
        "| T (K) | A: peak repro. (THz) | A: fit repro. (THz) "
        "| B: SED fit f(H) | B: equal-time FDT f(H) | C: weighting "
        "change (THz) |",
        "|---|---|---|---|---|---|",
    ]
    if audit:
        for T in SED_TEMPS:
            r = audit["data"]["T%d" % T]
            L.append("| %d | %.3g | %.3g | %.2f | %.2f | %+.2f |" %
                     (T, r["A_peak_reproduction_max_abs_THz"],
                      r["A_fit_reproduction_max_abs_THz"],
                      r["B_f_H_from_SED_fit_THz"],
                      r["B_f_H_from_equal_time_FDT_THz"],
                      r["C_weighting_change_THz"]))
    L += [
        "",
        "**Verdict.** YES -- the white dashed line is a deterministic",
        "function of the SED spectral intensity Phi(q,f): re-extracting the",
        "peaks from the stored Phi and re-fitting reproduces it EXACTLY",
        "(0 THz, check A). It is NOT computed from a spin-lattice Hessian,",
        "force constants, or equal-time fluctuations: that alternative",
        "(`f_fdt_THz`, retained only as a diagnostic) differs by 81 / 94",
        "THz at 900 / 1200 K (check B). The intensity enters through PEAK",
        "SELECTION (height threshold + strongest peak); using it as an",
        "explicit least-squares weight changes f(H) by < 0.5 THz (check C).",
        "",
        "The underlying trajectory IS an NVT+SLLG (spin-lattice) trajectory",
        "-- without it there would be no SED spectrum -- but no static or",
        "direct spin-lattice dispersion enters the fit. The 0 K LSWT branch",
        "is used only as a MASK to exclude the Gamma neighbourhood",
        "(f0 > 12 THz); it never supplies a fitted value. gamma and s are",
        "fixed unit-conversion constants.",
        "",
        "## Files",
        "",
        "| path | content |",
        "|---|---|",
        "| `data/dispersion_0K_LSWT.npz` | 0 K LSWT branch (501 q) |",
        "| `data/dispersion_T<T>.npz` | fitted + raw finite-T stiffness, "
        "S(q), J_n, dispersion |",
        "| `data/SED_T<T>.npz` | SED spectrum, dominant peaks, spectral "
        "centroid, and both overlaid curves (`f_fit_THz`, "
        "`f_LSWT_THz`) on the 101-q grid |",
        "| `data/dispersion_curves.csv` | all five curves on one grid |",
        "| `data/fit_summary.json`, `data/traj_summary.json` | exchange "
        "constants, fit quality, trajectory metadata |",
        "| `runs/T<T>_equil/`, `runs/T<T>_sample/` | complete GPUMD "
        "inputs/outputs |",
        "| `data/sed_fit_audit.json` | numerical audit of the fitted "
        "dispersion's origin |",
        "| `step1_traj.py`, `step2_spectra.py`, `step3_plots.py`, "
        "`step4_audit.py`, `step5_combine.py` | reproducible scripts |",
        "",
        "## Limitations",
        "",
        "1. 1200 K is above T_C ~ 1043 K: there is no long-range FM order,",
        "   so a sharp spin wave is ill-defined. Its curve is an EFFECTIVE",
        "   paramagnon stiffness from the FDT, not a propagating mode.",
        "2. The SED uses the three spin components in a FIXED global +z",
        "   frame; near/above T_C the order parameter is small and the",
        "   longitudinal/transverse separation becomes approximate.",
        "3. One 2000-atom cell and one seed per temperature; the shell fit",
        "   averages single-q noise but the residual is reported as R^2.",
        "   R^2 falls from 0.85-0.86 at 50-300 K to 0.30 / <0 at",
        "   900 / 1200 K -- the paramagnetic spectrum is no longer of",
        "   exchange-spin-wave form, so those two curves are effective",
        "   (paramagnon) frequencies, not sharp quasiparticle dispersions.",
    ]
    return "\n".join(L) + "\n"


def main():
    meta = json.loads((DATA / "fit_summary.json").read_text(encoding="utf-8"))
    ap = DATA / "sed_fit_audit.json"
    audit = (json.loads(ap.read_text(encoding="utf-8"))
             if ap.exists() else None)
    made = [fig_dispersion()]
    for i, T in enumerate(SED_TEMPS, start=2):
        made.append(fig_sed(T, i))
    (OUT / "README.md").write_text(readme_text(meta, audit),
                                   encoding="utf-8")
    # Keep the diagnostic sections (step6/7/8/9) on every regeneration.
    diag = OUT / "README_diagnostics.md"
    if diag.exists():
        with (OUT / "README.md").open("a", encoding="utf-8") as fh:
            fh.write("\n" + diag.read_text(encoding="utf-8"))
    for p in made:
        print("  wrote", p.name)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
