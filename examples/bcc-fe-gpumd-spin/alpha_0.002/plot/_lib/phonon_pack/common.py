"""bcc Fe (NM / FM / AFM): phonon, magnon and SED spectra -- shared helpers.

All spectra are produced with the shipped v4.3.2-r22-nonheat spin-NEP
(fe_mask17_2desc_r18.nep.txt) and the freshly compiled gpumd.exe.

Conventions
-----------
* Conventional cubic bcc cell, 2 atoms at (0,0,0) and (1/2,1/2,1/2).
  It is the reference ("basis") cell for `compute_phonon` and for the
  Bloch transform of the spin Hessian.  For FM/NM this is NOT the bcc
  primitive cell, so the dispersion is folded onto the simple-cubic BZ.
  For G-type AFM it *is* the magnetic cell.
* q in fractional coordinates of the reciprocal vectors of that cubic cell
  (i.e. 2*pi/a), so H = (0,0,1), N = (0,1/2,1/2), P = (1/2,1/2,1/2).
* omega2.out holds omega^2 in (rad/ps)^2 = (GPUMD "THz")^2.
  f[THz] = sign(w2)*sqrt(|w2|)/(2*pi);  E[meV] = f[THz]*4.135665538
"""
from pathlib import Path
import json
import shutil
import subprocess
import sys

import numpy as np

import os

HERE = Path(__file__).resolve().parent        # example3/set_up
ROOT = HERE.parent                            # example3
SETUP = HERE                                  # example3/set_up

# Portable configuration -- all paths are relative to this file or overridable
# by environment variables, so the example works on ANY machine after clone.
#   GPUMD_BIN  - path to gpumd.exe (or `gpumd` on Linux/macOS).  REQUIRED: point
#                this to your own GPUMD build (v4.3.2-r22-nonheat or compatible).
#   GPUMD_NEP  - path to the shipped NEP (defaults to set_up/fe_mask17_2desc_r18.nep.txt)
#   GPUMD_SOURCE - extra source dir (defaults to set_up)
#   GPUMD_RUNS   - scratch run root (defaults to example3/)
#   GPUMD_RESULTS- results dir (defaults to set_up/results)
SOURCE = Path(os.environ.get("GPUMD_SOURCE", str(SETUP)))
NEP = Path(os.environ.get("GPUMD_NEP",
                          str(SETUP / "fe_mask17_2desc_r18.nep.txt")))
BIN = Path(os.environ.get("GPUMD_BIN", "gpumd"))   # fall back to PATH
RUNS = Path(os.environ.get("GPUMD_RUNS", str(ROOT)))
RESULTS = Path(os.environ.get("GPUMD_RESULTS", str(SETUP / "results")))

# ---- physical constants ----------------------------------------------------
GAMMA = 3.0385                 # mu_B/(eV fs), LL convention (g=2)
HBAR_EV_FS = 0.6582119         # eV fs
RADFS_TO_THZ = 1.0e3 / (2 * np.pi)   # rad/fs -> THz (cyclic)
RADFS_TO_MEV = 658.2119        # rad/fs -> meV  (hbar * omega)
MEV_PER_THZ = 4.135665538
EV_PER_THZ = 0.004135665538
FE_MASS = 55.845               # amu
TIME_UNIT_CONVERSION = 10.18051   # fs per GPUMD natural time unit
NATURAL_TO_THZ = 1.0e6 / TIME_UNIT_CONVERSION ** 2  # omega2 natural -> (rad/ps)^2
TWOPI = 2.0 * np.pi

# ---- magnetic states -------------------------------------------------------
ORDERS = ("NM", "FM", "AFM")
S_MAG = 2.2                   # mu_B, Fe local moment used by the shipped examples

# high-symmetry path of the bcc conventional-cubic reciprocal cell
HSP = [
    ((0.0, 0.0, 0.0), "G"),
    ((0.0, 0.0, 1.0), "H"),
    ((0.0, 0.5, 0.5), "N"),
    ((0.0, 0.0, 0.0), "G"),
    ((0.5, 0.5, 0.5), "P"),
    ((0.0, 0.0, 1.0), "H"),
]
HSP_LABELS = [r"$\Gamma$", "H", "N", r"$\Gamma$", "P", "H"]


def spins_for(order, n=2):
    """Spin vectors (mu_B) for the 2-atom basis of the cubic cell."""
    s = np.zeros((n, 3))
    if order == "NM":
        return s
    if order == "FM":
        s[:, 2] = S_MAG
        return s
    if order == "AFM":
        # G-type: the two interpenetrating simple-cubic sublattices are
        # antiparallel; every one of the 8 nearest neighbours is anti-aligned.
        s[0, 2] = +S_MAG
        s[1, 2] = -S_MAG
        return s
    raise ValueError(order)


def signed_s(order):
    """Signed z component of the two basis spins (used by linearised LLG)."""
    return np.array([0.0, 0.0] if order == "NM" else
                    [+S_MAG, +S_MAG] if order == "FM" else
                    [+S_MAG, -S_MAG])


def cubic_cell(a, order):
    """Return (lattice 3x3, positions (2,3), spins (2,3)) for one basis cell."""
    lat = np.diag([a, a, a]).astype(float)
    pos = np.array([[0.0, 0.0, 0.0], [0.5 * a, 0.5 * a, 0.5 * a]])
    return lat, pos, spins_for(order, 2)


def supercell(a, order, ncell):
    """n x n x n replication with cell loop k,j,i and basis 0,1 (GPUMD order).

    Returns (lattice, positions, spins, cell_index) with
    cell_index[p] = (i,j,k,nu).
    """
    lat, pos, sp = cubic_cell(a, order)
    L = lat * ncell
    P, S, idx = [], [], []
    for k in range(ncell):
        for j in range(ncell):
            for i in range(ncell):
                shift = np.array([i, j, k], float) @ lat
                for nu in (0, 1):
                    P.append(pos[nu] + shift)
                    S.append(sp[nu].copy())
                    idx.append((i, j, k, nu))
    return L, np.array(P), np.array(S), np.array(idx, int)


# ---- extended XYZ I/O ------------------------------------------------------
def write_extxyz(path, lat, atoms, extra=""):
    """atoms: list of (symbol, pos[3], spin[3], vel[3] or None)."""
    lat = np.asarray(lat, float)
    has_vel = any(len(a) > 3 and a[3] is not None for a in atoms)
    props = "species:S:1:pos:R:3" + (":vel:R:3" if has_vel else "") + ":spin:R:3"
    lines = [str(len(atoms)),
             'Lattice="%s" Properties=%s pbc="T T T"%s' %
             (" ".join("%.12f" % v for v in lat.flatten()), props,
              (" " + extra) if extra else "")]
    for rec in atoms:
        sym, p, sp = rec[0], rec[1], rec[2]
        parts = [sym] + ["%.12f" % v for v in p]
        if has_vel:
            v = rec[3] if len(rec) > 3 and rec[3] is not None else np.zeros(3)
            parts += ["%.12e" % x for x in v]
        parts += ["%.12f" % v for v in sp]
        lines.append(" ".join(parts))
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_extxyz(path):
    """Read one or more extxyz frames; index columns by Properties= names."""
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    frames, i = [], 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        n = int(lines[i].strip())
        head = lines[i + 1]
        props = head.split("Properties=")[1].split()[0].strip('"')
        trip = props.split(":")
        cols, off = {}, 0
        for t in range(0, len(trip), 3):
            cols[trip[t]] = (off, int(trip[t + 2]))
            off += int(trip[t + 2])
        rows = [ln.split() for ln in lines[i + 2:i + 2 + n]]
        data = {}
        for name, (o, c) in cols.items():
            if name == "species":
                continue
            data[name] = np.array([[float(v) for v in r[o:o + c]] for r in rows], float)
        frames.append(dict(n=n, symbols=[r[0] for r in rows],
                           data=data, head=head))
        i += 2 + n
    return frames


def parse_thermo(path):
    """thermo.out first line: T KE PE ... ; return dict of float columns."""
    lines = [l for l in Path(path).read_text(errors="replace").splitlines()
             if l.strip() and not l.lstrip().startswith("#")]
    if not lines:
        return {}
    v = np.array([[float(x) for x in l.split()] for l in lines])
    return dict(T=v[:, 0], KE=v[:, 1], PE=v[:, 2], all=v)


# ---- running GPUMD ---------------------------------------------------------
def prepare(d, lat, atoms, extra=""):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    write_extxyz(d / "model.xyz", lat, atoms, extra=extra)
    shutil.copyfile(NEP, d / "nep.txt")
    return d


def run_gpumd(d, run_in, timeout=3600, clean=("omega2.out", "D.out", "thermo.out",
                                              "sed.out", "sed_qv.out", "torque.xyz",
                                              "traj.xyz", "stdout.txt")):
    d = Path(d)
    (d / "run.in").write_text(run_in, encoding="utf-8")
    for f in clean:
        p = d / f
        if p.exists():
            p.write_text("")
    with open(d / "stdout.txt", "w", encoding="utf-8") as fh:
        rc = subprocess.run([str(BIN)], cwd=str(d), stdout=fh,
                            stderr=subprocess.STDOUT, timeout=timeout).returncode
    return rc, (d / "stdout.txt").read_text(encoding="utf-8", errors="replace")


def single_point(d, lat, atoms, timeout=900):
    """One static evaluation; returns (torque[N,3], force[N,3], PE_per_atom)."""
    prepare(d, lat, atoms)
    rc, txt = run_gpumd(d, "potential nep.txt\ntime_step 0.001 1\nensemble nve\n"
                           "dump_thermo 1\ndump_xyz 1 probe.xyz torque force\nrun 1\n",
                        timeout=timeout, clean=("probe.xyz", "thermo.out", "stdout.txt"))
    if rc != 0:
        raise RuntimeError("gpumd rc=%d in %s:\n%s" % (rc, d, txt[-2500:]))
    fr = parse_extxyz(d / "probe.xyz")
    if not fr:
        raise RuntimeError("no probe.xyz output in %s:\n%s" % (d, txt[-1500:]))
    d0 = fr[0]["data"]
    pe = None
    th = parse_thermo(d / "thermo.out")
    if th:
        pe = float(th["PE"][0])
    return d0.get("torque"), d0.get("force"), pe


def q_path(n_per_segment=100):
    """Dense q path matching compute_phonon's interpolation."""
    pts = [np.array(q, float) for q, _ in HSP]
    qs = [pts[0].copy()]
    for a, b in zip(pts[:-1], pts[1:]):
        for j in range(1, n_per_segment + 1):
            qs.append(a + (j / n_per_segment) * (b - a))
    return np.array(qs)


def path_axis(a, n_per_segment=100):
    """Cartesian path length (1/A) and tick positions for the HSP path."""
    rec = 2 * np.pi * np.linalg.inv(np.diag([a, a, a]))
    pts = [np.array(q, float) for q, _ in HSP]
    x, ticks = [0.0], [0.0]
    for p, q in zip(pts[:-1], pts[1:]):
        dq = (q - p) / n_per_segment
        step = np.linalg.norm(dq @ rec)
        for _ in range(n_per_segment):
            x.append(x[-1] + step)
        ticks.append(x[-1])
    return np.array(x), np.array(ticks)


def write_kpoints(path, n_per_segment=100):
    lines = ["# bcc conventional-cubic reciprocal fractional coordinates",
             "# G - H - N - G - P - H"]
    for (q, _), name in zip(HSP, HSP_LABELS):
        lines.append("%.10f %.10f %.10f %s" % (q[0], q[1], q[2],
                                                name.replace("$", "")))
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False),
                          encoding="utf-8")


def omega2_to_freq(w2):
    """Signed frequencies from omega2.out [(rad/ps)^2]."""
    w = np.sqrt(np.abs(w2)) * np.sign(w2)
    return dict(omega_rad_ps=w, f_THz=w / TWOPI, E_meV=w * 0.6582119)
