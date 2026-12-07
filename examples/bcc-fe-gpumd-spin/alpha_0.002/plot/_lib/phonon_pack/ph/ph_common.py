"""Shared helpers for the phonopy + GPUMD + hiphive phonon workflow.

All intermediate files live in ``ph/``.  The reference cell is the
**1-atom bcc primitive (rhombohedral) cell** -- using the 2-atom
conventional cubic cell would fold H=(0,0,1) back to Gamma and produce
the spurious zero-frequency branch found in earlier rounds.

Geometry
--------
    a1 = a/2 (-1, 1, 1),  a2 = a/2 (1,-1, 1),  a3 = a/2 (1, 1,-1)
    reciprocal (units 2pi/a, rows):
        b1 = (0,1,1),  b2 = (1,0,1),  b3 = (1,1,0)
    Cartesian q (2pi/a units) -> primitive fractional k:
        k1=(qy+qz-qx)/2, k2=(qx+qz-qy)/2, k3=(qx+qy-qz)/2

Units
-----
GPUMD forces are eV/Angstrom, displacements in Angstrom, mass in amu.
phonopy's default frequency factor (VaspToTHz) converts
sqrt(eV/Angstrom^2 / amu) -> THz, consistent with GPUMD's convention.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

import common as C

PH = C.HERE / "ph"
PH0K = PH / "0K"
PHMD = PH / "md"
PHFIT = PH / "hiphive"
PHFIG = PH / "figures"
PHDATA = PH / "data"

ORDERS = ("NM", "FM")
TEMPS = (50, 300, 900, 1200)
DSM = 8                       # supercell_matrix = 8 I (512 atoms)
DISP = 0.01                    # Angstrom, phonopy finite displacement
DUMP_INTERVAL = 20            # steps (0.1 fs -> 2 fs sampling)
N_EQ_FRAMES = 200             # equilibrated frames used by hiphive
N_STEPS = 12000               # total MD steps (1.2 ps)
SEEDS = {50: 20261401, 100: 20261402, 300: 20261403,
         900: 20261409, 1200: 20261412}
RC2 = 5.5                     # hiphive 2nd-order cutoff (Angstrom)


def primitive_lattice(a):
    return (a / 2.0) * np.array([[-1.0, 1.0, 1.0],
                                 [1.0, -1.0, 1.0],
                                 [1.0, 1.0, -1.0]])


def to_frac(q):
    qx, qy, qz = np.asarray(q, float)
    return np.array([(qy + qz - qx) / 2.0,
                     (qx + qz - qy) / 2.0,
                     (qx + qy - qz) / 2.0])


def q_path_primitive(n_per_seg=100):
    """Dense Gamma-H-N-Gamma-P-H path in PRIMITIVE fractional coords."""
    pts = [np.asarray(q, float) for q, _ in C.HSP]
    ks = [to_frac(p) for p in pts]
    q = [ks[0].copy()]
    for a, b in zip(ks[:-1], ks[1:]):
        for j in range(1, n_per_seg + 1):
            q.append(a + (b - a) * j / n_per_seg)
    return np.array(q)


def ksym_primitive():
    """Tick positions (Cartesian path length, 2pi/a units) for the HSP path."""
    pts = [np.asarray(p, float) for p, _ in C.HSP]
    x, ticks = [0.0], [0.0]
    for p, q in zip(pts[:-1], pts[1:]):
        dq = (q - p) / 100.0
        step = np.linalg.norm(dq)
        for _ in range(100):
            x.append(x[-1] + step)
        ticks.append(x[-1])
    return np.array(x), np.array(ticks)


def spin_array(order, n):
    """FM: +z 2.2 muB; NM: WITHOUT spin (no spin column at all)."""
    s = np.zeros((n, 3))
    if order == "FM":
        s[:, 2] = C.S_MAG
    return s


def write_model(d, lat, pos, order, vel=None):
    """Write model.xyz.  NM has NO spin column (without-spin definition)."""
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    lat = np.asarray(lat, float)
    pos = np.asarray(pos, float)
    n = len(pos)
    cols = "species:S:1:pos:R:3"
    if vel is not None:
        cols += ":vel:R:3"
    if order == "FM":
        cols += ":spin:R:3"
    head = ('Lattice="%s" Properties=%s pbc="T T T"' %
            (" ".join("%.12f" % v for v in lat.flatten()), cols))
    lines = [str(n), head]
    for i in range(n):
        row = ["Fe"] + ["%.12f" % v for v in pos[i]]
        if vel is not None:
            row += ["%.12e" % v for v in vel[i]]
        if order == "FM":
            row += ["%.8f" % v for v in spin_array(order, n)[i]]
        lines.append(" ".join(row))
    (d / "model.xyz").write_text("\n".join(lines) + "\n", encoding="utf-8")
    shutil.copyfile(C.NEP, d / "nep.txt")
    return d


def run_gpumd(d, run_in, timeout=3600, clean=()):
    d = Path(d)
    (d / "run.in").write_text(run_in, encoding="utf-8")
    for f in clean:
        p = d / f
        if p.exists():
            p.write_text("")
    with open(d / "stdout.txt", "w", encoding="utf-8") as fh:
        rc = subprocess.run([str(C.BIN)], cwd=str(d), stdout=fh,
                            stderr=subprocess.STDOUT,
                            timeout=timeout).returncode
    return rc, (d / "stdout.txt").read_text(encoding="utf-8", errors="replace")


def single_point_forces(d, lat, pos, order, timeout=900):
    """One static GPUMD evaluation; returns forces (N,3) [eV/A]."""
    write_model(d, lat, pos, order)
    rc, txt = run_gpumd(d, "potential nep.txt\ntime_step 0.001 1\n"
                           "ensemble nve\ndump_xyz 1 forces.xyz force potential\n"
                           "run 1\n", timeout=timeout,
                        clean=("forces.xyz", "stdout.txt", "thermo.out"))
    if rc != 0:
        raise RuntimeError("rc=%d in %s:\n%s" % (rc, d, txt[-1800:]))
    fr = C.parse_extxyz(d / "forces.xyz")
    if not fr:
        raise RuntimeError("no forces.xyz in %s:\n%s" % (d, txt[-1200:]))
    f = fr[0]["data"].get("forces")
    if f is None:
        raise RuntimeError("forces column missing in %s (keys=%s)" %
                           (d, list(fr[0]["data"].keys())))
    return np.asarray(f, float), txt


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False),
                          encoding="utf-8")


def supercell_geometry(a):
    """Reference supercell (cell, ideal positions, primitive lattice).

    Deliberately generated with phonopy so the atom ORDER is identical to
    step 1's displaced supercells; hiphive's force constants can then be
    fed straight into the phonopy dynamical matrix.
    """
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms
    prim = primitive_lattice(a)
    uc = PhonopyAtoms(symbols=["Fe"], cell=prim,
                       scaled_positions=[[0.0, 0.0, 0.0]])
    ph = Phonopy(uc, supercell_matrix=np.diag([DSM] * 3),
                 primitive_matrix=np.eye(3))
    return np.asarray(ph.supercell.cell, float), \
        np.asarray(ph.supercell.positions, float), prim


def wrap_positions(pos, lat):
    """Map Cartesian positions into the (rhombohedral) simulation box."""
    lat = np.asarray(lat, float)
    frac = np.asarray(pos, float) @ np.linalg.inv(lat)
    frac -= np.floor(frac)
    return frac @ lat


def init_dirs():
    for p in (PH, PH0K, PHMD, PHFIT, PHFIG, PHDATA):
        p.mkdir(parents=True, exist_ok=True)
