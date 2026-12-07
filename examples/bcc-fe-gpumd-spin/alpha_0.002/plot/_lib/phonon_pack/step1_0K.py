"""0 K phonopy finite-displacement force constants at the EXPERIMENTAL
300 K lattice constant of alpha-Fe, a = 2.8665 A.

This is a genuine RECOMPUTATION: the cell, the displaced structures and all
GPUMD single-point forces are regenerated.  Nothing from the a = 2.8254 A
run is reused or rescaled.

Output: 0K/FM/{force_constants.npy, FORCE_SETS, phonopy.yaml,
         dispersion_0K.npz, meta.json, disp_XX/}
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ph"))
import common as C                       # noqa: E402
import ph.ph_common as P                 # noqa: E402

A_EXP = 2.8665                            # room-temperature alpha-Fe
ZERO = OUT / "0K" / "FM"


def wrap(pos, lat):
    frac = np.asarray(pos, float) @ np.linalg.inv(np.asarray(lat, float))
    frac -= np.floor(frac)
    return frac @ np.asarray(lat, float)


def main():
    ZERO.mkdir(parents=True, exist_ok=True)
    uc = PhonopyAtoms(symbols=["Fe"], cell=P.primitive_lattice(A_EXP),
                      scaled_positions=[[0.0, 0.0, 0.0]])
    ph = Phonopy(uc, supercell_matrix=np.diag([P.DSM] * 3),
                 primitive_matrix=np.eye(3))
    ph.generate_displacements(distance=P.DISP, is_plusminus=True)
    scs = ph.supercells_with_displacements
    print("a = %.4f A, %d displaced supercells, %d atoms each" %
          (A_EXP, len(scs), len(scs[0])), flush=True)

    forces, meta = [], []
    for i, sc in enumerate(scs):
        d = ZERO / ("disp_%02d" % i)
        lat = np.asarray(sc.cell, float)
        pos = wrap(np.asarray(sc.positions, float), lat)
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "displaced.xyz", "w", encoding="utf-8") as fh:
            fh.write("%d\n" % len(pos))
            fh.write('Lattice="%s" Properties=species:S:1:pos:R:3 '
                     'pbc="T T T"\n' %
                     " ".join("%.12f" % v for v in lat.flatten()))
            for p in pos:
                fh.write("Fe " + " ".join("%.12f" % v for v in p) + "\n")
        t0 = time.time()
        f, _ = P.single_point_forces(d, lat, pos, "FM")
        forces.append(f)
        disp = np.asarray(sc.positions) - np.asarray(ph.supercell.positions)
        meta.append(dict(index=i, n_atoms=len(pos),
                         max_force_eV_A=float(np.abs(f).max()),
                         elapsed_s=round(time.time() - t0, 2),
                         displaced_atom=int(np.argmax(np.linalg.norm(
                             disp, axis=1)))))
        print("  disp %02d  |F|max=%.4g eV/A  %.1f s" %
              (i, np.abs(f).max(), time.time() - t0), flush=True)

    ph.forces = forces
    ph.produce_force_constants()
    ph.save(str(ZERO / "phonopy.yaml"))
    fc = np.asarray(ph.force_constants, float)
    np.save(ZERO / "force_constants.npy", fc)
    with open(ZERO / "FORCE_SETS", "w", encoding="utf-8") as fh:
        fh.write("%d\n%d\n\n" % (len(scs), len(scs[0])))
        for i, f in enumerate(forces):
            disp = np.asarray(scs[i].positions) - np.asarray(
                ph.supercell.positions)
            fh.write("# File: %d-%d\n" % (i + 1, 1))
            fh.write("%d\n" % meta[i]["displaced_atom"])
            fh.write("%.10f %.10f %.10f\n" %
                     tuple(disp[meta[i]["displaced_atom"]]))
            for row in f:
                fh.write("%.14f %.14f %.14f\n" % tuple(row))

    q = P.q_path_primitive()
    x, ticks = P.ksym_primitive()
    ph.run_qpoints(q, with_dynamical_matrices=False)
    fq = np.asarray(ph.get_qpoints_dict()["frequencies"], float)
    np.savez(ZERO / "dispersion_0K.npz", f_THz=fq, q_frac=q,
             kpath=x, ticks=ticks, order="FM", a_A=A_EXP,
             method="phonopy+GPUMD")
    info = dict(order="FM", a_A=A_EXP,
                primitive_cell=P.primitive_lattice(A_EXP).tolist(),
                supercell_matrix=[P.DSM] * 3, n_displacements=len(scs),
                displacement_A=P.DISP, displacements=meta,
                H_f_THz=np.sort(fq[100]).tolist(),
                Gamma_f_THz=np.sort(fq[0]).tolist(),
                f_max_THz=float(fq.max()),
                min_frequency_THz=float(fq.min()),
                n_imaginary_points=int((fq < -1e-3).sum()),
                note="FM |S|=2.2 muB along +z; experimental 300 K volume")
    (ZERO / "meta.json").write_text(json.dumps(info, indent=2),
                                    encoding="utf-8")
    print("0 K: Gamma=%s  H=%s  fmax=%.3f THz  min=%.3f THz  "
          "imaginary=%d" %
          (np.round(info["Gamma_f_THz"], 3),
           np.round(info["H_f_THz"], 3), info["f_max_THz"],
           info["min_frequency_THz"], info["n_imaginary_points"]), flush=True)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
