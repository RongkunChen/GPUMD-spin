"""hiphive 2nd+3rd order IFC fit and phonopy dispersion at a = 2.8665 A.

Same engine, cutoffs, fit method and path as ../step2_fit.py, but every
input (MD frames, cell, 0 K reference FC) is regenerated at the
experimental lattice constant.  No rescaling of any kind.

Outputs: hiphive/FM_T<T>/{fc2.npy, fc3_prim.npy, fc2.hdf5, fc3.hdf5,
         fit_meta.json}, data/{dispersions.npz, ifc_summary.json}
"""
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
from ase import Atoms
from hiphive import ClusterSpace, ForceConstantPotential
from hiphive.force_constant_model import ForceConstantModel
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms
from trainstation import Optimizer

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
import common as C                       # noqa: E402
import ph.ph_common as P                 # noqa: E402

MD, FIT, DATA = OUT / "md", OUT / "hiphive", OUT / "data"
FIT.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)

A_EXP = 2.8665
RC2, RC3 = 5.5, 4.5
TEMPS = (50, 300, 900, 1200)
DSM = P.DSM


def phonopy_dispersion(fc2, q):
    uc = PhonopyAtoms(symbols=["Fe"], cell=P.primitive_lattice(A_EXP),
                      scaled_positions=[[0.0, 0.0, 0.0]])
    ph = Phonopy(uc, supercell_matrix=np.diag([DSM] * 3),
                 primitive_matrix=np.eye(3))
    ph.force_constants = np.asarray(fc2, float)
    ph.run_qpoints(q)
    return np.asarray(ph.get_qpoints_dict()["frequencies"], float)


def supercell_index_map(ideal, prim):
    nvec = np.rint(ideal @ np.linalg.inv(prim)).astype(int) % DSM
    return {tuple(v): i for i, v in enumerate(nvec)}, nvec


def primitive_slices(fcs, ideal, prim):
    n = len(ideal)
    idx, nvec = supercell_index_map(ideal, prim)
    i0 = [i for i, v in enumerate(nvec) if np.all(v == 0)][0]
    v0 = nvec[i0]
    fc2 = np.asarray(fcs.get_fc_array(order=2), float)
    fc2p = np.zeros((1, n, 3, 3))
    for j in range(n):
        fc2p[0, idx[tuple((nvec[j] - v0) % DSM)]] = fc2[i0, j]
    d3 = fcs.get_fc_dict(order=3)
    fc3p = np.zeros((1, n, n, 3, 3, 3))
    used = 0
    for key, val in d3.items():
        i, j, k = (int(key[0]), int(key[1]), int(key[2]))
        if i != i0:
            continue
        fc3p[0, idx[tuple((nvec[j] - v0) % DSM)],
             idx[tuple((nvec[k] - v0) % DSM)]] = np.asarray(val, float)
        used += 1
    return fc2p, fc3p, i0, used


def fit_one(T):
    out = FIT / ("FM_T%d" % T)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(MD / ("FM_T%d" % T) / "frames.npz")
    U, F = z["displacements"], z["forces"]
    ideal, L, prim = z["ideal_positions"], z["cell"], z["primitive"]
    n = len(ideal)

    ap = Atoms("Fe", positions=[[0.0, 0.0, 0.0]], cell=prim, pbc=True)
    ai = Atoms("Fe%d" % n, positions=ideal, cell=L, pbc=True)
    cs = ClusterSpace(ap, [RC2, RC3], symprec=1e-4)
    fcm = ForceConstantModel(ai, cs)
    A = np.vstack([fcm.get_fit_matrix(np.asarray(u, float)) for u in U])
    y = np.concatenate([np.asarray(f, float).reshape(-1) for f in F])
    opt = Optimizer((A, y), fit_method="least-squares",
                    train_size=1.0, seed=20261700 + T,
                    check_condition=False)
    opt.train()
    fcp = ForceConstantPotential(cs, opt.parameters)
    fcs = fcp.get_force_constants(ai)

    fc2 = np.asarray(fcs.get_fc_array(order=2), float)
    fc2p, fc3p, i0, used = primitive_slices(fcs, ideal, prim)
    np.save(out / "fc2.npy", fc2)
    np.save(out / "fc3_prim.npy", fc3p)
    np.save(out / "parameters.npy", np.asarray(opt.parameters))
    with h5py.File(out / "fc2.hdf5", "w") as hf:
        hf.create_dataset("fc2", data=fc2p)
    with h5py.File(out / "fc3.hdf5", "w") as hf:
        hf.create_dataset("fc3", data=fc3p, compression="gzip")
    try:
        cs.write(str(out / "cluster_space.cs"))
        fcp.write(str(out / "fcp.fcp"))
    except Exception as e:
        (out / "write.log").write_text(str(e), encoding="utf-8")

    q = P.q_path_primitive()
    x, ticks = P.ksym_primitive()
    fq = phonopy_dispersion(fc2, q)
    np.savez(out / "dispersion.npz", f_THz=fq, q_frac=q, kpath=x,
             ticks=ticks, order="FM", T_K=T, a_A=A_EXP)
    info = dict(T_K=T, a_A=A_EXP, n_frames=len(U), n_atoms=n,
                cutoffs_A=[RC2, RC3], n_dofs=int(cs.n_dofs),
                rmse_train_eV_A=float(opt.rmse_train),
                rms_disp_A=float(np.sqrt((U ** 2).sum(axis=2).mean())),
                rms_force_eV_A=float(np.sqrt((F ** 2).sum(axis=2).mean())),
                ASR_residual_fc2=float(np.abs(fc2.sum(axis=1)).max()),
                primitive_atom_index=i0, n_fc3_clusters_used=used,
                H_f_THz=np.sort(fq[100]).tolist(),
                Gamma_f_THz=float(np.abs(fq[0]).max()),
                f_max_THz=float(fq.max()),
                min_frequency_THz=float(fq.min()),
                n_imaginary_points=int((fq < -1e-3).sum()))
    (out / "fit_meta.json").write_text(json.dumps(info, indent=1),
                                       encoding="utf-8")
    print("T=%4d  RMSE=%.4f eV/A  |u|=%.3f A  H=%s THz  imag=%d" %
          (T, info["rmse_train_eV_A"], info["rms_disp_A"],
           np.round(np.sort(fq[100]), 2).tolist(),
           info["n_imaginary_points"]), flush=True)
    return info, fq, x, ticks


def main():
    q = P.q_path_primitive()
    x, ticks = P.ksym_primitive()
    fc0 = np.load(OUT / "0K" / "FM" / "force_constants.npy")
    curves = {"FM_0K": phonopy_dispersion(fc0, q)}
    meta = dict(protocol=dict(
        description="2nd+3rd order IFCs fitted from NVT+SLLG trajectories "
                    "at the experimental 300 K lattice constant",
        a_A=A_EXP, rc2_A=RC2, rc3_A=RC3,
        primitive="1-atom bcc rhombohedral", supercell=[DSM] * 3,
        equilibrated_frames=200,
        note="all force constants RECOMPUTED, none rescaled"),
        fits=[])
    for T in TEMPS:
        t0 = time.time()
        info, fq, x, ticks = fit_one(T)
        info["elapsed_s"] = round(time.time() - t0, 1)
        curves["FM_T%d" % T] = fq
        meta["fits"].append(info)
        (DATA / "ifc_summary.json").write_text(
            json.dumps(meta, indent=1), encoding="utf-8")
    np.savez_compressed(DATA / "dispersions.npz", kpath=x, ticks=ticks,
                        q_frac=q, a_A=A_EXP, **curves)
    print("step3 done", flush=True)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
