# Example 3 — bcc Fe Spin–Lattice Dynamics: A Portable Reproduction Package (GitHub Edition)

This example provides a **GPUMD input-file archive** for bcc Fe magnetization/heat-capacity statistics and magnon/phonon spectra.
It works on any machine (it does not rely on the author's local paths). Each run archives **input files only**
(`model.xyz` / `nep.txt` / `run.in`); bulky output trajectories are not included. Recomputation is done by running
your own GPUMD as described in each sub-package README. All results are based on **GPUMD-spin V1**
(licensed under LGPL-3.0-or-later) and the spin-polarized NEP potential included here,
`fe_mask17_2desc_r18.nep.txt`.

## Directory Structure

```
example3/
├── README.md                       ← this file (top-level entry point)
├── set_up/                         ← initial setup: potential, common scripts, 0 K references
│   ├── README.md
│   ├── fe_mask17_2desc_r18.nep.txt ← bundled NEP potential (identical to nep.txt in every run)
│   ├── common.py                   ← portable common utilities (paths via environment variables)
│   └── results/                    ← 0 K Hessian/LSWT references (Kspin/magnon/phonon FM)
│
├── alpha_0.3/                      ← statistical properties (M(T) and C_V(T), α = 0.3)
│   ├── README.md
│   ├── runs/
│   │   ├── only_spin/             ← frozen-lattice pure SLLG (NVE + fix 0)
│   │   │   ├── 5x5x5/T0…T1600/    ← 33 temperature points, 50 K step
│   │   │   ├── 10x10x10/T0…T1600/
│   │   │   └── 12x12x12/T0…T1600/
│   │   └── spin_lattice/          ← NVT+SLLG with a freely moving lattice
│   │       ├── 5x5x5/T0…T1600/
│   │       ├── 10x10x10/T0…T1600/
│   │       └── 12x12x12/T0…T1600/
│   └── references/
│       └── Kuzmin2005_PRL94_107204_Tc1043K.pdf   ← experimental Curie temperature T_C = 1043 K
│
└── alpha_0.002/                    ← magnon SED and phonon dispersion (α = 0.002)
    ├── README.md
    ├── runs/
    │   └── spin_lattice/          ← magnon/phonon both use spin-lattice in this paper;
    │       └── 10x10x10/              there are no spin-only data
    │           ├── magnon/        ← SED production runs (T = 300/900/1200 K) + equilibration pre-runs
    │           └── phonon/        ← FM phonon runs (T = 50/300/900/1200 K) + 0 K finite displacements
    └── references/
        ├── magnon/                ← experimental magnon dispersion (Mook & Nicklow 1973), original PDF
        ├── phonon_295K/           ← experimental phonon dispersion at 295 K (Minkiewicz 1967), original PDF
        └── phonon_1173K/          ← PM Fe phonon dispersion at 1173 K (Koermann 2012), original PDF
```

Counts: α = 0.3 has **198 runs** (2 protocols × 3 supercells × 33 temperature points); α = 0.002 has
**12 runs** (6 magnon + 6 phonon). Every run directory is a self-contained set of three input files.

## Overview of the Three Parts

| Part | Quantity | α | Protocol | Supercell | Temperature | Reference experiment |
|---|---|---|---|---|---|---|
| `alpha_0.3` | M(T), C_V(T) | 0.3 | only-spin + spin-lattice | 5³/10³/12³ | 0–1600 K (50 K) | T_C = 1043 K (Kuz'min 2005) |
| `alpha_0.002` magnon | magnon dispersion, SED spectra | 0.002 | spin-lattice | 10³ | 300/900/1200 K | Mook & Nicklow 1973 |
| `alpha_0.002` phonon | phonon dispersion (FM/PM) | 0.002 (except 0 K displacements) | spin-lattice | 10³ | 50/300/900/1200 K | Minkiewicz 1967 (295 K), Koermann 2012 (1173 K) |

## General Running Instructions (Any Platform)

1. **Prepare GPUMD**: obtain/compile **GPUMD-spin V1** yourself (it must support spin NEP).
   The binary is not bundled with this package.
   - Linux/macOS: put the executable on `PATH`, or set `GPUMD_BIN=/path/to/gpumd`.
   - Windows: set `GPUMD_BIN=C:\path\to\gpumd.exe`.
2. **Check the potential file**: every run directory already contains its own `nep.txt`
   (byte-for-byte identical to `set_up/fe_mask17_2desc_r18.nep.txt`); `run.in` refers to it by the relative
   name `potential nep.txt`, so no external path is needed.
3. **Run a single run**: `cd` into any run directory and execute `gpumd < run.in > stdout.txt`
   (on Windows, use the full path to your executable or the `GPUMD_BIN` you have set).
4. **Python dependencies** (needed only for post-processing / recomputing the 0 K references): `numpy`, `scipy`, `matplotlib`,
   `hiphive`, `phonopy`, `phono3py`. Run scripts with `python` from your environment; do not hard-code an absolute interpreter path.
5. **Portable configuration**: all paths in `set_up/common.py` are relative to that file and can be overridden with
   `GPUMD_BIN` / `GPUMD_NEP` / `GPUMD_SOURCE` / `GPUMD_RUNS` / `GPUMD_RESULTS`.

## Important Notes

- **only-spin vs spin-lattice**: only-spin = atoms frozen (`fix 0` + pure SLLG in NVE);
  spin-lattice = NVT+SLLG with a freely moving lattice. The two must not be mixed.
- **Role of α**: α = 0.3 is used for equilibrium statistics (magnetization, heat capacity); α = 0.002 is used for
  spectroscopy (SED spectra, phonon dispersion). α does not change the FDT equilibrium distribution, only the relaxation rate.
- **Temperature step and trajectory length**: all α = 0.3 temperature points use 5 ps (10 ps for 800–1200 K);
  C_V uses 50 K central differences. See `alpha_0.3/README.md` for details.
- **Experimental C_p → C_V**: comparison of the `alpha_0.3` heat capacity with experiment involves the
  `C_p−C_V = V_m T α_V² B_T` conversion; see that sub-package README.

(This archive contains inputs and references only; output trajectories and plotting scripts are not included;
see the other examples in the repository for the complete analysis chain.)
