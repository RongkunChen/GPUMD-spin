# alpha_0.002 — Magnon SED and Phonon Dispersion (Including Phonon Dispersion Calculation)

This sub-package archives the **GPUMD inputs** for the bcc Fe **magnon spectra (SED)** and
**phonon dispersion** at α = 0.002.
**In this paper both magnon and phonon runs use the spin-lattice protocol; there are no spin-only data.**
A total of **12 runs**, all using a **10×10×10 supercell (2000 atoms)**.

## Directory Structure

```
alpha_0.002/
├── README.md
├── runs/
│   └── spin_lattice/
│       └── 10x10x10/
│           ├── magnon/                     ← magnon SED
│           │   ├── alpha0002_T300/         ← SED production run, α=0.002
│           │   ├── alpha0002_T900/
│           │   ├── alpha0002_T1200/
│           │   ├── prep_continue_T300/     ← equilibration pre-run (α=0.3, short trajectory)
│           │   ├── prep_continue_T900/
│           │   └── prep_continue_T1200/
│           └── phonon/                     ← phonon dispersion
│               ├── FM_T50/                 ← α=0.002 NVT+SLLG + force/trajectory dump
│               ├── FM_T300/
│               ├── FM_T900/
│               ├── FM_T1200/
│               └── 0K/                     ← 0 K finite displacement (no SLLG, nve)
│                   ├── disp_00/
│                   └── disp_01/
└── references/
    ├── magnon/        ← Mook & Nicklow 1973 PDF
    ├── phonon_295K/   ← Minkiewicz 1967 PDF (original)
    └── phonon_1173K/  ← Koermann 2012 PDF
```

Each run directory contains self-contained inputs; the 0 K finite-displacement runs additionally
contain `displaced.xyz` (the displaced configuration).

## 1. Magnon SED (magnon/)

- **Production runs** (`alpha0002_T*`): α = 0.002, spin-lattice:
  ```
  potential nep.txt
  time_step 0.02 100
  ensemble nvt_lan <T> <T> 500
  spin_llg gamma=3.0385 alpha=0.002 T=<T> scheme=geometric
  run 128000
  ```
  Temperatures 300 / 900 / 1200 K. SED (spectral energy density) is computed from the final
  equilibrated part of the trajectory.
- **Equilibration pre-runs** (`prep_continue_T*`): short α = 0.3 trajectories (20480 steps),
  bringing the system to equilibrium before the production run continues; preparation steps of the magnon chain.
- **Analysis convention**: SED is estimated on the full Γ–H–N–P–Γ high-symmetry path from the final trajectory segment.

## 2. Phonon Dispersion (phonon/)

This sub-package contains the **complete calculation chain for the phonon dispersion relation**, in two steps:

1. **0 K reference finite displacements** (`0K/disp_00`, `disp_01`):
   ```
   potential nep.txt
   time_step 0.001 1
   ensemble nve
   dump_xyz 1 forces.xyz force potential
   run 1
   ```
   Small displacements are applied to the 0 K equilibrium configuration and GPUMD computes the forces
   in a single step, for the finite-displacement method / force-constant fitting.

2. **Finite-temperature SLLG trajectories** (`FM_T*`): α = 0.002, spin-lattice,
   dumping positions/forces/velocities simultaneously; hiphive is used to fit second- (and third-) order
   force constants to obtain the phonon dispersion at each temperature:
   ```
   potential nep.txt
   time_step 0.018 100
   ensemble nvt_lan <T> <T> 556
   spin_llg gamma=3.0385 alpha=0.002 T=<T> scheme=geometric
   dump_xyz 111 traj.xyz velocity force potential unwrapped_position
   run 66600
   ```
   Temperatures 50 / 300 / 900 / 1200 K. The 0 K Hessian reference is `../set_up/results/phonon_FM.npz`.

## 3. References and Experimental Comparison Data

| Directory | Content | Reference |
|---|---|---|
| `references/magnon/` | Original PDF of experimental magnon dispersion points | H. A. Mook, R. M. Nicklow, "Neutron Scattering Investigation of the Magnetic Excitations in Iron", Phys. Rev. B **7**, 336 (1973) |
| `references/phonon_295K/` | Original PDF of room-temperature (295 K) α-Fe phonon dispersion points | V. J. Minkiewicz, G. Shirane, R. Nathans, "Phonon Dispersion Relation for Iron", Phys. Rev. **162**, 528 (1967) |
| `references/phonon_1173K/` | Original PDF of paramagnetic (PM) bcc Fe 1173 K phonon dispersion points | F. Körmann et al., "Atomic forces at finite magnetic temperatures: Phonons in paramagnetic iron", Phys. Rev. B **85**, 125104 (2012) |


## 4. Reproduction Steps

1. magnon: first run `prep_continue_T*` to obtain equilibrated configurations, then run
   `alpha0002_T*` to produce the SED trajectories.
2. phonon: first run `0K/disp_*` for the 0 K force-constant reference, then `FM_T*` for finite-temperature
   forces/trajectories, and use hiphive to fit force constants (see the helper functions in
   `set_up/common.py`) to compute the dispersion.
3. For plotting, overlay the experimental CSV data in `references/`; style: Times New Roman, dpi 300, no grid.
4. Python dependencies: `numpy`, `scipy`, `matplotlib`, `hiphive`, `phonopy`, `phono3py`.

## Notes

- α = 0.002 is used for spectroscopy (SED spectra); smaller α requires smaller dt
  (constraint C24: x = γ|B|dt/α ≤ 2); the magnon production run already uses time_step 0.02 fs to satisfy it.
- T = 900/1200 K is near/above T_C ≈ 1043 K, in the paramagnetic (PM) phase with no long-range
  magnetic order; the SED in this temperature range is a continuum and must be interpreted with care.
