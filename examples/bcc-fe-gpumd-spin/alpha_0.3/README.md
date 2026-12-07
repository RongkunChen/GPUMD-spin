# alpha_0.3 — Statistical Properties: M(T) and C_V(T)

This sub-package archives the **GPUMD inputs** for bcc Fe magnetization versus temperature M(T) and
constant-volume heat capacity C_V(T) at α = 0.3.
A total of **198 runs = 2 protocols × 3 supercells × 33 temperature points**.

## Directory Structure

```
alpha_0.3/
├── README.md
├── runs/
│   ├── only_spin/            frozen lattice, pure SLLG: NVE + fix 0 (atoms fixed)
│   │   ├── 5x5x5/T0…T1600/  250 atoms
│   │   ├── 10x10x10/T0…T1600/  2000 atoms
│   │   └── 12x12x12/T0…T1600/  3456 atoms
│   └── spin_lattice/        NVT+SLLG, lattice free to move
│       ├── 5x5x5/T0…T1600/
│       ├── 10x10x10/T0…T1600/
│       └── 12x12x12/T0…T1600/
└── references/
    └── Kuzmin2005_PRL94_107204_Tc1043K.pdf
```

- Temperature grid: **0–1600 K in 50 K steps, 33 points** (directory names `T<K>`, e.g. `T300`).
- Each run directory contains three self-contained inputs: `model.xyz` (initial configuration with spins),
  `nep.txt` (potential), and `run.in`.
- **Definitions of the only-spin and spin-lattice protocols**:
  - only-spin: `ensemble nve` + `fix 0`; atom positions are frozen and only the spins precess via SLLG;
  - spin-lattice: `ensemble nvt_lan T T n` + SLLG; lattice and spins are coupled and free to move.

## Key run.in Parameters

```
potential nep.txt
time_step 0.1 100                       # 0.1 fs; 100 is the internal unit conversion
ensemble nvt_lan <T> <T> 100            # spin-lattice; only-spin uses "ensemble nve" + "fix 0"
spin_llg gamma=3.0385 alpha=0.3 T=<T> seed=...
dump_thermo 100
dump_magnetization 100 magnetization.out warmup 5
dump_xyz 50000 last.xyz spin
run 50000                               # 5 ps; 100000 steps = 10 ps for 800–1200 K
```

- **α = 0.3**, γ = 3.0385 μB/(eV·fs).
- Heat-capacity sampling must reach equilibrium; this archive corresponds to statistics from the final stationary window.
- The 800–1200 K points use 10 ps trajectories to cover the slow relaxation near T_C.

## Post-processing Conventions (for Reference When Recomputing)

- **Magnetization M(T)**: take column 10 of `magnetization.out`, `|M|0 = |Σ_i S_i|/N` (μB/atom, unnormalized),
  averaged over the **last 50 frames** of each trajectory; the error band is the per-frame ±1σ of those 50 frames.
  (Note: this is not the normalized `|sum S|/sum|S|` in `stdout`.)
- **Heat capacity C_V**: `C_V = d⟨E⟩/dT × 96485.33212 J/(mol·K)`,
  50 K central difference; only-spin uses PE, spin-lattice uses KE+PE;
  the uncertainty is propagated from the standard error of the energy at each temperature through the central difference.
- **Dulong–Petit limit**: 3R ≈ 24.94 J/(mol·K).
- Experimental C_p must be converted to C_V for comparison: `C_p − C_V = V_m T α_V² B_T`.

## References

- **T_C = 1043 K** (experimental Curie temperature, vertical line in the figure): M. D. Kuz'min,
  "Shape of Temperature Dependence of Spontaneous Magnetization of
  Ferromagnets: Quantitative Analysis", Phys. Rev. Lett. **94**, 107204 (2005).
  The original PDF is `references/Kuzmin2005_PRL94_107204_Tc1043K.pdf`.
- **Experimental heat capacity C_p (if comparison is needed)**: P. D. Desai, J. Phys. Chem. Ref. Data **15**(3), 967 (1986).

## Reproduction Steps

1. In each run directory run `gpumd < run.in > stdout.txt` (`GPUMD_BIN` points to your executable).
2. Extract M(T) and ⟨E⟩ from `magnetization.out` / `thermo.out` following the conventions above.
3. Obtain C_V(T) by 50 K central differences; plotting style: Times New Roman, dpi 300, no title/grid,
   color encodes supercell size, dashed lines with filled circles = only-spin,
   solid lines with open squares = spin-lattice,
   red dash-dotted line = Exp. T_C = 1043 K.
