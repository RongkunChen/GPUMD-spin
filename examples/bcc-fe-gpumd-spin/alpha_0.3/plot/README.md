# plot — Plotting Scripts for Statistical-Property Figures (Single Figures)

This directory archives the plotting scripts for three **single figures** from the α = 0.3 part,
together with the packing scripts that generate their plotting data.
It contains no code that reads or overlays experimental data, and no scripts for combined large figures.

## File List

| File | Purpose |
|---|---|
| `plot_figCV.py` | Plot `figCV.png` |
| `plot_fig1.py` | Plot `FIG1.png` |
| `plot_fm_slice.py <T>` | Plot `fig_FM_slice_T<T>.png` |
| `pack_cv.py` | Pack `cv_5ps.csv` |
| `pack_fm_slice.py` | Pack `components_balanced_T<T>.npz` |
| `data/config_FM.npz` | Bundled geometry configuration (a, positions, cell_index, and 0 K spins of the 10³ supercell), used by the slice script |

## Reproduction Workflow

Run all scripts inside this directory (`plot/`). The `runs/` of example3 contain input files only,
so **you must first run the runs with your own GPUMD**, then pack and plot after outputs exist:

```bash
# 1) Run GPUMD: enter ../runs/<protocol>/<size>/T<T>/ and execute gpumd < run.in > stdout.txt
#    (this produces thermo.out, magnetization.out, last.xyz)

# 2) Pack plotting data
python pack_cv.py                 # -> data/cv_5ps.csv, data/scan_5ps_last50.csv
python pack_fm_slice.py           # -> data/components_balanced_T*.npz

# 3) Plot single figures
python plot_figCV.py              # -> figures/figCV.png
python plot_fig1.py               # -> figures/FIG1.png
python plot_fm_slice.py 300       # -> figures/fig_FM_slice_T300.png (T = 0/50/.../1200)
```

## Data Dependencies and Conventions

- `pack_cv.py` takes the magnetization from column 10 of `magnetization.out` (0-based index 9),
  `|M|0 = |ΣS_i|/N` (μB/atom, unnormalized); FIG1 averages the **last 50 frames** of each trajectory.
  C_V uses a 50 K central difference `C_V = d⟨E⟩/dT × 96485.33212`.
- `pack_fm_slice.py` reads the last-frame spins from `last.xyz` (extended XYZ, `Properties=...spin:R:3`)
  and decomposes them along the effective-field direction; the "equilibrated-frame selection" of the
  original paper can be replaced with your own equilibrium analysis.
- `plot_fm_slice.py` depends on `data/config_FM.npz` (bundled) and
  `data/components_balanced_T<T>.npz`.
- Dependencies: the plotting scripts need only `numpy`, `matplotlib`.
