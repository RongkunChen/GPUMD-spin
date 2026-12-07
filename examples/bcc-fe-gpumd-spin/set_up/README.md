# set_up — Initial Configuration

This directory stores the **initial configuration** shared by all calculations: the NEP potential,
common Python utilities, and 0 K reference results. It is self-contained and does not depend on
the author's local paths.

## Files

| File | Description |
|---|---|
| `fe_mask17_2desc_r18.nep.txt` | Bundled spin NEP potential (Fe, mask17, 2 descriptors, r18). **The `nep.txt` in every run directory is byte-for-byte identical to this file.** |
| `common.py` | Portable common utilities: supercell construction, extxyz parsing, GPUMD invocation, q-points along high-symmetry paths, and dispersion-plot helpers. Paths are configured via environment variables (see below). |
| `results/Kspin_FM.npz` | 0 K spin force constants (Hessian) of the FM state, used for the LSWT reference dispersion. |
| `results/magnon_FM.npz` | 0 K magnon dispersion (LSWT) reference data of the FM state. |
| `results/phonon_FM.npz` | 0 K finite-displacement phonon dispersion reference data of the FM state. |

## Potential File and Version

- GPUMD version: **GPUMD-spin V1** (licensed under LGPL-3.0-or-later).
  Use a compatible GPUMD build (supporting spin NEP + SLLG).
- The NEP potential `fe_mask17_2desc_r18.nep.txt` is bundled; no separate download is needed.

## Portable Configuration of the Common Script

`common.py` derives its paths relative to its own location by default and allows overrides via environment variables:

| Environment variable | Default | Meaning |
|---|---|---|
| `GPUMD_BIN` | `gpumd` (searched on `PATH`) | GPUMD executable; point to your own build |
| `GPUMD_NEP` | `set_up/fe_mask17_2desc_r18.nep.txt` | NEP potential path |
| `GPUMD_SOURCE` | `set_up/` | additional input source directory |
| `GPUMD_RUNS` | `example3/` | staging root directory for runs |
| `GPUMD_RESULTS` | `set_up/results/` | results output directory |

Example (Linux/macOS):

```bash
export GPUMD_BIN=/path/to/gpumd
python your_analysis.py
```

Example (Windows PowerShell):

```powershell
$env:GPUMD_BIN = "C:\path\to\gpumd.exe"
python your_analysis.py
```

## Python Dependencies

`numpy`, `scipy`, `matplotlib`, `hiphive`, `phonopy`, `phono3py`
(the last two are needed only when recomputing the 0 K phonon dispersion / force constants).
Just use the `python` in your environment.
