# Hypersonic Mack-mode baseline: Mach 4.5 flat plate (uncharged)

Research code for the question *does non-uniform electrostatic surface charging change Mack-mode growth and
transition onset?* This repository holds the **uncharged computational baseline**: a converged laminar
Mach 4.5 flat-plate base flow from [ONERA BROADCAST](https://github.com/onera/Broadcast) (MPL-2.0, upstream
history kept; upstream README is `README_BROADCAST.rst`), wall-normal profiles, a local compressible linear
stability (LST) sweep, an N-factor envelope, and one clearly labelled charge-model sensitivity test.

Static results page (GitHub Pages): https://trividve.github.io/hypersonic-mack-baseline/

## Case
| | |
|---|---|
| Geometry | 2D flat plate, L = 0.59 m, domain height 0.035 m, inflow at x = 0.006 m |
| Free stream | Mach 4.5, T_inf = 400 K, Re_unit = 3.4e6 /m (`config.json`) |
| Grid | 300 x 150 (fine), 150 x 75 (coarse check) |
| Wall | **adiabatic** no-slip (`routinew = 'bc_wall_viscous_adia_2d'`, `card_bl2d_fv_npz.py` line 95); wall settles near 1810 K (recovery) |
| Solver | BROADCAST 5th-order finite volume, Newton fixed point, residual ~180 -> ~6 |
| Charge | none in the base-flow card |

Solver units: lengths are Reynolds-scaled, x_nd = x[m] * Re_unit (so x_nd is also Re_x); u scaled by U_inf,
rho by rho_inf, T by T_inf; speed = x-momentum / density.

## What is done
1. **Profiles** `Wksp/dnc_5/profiles.npz` (`extract_profiles.py`): 10 stations, x = 0.08-0.53 m; u, v, T, rho, p,
   dU/dy, dT/dy, and streamwise derivatives dU/dx, dV/dx, dT/dx, drho/dx (for a later PSE march), edge values,
   delta99, delta*, theta, Re_delta*, reference state. A `readme` string inside the file documents every array.
   Coarse-grid profiles in `Wksp/dnc_5_coarse/profiles.npz`.
2. **Wall condition** `Wksp/dnc_5/wall_condition.json` (`write_wall_condition.py`): adiabatic, with the evidence line.
3. **Local LST** `Wksp/dnc_5/growth_rate.npz`, `source='local-lst'` (`run_lst.py` + `lst_local.py`):
   2D spatial problem, Chebyshev collocation (N = 81, rational map L = 2), linearised compressible N-S
   (Malik / Ahmed-Jossy-Gupta form), disturbance BCs u' = v' = 0, dT'/dy = 0 at the wall. 60-700 kHz in 10 kHz steps.
   - Most amplified frequency falls from 540 kHz (x = 0.08 m) to 190 kHz (x = 0.53 m); 260 kHz near x = 0.28 m.
   - Peak spatial growth about 10 /m (7.6-14.4 /m across stations).
   - Checks (`growth_rate_report.json`): N = 81 vs 121 within about 1 %; map L = 1 / 4 within about 6 %;
     Chebyshev Poisson test exact; operator benchmark vs Ahmed, Jossy & Gupta (arXiv:2502.08091) case M1
     (M 4.5, Re_delta* 10000, alpha 2.25, wall T' = 0): omega = 2.041 + 0.0299i here vs published 2.049 + 0.0247i
     (real part 0.4 % off, growth rate about 20 % high) - an operator sanity check, not a full validation.
4. **N factor / onset** `Wksp/dnc_5/onset.json`: max N about 1.1 at x = 0.53 m, so **N = 10 is never reached on this
   plate**. N = 10 is a calibration choice, not a measured transition. N is a lower bound (integration starts at the
   first station; 10 stations ~5 cm apart).
5. **Coarse-mesh check** `Wksp/dnc_5/mesh_stability_check.json`: peak frequency near 0.28 m is 260 kHz on both grids;
   max N 1.08 (fine) vs 1.16 (coarse). The base flow itself is not grid-converged (see `mesh_check.json`).
6. **Charge-model sensitivity (not validated)** `charge_model.json`, `growth_rate_charged.npz`
   (`source='local-lst-charged'`), `charge_comparison.json`: a Gaussian near-wall temperature rise of 5 % of T_w
   (about 90 K, height 0.2 delta99) over a 0.20-0.40 m patch, applied to the profiles (base flow not re-solved).
   Inside the patch the peak frequency moves up by about 0-10 kHz and peak growth drops by about 5-11 %; max N 1.08 -> 0.98.
   This is a crude thermal stand-in, **not** a plasma / electrostatic model.
7. Results page (`ui_server.py`) and static export (`export_static_page.py`).

## Not done
- Step 3 (rerun at another Mach or Re_unit): **skipped**. It needs a new BROADCAST base-flow Newton solve on a 12 GB laptop.
- No DNS, no turbulence, no cone (one cone with switchable patches is future work), no physical charge model in the solver.
- BiGlobal (`biglobal.py`) ran out of memory at 8.58 GB and was not rerun; no full-domain eigenproblem is used.
- Non-parallel effects: LST is local. A PSE march is planned; `profiles.npz` carries the streamwise derivatives for it.
- `mack_estimate.py` produces the **229 kHz engineering sketch**. It is not a result, is not shown on any page, and now
  writes only `growth_sketch.npz` / `onset_sketch.json`.

## Run
Linux / WSL, conda env with numpy, scipy, psutil, matplotlib, flask (here `~/miniforge3/envs/broadcast`).
```bash
ulimit -s unlimited
export OMP_NUM_THREADS=1
PY=~/miniforge3/envs/broadcast/bin/python
# base flow (Fortran extensions must be compiled first, see README_BROADCAST.rst / srcfv/compile_*.py)
$PY card_bl2d_fv_npz.py                       # fine 300x150 -> Wksp/dnc_5 (Mach/T0/Runit/ite from config.json)
$PY card_bl2d_fv_npz_coarse.py                # coarse 150x75 -> Wksp/dnc_5_coarse
# post-processing (minutes, < 1 GB RAM)
$PY extract_profiles.py
$PY extract_profiles.py Wksp/dnc_5_coarse/state_atcenter_ite10.dat Wksp/dnc_5_coarse/profiles.npz 0.012
$PY write_wall_condition.py
$PY run_lst.py --workers 2
$PY postprocess_lst.py uncharged
$PY run_lst.py --profiles Wksp/dnc_5_coarse/profiles.npz --out Wksp/dnc_5_coarse/growth_rate.npz --skip-checks
$PY postprocess_lst.py mesh
$PY postprocess_lst.py charge-model
$PY run_lst.py --charge-model Wksp/dnc_5/charge_model.json --out Wksp/dnc_5/growth_rate_charged.npz --skip-checks
$PY postprocess_lst.py charged
# local page on http://localhost:8080
$PY ui_server.py
```
Large solver dumps (`state_*.dat`, `tree*.npz`, `*.vtk`) and compiled `*.so` files are not in git.
