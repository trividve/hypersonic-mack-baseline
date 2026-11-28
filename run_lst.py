#!/usr/bin/env python3
"""Local (parallel-flow) compressible LST: 2D spatial Mack-mode sweep on profiles.npz.

Run from the case directory:
    ulimit -s unlimited; export OMP_NUM_THREADS=1
    python run_lst.py                                   # fine mesh, uncharged
    python run_lst.py --profiles Wksp/dnc_5_coarse/profiles.npz --out Wksp/dnc_5_coarse/growth_rate.npz
    python run_lst.py --charge-model Wksp/dnc_5/charge_model.json --out Wksp/dnc_5/growth_rate_charged.npz

Physics/numerics are in lst_local.py: Chebyshev collocation with a rational wall-normal map,
linearised compressible Navier-Stokes in the Malik / Ahmed-Jossy-Gupta (arXiv:2502.08091) form,
2D disturbance exp(i(alpha x - omega t)), spatial problem solved as a linearised quadratic
eigenproblem for complex alpha at real omega. Disturbance BCs: u'=v'=0 and dT'/dy=0 at the
adiabatic wall, decay in the free stream. Mode filter: phase speed 0.55-0.98 U_e (c~1 continuum excluded),
eigen-residual < 1e-3; the most amplified passing mode is kept.

LOCAL parallel-flow LST only: no non-parallel terms, no curvature. The per-station alpha and
profiles are intended to seed a later PSE march. Memory per solve is < 0.2 GB (guarded at 0.9 GB).
"""
import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import lst_local as L

CASE = Path(__file__).resolve().parent
FREQ_HZ = np.arange(60e3, 700e3 + 1, 10e3)
N_COLLOC = 81
MAP_L = 2.0
N_MARKER = 10.0
_D = None
_CHARGE = None


def apply_charge(d, k, temperature_k, rho):
    """Model sensitivity, not validated. See charge_model.json for the formula."""
    m = _CHARGE
    if m is None:
        return temperature_k, rho
    x = float(d["x_m"][k])
    if not (m["patch_x_start_m"] <= x <= m["patch_x_end_m"]):
        return temperature_k, rho
    y = d["y_m"]
    eps = m["decay_height_over_delta99"] * float(d["delta99_nd"][k] / d["Runit_per_m"])
    tw = float(d["T_wall_extrap"][k] * d["T_inf_K"])
    dT = m["wall_temperature_rise_fraction"] * tw * np.exp(-(y / eps) ** 2)
    t_new = temperature_k + dT
    return t_new, rho * temperature_k / t_new   # constant pressure across the layer


def one(args):
    k, f, n, map_L = args
    d = _D
    t = d["T_K"][k]
    r = d["rho"][k] * float(d["rho_inf_kg_m3"])
    t, r = apply_charge(d, k, t, r)
    rep = {}
    g = L.spatial_growth_rate(d["y_m"], d["u"][k] * float(d["U_inf_m_s"]), t, r, float(d["M_e"][k]), f,
                              wall="adiabatic", n=n, map_L=map_L, report=rep)
    return k, f, n, map_L, g, rep


def _init(prof, charge):
    global _D, _CHARGE
    _D = dict(np.load(prof, allow_pickle=True))
    _CHARGE = charge


def benchmark():
    """Operator check vs Ahmed, Jossy & Gupta (arXiv:2502.08091) case M1: M=4.5,
    Re_delta*=10000, alpha=2.25, published temporal omega = 2.049 + 0.0247i with T'=0 at the wall."""
    bf = L.ahmed_base_flow()
    out = {"published": [2.049, 0.0247]}
    for n in (81, 121):
        vals = L.temporal_modes(bf["y"], bf["u"], bf["T"], 2.25, 10000.0, 4.5, 0.7, 1.8,
                                wall="isothermal", n=n, map_L=2.0, adiabatic_mean=True)
        vals = vals[np.isfinite(vals)]
        c = vals.real / 2.25
        ok = (c > 0.5) & (c < 1.05) & (np.abs(vals.imag) < 0.5)
        best = vals[ok][np.argmax(vals[ok].imag)] if ok.any() else None
        out[f"n{n}"] = None if best is None else [float(best.real), float(best.imag)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profiles", default="Wksp/dnc_5/profiles.npz")
    ap.add_argument("--out", default="Wksp/dnc_5/growth_rate.npz")
    ap.add_argument("--charge-model", default=None)
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--skip-checks", action="store_true")
    a = ap.parse_args()
    prof, out = CASE / a.profiles, CASE / a.out
    charge = json.loads((CASE / a.charge_model).read_text()) if a.charge_model else None
    report_path = out.with_name(out.stem + "_report.json")
    t0 = time.time()
    _init(prof, charge)
    d = _D
    ns = d["x_m"].size
    report = {"profiles": str(a.profiles), "charge_model": a.charge_model,
              "n_collocation": N_COLLOC, "map_L": MAP_L}
    if not a.skip_checks:
        report["poisson_check"] = L.poisson_check()
        report["benchmark_temporal"] = benchmark()

    jobs = [(k, float(f), N_COLLOC, MAP_L) for k in range(ns) for f in FREQ_HZ]
    growth = np.full((ns, FREQ_HZ.size), np.nan)
    ar, ai, cph, res = (np.full_like(growth, np.nan) for _ in range(4))
    re_d, d99 = np.full(ns, np.nan), np.full(ns, np.nan)
    with Pool(a.workers, initializer=_init, initargs=(prof, charge)) as pool:
        for k, f, _n, _l, g, rep in pool.imap_unordered(one, jobs, chunksize=2):
            j = int(np.argmin(abs(FREQ_HZ - f)))
            growth[k, j] = g
            if rep.get("alpha") is not None:
                ar[k, j], ai[k, j] = rep["alpha"]
                cph[k, j], res[k, j] = rep["phase_speed"], rep["residual"]
            re_d[k], d99[k] = rep.get("reynolds_thickness", np.nan), rep.get("delta99_m", np.nan)
        gpk = np.where(np.isfinite(growth), growth, -np.inf)
        jpk = gpk.argmax(axis=1)
        peak_hz = FREQ_HZ[jpk]
        peak_sigma = growth[np.arange(ns), jpk]
        checks = []
        if not a.skip_checks:
            variants = ((61, 2.0), (81, 2.0), (121, 2.0), (81, 1.0), (81, 4.0))
            cj = [(k, float(peak_hz[k]), n, mL) for k in range(ns) for n, mL in variants]
            rows = {}
            for k, f, n, mL, g, _rep in pool.imap_unordered(one, cj):
                rows.setdefault(k, {"x_m": float(d["x_m"][k]), "f_hz": f})[f"n{n}_L{mL:g}"] = \
                    None if not np.isfinite(g) else round(float(g), 4)
            checks = [rows[k] for k in sorted(rows)]
            report["resolution_check"] = checks

    x = d["x_m"]
    sig = np.where(np.isfinite(growth), np.maximum(growth, 0.0), 0.0)
    nf = np.zeros_like(sig)
    for k in range(1, ns):
        nf[k] = nf[k - 1] + 0.5 * (sig[k] + sig[k - 1]) * (x[k] - x[k - 1])
    n_env = nf.max(axis=1)
    source = "local-lst-charged" if charge else "local-lst"
    np.savez(
        out, source=np.array(source),
        readme=np.array(
            "Local parallel-flow compressible LST (lst_local.py via run_lst.py) on " + str(a.profiles) + ". "
            "growth_per_m = -Im(alpha) [1/m], positive = amplified downstream; rows = stations (x_station, "
            "Reynolds-scaled; x_m in metres), columns = frequency_hz. alpha_*_nd are scaled by each station's "
            "delta99_m. 2D (beta=0) Mack/second mode, disturbance wall BC u'=v'=0, dT'/dy=0. NaN = no discrete "
            "mode passed the filter (phase speed 0.55-0.98 U_e (c~1 continuum excluded), residual<1e-3). n_factor integrates max(sigma,0) "
            "from the first station only, so it is a lower bound. Not the 229 kHz engineering sketch. "
            "Base flow not grid-converged." + (" CHARGED: model sensitivity, not validated." if charge else "")),
        frequency_hz=FREQ_HZ, x_station=d["x_nd"], x_m=x, growth_per_m=growth,
        alpha_r_nd=ar, alpha_i_nd=ai, phase_speed=cph, residual=res,
        delta99_m=d99, reynolds_delta99=re_d, n_factor=nf, n_envelope=n_env,
        peak_hz=peak_hz, peak_growth_per_m=peak_sigma, n_collocation=N_COLLOC, map_L=MAP_L,
        wall_bc=np.array("adiabatic: u'=v'=0, dT'/dy=0"), prandtl=0.72, sutherland_C_K=110.4, beta=0.0,
    )
    above = np.flatnonzero(n_env >= N_MARKER)
    onset = None
    if above.size:
        k = above[0]
        onset = float(x[k - 1] + (N_MARKER - n_env[k - 1]) / (n_env[k] - n_env[k - 1]) * (x[k] - x[k - 1])) if k else float(x[0])
    report.update({"source": source, "x_m": x.tolist(), "peak_hz": peak_hz.tolist(),
                   "peak_growth_per_m": [None if not np.isfinite(v) else float(v) for v in peak_sigma],
                   "n_envelope": n_env.tolist(), "max_N": float(n_env.max()),
                   "freq_of_max_N_hz": float(FREQ_HZ[int(np.argmax(nf[-1]))]),
                   "onset_m_at_N_marker": onset, "N_marker": N_MARKER, "elapsed_s": round(time.time() - t0, 1)})
    report_path.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "resolution_check"}, indent=1))
    if checks:
        print(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
