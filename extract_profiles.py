#!/usr/bin/env python3
"""Extract wall-normal base-flow profiles from the converged BROADCAST state.

Input : Wksp/dnc_5/state_atcenter_ite10.dat  (Tecplot ASCII, POINT, I=300 J=150,
        variables X Y ro rou rov row roe, I index fastest = streamwise).
        Written by BROADCAST_npz.py (cell-centre values, first row is the first
        cell centre above the wall, NOT the wall itself).
Output: Wksp/dnc_5/profiles.npz  (see the 'readme' string stored inside it).

Nondimensionalisation (card_bl2d_fv_npz.py, stateref='m0_runit_t0'):
  rho_ref = rho_inf, V_ref = U_inf, T_ref = T_inf, L_ref = mu_inf/(rho_inf U_inf) = 1/Runit [m]
  => x_nd = x_m * Runit  ("Reynolds-scaled" x; x_nd is also the local Re_x),
     y_nd = y_m * Runit,
     u = U/U_inf, rho = rho/rho_inf, T = T/T_inf,
     p = p/(rho_inf U_inf^2) = rho T /(gamma M^2),
     roe = rho E / (rho_inf U_inf^2) with E = e + |u|^2/2.

Usage: python extract_profiles.py [state.dat] [out.npz] [xini_m]
       (coarse card: python extract_profiles.py Wksp/dnc_5_coarse/state_atcenter_ite10.dat Wksp/dnc_5_coarse/profiles.npz 0.012)
"""
import json
import sys
from pathlib import Path

import numpy as np

CASE = Path(__file__).resolve().parent
STATE = CASE / "Wksp" / "dnc_5" / "state_atcenter_ite10.dat"
OUT = CASE / "Wksp" / "dnc_5" / "profiles.npz"

# Physical constants from card_bl2d_fv_npz.py; Mach/T0/Runit from the state sidecar.
GAMMA, RGAS, PR = 1.4, 287.1, 0.72
MU_SUTH, T_SUTH, C_SUTH = 1.716e-5, 273.15, 110.4
PLATE_START_M, PLATE_LENGTH_M = 0.0060, 0.59
STATIONS_M = np.array([0.08, 0.13, 0.18, 0.23, 0.28, 0.33, 0.38, 0.43, 0.48, 0.53])


def trap(f, x):
    """Trapezoid rule (works on numpy 1.x and 2.x)."""
    return float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(x)))


def sutherland(t_k):
    return MU_SUTH * (t_k / T_SUTH) ** 1.5 * (T_SUTH + C_SUTH) / (t_k + C_SUTH)


def read_tecplot(path):
    im = jm = None
    rows = []
    with open(path) as fh:
        for line in fh:
            s = line.strip()
            if s.upper().startswith("ZONE"):
                parts = s.replace(",", " ").replace("=", " ").split()
                im = int(parts[parts.index("I") + 1])
                jm = int(parts[parts.index("J") + 1])
                continue
            if not s or s[0].isalpha() or s[0] == '"':
                continue
            rows.append([float(v) for v in s.split()])
    data = np.asarray(rows)
    assert data.shape[0] == im * jm, (data.shape, im, jm)
    # POINT ordering, I fastest -> reshape (jm, im) then transpose to [i, j]
    fields = {name: data[:, k].reshape(jm, im).T
              for k, name in enumerate(["x", "y", "ro", "rou", "rov", "row", "roe"])}
    return im, jm, fields


def main():
    state = Path(sys.argv[1]) if len(sys.argv) > 1 else STATE
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
    plate_start = float(sys.argv[3]) if len(sys.argv) > 3 else PLATE_START_M
    side = state.with_suffix(".json")
    meta = json.loads(side.read_text()) if side.is_file() else {"Mach": 4.5, "T0": 400.0, "Runit": 3.4e6}
    mach, t_inf, runit = float(meta["Mach"]), float(meta["T0"]), float(meta["Runit"])
    u_inf = mach * np.sqrt(GAMMA * RGAS * t_inf)
    mu_inf = sutherland(t_inf)
    rho_inf = runit * mu_inf / u_inf
    p_inf = rho_inf * RGAS * t_inf

    im, jm, f = read_tecplot(state)
    x, y = f["x"], f["y"]
    rho = f["ro"]
    u = f["rou"] / rho
    v = f["rov"] / rho
    e_tot = f["roe"] / rho
    T = GAMMA * (GAMMA - 1.0) * mach ** 2 * (e_tot - 0.5 * (u ** 2 + v ** 2))
    p = rho * T / (GAMMA * mach ** 2)

    # sanity: x is uniform per column, y identical across columns
    assert np.allclose(x, x[:, :1]), "x varies along a column"
    assert np.allclose(y, y[:1, :]), "y varies along a row"
    x1 = x[:, 0]
    y1 = y[0, :]
    dx = np.gradient(x1)

    idx = np.array([int(np.argmin(abs(x1 / runit - xm))) for xm in STATIONS_M])
    ns = idx.size

    def col(a):
        return a[idx, :]

    def ddx(a):  # streamwise derivative (2nd-order central on the uniform x grid), nondim
        return np.gradient(a, x1, axis=0)[idx, :]

    U, V, TT, R, P = col(u), col(v), col(T), col(rho), col(p)
    # wall-normal derivatives on the stretched y grid
    dUdy = np.gradient(U, y1, axis=1)
    dTdy = np.gradient(TT, y1, axis=1)

    # integral / edge quantities per station
    edge = {k: np.zeros(ns) for k in ["U_e", "T_e", "rho_e", "M_e", "delta99_nd", "delta_star_nd",
                                       "theta_nd", "T_wall_extrap", "Re_delta_star", "Re_x_local",
                                       "blasius_length_nd", "R_blasius"]}
    for k in range(ns):
        t_out = np.median(TT[k, -20:])
        span = TT[k, 0] - t_out
        cooled = np.flatnonzero((TT[k] - t_out) / span < 0.02)
        j_th = cooled[0] if cooled.size else jm // 2
        band = slice(j_th, min(jm, int(j_th * 1.8) + 3))
        Ue, Te, re = np.median(U[k, band]), np.median(TT[k, band]), np.median(R[k, band])
        hit = np.flatnonzero(U[k] >= 0.99 * Ue)
        d99 = y1[hit[0]] if hit.size else np.nan
        yw = np.r_[0.0, y1]
        fu = np.r_[0.0, R[k] * U[k] / (re * Ue)]
        inside = yw <= 1.5 * d99
        dstar = trap((1 - fu)[inside], yw[inside])
        th = trap((fu * (1 - np.r_[0.0, U[k]] / Ue))[inside], yw[inside])
        # quadratic extrapolation of T to y=0 (adiabatic wall -> dT/dy ~ 0)
        c = np.polyfit(y1[:3], TT[k, :3], 2)
        edge["T_wall_extrap"][k] = np.polyval(c, 0.0)
        edge["U_e"][k], edge["T_e"][k], edge["rho_e"][k] = Ue, Te, re
        edge["M_e"][k] = mach * Ue / np.sqrt(Te)
        edge["delta99_nd"][k], edge["delta_star_nd"][k], edge["theta_nd"][k] = d99, dstar, th
        nu_e = sutherland(Te * t_inf) / mu_inf / re / Ue  # nondim kinematic viscosity / (U_e) in L_ref units
        edge["Re_delta_star"][k] = dstar / nu_e
        edge["Re_x_local"][k] = x1[idx[k]] / nu_e  # x from the grid origin, edge viscosity
        edge["blasius_length_nd"][k] = np.sqrt(nu_e * x1[idx[k]])
        edge["R_blasius"][k] = np.sqrt(edge["Re_x_local"][k])

    readme = (
        "profiles.npz - wall-normal base-flow profiles of the converged laminar Mach 4.5 flat-plate "
        "BROADCAST solution (state_atcenter_ite10.dat, 300x150, adiabatic wall, no charge). "
        "Arrays with shape (n_station, jm) are profiles; (n_station,) are per-station scalars. "
        "x_nd, y_nd are REYNOLDS-SCALED lengths: x_nd = x[m]*Runit, y_nd = y[m]*Runit (L_ref = 1/Runit m). "
        "x_nd is measured from the grid origin; the inflow boundary sits at x = xini (plate_start_m; 0.006 m fine, 0.012 m coarse). "
        "y_nd are cell-centre heights; the wall (y=0) is NOT included, the first point is the first cell centre. "
        "u, v scaled by U_inf; T by T_inf (T_K = T*T_inf); rho by rho_inf; p by rho_inf*U_inf^2 (p = rho*T/(gamma*M^2)). "
        "dU_dy, dT_dy are d/dy_nd; dU_dx, dV_dx, dT_dx, drho_dx are d/dx_nd (central differences on the 300-pt x grid) "
        "for non-parallel / PSE use. Edge quantities from the band just above the thermal layer. "
        "Base flow is not grid-converged (300x150 vs 150x75 thickness gap noted in mesh_check.json)."
    )
    np.savez(
        out,
        readme=np.array(readme),
        source_state=np.array(str(state.name)),
        x_nd=x1[idx], x_m=x1[idx] / runit, i_index=idx,
        y_nd=y1, y_m=y1 / runit,
        u=U, v=V, T=TT, T_K=TT * t_inf, rho=R, p=P,
        dU_dy=dUdy, dT_dy=dTdy,
        dU_dx=ddx(u), dV_dx=ddx(v), dT_dx=ddx(T), drho_dx=ddx(rho),
        Mach=mach, T_inf_K=t_inf, Runit_per_m=runit, U_inf_m_s=u_inf, rho_inf_kg_m3=rho_inf,
        p_inf_Pa=p_inf, mu_inf_Pa_s=mu_inf, gamma=GAMMA, Prandtl=PR, R_gas=RGAS,
        sutherland_C_K=C_SUTH, plate_start_m=plate_start, wall="adiabatic",
        **edge,
    )
    summary = {
        "x_m": (x1[idx] / runit).round(4).tolist(),
        "delta99_mm": (edge["delta99_nd"] / runit * 1e3).round(3).tolist(),
        "Re_delta_star": edge["Re_delta_star"].round(0).tolist(),
        "T_wall_K": (edge["T_wall_extrap"] * t_inf).round(1).tolist(),
        "M_e": edge["M_e"].round(3).tolist(),
        "first_cell_y_um": float(y1[0] / runit * 1e6),
        "points_in_delta99": [int(np.sum(y1 <= d)) for d in edge["delta99_nd"]],
    }
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
