#!/usr/bin/env python3
"""Compressible local linear stability on one wall-normal profile.

The disturbance is exp(i alpha x - i omega t). A positive growth rate is
-Im(alpha) per meter: the wave grows as it travels downstream.

The linearized equations follow the parallel-flow form written out by
Ahmed, Jossy, and Gupta, arXiv:2502.08091, equations (7a)-(7d), which
match Malik's compressible operator. Pressure is scaled by rho_e R T_e,
so the base pressure is 1 and the base density is 1/T.

Their published Mach 4.5 digit (alpha = 2.25, omega = 2.049 + 0.0247 i)
uses an isothermal disturbance on a wall held at the recovery temperature.
An adiabatic wall instead uses a zero heat-flux disturbance, dT'/dy = 0.
Those are different boundary conditions. A match to that digit checks the
operator; it does not validate an adiabatic-wall growth rate.
"""

from __future__ import annotations

import numpy as np
import psutil
from scipy.integrate import solve_ivp
from scipy.linalg import eig
from scipy.optimize import brentq

GAMMA = 1.4
RGAS = 287.1
RSS_LIMIT = 900_000_000
PHASE_MAX = 0.98  # upper phase-speed bound for the Mack-mode filter


class LstMemoryError(MemoryError):
    """One profile used more than the allowed memory."""


def _guard(where):
    rss = psutil.Process().memory_info().rss
    if rss > RSS_LIMIT:
        raise LstMemoryError(f"{where} RSS {rss / 1e9:.3f} GB exceeds 0.9 GB")
    return rss


def chebyshev(n):
    """n points from +1 down to -1, and the derivative matrix d/ds."""
    if n < 4:
        raise ValueError("need at least 4 Chebyshev points")
    j = np.arange(n, dtype=float)
    s = np.cos(np.pi * j / (n - 1))
    c = np.ones(n)
    c[0] = 2.0
    c[-1] = 2.0
    c *= (-1.0) ** j
    gap = np.subtract.outer(s, s)
    deriv = np.outer(c, 1.0 / c) / (gap + np.eye(n))
    deriv[np.diag_indices(n)] -= deriv.sum(axis=1)
    return s, deriv


def wall_normal_operators(n, map_L):
    """Rational map. Index 0 is the freestream at infinity. The last index is the wall."""
    s, ds = chebyshev(n)
    dsdy = np.zeros(n)
    y = np.full(n, np.inf)
    finite = np.abs(s - 1.0) > 1e-13
    one_minus = 1.0 - s[finite]
    dsdy[finite] = one_minus ** 2 / (2.0 * map_L)
    y[finite] = map_L * (1.0 + s[finite]) / one_minus
    dy = dsdy[:, None] * ds
    dyy = dy @ dy
    return y, dy, dyy, n - 1, 0


def _put(mat, eq, var, block):
    mat[eq::4, var::4] += block


def _diag(values):
    return np.diag(np.asarray(values, dtype=np.complex128))


def split_operators(u, uy, temperature, ty, re_number, mach, prandtl, sutherland_s, dy):
    """Return S0, S1, S2, B0 such that (S0 + alpha S1 + alpha**2 S2 - i omega B0) q = 0."""
    n = u.size
    g = np.maximum(temperature, 1e-8)
    fp = uy
    gp = ty
    mu = g ** 1.5 * (1.0 + sutherland_s) / (g + sutherland_s)
    mu_t = (
        1.5 * np.sqrt(g) * (1.0 + sutherland_s) / (g + sutherland_s)
        - g ** 1.5 * (1.0 + sutherland_s) / (g + sutherland_s) ** 2
    )
    pressure_coef = g / (GAMMA * mach ** 2)
    viscous = g / re_number
    heat = GAMMA * g / (prandtl * re_number)
    dissipation = GAMMA * (GAMMA - 1.0) * mach ** 2 / re_number * g * fp
    eye = np.eye(n)
    zero = np.zeros((4 * n, 4 * n), dtype=np.complex128)
    s0 = zero.copy()
    s1 = zero.copy()
    s2 = zero.copy()
    b0 = zero.copy()

    # Continuity. The unknown slot 2 is pressure; this row is the continuity equation.
    _put(s0, 2, 1, _diag(1.0 / g) @ dy - _diag(gp / g ** 2))
    _put(s1, 2, 0, _diag(1j / g))
    _put(s1, 2, 2, _diag(1j * u / g))
    _put(s1, 2, 3, _diag(-1j * u / g ** 2))
    _put(b0, 2, 2, _diag(1.0 / g))
    _put(b0, 2, 3, _diag(-1.0 / g ** 2))

    # Streamwise momentum.
    shear_temperature = dy @ _diag(mu_t * fp)
    _put(s0, 0, 1, _diag(fp))
    _put(s0, 0, 0, -_diag(viscous) @ (dy @ _diag(mu) @ dy))
    _put(s0, 0, 3, -_diag(viscous) @ shear_temperature)
    _put(s1, 0, 0, _diag(1j * u))
    _put(s1, 0, 2, _diag(1j * pressure_coef))
    _put(
        s1,
        0,
        1,
        -_diag(viscous) @ (1j * dy @ _diag(mu) - (2.0 / 3.0) * 1j * _diag(mu) @ dy),
    )
    _put(s2, 0, 0, _diag((4.0 / 3.0) * viscous * mu))

    # Wall-normal momentum.
    _put(s0, 1, 2, _diag(pressure_coef) @ dy)
    _put(s0, 1, 1, -_diag(viscous) @ ((4.0 / 3.0) * dy @ _diag(mu) @ dy))
    _put(s1, 1, 1, _diag(1j * u))
    _put(
        s1,
        1,
        0,
        -_diag(viscous) @ (1j * _diag(mu) @ dy - (2.0 / 3.0) * 1j * dy @ _diag(mu)),
    )
    _put(s1, 1, 3, -_diag(viscous) @ _diag(1j * mu_t * fp))
    _put(s2, 1, 1, _diag(viscous * mu))

    # Energy. The paper's form is the temperature equation multiplied by g = 1/rho.
    _put(s0, 3, 1, _diag(gp) + _diag(g * (GAMMA - 1.0)) @ dy)
    _put(
        s0,
        3,
        3,
        -_diag(heat) @ (dy @ _diag(mu) @ dy + dy @ _diag(mu_t * gp))
        - _diag(dissipation * mu_t * fp),
    )
    _put(s0, 3, 0, -_diag(2.0 * dissipation * mu) @ dy)
    _put(s1, 3, 3, _diag(1j * u))
    _put(s1, 3, 0, _diag(1j * g * (GAMMA - 1.0)))
    _put(s1, 3, 1, -_diag(2.0 * dissipation * mu * 1j))
    _put(s2, 3, 3, _diag(heat * mu))

    _put(b0, 0, 0, eye)
    _put(b0, 1, 1, eye)
    _put(b0, 3, 3, eye)
    return s0, s1, s2, b0


def _clear(mats, row):
    for mat in mats:
        mat[row, :] = 0.0


def apply_wall(s0, s1, s2, b0, dy, wall, far, wall_condition):
    """No-slip. Adiabatic means dT'/dy = 0. Isothermal means T' = 0. Far field decays."""
    n = dy.shape[0]
    for node in (wall, far):
        for slot in (0, 1):
            row = 4 * node + slot
            _clear((s0, s1, s2, b0), row)
            s0[row, row] = 1.0
        row = 4 * node + 3
        _clear((s0, s1, s2, b0), row)
        if node == wall and wall_condition == "adiabatic":
            s0[row, 3::4] = dy[node, :]
        else:
            s0[row, row] = 1.0
    return n


def sample_profile(y_nodes, y_data, u_data, t_data, adiabatic_mean):
    """Interpolate a profile onto the collocation nodes. y_data is nondimensional."""
    order = np.argsort(y_data)
    y_data = np.asarray(y_data, dtype=float)[order]
    u_data = np.asarray(u_data, dtype=float)[order]
    t_data = np.asarray(t_data, dtype=float)[order]
    if y_data[0] > 0.0:
        y_data = np.r_[0.0, y_data]
        u_data = np.r_[0.0, u_data]
        t_data = np.r_[t_data[0], t_data]
    u_data = u_data.copy()
    t_data = t_data.copy()
    u_data[0] = 0.0
    uy = np.gradient(u_data, y_data)
    ty = np.gradient(t_data, y_data)
    if adiabatic_mean:
        ty[0] = 0.0
    finite = np.isfinite(y_nodes)
    ymax = float(y_data[-1])
    query = np.minimum(np.where(finite, y_nodes, ymax), ymax)
    u = np.interp(query, y_data, u_data)
    temperature = np.interp(query, y_data, t_data)
    du = np.interp(query, y_data, uy)
    dt = np.interp(query, y_data, ty)
    outer = (~finite) | (y_nodes > ymax)
    u[outer] = u_data[-1]
    temperature[outer] = t_data[-1]
    du[outer] = 0.0
    dt[outer] = 0.0
    wall = int(np.argmin(np.where(finite, y_nodes, np.inf)))
    u[wall] = 0.0
    return u, du, temperature, dt


def temporal_modes(y_data, u_data, t_data, alpha, re_number, mach, prandtl, sutherland_s,
                   wall="adiabatic", n=64, map_L=2.0, adiabatic_mean=True):
    """Eigenvalues omega for a real or complex streamwise wavenumber alpha."""
    _guard("before temporal assembly")
    y_nodes, dy, _dyy, wall_index, far_index = wall_normal_operators(n, map_L)
    u, uy, temperature, ty = sample_profile(y_nodes, y_data, u_data, t_data, adiabatic_mean)
    s0, s1, s2, b0 = split_operators(u, uy, temperature, ty, re_number, mach, prandtl, sutherland_s, dy)
    apply_wall(s0, s1, s2, b0, dy, wall_index, far_index, wall)
    matrix = s0 + alpha * s1 + (alpha ** 2) * s2
    mass = 1j * b0
    _guard("before temporal eig")
    values = eig(matrix, mass, left=False, right=False, check_finite=False)
    _guard("after temporal eig")
    return values


def spatial_modes(y_data, u_data, t_data, omega, re_number, mach, prandtl, sutherland_s,
                  wall="adiabatic", n=64, map_L=2.0, adiabatic_mean=True):
    """Eigenvalues alpha and a residual for each finite mode. omega is real and nondimensional."""
    _guard("before spatial assembly")
    y_nodes, dy, _dyy, wall_index, far_index = wall_normal_operators(n, map_L)
    u, uy, temperature, ty = sample_profile(y_nodes, y_data, u_data, t_data, adiabatic_mean)
    s0, s1, s2, b0 = split_operators(u, uy, temperature, ty, re_number, mach, prandtl, sutherland_s, dy)
    apply_wall(s0, s1, s2, b0, dy, wall_index, far_index, wall)
    a0 = s0 - 1j * omega * b0
    a1 = s1
    a2 = s2
    size = a0.shape[0]
    eye = np.eye(size, dtype=np.complex128)
    zero = np.zeros_like(a0)
    left = np.block([[a0, a1], [zero, eye]])
    right = np.block([[zero, -a2], [eye, zero]])
    _guard("before spatial eig")
    values, vectors = eig(left, right, left=False, right=True, check_finite=False)
    _guard("after spatial eig")
    residual = np.full(values.shape, np.inf)
    amplitude = vectors[:size, :]
    finite = np.isfinite(values)
    # Residuals are only needed for candidates the Mack-mode filter can accept.
    candidate = finite & (np.real(np.where(finite, values, 0)) > 0.15) & \
        (np.real(np.where(finite, values, 0)) <= 12.0) & (np.abs(np.imag(np.where(finite, values, 0))) <= 1.0)
    for index in np.flatnonzero(candidate):
        column = amplitude[:, index]
        norm = np.linalg.norm(column)
        if norm < 1e-14:
            continue
        column = column / norm
        mismatch = (a0 + values[index] * a1 + values[index] ** 2 * a2) @ column
        residual[index] = np.linalg.norm(mismatch)
    return values, residual


def choose_spatial_mode(values, residual):
    """Pick the downstream wave whose phase speed sits in the Mack-mode window."""
    best = None
    for alpha, resid in zip(values, residual):
        if not np.isfinite(alpha) or not np.isfinite(resid):
            continue
        if resid > 1e-3:
            continue
        if alpha.real <= 0.15 or alpha.real > 12.0:
            continue
        if abs(alpha.imag) > 1.0:
            continue
        phase = (0.0 + 0.0j)  # set below
        phase = None
        # omega is not known here; the caller filters phase speed.
        candidate = (alpha, resid)
        if best is None or alpha.imag < best[0].imag:
            best = candidate
    return best


def select_growth_mode(values, residual, omega):
    """Most unstable discrete mode with a Mach-wave phase speed and a small residual."""
    best = None
    for alpha, resid in zip(values, residual):
        if not np.isfinite(alpha) or resid > 1e-3:
            continue
        if alpha.real <= 0.15 or alpha.real > 12.0 or abs(alpha.imag) > 1.0:
            continue
        phase = omega / alpha.real
        # c ~ 1 is the free-stream entropy/vorticity continuum (alpha_i ~ 0 or spurious);
        # keep it out so it is never reported as a Mack-mode growth rate.
        if not (0.55 <= phase <= PHASE_MAX):
            continue
        if best is None or alpha.imag < best[0].imag:
            best = (alpha, float(resid), float(phase))
    return best


def delta99(y_m, u_ms):
    """Smallest height where the speed reaches 99 percent of the outer speed."""
    scales = layer_scales(y_m, u_ms, None, None)
    return scales["delta99_m"], scales["u_edge"]


def layer_scales(y_m, u_ms, temperature=None, rho=None):
    """Edge state just outside the hot layer, and the 99 percent thickness.

    A weak drift in the outer mesh can sit above the boundary layer. The edge
    speed is taken in a band just above the thermal layer when a temperature
    profile is supplied, so that drift is not mistaken for the layer edge.
    """
    order = np.argsort(np.asarray(y_m, dtype=float))
    y_m = np.asarray(y_m, dtype=float)[order]
    u_ms = np.asarray(u_ms, dtype=float)[order]
    temperature = None if temperature is None else np.asarray(temperature, dtype=float)[order]
    rho = None if rho is None else np.asarray(rho, dtype=float)[order]
    top = y_m >= 0.85 * y_m[-1]
    if temperature is None or np.count_nonzero(top) < 2:
        band = y_m >= 0.6 * y_m[-1]
        u_edge = float(np.median(u_ms[band])) if np.any(band) else float(u_ms[-1])
        t_edge = None if temperature is None else float(np.median(temperature[band]))
        rho_edge = None if rho is None else float(np.median(rho[band]))
        y_hi = float(y_m[-1])
    else:
        t_out = float(np.median(temperature[top]))
        t_wall = float(temperature[0])
        span = t_wall - t_out
        if abs(span) < 1e-8:
            return layer_scales(y_m, u_ms, None, rho)
        cooled = np.flatnonzero((temperature - t_out) / span < 0.05)
        y_thermal = float(y_m[cooled[0]]) if cooled.size else float(y_m[len(y_m) // 2])
        y_hi = min(float(y_m[-1]), max(2.2 * y_thermal, y_thermal + 1.0e-3))
        band = (y_m >= y_thermal) & (y_m <= y_hi)
        if np.count_nonzero(band) < 3:
            band = y_m >= y_thermal
        u_edge = float(np.median(u_ms[band]))
        t_edge = float(np.median(temperature[band]))
        rho_edge = None if rho is None else float(np.median(rho[band]))
    if u_edge <= 0.0:
        thickness = None
    else:
        hit = np.flatnonzero((u_ms >= 0.99 * u_edge) & (y_m <= y_hi))
        thickness = float(y_m[hit[0]]) if hit.size else None
    return {
        "delta99_m": thickness,
        "u_edge": u_edge,
        "T_edge": t_edge,
        "rho_edge": rho_edge,
    }


def spatial_growth_rate(y, u, temperature, rho, mach, frequency, wall="adiabatic",
                        prandtl=0.72, sutherland_s_kelvin=110.4, n=61, map_L=2.0,
                        report=None):
    """Spatial growth rate in 1/m for one profile.

    y is meters, u is m/s, temperature is kelvin, rho is kg/m^3.
    frequency is hertz. mach is the edge Mach number used in the equations.
    Positive means a small wave grows downstream.
    """
    y = np.asarray(y, dtype=float)
    u = np.asarray(u, dtype=float)
    temperature = np.asarray(temperature, dtype=float)
    rho = np.asarray(rho, dtype=float)
    scales = layer_scales(y, u, temperature, rho)
    thickness = scales["delta99_m"]
    u_edge = scales["u_edge"]
    if thickness is None or thickness <= 0.0 or u_edge <= 0.0:
        if report is not None:
            report["growth_per_m"] = None
            report["reason"] = "no 99 percent thickness"
        return np.nan
    t_edge = scales["T_edge"]
    rho_edge = scales["rho_edge"]
    if t_edge <= 0.0 or rho_edge <= 0.0:
        return np.nan
    mu_edge = _sutherland(t_edge, sutherland_s_kelvin)
    re_number = rho_edge * u_edge * thickness / mu_edge
    s_nd = sutherland_s_kelvin / t_edge
    y_nd = y / thickness
    u_nd = u / u_edge
    t_nd = temperature / t_edge
    omega = 2.0 * np.pi * float(frequency) * thickness / u_edge
    values, residual = spatial_modes(
        y_nd, u_nd, t_nd, omega, re_number, float(mach), prandtl, s_nd,
        wall=wall, n=n, map_L=map_L, adiabatic_mean=(wall == "adiabatic"),
    )
    chosen = select_growth_mode(values, residual, omega)
    if chosen is None:
        growth = np.nan
        alpha = None
        phase = None
        resid = None
    else:
        alpha, resid, phase = chosen
        growth = float(-alpha.imag / thickness)
    if report is not None:
        report.update({
            "growth_per_m": None if growth != growth else growth,
            "alpha": None if alpha is None else [alpha.real, alpha.imag],
            "phase_speed": phase,
            "residual": resid,
            "omega_nd": omega,
            "reynolds_thickness": re_number,
            "delta99_m": thickness,
            "u_edge_m_s": u_edge,
            "T_edge_K": t_edge,
            "rho_edge": rho_edge,
            "mach": float(mach),
            "wall": wall,
            "n": n,
            "map_L": map_L,
            "rss_bytes": psutil.Process().memory_info().rss,
        })
    return growth


def _sutherland(temperature_k, s_kelvin, mu_ref=1.716e-5, t_ref=273.15):
    return mu_ref * (temperature_k / t_ref) ** 1.5 * (t_ref + s_kelvin) / (temperature_k + s_kelvin)


def adiabatic_similarity(mach, prandtl=0.72, gamma=1.4, eta_max=12.0):
    """Chapman-Rubesin adiabatic plate. eta uses f''' + f f'' = 0.

    The repo finite-difference loop in SIM/similarityBL.py drops the
    denominator in the f update and its __main__ calls the function with
    the wrong arguments. This integrates the same ODE pair by shooting.
    """
    def blasius(_eta, state):
        return [state[1], state[2], -state[0] * state[2]]

    def f_edge(wall_curvature):
        sol = solve_ivp(blasius, (0.0, eta_max), [0.0, 0.0, wall_curvature],
                        rtol=1e-8, atol=1e-9, dense_output=True)
        return sol.y[1, -1] - 1.0, sol

    lo, hi = 0.3, 0.7
    if f_edge(lo)[0] * f_edge(hi)[0] > 0.0:
        return None
    curvature = brentq(lambda value: f_edge(value)[0], lo, hi, xtol=1e-10)
    _mismatch, flow = f_edge(curvature)
    # Static temperature ratio. At Pr = 1 this is the Crocco integral.
    # theta'' + Pr f theta' + Pr (gamma-1) M^2 (f'')^2 = 0, theta'(0) = 0, theta(inf) = 1.
    dissipation = prandtl * (gamma - 1.0) * mach ** 2

    def energy(eta, state):
        _theta, slope = state
        f_value, _fp_value, fpp_value = flow.sol(eta)
        second = -prandtl * f_value * slope - dissipation * fpp_value ** 2
        return [slope, second]

    def edge_temperature(wall_value):
        sol = solve_ivp(energy, (0.0, eta_max), [wall_value, 0.0], rtol=1e-8, atol=1e-9)
        return sol.y[0, -1] - 1.0

    if edge_temperature(1.2) * edge_temperature(8.0) > 0.0:
        return None
    theta_wall = brentq(edge_temperature, 1.2, 8.0, xtol=1e-10)
    eta = np.linspace(0.0, eta_max, 4001)
    sampled = flow.sol(eta)
    thermal = solve_ivp(energy, (0.0, eta_max), [theta_wall, 0.0], t_eval=eta, rtol=1e-8, atol=1e-9)
    if not thermal.success:
        return None
    temperature_ratio = thermal.y[0]
    recovery = 1.0 + 0.5 * (gamma - 1.0) * mach ** 2
    total = (temperature_ratio + 0.5 * (gamma - 1.0) * mach ** 2 * sampled[1] ** 2) / recovery
    return {
        "eta": eta,
        "f": sampled[0],
        "fp": sampled[1],
        "fpp": sampled[2],
        "g": total,
        "gp": thermal.y[1],
        "T_over_Te": temperature_ratio,
        "g_wall": float(total[0]),
        "fpp_wall": float(curvature),
        "eta_max": eta_max,
        "prandtl": prandtl,
        "mach": mach,
    }


def similarity_y(profile, x_m, temperature_edge, unit_reynolds, sutherland_s=110.4):
    """Map the similarity coordinate onto meters at one station."""
    temperature_ratio = profile["T_over_Te"]
    fp = profile["fp"]
    eta = profile["eta"]
    wall = float(temperature_ratio[0] * temperature_edge)
    chapman = np.sqrt(wall / temperature_edge) * (temperature_edge + sutherland_s) / (wall + sutherland_s)
    u_edge = profile["mach"] * np.sqrt(GAMMA * RGAS * temperature_edge)
    mu_edge = _sutherland(temperature_edge, sutherland_s)
    rho_edge = unit_reynolds * mu_edge / u_edge
    nu_edge = mu_edge / rho_edge
    scale = np.sqrt(u_edge / (2.0 * chapman * nu_edge * x_m))
    d_eta = np.diff(eta, prepend=eta[0])
    y_m = np.cumsum(temperature_ratio * d_eta) / scale
    y_m[0] = 0.0
    hit = np.flatnonzero(fp >= 0.99)
    thickness = float(y_m[hit[0]]) if hit.size else None
    return y_m, thickness, {
        "chapman": float(chapman),
        "u_edge_m_s": float(u_edge),
        "T_wall_K": wall,
        "scale_per_m": float(scale),
    }


def poisson_check(n=32):
    """-u'' = lambda u on [-1, 1] with u(ends)=0. First eigenvalue is (pi/2)^2."""
    _s, deriv = chebyshev(n)
    second = deriv @ deriv
    interior = -second[1:-1, 1:-1]
    values = np.sort(np.real(eig(interior, left=False, right=False, check_finite=False)))
    expected = (np.pi / 2.0) ** 2
    return {"lowest": float(values[0]), "expected": float(expected), "abs_error": float(abs(values[0] - expected))}


def ahmed_base_flow():
    """Mach 4.5 adiabatic mean flow, normalized by displacement thickness.

    Ahmed, Jossy, and Gupta hold the disturbance temperature at zero on a
    wall whose mean temperature is the recovery temperature. Pr = 0.7 and
    the Sutherland constant over T_e is 1.8, as in that paper.
    """
    profile = adiabatic_similarity(4.5, prandtl=0.7, eta_max=36.0)
    if profile is None:
        return None
    temperature_ratio = profile["T_over_Te"]
    fp = profile["fp"]
    eta = profile["eta"]
    d_eta = np.diff(eta, prepend=eta[0])
    integrand = temperature_ratio - fp
    delta_scale = np.cumsum(integrand * d_eta)
    y_scale = np.cumsum(temperature_ratio * d_eta)
    delta_star = float(delta_scale[-1])
    y_nd = y_scale / delta_star
    # Keep the region that contains the layer and a stretch of freestream.
    keep = y_nd <= 40.0
    return {
        "y": y_nd[keep],
        "u": fp[keep],
        "T": temperature_ratio[keep],
        "delta_star_scale": delta_star,
        "T_wall_over_Te": float(temperature_ratio[0]),
        "g_wall": profile["g_wall"],
    }
