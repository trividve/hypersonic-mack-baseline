#!/usr/bin/env python3
"""Post-process local-LST outputs (no eigenvalues are computed or edited here).

    python postprocess_lst.py charge-model   # writes Wksp/dnc_5/charge_model.json (before the charged run)
    python postprocess_lst.py uncharged      # onset.json, growth_curve.png, n_factor.png
    python postprocess_lst.py mesh           # mesh_stability_check.json (fine vs coarse)
    python postprocess_lst.py charged        # charge_comparison.json, charge_comparison.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CASE = Path(__file__).resolve().parent
D5 = CASE / "Wksp" / "dnc_5"
DC = CASE / "Wksp" / "dnc_5_coarse"
N_MARKER = 10.0
LABEL = "model sensitivity, not validated"


def load(path):
    d = dict(np.load(path, allow_pickle=False))
    if str(d["source"]) not in ("local-lst", "local-lst-charged"):
        raise SystemExit(f"{path} is not a local-LST result (source={d['source']}); refusing.")
    return d


def onset_x(x, n_env):
    above = np.flatnonzero(n_env >= N_MARKER)
    if not above.size:
        return None
    k = above[0]
    if k == 0:
        return float(x[0])
    return float(x[k - 1] + (N_MARKER - n_env[k - 1]) / (n_env[k] - n_env[k - 1]) * (x[k] - x[k - 1]))


def summary(d):
    x, n_env = d["x_m"], d["n_envelope"]
    k_mid = int(np.argmin(abs(x - 0.30)))
    j_n = int(np.argmax(d["n_factor"][-1]))
    return {
        "x_m": x.tolist(),
        "peak_hz_per_station": d["peak_hz"].tolist(),
        "peak_growth_per_m_per_station": [None if not np.isfinite(v) else float(v) for v in d["peak_growth_per_m"]],
        "n_envelope": n_env.tolist(),
        "max_N": float(n_env.max()),
        "frequency_of_max_N_hz": float(d["frequency_hz"][j_n]),
        "x_peak_m": float(x[k_mid]),
        "peak_frequency_hz": float(d["peak_hz"][k_mid]),
        "onset_m": onset_x(x, n_env),
    }


def cmd_charge_model():
    model = {
        "label": LABEL,
        "type": "localized wall-temperature rise (surrogate for a heated / charged surface patch)",
        "formula": ("T_c(x,y) = T(x,y) + A * T_w(x) * exp(-(y / (c * delta99(x)))**2) for x_start <= x <= x_end; "
                    "rho_c = rho * T / T_c (pressure unchanged across the layer); u(y) unchanged; "
                    "outside the patch the profile is untouched. dT_c/dy = 0 at the wall, so the mean flow stays "
                    "compatible with the adiabatic disturbance BC."),
        "wall_temperature_rise_fraction": 0.05,
        "decay_height_over_delta99": 0.2,
        "patch_x_start_m": 0.20,
        "patch_x_end_m": 0.40,
        "approx_wall_temperature_rise_K": 0.05 * 1810.0,
        "applied_to": "profiles.npz (fine 300x150) before local LST; the base flow itself is NOT re-solved",
        "what_it_is_not": ("Not a plasma, electrostatic or EHD model; no charge enters the BROADCAST card. "
                           "A crude stand-in to test how sensitive the local Mack-mode growth is to a near-wall "
                           "thermal change over one patch."),
        "implemented_in": "run_lst.py: apply_charge()",
    }
    (D5 / "charge_model.json").write_text(json.dumps(model, indent=2) + "\n")
    print(json.dumps(model, indent=2))


def cmd_uncharged():
    d = load(D5 / "growth_rate.npz")
    wall = json.loads((D5 / "wall_condition.json").read_text())
    s = summary(d)
    onset = {
        "source": "local-lst",
        "N_marker": N_MARKER,
        "N_marker_note": "N=10 is a calibration choice (quiet-tunnel/flight-like assumption), not a measured transition.",
        "onset_m": s["onset_m"],
        "wall": wall["condition"],
        "wall_temperature_K": wall.get("wall_temperature_K"),
        "peak_frequency_hz": s["peak_frequency_hz"],
        "x_peak_m": s["x_peak_m"],
        "max_N": s["max_N"],
        "frequency_of_max_N_hz": s["frequency_of_max_N_hz"],
        "x_m": s["x_m"],
        "n_envelope": s["n_envelope"],
        "peak_hz_per_station": s["peak_hz_per_station"],
        "method": ("N(f, x) = integral of max(sigma(f, x), 0) dx (trapezoid over the profile stations, starting at the "
                   "first station x_m[0]), envelope = max over f. Lower bound because growth upstream of x_m[0] is not counted."),
        "caveats": "Local parallel-flow LST, 2D, adiabatic, no charge. Base flow not grid-converged. Not the 229 kHz sketch.",
    }
    (D5 / "onset.json").write_text(json.dumps(onset, indent=2) + "\n")
    f = d["frequency_hz"] / 1e3
    fig, ax = plt.subplots(figsize=(8, 5))
    for k, x in enumerate(d["x_m"]):
        ax.plot(f, d["growth_per_m"][k], label=f"x = {x:.2f} m")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("frequency [kHz]")
    ax.set_ylabel("spatial growth rate -alpha_i [1/m]")
    ax.set_title("Local LST, Mach 4.5 flat plate, adiabatic wall, uncharged (source: local-lst)")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(D5 / "growth_curve.png", dpi=130)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    for j in range(0, f.size, 2):
        ax.plot(d["x_m"], d["n_factor"][:, j], color="0.75", lw=0.8)
    ax.plot(d["x_m"], d["n_envelope"], "k-o", lw=2, label="N envelope")
    ax.axhline(N_MARKER, color="r", ls="--", label="N = 10 (calibration choice, not measured)")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("N factor (from first station)")
    ax.set_title("N-factor envelope, local LST (lower bound)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(D5 / "n_factor.png", dpi=130)
    plt.close(fig)
    print(json.dumps(onset, indent=2))


def cmd_mesh():
    fine, coarse = load(D5 / "growth_rate.npz"), load(DC / "growth_rate.npz")
    sf, sc = summary(fine), summary(coarse)
    kc = int(np.argmin(abs(coarse["x_m"] - sf["x_peak_m"])))
    move = abs(sc["peak_hz_per_station"][kc] - sf["peak_frequency_hz"]) / sf["peak_frequency_hz"]
    out = {
        "source": "local-lst",
        "fine": {"grid": "300x150", **sf},
        "coarse": {"grid": "150x75", "x_compare_m": float(coarse["x_m"][kc]),
                   "peak_frequency_at_compare_hz": sc["peak_hz_per_station"][kc], **sc},
        "peak_frequency_relative_change": move,
        "max_N_fine": sf["max_N"], "max_N_coarse": sc["max_N"],
        "note": "Frequency grid is 10 kHz, so peak-frequency changes below ~10 kHz are not resolved.",
    }
    out["sentence"] = (f"Near x = {sf['x_peak_m']:.2f} m the most amplified frequency is "
                       f"{sf['peak_frequency_hz']/1e3:.0f} kHz on 300x150 and "
                       f"{sc['peak_hz_per_station'][kc]/1e3:.0f} kHz on 150x75 ({100*move:.0f}% change, 10 kHz bins). "
                       f"Max N is {sf['max_N']:.2f} (fine) vs {sc['max_N']:.2f} (coarse). The base flow is not grid-converged.")
    (D5 / "mesh_stability_check.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out["sentence"])


def cmd_charged():
    un, ch = load(D5 / "growth_rate.npz"), load(D5 / "growth_rate_charged.npz")
    model = json.loads((D5 / "charge_model.json").read_text())
    su, sc = summary(un), summary(ch)
    out = {
        "label": LABEL,
        "charge_model": "charge_model.json",
        "uncharged": {k: su[k] for k in ("peak_hz_per_station", "peak_growth_per_m_per_station", "max_N", "onset_m")},
        "charged": {k: sc[k] for k in ("peak_hz_per_station", "peak_growth_per_m_per_station", "max_N", "onset_m")},
        "x_m": su["x_m"],
        "patch_m": [model["patch_x_start_m"], model["patch_x_end_m"]],
        "N_marker": N_MARKER,
        "N_marker_note": "calibration choice, not measured transition",
    }
    def fmt(v):
        return "not reached" if v is None else f"{v:.3f} m"
    inside = [k for k, x in enumerate(su["x_m"]) if model["patch_x_start_m"] <= x <= model["patch_x_end_m"]]
    rows = "; ".join(f"x={su['x_m'][k]:.2f} m: {su['peak_hz_per_station'][k]/1e3:.0f} -> {sc['peak_hz_per_station'][k]/1e3:.0f} kHz, "
                     f"sigma_max {su['peak_growth_per_m_per_station'][k]:.2f} -> {sc['peak_growth_per_m_per_station'][k]:.2f} 1/m"
                     for k in inside)
    out["sentence"] = (f"Patch {model['patch_x_start_m']}-{model['patch_x_end_m']} m, wall-temperature rise "
                       f"{100*model['wall_temperature_rise_fraction']:.0f}% of T_w. Peak frequency / max growth inside the patch: {rows}. "
                       f"Max N {su['max_N']:.2f} uncharged vs {sc['max_N']:.2f} charged; N=10 onset {fmt(su['onset_m'])} vs {fmt(sc['onset_m'])}.")
    (D5 / "charge_comparison.json").write_text(json.dumps(out, indent=2) + "\n")
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
    f = un["frequency_hz"] / 1e3
    for k in inside:
        l, = axs[0].plot(f, un["growth_per_m"][k], label=f"x={su['x_m'][k]:.2f} uncharged")
        axs[0].plot(f, ch["growth_per_m"][k], "--", color=l.get_color(), label=f"x={su['x_m'][k]:.2f} charged")
    axs[0].axhline(0, color="k", lw=0.6)
    axs[0].set_xlabel("frequency [kHz]"); axs[0].set_ylabel("-alpha_i [1/m]"); axs[0].legend(fontsize=7)
    axs[0].set_title("Growth inside the patch")
    axs[1].plot(su["x_m"], su["n_envelope"], "k-o", label="uncharged")
    axs[1].plot(sc["x_m"], sc["n_envelope"], "r--s", label="charged (model)")
    axs[1].axvspan(*out["patch_m"], color="orange", alpha=0.2, label="patch")
    axs[1].set_xlabel("x [m]"); axs[1].set_ylabel("N envelope"); axs[1].legend()
    fig.suptitle("Charged vs uncharged: model sensitivity, not validated")
    fig.tight_layout()
    fig.savefig(D5 / "charge_comparison.png", dpi=130)
    plt.close(fig)
    print(out["sentence"])


if __name__ == "__main__":
    {"charge-model": cmd_charge_model, "uncharged": cmd_uncharged,
     "mesh": cmd_mesh, "charged": cmd_charged}[sys.argv[1]]()
