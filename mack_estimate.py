#!/usr/bin/env python3
"""ENGINEERING SKETCH ONLY (the "229 kHz curve"). NOT A RESULT. Not shown on the page.

Mack second-mode sketch. Writes growth_sketch.npz / onset_sketch.json only.

This is an estimate, not a BROADCAST linear-stability eigenvalue.
resolvent_all.py does not read the tree. biglobal.py and
resolvent_all3D_1block.py each solve one PETSc eigenproblem and do not
write growth rate versus frequency. card_bl2d_stability.py is not in
this folder. This script does not call PETSc.

Relations used for the sketch, at one station (0.3 m unless changed below):

- Edge speed u_e = Mach * 340 m/s.
- delta_99 = 5 * x / sqrt(Re_x) * sqrt(1 + 0.5 * (gamma - 1) * Mach^2)
  with gamma = 1.4 and Re_x = Runit * x.
- Second-mode frequency f = u_e / (2 * delta_99).
- Growth versus frequency is a Gaussian centered on f. The peak spatial
  growth is 40 per meter. The width below only draws the bump. It is not
  an eigenvalue.
- N is the integral of that peak growth from the nose to x.
- Onset is the first x where N >= 10. N = 10 is a quiet-flow marker.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

CASE = Path("/home/trivid/cfd/Broadcast")
CONFIG = CASE / "config.json"
OUT_DIR = CASE / "Wksp" / "dnc_5"
GROWTH = OUT_DIR / "growth_sketch.npz"   # never growth_rate.npz (that file is real local LST only)
ONSET = OUT_DIR / "onset_sketch.json"    # never onset.json

GAMMA = 1.4
SOUND_M_S = 340.0
STATION_M = 0.3
PEAK_GROWTH_PER_M = 40.0
N_MARKER = 10.0
# Drawing width of the Gaussian, as a fraction of the center frequency.
# The relations fix the center and the peak height. They do not fix this width.
SIGMA_FRACTION = 0.2
HANDOFF = (
    "OpenFOAM may start a turbulent wall model downstream of onset_m. "
    "This file does not contain a turbulent solution."
)


def _finite(name, value):
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"{name} is not finite")
    return number


def load_config(path=CONFIG):
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}")
    with path.open() as handle:
        raw = json.load(handle)
    mach = _finite("Mach", raw["Mach"])
    t0 = _finite("T0", raw["T0"])
    runit = _finite("Runit", raw["Runit"])
    if mach <= 0:
        raise ValueError("Mach must be positive")
    if runit <= 0:
        raise ValueError("Runit must be positive")
    return mach, t0, runit


def second_mode(mach, runit, station_m=STATION_M):
    """Return the sketch arrays. Raises ValueError instead of inventing a curve."""
    station_m = _finite("station", station_m)
    if station_m <= 0:
        raise ValueError("station must be positive")
    re_x = runit * station_m
    if re_x <= 0:
        raise ValueError("Re_x must be positive")
    compress = np.sqrt(1.0 + 0.5 * (GAMMA - 1.0) * mach * mach)
    delta_99 = 5.0 * station_m / np.sqrt(re_x) * compress
    if not np.isfinite(delta_99) or delta_99 <= 0:
        raise ValueError("boundary-layer thickness is not positive")
    u_e = mach * SOUND_M_S
    frequency_0 = u_e / (2.0 * delta_99)
    if not np.isfinite(frequency_0) or frequency_0 <= 0:
        raise ValueError("second-mode frequency is not positive")

    high = max(1.0e6, 3.0 * frequency_0)
    frequency_hz = np.linspace(0.0, high, 501)
    nearest = int(np.argmin(np.abs(frequency_hz - frequency_0)))
    frequency_hz[nearest] = frequency_0
    sigma = SIGMA_FRACTION * frequency_0
    growth_per_m = PEAK_GROWTH_PER_M * np.exp(-0.5 * ((frequency_hz - frequency_0) / sigma) ** 2)

    # N(x) = integral from the nose of the peak growth. The peak height is
    # the constant sketch value, so the integral is peak * x.
    x_scan = np.linspace(0.0, max(2.0, station_m * 2.0), 200001)
    n_scan = PEAK_GROWTH_PER_M * x_scan
    crossed = np.flatnonzero(n_scan >= N_MARKER)
    if crossed.size == 0:
        raise ValueError("N never reaches 10 on the scan")
    onset_m = float(x_scan[crossed[0]])
    n_to_x = float(PEAK_GROWTH_PER_M * station_m)
    if not np.isfinite(onset_m) or not np.isfinite(n_to_x):
        raise ValueError("N result is not finite")
    return {
        "frequency_hz": frequency_hz,
        "growth_per_m": growth_per_m,
        "N_to_x": n_to_x,
        "onset_m": onset_m,
        "second_mode_hz": float(frequency_0),
        "delta_99_m": float(delta_99),
        "u_e_m_s": float(u_e),
        "mach": float(mach),
        "T0": None,
        "runit": float(runit),
        "station_m": float(station_m),
        "source": "estimate",
    }


def sanity_line(frequency_hz, growth_per_m):
    frequency_hz = np.asarray(frequency_hz, dtype=float)
    growth_per_m = np.asarray(growth_per_m, dtype=float)
    peak = int(np.argmax(growth_per_m))
    peak_growth = float(growth_per_m[peak])
    peak_hz = float(frequency_hz[peak])
    if peak_growth > 0.0 and 50_000.0 <= peak_hz <= 2_000_000.0:
        return "Peak looks plausible."
    return "Peak looks wrong. Do not use this curve."


def onset_payload(record):
    return {
        "mach": float(record["mach"]),
        "T0": float(record["T0"]),
        "runit": float(record["runit"]),
        "onset_m": float(record["onset_m"]),
        "N_marker": 10,
        "second_mode_hz": float(record["second_mode_hz"]),
        "source": str(record["source"]),
        "sentence": HANDOFF,
    }


def _replace_savez(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.parent / (path.stem + "_partial.npz")
    if partial.exists():
        partial.unlink()
    np.savez(partial, **arrays)
    os.replace(partial, path)


def _replace_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".json.partial")
    partial.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(partial, path)


def _growth_arrays(record):
    return {
        "frequency_hz": np.asarray(record["frequency_hz"], dtype=np.float64),
        "growth_per_m": np.asarray(record["growth_per_m"], dtype=np.float64),
        "N_to_x": np.float64(record["N_to_x"]),
        "onset_m": np.float64(record["onset_m"]),
        "second_mode_hz": np.float64(record["second_mode_hz"]),
        "source": np.array(record["source"]),
        "mach": np.float64(record["mach"]),
        "T0": np.float64(record["T0"]),
        "runit": np.float64(record["runit"]),
        "station_m": np.float64(record["station_m"]),
    }


def write_growth(path, record):
    _replace_savez(path, **_growth_arrays(record))


def read_growth(path):
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    with np.load(path) as data:
        source = np.asarray(data["source"]).reshape(-1)[0]
        record = {
            "frequency_hz": np.asarray(data["frequency_hz"], dtype=float).copy(),
            "growth_per_m": np.asarray(data["growth_per_m"], dtype=float).copy(),
            "N_to_x": float(np.asarray(data["N_to_x"]).reshape(-1)[0]),
            "onset_m": float(np.asarray(data["onset_m"]).reshape(-1)[0]),
            "second_mode_hz": float(np.asarray(data["second_mode_hz"]).reshape(-1)[0]),
            "source": str(source),
            "mach": float(np.asarray(data["mach"]).reshape(-1)[0]),
            "T0": float(np.asarray(data["T0"]).reshape(-1)[0]),
            "runit": float(np.asarray(data["runit"]).reshape(-1)[0]),
            "station_m": float(np.asarray(data["station_m"]).reshape(-1)[0]),
        }
    return record


def write_onset_card(growth_path=GROWTH, onset_path=ONSET):
    """Rewrite onset.json from the latest growth file. Does not solve."""
    record = read_growth(growth_path)
    if record["source"] not in ("estimate", "broadcast"):
        raise ValueError(f"unexpected source {record['source']}")
    payload = onset_payload(record)
    _replace_json(Path(onset_path), payload)
    return payload


def main():
    print("This is an estimate, not a BROADCAST LST eigenvalue.", flush=True)
    print("No electric charge. Turbulent flow is not solved.", flush=True)
    try:
        mach, t0, runit = load_config()
        record = second_mode(mach, runit, STATION_M)
    except (OSError, KeyError, TypeError, ValueError, FileNotFoundError) as exc:
        print(f"Estimate stopped: {exc}", flush=True)
        print("No growth curve was written.", flush=True)
        return 1
    record["T0"] = t0
    line = sanity_line(record["frequency_hz"], record["growth_per_m"])
    print(f"Station x = {record['station_m']} m", flush=True)
    print(f"Edge speed u_e = {record['u_e_m_s']} m/s", flush=True)
    print(f"Boundary-layer thickness delta_99 = {record['delta_99_m']} m", flush=True)
    print(f"Second-mode frequency = {record['second_mode_hz']} Hz", flush=True)
    print(f"Peak growth = {PEAK_GROWTH_PER_M} per meter", flush=True)
    print(f"N at station = {record['N_to_x']}", flush=True)
    print(f"Onset where N reaches {N_MARKER:g} = {record['onset_m']} m", flush=True)
    print("source = estimate", flush=True)
    print(line, flush=True)
    payload = onset_payload(record)
    growth_partial = GROWTH.parent / (GROWTH.stem + "_partial.npz")
    onset_partial = ONSET.with_suffix(".json.partial")
    try:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        if growth_partial.exists():
            growth_partial.unlink()
        np.savez(growth_partial, **_growth_arrays(record))
        onset_partial.write_text(json.dumps(payload, indent=2) + "\n")
        os.replace(growth_partial, GROWTH)
        os.replace(onset_partial, ONSET)
    except OSError as exc:
        for leftover in (growth_partial, onset_partial):
            if leftover.exists():
                leftover.unlink()
        print(f"Estimate stopped: {exc}", flush=True)
        print("No growth curve was written.", flush=True)
        return 1
    print(f"wrote {GROWTH}", flush=True)
    print(f"wrote {ONSET}", flush=True)
    print(payload["sentence"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
