#!/usr/bin/env python3
"""Local page for one flat-plate case.

The solver starts only through the bash line that sets an unlimited stack.
A sidecar json is written next to each state file this server runs.
The page shows that sidecar, the base-flow check, the coarse-mesh check,
and the stability search. It does not run mack_estimate.py, ParaView,
or OpenFOAM. The card file is not rewritten. One job at a time.
"""

import datetime
import json
import math
import os
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from flask import Flask, jsonify, render_template_string, request, send_file

CASE = Path("/home/trivid/cfd/Broadcast")
PYTHON = "/home/trivid/miniforge3/envs/broadcast/bin/python"
CONFIG = CASE / "config.json"
STATE_DIR = CASE / "Wksp" / "dnc_5"
COARSE_DIR = CASE / "Wksp" / "dnc_5_coarse"
PREVIEW = STATE_DIR / "preview_clear.png"
JOB_DIR = STATE_DIR / "job_previews"
FIELDS = ("Mach", "T0", "Runit", "ite")
PREFILL = {"Mach": "4.5", "T0": "400", "Runit": "3400000", "ite": "10"}
SKETCH_LABEL = "engineering sketch, not a result."

app = Flask(__name__)
_lock = threading.Lock()
_jobs = {}
_active_id = None
_last_id = None

PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>Air over a flat plate</title>
  <style>
    body { margin: 0; font-family: Georgia, "Times New Roman", serif; background: #f7f4ee; color: #1d1a16; }
    main { max-width: 880px; margin: 0 auto; padding: 28px 18px 64px; }
    h1 { font-size: 1.6rem; margin: 0 0 8px; }
    h2 { font-size: 1.25rem; margin: 22px 0 8px; }
    p { line-height: 1.4; }
    form { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
    label { display: flex; flex-direction: column; gap: 4px; font-size: 1rem; }
    label span { color: #444; font-size: .95rem; }
    input { padding: 8px; font-size: 1.05rem; border: 1px solid #b9b2a6; border-radius: 6px; }
    .actions { grid-column: 1 / -1; display: flex; flex-wrap: wrap; gap: 10px; }
    button { padding: 10px 18px; font-size: 1rem; border: 0; border-radius: 6px; background: #2457c5; color: white; cursor: pointer; }
    button:disabled { opacity: .55; cursor: not-allowed; }
    .shapes { display: flex; flex-wrap: wrap; gap: 8px; margin: 14px 0; }
    .shapes button { background: #d9d3c7; color: #3a342c; }
    pre { white-space: pre-wrap; background: white; border: 1px solid #ddd; border-radius: 6px;
          padding: 12px; min-height: 7em; font-family: Consolas, monospace; font-size: .85rem; }
    img { width: 100%; margin-top: 8px; background: white; border: 1px solid #ddd; }
    .note { background: white; border: 1px solid #ddd; border-radius: 6px; padding: 10px 12px; }
    @media (max-width: 640px) { form { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
<main>
  <h1>Air moving over a flat plate</h1>
  <p>Set how fast the air is, how warm it is, how thick it is, and how many solver steps. Press Run. The box fills with each solver step. A picture appears only if that run finishes cleanly.</p>
  <form id="run-form">
    <label>Mach <span>how fast compared with sound</span>
      <input id="Mach" inputmode="decimal" autocomplete="off" required></label>
    <label>T0 <span>temperature</span>
      <input id="T0" inputmode="decimal" autocomplete="off" required></label>
    <label>Runit <span>how thick the air is</span>
      <input id="Runit" inputmode="decimal" autocomplete="off" required></label>
    <label>ite <span>how many solver steps</span>
      <input id="ite" inputmode="numeric" autocomplete="off" required></label>
    <div class="actions">
      <button id="run" type="submit">Run</button>
    </div>
  </form>
  <div class="shapes">
    <button type="button" disabled>Triangle, not in this solver.</button>
    <button type="button" disabled>Square, not in this solver.</button>
    <button type="button" disabled>Airfoil, not in this solver.</button>
    <button type="button" disabled>Cylinder, not in this solver.</button>
  </div>
  <h2>Inputs for the saved state</h2>
  <p id="sidecar-line" class="note">{{ sidecar_line }}</p>
  <h2>Base-flow check</h2>
  <p id="baseflow-line">{{ baseflow_line }}</p>
  <h2>Coarse mesh</h2>
  <p id="mesh-line">{{ mesh_line }}</p>
  <h2>Wall</h2>
  <p id="wall-line">{{ wall_line }}</p>
  <h2>Laminar density and speed (300 by 150)</h2>
  {% if laminar_ready %}
  <img src="/saved-preview" alt="Laminar density and streamwise speed over the flat plate">
  {% else %}
  <p>The saved laminar picture is not ready.</p>
  {% endif %}
  <p>Future work only: a single cone geometry with switchable surface patches. Not modelled here.</p>
  <h2>Coarse stability</h2>
  <p id="mesh-stability-line">{{ mesh_stability_line }}</p>
  <h2>Does a small ripple grow? (local LST, uncharged)</h2>
  <p id="lst-line">{{ lst_line }}</p>
  {% if growth_ready %}
  <img src="/growth-curve.png" alt="Local LST spatial growth rate versus frequency">
  <img src="/n-factor.png" alt="N-factor envelope, N=10 is a calibration marker">
  {% else %}
  <p>No real local-LST growth curve exists yet, so none is shown.</p>
  {% endif %}
  {% if charge_ready %}
  <h2>Charged vs uncharged (model sensitivity, not validated)</h2>
  <p id="charge-line">{{ charge_line }}</p>
  <img src="/charge-comparison.png" alt="Charged versus uncharged growth, model sensitivity, not validated">
  {% endif %}
  <h2>Stability search</h2>
  <p id="stability-line">{{ stability_line }}</p>
  <p>The 229 kHz curve from mack_estimate.py is an engineering sketch, not a result, and is not shown here.</p>
  <pre id="log">{{ job_log }}</pre>
  <p>Turbulent flow is not solved.</p>
  <p id="picture-note"></p>
  <img id="graph" alt="Air moving over a flat plate" hidden>
</main>
<script id="boot" type="application/json">{{ boot|safe }}</script>
<script>
const boot = JSON.parse(document.getElementById("boot").textContent);
const logEl = document.getElementById("log");
const img = document.getElementById("graph");
const noteEl = document.getElementById("picture-note");
const runButton = document.getElementById("run");
const sidecarEl = document.getElementById("sidecar-line");
const baseflowEl = document.getElementById("baseflow-line");
const meshEl = document.getElementById("mesh-line");
const stabilityEl = document.getElementById("stability-line");
let sawRunning = Boolean(boot.activeJob);
for (const name of ["Mach", "T0", "Runit", "ite"]) {
  document.getElementById(name).value = boot.fields[name];
}

function hideImg() {
  img.hidden = true;
  img.removeAttribute("src");
}
function showImg(url) {
  img.hidden = false;
  img.src = url + (url.indexOf("?") === -1 ? "?t=" : "&t=") + Date.now();
}
function fillChecks(checks) {
  if (!checks) return;
  if (checks.sidecar_line) sidecarEl.textContent = checks.sidecar_line;
  if (checks.baseflow_line) baseflowEl.textContent = checks.baseflow_line;
  if (checks.mesh_line) meshEl.textContent = checks.mesh_line;
  if (checks.stability_line) stabilityEl.textContent = checks.stability_line;
}
function render(data) {
  if (data && data.checks) fillChecks(data.checks);
  if (!data || data.status === "idle") {
    if (sawRunning) {
      logEl.textContent = boot.log || "Running";
      hideImg();
      noteEl.textContent = "";
      runButton.disabled = true;
      return;
    }
    logEl.textContent = "Idle";
    runButton.disabled = false;
    if (boot.savedPreview) {
      showImg("/saved-preview");
      noteEl.textContent = "Saved 300 by 150 picture from the earlier clean run.";
    } else {
      hideImg();
      noteEl.textContent = "";
    }
    return;
  }
  if (data.status === "running" || data.status === "queued") {
    sawRunning = true;
    logEl.textContent = data.log || "Running";
    hideImg();
    noteEl.textContent = "";
    runButton.disabled = true;
    return;
  }
  if (data.status === "error") {
    const code = (data.exit_code === null || data.exit_code === undefined) ? "" : "Exit code " + data.exit_code;
    logEl.textContent = [code, data.log || ""].filter(Boolean).join("\\n");
    hideImg();
    noteEl.textContent = "This run failed. The log is kept. An older picture is not shown as this run.";
    runButton.disabled = false;
    return;
  }
  logEl.textContent = data.log || data.status;
  runButton.disabled = false;
  if (data.laminar_url) {
    showImg(data.laminar_url);
    noteEl.textContent = "Picture from this run.";
    return;
  }
  hideImg();
  if (data.kind === "coarse") {
    noteEl.textContent = "The coarse run does not replace the 300 by 150 picture.";
  } else {
    noteEl.textContent = "";
  }
}

async function poll() {
  let res;
  try {
    res = await fetch("/status");
  } catch (err) {
    setTimeout(poll, 2000);
    return;
  }
  if (!res.ok) {
    setTimeout(poll, 2000);
    return;
  }
  const data = await res.json();
  render(data);
  if (data.status === "running" || data.status === "queued" || (sawRunning && data.status === "idle")) {
    setTimeout(poll, 2000);
  }
}

function formBody() {
  const body = {};
  for (const name of ["Mach", "T0", "Runit", "ite"]) {
    body[name] = document.getElementById(name).value;
  }
  return body;
}

document.getElementById("run-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  hideImg();
  noteEl.textContent = "";
  runButton.disabled = true;
  logEl.textContent = "Running";
  sawRunning = true;
  const res = await fetch("/run", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(formBody()),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    if (res.status === 409) {
      logEl.textContent = boot.log || data.error || "A run is already in progress";
      poll();
      return;
    }
    sawRunning = false;
    logEl.textContent = data.error || "Rejected";
    runButton.disabled = false;
    return;
  }
  poll();
});

if (boot.activeJob) {
  runButton.disabled = true;
  logEl.textContent = boot.log || "Running";
  hideImg();
}
poll();
</script>
</body>
</html>
"""


class Job:
    def __init__(self, job_id, params, kind):
        self.id = job_id
        self.params = params
        self.kind = kind
        self.status = "queued"
        self.lines = []
        self.exit_code = None
        self.laminar = None
        self.command = None

    def add(self, line):
        text = str(line).rstrip("\n")
        with _lock:
            self.lines.append(text)

    def log(self):
        with _lock:
            return "\n".join(self.lines)


def _parse_payload(payload):
    if not isinstance(payload, dict):
        return None, "Need Mach, T0, Runit, and ite"
    parsed = {}
    errors = []
    for name in FIELDS:
        if name not in payload or payload[name] is None:
            errors.append(f"{name} is empty")
            continue
        raw = payload[name]
        if isinstance(raw, bool):
            errors.append(f"{name} is not a finite number")
            continue
        if isinstance(raw, str):
            raw = raw.strip()
            if raw == "":
                errors.append(f"{name} is empty")
                continue
        try:
            number = float(raw)
        except (TypeError, ValueError):
            errors.append(f"{name} is not a finite number")
            continue
        if not math.isfinite(number):
            errors.append(f"{name} is not a finite number")
            continue
        if name == "ite":
            if number < 1 or abs(number - round(number)) > 1e-9:
                errors.append("ite must be a positive whole number")
                continue
            parsed[name] = int(round(number))
        else:
            parsed[name] = number
    if errors:
        return None, "; ".join(errors)
    return parsed, None


def _write_config(parsed):
    body = {name: parsed[name] for name in FIELDS}
    temporary = CONFIG.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(body, indent=2) + "\n")
    temporary.replace(CONFIG)


def _solver_body(script):
    return (
        "ulimit -s unlimited; export OMP_NUM_THREADS=1; "
        "cd /home/trivid/cfd/Broadcast; "
        f"exec {PYTHON} {script}"
    )


def _solver_line(script):
    return "bash -c '" + _solver_body(script) + "'"


def _exit_line(code):
    if code < 0:
        return f"exit code {code} (signal {-code})"
    return f"exit code {code}"


def _stream(proc, job):
    if proc.stdout is not None:
        for line in proc.stdout:
            job.add(line)
    return proc.wait()


def _run_script(job, script):
    preflight = subprocess.run(
        ["bash", "-c", "ulimit -s unlimited; echo ulimit -s unlimited; echo ulimit -s $(ulimit -s)"],
        capture_output=True,
        text=True,
    )
    logged = (preflight.stdout or "").splitlines()
    if not logged:
        job.add("ulimit -s unlimited")
    for line in logged:
        job.add(line)
    shown = _solver_line(script)
    job.command = shown
    job.add(shown)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    proc = subprocess.Popen(
        ["bash", "-c", _solver_body(script)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        cwd=str(CASE),
    )
    code = _stream(proc, job)
    job.exit_code = code
    job.add(_exit_line(code))
    return code


def _finish(job, status):
    global _active_id, _last_id
    with _lock:
        job.status = status
        if _active_id == job.id:
            _active_id = None
        _last_id = job.id


def _load_tecplot(path):
    rows = []
    with open(path) as handle:
        for line in handle:
            text = line.strip()
            if not text or text[0].isalpha() or text.startswith('"') or "=" in text.split()[0]:
                continue
            parts = text.replace(",", " ").split()
            try:
                rows.append([float(part) for part in parts])
            except ValueError:
                continue
    return np.asarray(rows)


def _as_grid(values, im, jm):
    if values.size != im * jm:
        return None
    return values.reshape((im, jm), order="F")


def _infer_shape(y_col):
    if y_col.size < 2:
        return None
    y0 = float(y_col[0])
    tol = 1e-6 * max(1.0, abs(y0))
    im = 1
    while im < y_col.size and abs(float(y_col[im]) - y0) <= tol:
        im += 1
    if im > 1 and y_col.size % im == 0:
        return im, y_col.size // im
    return None


def _publish_png(fig, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.parent / (destination.name + ".partial")
    fig.savefig(partial, format="png", dpi=140)
    plt.close(fig)
    partial.replace(destination)


def _draw_laminar(rows, mach, destination):
    x_col = rows[:, 0]
    y_col = rows[:, 1]
    density = rows[:, 2]
    speed = rows[:, 3] / np.maximum(density, 1e-30)
    shape = _infer_shape(y_col)
    x_grid = y_grid = rho_grid = speed_grid = None
    if shape is not None:
        im, jm = shape
        x_grid = _as_grid(x_col, im, jm)
        y_grid = _as_grid(y_col, im, jm)
        rho_grid = _as_grid(density, im, jm)
        speed_grid = _as_grid(speed, im, jm)

    fig = plt.figure(figsize=(10.2, 8.6))
    fig.suptitle("Air moving over a flat plate", fontsize=16, y=0.98)
    fig.text(
        0.5,
        0.935,
        f"Mach {mach:g}. Steady laminar air. No electric charge.",
        ha="center",
        fontsize=11,
    )
    axes = fig.subplots(2, 1, sharex=True)
    fig.subplots_adjust(top=0.88, bottom=0.16, hspace=0.38, left=0.14, right=0.90)
    panels = (
        (axes[0], rho_grid, density, "Density", "viridis"),
        (axes[1], speed_grid, speed, "Speed along the plate", "cividis"),
    )
    for axis, grid, flat, title, cmap in panels:
        if grid is not None:
            mesh = axis.pcolormesh(x_grid, y_grid, grid, shading="auto", cmap=cmap)
        else:
            mesh = axis.tricontourf(x_col, y_col, flat, levels=24, cmap=cmap)
        fig.colorbar(mesh, ax=axis)
        axis.set_title(title, pad=16)
        axis.set_ylabel("height above the wall")
    axes[0].margins(x=0.02, y=0.04)
    axes[1].set_xlabel("distance along the plate (solver units, not meters)")
    axes[0].annotate(
        "",
        xy=(0.86, 0.90),
        xytext=(0.28, 0.90),
        xycoords="axes fraction",
        textcoords="axes fraction",
        arrowprops={"arrowstyle": "-|>", "color": "black", "lw": 1.6},
        annotation_clip=False,
    )
    axes[0].text(
        0.28,
        0.78,
        "air moves this way",
        transform=axes[0].transAxes,
        ha="left",
        va="top",
        fontsize=12,
        color="black",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1},
    )
    axes[1].text(0.5, -0.22, "wall", transform=axes[1].transAxes, ha="center", va="top", fontsize=12)
    fig.text(
        0.5,
        0.055,
        "Darker or slower color on the wall means the air is dragging on the surface.",
        ha="center",
        fontsize=10,
    )
    fig.text(0.5, 0.025, "Turbulent flow is not solved.", ha="center", fontsize=10)
    _publish_png(fig, destination)


def _write_sidecar(state_path, params, exit_code, command, when=None):
    payload = {
        "Mach": params["Mach"],
        "T0": params["T0"],
        "Runit": params["Runit"],
        "ite": params["ite"],
        "date": when or datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "exit_code": exit_code,
        "command": command,
        "state_file": str(state_path),
    }
    dest = Path(state_path).with_suffix(".json")
    temporary = dest.with_name(dest.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(dest)
    return dest


def _states_since(directory, started):
    if not directory.is_dir():
        return []
    found = []
    for path in directory.glob("state_atcenter_ite*.dat"):
        if path.is_file() and path.stat().st_mtime >= started - 1.0:
            found.append(path)
    return sorted(found, key=lambda path: path.stat().st_mtime)


def _worker(job_id):
    job = _jobs[job_id]
    with _lock:
        job.status = "running"
    try:
        if job.kind == "coarse":
            script = "card_bl2d_fv_npz_coarse.py"
            out_dir = COARSE_DIR
        elif job.kind == "base":
            script = "card_bl2d_fv_npz.py"
            out_dir = STATE_DIR
        else:
            job.add("This page does not run mack_estimate.py.")
            job.add("The picture was not updated.")
            _finish(job, "error")
            return
        started = time.time()
        code = _run_script(job, script)
        written = _states_since(out_dir, started)
        if written:
            side = _write_sidecar(written[-1], job.params, code, job.command)
            job.add(f"wrote {side}")
        if code != 0:
            job.add("The picture was not updated.")
            _finish(job, "error")
            return
        if not written:
            raise RuntimeError(f"exit 0 but no new state file in {out_dir}")
        if job.kind == "coarse":
            job.add("Coarse files stay in Wksp/dnc_5_coarse. The 300 by 150 picture was left in place.")
            _finish(job, "done")
            return
        rows = _load_tecplot(written[-1])
        if len(rows) < 100:
            raise RuntimeError(f"only {len(rows)} points in {written[-1].name}")
        job.add(f"reading {written[-1].name}")
        JOB_DIR.mkdir(parents=True, exist_ok=True)
        snapshot = JOB_DIR / f"{job.id}_laminar.png"
        _draw_laminar(rows, job.params["Mach"], snapshot)
        shutil.copyfile(snapshot, PREVIEW)
        job.laminar = snapshot
        job.add(f"wrote {PREVIEW}")
        _finish(job, "done")
    except Exception as exc:
        job.add(f"Job failed: {exc}")
        job.add("The picture was not updated.")
        job.laminar = None
        _finish(job, "error")


def _current_job():
    with _lock:
        if _active_id is not None:
            return _jobs.get(_active_id)
        if _last_id is not None:
            return _jobs.get(_last_id)
    return None


def _read_json(path):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _newest_state(directory):
    files = [path for path in directory.glob("state_atcenter_ite*.dat") if path.is_file()]
    if not files:
        return None
    return max(files, key=lambda path: path.stat().st_mtime)


def _sidecar_line(sidecar, label):
    if not sidecar:
        return f"{label}: no sidecar json next to the state file yet."
    return (
        f"{label}: Mach {sidecar.get('Mach')}, T0 {sidecar.get('T0')}, "
        f"Runit {sidecar.get('Runit')}, ite {sidecar.get('ite')}, "
        f"date {sidecar.get('date')}, exit code {sidecar.get('exit_code')}. "
        f"Command: {sidecar.get('command')}"
    )


def _real_lst():
    """True only when growth_rate.npz is a real local-LST result (never the 229 kHz sketch)."""
    path = STATE_DIR / "growth_rate.npz"
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            return str(data["source"]) == "local-lst"
    except Exception:
        return False


def _wall_line():
    data = _read_json(STATE_DIR / "wall_condition.json")
    if not data:
        return "The wall condition has not been written."
    text = f"Wall: {data.get('condition')}."
    if data.get("wall_temperature_K") is not None:
        text += f" Wall temperature {data['wall_temperature_K']} K."
    if data.get("recovery_wall_temperature_K_from_profiles"):
        text += f" Resulting (recovery) wall temperature in the base flow: about {data['recovery_wall_temperature_K_from_profiles']:.0f} K."
    return f"{text} Source: {data.get('source_file')} ({data.get('routine')})."


def _mesh_stability_line():
    data = _read_json(STATE_DIR / "mesh_stability_check.json")
    if not data:
        return "The coarse stability check has not been written."
    return data.get("sentence") or "The coarse stability check has not been written."


def _lst_line():
    onset = _read_json(STATE_DIR / "onset.json")
    if not onset or not _real_lst():
        return "Local LST has not produced a real growth_rate.npz, so no growth curve or onset is shown."
    peak = onset.get("peak_frequency_hz")
    peak_text = f"Most amplified frequency at {onset.get('x_peak_m', 0):.2f} m: {peak / 1000.0:.0f} kHz." if peak else ""
    onset_m = onset.get("onset_m")
    if isinstance(onset_m, (int, float)):
        where = f"The N envelope reaches N={onset.get('N_marker'):g} at {onset_m:.3f} m."
    else:
        where = (f"The N envelope peaks at N={onset.get('max_N', 0):.2f} on this plate and never reaches "
                 f"N={onset.get('N_marker'):g}, so no onset location.")
    return (f"Local parallel-flow LST, one profile at a time, {onset.get('wall')} wall. {peak_text} {where} "
            "N=10 is a calibration choice, not a measured transition. Not grid-converged.")


def _charge_line():
    data = _read_json(STATE_DIR / "charge_comparison.json")
    if not data:
        return ""
    return data.get("sentence", "") + " Model sensitivity, not validated."


def _stability_line(data):
    if not data:
        return "Stability search has not been written."
    found = ", ".join(data.get("found") or []) or "none"
    missing = ", ".join(data.get("missing") or []) or "none"
    source = data.get("source", "")
    label = "broadcast" if source == "broadcast" else "estimate"
    reason = data.get("reason") or ""
    note = data.get("note") or ""
    return f"Label: {label}. Found: {found}. Missing: {missing}. Source: {source}. {reason} {note}".strip()


def _checks():
    fine_state = _newest_state(STATE_DIR)
    fine_side = _read_json(fine_state.with_suffix(".json")) if fine_state else None
    coarse_state = _newest_state(COARSE_DIR)
    coarse_side = _read_json(coarse_state.with_suffix(".json")) if coarse_state else None
    lines = [_sidecar_line(fine_side, "300 by 150")]
    if coarse_state is not None:
        lines.append(_sidecar_line(coarse_side, "150 by 75"))
    base = _read_json(STATE_DIR / "baseflow_check.json")
    mesh = _read_json(STATE_DIR / "mesh_check.json")
    stability = _read_json(STATE_DIR / "stability_search.json")
    return {
        "sidecar": fine_side,
        "coarse_sidecar": coarse_side,
        "baseflow": base,
        "mesh": mesh,
        "stability": stability,
        "sidecar_line": " ".join(lines),
        "baseflow_line": (base or {}).get("sentence") or "The base-flow check has not been written.",
        "mesh_line": (mesh or {}).get("sentence") or "The 150 by 75 comparison has not been written.",
        "stability_line": _stability_line(stability),
        "wall_line": _wall_line(),
        "lst_line": _lst_line(),
        "mesh_stability_line": _mesh_stability_line(),
        "laminar_ready": PREVIEW.is_file(),
        "growth_ready": _real_lst() and (STATE_DIR / "growth_curve.png").is_file()
        and (STATE_DIR / "n_factor.png").is_file(),
        "charge_line": _charge_line(),
        "charge_ready": _real_lst() and (STATE_DIR / "charge_comparison.json").is_file()
        and (STATE_DIR / "charge_comparison.png").is_file(),
    }


def _status_payload(job):
    checks = _checks()
    if job is None:
        return {
            "status": "idle",
            "log": "Idle",
            "exit_code": None,
            "laminar_url": None,
            "kind": None,
            "checks": checks,
        }
    show = job.status == "done" and job.exit_code == 0 and job.laminar is not None
    return {
        "job_id": job.id,
        "kind": job.kind,
        "status": job.status,
        "log": job.log(),
        "exit_code": job.exit_code,
        "laminar_url": f"/result/{job.id}" if show else None,
        "checks": checks,
    }


def _start(kind, parsed):
    global _active_id
    with _lock:
        if _active_id is not None:
            active = _jobs.get(_active_id)
            if active is not None and active.status in ("queued", "running"):
                return jsonify(error="A run is already in progress", job_id=_active_id), 409
        try:
            _write_config(parsed)
        except OSError as exc:
            return jsonify(error=f"Could not write config.json: {exc}"), 500
        job = Job(uuid.uuid4().hex, parsed, kind)
        _jobs[job.id] = job
        _active_id = job.id
    threading.Thread(target=_worker, args=(job.id,), daemon=True).start()
    return jsonify(job_id=job.id, kind=kind), 202


def _read_request_payload():
    payload = request.get_json(silent=True)
    if payload is None and request.form:
        payload = {name: request.form.get(name) for name in FIELDS}
    return payload


def _page_context():
    with _lock:
        active = _active_id
        current = _jobs.get(active) if active else None
        log = "\n".join(current.lines) if current is not None else ""
        fields = dict(PREFILL)
        if current is not None:
            for name in FIELDS:
                fields[name] = str(current.params[name])
        elif _last_id and _jobs.get(_last_id) is not None:
            last = _jobs[_last_id]
            for name in FIELDS:
                fields[name] = str(last.params[name])
    checks = _checks()
    boot = json.dumps({
        "fields": fields,
        "activeJob": active,
        "log": log,
        "savedPreview": PREVIEW.is_file(),
    })
    if active:
        job_log = log or "Running"
    else:
        job_log = "Idle"
    return {
        "boot": boot,
        "job_log": job_log,
        "sidecar_line": checks["sidecar_line"],
        "baseflow_line": checks["baseflow_line"],
        "mesh_line": checks["mesh_line"],
        "stability_line": checks["stability_line"],
        "wall_line": checks["wall_line"],
        "lst_line": checks["lst_line"],
        "mesh_stability_line": checks["mesh_stability_line"],
        "laminar_ready": checks["laminar_ready"],
        "growth_ready": checks["growth_ready"],
        "charge_ready": checks["charge_ready"],
        "charge_line": checks["charge_line"],
    }


@app.route("/")
def home():
    return render_template_string(PAGE, **_page_context())


@app.post("/run")
def run():
    parsed, error = _parse_payload(_read_request_payload())
    if error:
        return jsonify(error=error), 400
    return _start("base", parsed)


@app.post("/coarse")
def coarse():
    parsed, error = _parse_payload(_read_request_payload())
    if error:
        return jsonify(error=error), 400
    return _start("coarse", parsed)


@app.post("/stability")
def stability():
    return jsonify(error="This page does not run a stability sketch."), 410


@app.post("/onset-card")
def onset_card():
    return jsonify(error="This page does not write an onset card from a sketch."), 410


@app.get("/status")
def status_current():
    return jsonify(_status_payload(_current_job()))


@app.get("/status/<job_id>")
def status_one(job_id):
    job = _jobs.get(job_id)
    if job is None:
        return jsonify(error="Unknown job"), 404
    return jsonify(_status_payload(job))


@app.get("/checks")
def checks():
    return jsonify(_checks())


@app.get("/charge-comparison.png")
def charge_comparison_png():
    path = STATE_DIR / "charge_comparison.png"
    if not path.is_file() or not _real_lst():
        return jsonify(error="No charged comparison."), 404
    return send_file(path, mimetype="image/png", max_age=0)


@app.get("/growth-curve.png")
def growth_curve_png():
    path = STATE_DIR / "growth_curve.png"
    if not path.is_file() or not _real_lst():
        return jsonify(error="The wave curve is not ready."), 404
    return send_file(path, mimetype="image/png", max_age=0)


@app.get("/n-factor.png")
def n_factor_png():
    path = STATE_DIR / "n_factor.png"
    if not path.is_file() or not _real_lst():
        return jsonify(error="The wave curve is not ready."), 404
    return send_file(path, mimetype="image/png", max_age=0)


@app.get("/saved-preview")
def saved_preview():
    if not PREVIEW.is_file():
        return jsonify(error="No saved picture"), 404
    return send_file(PREVIEW, mimetype="image/png", max_age=0)


@app.get("/result/<job_id>")
def result(job_id):
    job = _jobs.get(job_id)
    path = None if job is None else job.laminar
    if (
        job is None
        or job.status != "done"
        or job.exit_code != 0
        or path is None
        or not path.is_file()
    ):
        return jsonify(error="No picture for this job"), 404
    return send_file(path, mimetype="image/png", max_age=0)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8080, threaded=True)
