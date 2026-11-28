#!/usr/bin/env python3
"""Export a static, read-only copy of the results page for GitHub Pages.

    python export_static_page.py site/

Writes site/index.html plus the images. Only real files are shown: the growth curve,
N-factor and onset appear only if Wksp/dnc_5/growth_rate.npz has source 'local-lst';
the charged comparison only if charge_comparison.json exists. The run form of the
local page (ui_server.py) is not exported because GitHub Pages cannot run the solver.
"""
import html
import json
import shutil
import sys
from pathlib import Path

import numpy as np

CASE = Path(__file__).resolve().parent
D5 = CASE / "Wksp" / "dnc_5"
DC = CASE / "Wksp" / "dnc_5_coarse"


def rj(p):
    return json.loads(p.read_text()) if p.is_file() else None


def laminar_png(dest):
    """Same density/speed figure as the local page (ui_server._draw_laminar)."""
    import ui_server
    state = D5 / "state_atcenter_ite10.dat"
    if state.is_file():
        rows = ui_server._load_tecplot(state)
        ui_server._draw_laminar(rows, 4.5, dest)
        return True
    for cand in (D5 / "preview_clear.png", D5 / "laminar.png"):
        if cand.is_file():
            shutil.copy(cand, dest)
            return True
    return False


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "site")
    out.mkdir(parents=True, exist_ok=True)
    e = html.escape
    parts = []
    wall = rj(D5 / "wall_condition.json")
    real = False
    g = D5 / "growth_rate.npz"
    if g.is_file():
        with np.load(g) as d:
            real = str(d["source"]) == "local-lst"
    parts.append("<h2>Case</h2><p>Laminar Mach 4.5 flat plate, BROADCAST finite-volume Navier-Stokes, "
                 "300 x 150 cells, T_inf = 400 K, unit Reynolds number 3.4e6 per m, Newton residual ~180 to ~6. "
                 "Uncharged base flow (no charge in the solver card). Not grid-converged.</p>")
    if wall:
        tw = wall.get("recovery_wall_temperature_K_from_profiles")
        parts.append(f"<h2>Wall</h2><p><b>{e(wall['condition'])}</b> (no imposed wall temperature; the wall settles near "
                     f"{tw:.0f} K). Evidence: <code>{e(wall['source_file'])}</code> line {wall['source_line']}: "
                     f"<code>{e(wall['evidence_line'])}</code>.</p>")
    if laminar_png(out / "laminar.png"):
        parts.append('<h2>Laminar density and speed</h2><img src="laminar.png" alt="Laminar density and speed">')
    onset = rj(D5 / "onset.json")
    if real and onset and (D5 / "growth_curve.png").is_file():
        for n in ("growth_curve.png", "n_factor.png"):
            shutil.copy(D5 / n, out / n)
        o = onset
        where = (f"The N envelope reaches N=10 at {o['onset_m']:.3f} m." if o.get("onset_m") is not None else
                 f"The N envelope peaks at N = {o['max_N']:.2f} and never reaches N = 10 on this 0.59 m plate, so no onset location is predicted.")
        parts.append(f"<h2>Local linear stability (uncharged)</h2><p>Local parallel-flow compressible LST, 2D Mack/second mode, "
                     f"Chebyshev collocation, adiabatic disturbance wall. Most amplified frequency near x = {o['x_peak_m']:.2f} m: "
                     f"<b>{o['peak_frequency_hz']/1e3:.0f} kHz</b>. {e(where)} "
                     f"N = 10 is a calibration choice, not a measured transition. The N values are a lower bound "
                     f"(integration starts at x = {o['x_m'][0]:.2f} m).</p>"
                     '<img src="growth_curve.png" alt="growth rate vs frequency"><img src="n_factor.png" alt="N factor">')
    else:
        parts.append("<h2>Local linear stability</h2><p>No real local-LST result is available, so no growth curve is shown.</p>")
    mesh = rj(D5 / "mesh_stability_check.json")
    if real and mesh:
        parts.append(f"<h2>Coarse-mesh check</h2><p>{e(mesh['sentence'])}</p>")
    comp = rj(D5 / "charge_comparison.json")
    if real and comp and (D5 / "charge_comparison.png").is_file():
        shutil.copy(D5 / "charge_comparison.png", out / "charge_comparison.png")
        model = rj(D5 / "charge_model.json") or {}
        parts.append("<h2>Charged vs uncharged: model sensitivity, not validated</h2>"
                     f"<p>{e(comp['sentence'])}</p><p>Model: {e(model.get('formula', ''))}</p>"
                     f"<p>{e(model.get('what_it_is_not', ''))}</p>"
                     '<img src="charge_comparison.png" alt="charged vs uncharged, model sensitivity">')
    parts.append("<h2>Not done / not shown</h2><ul>"
                 "<li>No DNS, no turbulence, no cone geometry (a cone with switchable patches is future work).</li>"
                 "<li>No physical charge model in the flow solver; the charged case is a crude wall-temperature surrogate.</li>"
                 "<li>The 229 kHz curve from <code>mack_estimate.py</code> is an engineering sketch, not a result, and is not shown.</li>"
                 "<li>BiGlobal (biglobal.py) ran out of memory at 8.58 GB on a 12 GB laptop and was not rerun.</li>"
                 "<li>Non-parallel effects (PSE) not yet included; profiles.npz is laid out to seed a PSE march.</li></ul>")
    page = ("<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
            "<title>Mach 4.5 flat plate: uncharged Mack-mode baseline</title><style>body{font-family:Georgia,serif;"
            "background:#f7f4ee;color:#1d1a16;max-width:900px;margin:0 auto;padding:24px 16px 64px;line-height:1.45}"
            "img{width:100%;background:#fff;border:1px solid #ddd;margin:8px 0}code{background:#fff;padding:0 3px}</style>"
            "</head><body><h1>Air over a flat plate at Mach 4.5: uncharged Mack-mode baseline</h1>"
            "<p>Static snapshot of the local results page (the solver form only works locally).</p>"
            + "".join(parts) + "</body></html>")
    (out / "index.html").write_text(page)
    print("wrote", out / "index.html")


if __name__ == "__main__":
    main()
