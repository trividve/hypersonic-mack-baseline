#!/usr/bin/env python3
"""Export a static, read-only copy of the results page for GitHub Pages.

    python export_static_page.py site/

Writes site/index.html plus the images. The layout matches the cleaned
ui_server.py page (captions, no shape buttons, no raw log, no stability-search
box, no schlieren). The Run / Check stability / Write onset card form is not
exported because GitHub Pages cannot run the solver or write files.
"""
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

CASE = Path(__file__).resolve().parent
D5 = CASE / "Wksp" / "dnc_5"


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "site")
    out.mkdir(parents=True, exist_ok=True)

    import ui_server

    ui_server.CASE = CASE
    ui_server.CONFIG = CASE / "config.json"
    ui_server.STATE_DIR = D5
    ui_server.COARSE_DIR = CASE / "Wksp" / "dnc_5_coarse"
    ui_server.PREVIEW = D5 / "preview_clear.png"
    ui_server.JOB_DIR = D5 / "job_previews"

    # Prefer the same density/speed figure the local page draws.
    dest_laminar = out / "laminar.png"
    state = D5 / "state_atcenter_ite10.dat"
    if state.is_file():
        rows = ui_server._load_tecplot(state)
        ui_server._draw_laminar(rows, 4.5, dest_laminar)
        preview = dest_laminar
    else:
        preview = None
        for cand in (D5 / "preview_clear.png", D5 / "laminar.png"):
            if cand.is_file():
                shutil.copy(cand, dest_laminar)
                preview = dest_laminar
                break
    if preview is not None:
        ui_server.PREVIEW = preview

    client = ui_server.app.test_client()
    response = client.get("/")
    if response.status_code != 200:
        raise SystemExit(f"ui_server rendered / as {response.status_code}")
    page = response.get_data(as_text=True)

    # Swap live image routes for local files and drop the interactive form.
    copies = {
        "/saved-preview": ("laminar.png", dest_laminar if dest_laminar.is_file() else None),
        "/growth-curve.png": ("growth_curve.png", D5 / "growth_curve.png"),
        "/n-factor.png": ("n_factor.png", D5 / "n_factor.png"),
        "/charge-comparison.png": ("charge_comparison.png", D5 / "charge_comparison.png"),
    }
    for src, (name, path) in copies.items():
        if path is not None and path.is_file():
            if path.resolve() != (out / name).resolve():
                shutil.copy(path, out / name)
            page = page.replace(src, name)

    page = re.sub(
        r"<form id=\"run-form\">.*?</form>",
        "<p class=\"note\">This is a static copy of the results page. "
        "The Run, Check stability, and Write onset card buttons work only on "
        "the local page at http://localhost:8080.</p>",
        page,
        count=1,
        flags=re.S,
    )
    page = re.sub(r"<p id=\"status\"[^>]*>.*?</p>", "", page, count=1, flags=re.S)
    page = re.sub(r"<script id=\"boot\".*?</script>\s*<script>.*?</script>", "", page, count=1, flags=re.S)
    (out / "index.html").write_text(page)
    print("wrote", out / "index.html")


if __name__ == "__main__":
    main()
