#!/usr/bin/env python3
"""Write Wksp/dnc_5/wall_condition.json from the case card (no guessing)."""
import json
import re
from pathlib import Path

import numpy as np

CASE = Path(__file__).resolve().parent
card = CASE / "card_bl2d_fv_npz.py"
lines = card.read_text().splitlines()
hit = [(i + 1, l.strip()) for i, l in enumerate(lines) if re.match(r"\s*routinew\s*=", l)]
lineno, evidence = hit[0]
routine = re.search(r"'([^']+)'", evidence).group(1)
if "adia" in routine:
    condition, iso, tw = "adiabatic", False, None
elif "iso" in routine:
    condition, iso, tw = "isothermal", True, "see card"
else:
    condition, iso, tw = "ambiguous", None, None
prof = CASE / "Wksp" / "dnc_5" / "profiles.npz"
t_rec = None
if prof.is_file():
    d = np.load(prof)
    t_rec = float(np.mean(d["T_wall_extrap"]) * float(d["T_inf_K"]))
out = {
    "condition": condition,
    "isothermal": iso,
    "wall_temperature_K": tw,
    "source_file": card.name,
    "source_line": lineno,
    "evidence_line": evidence,
    "routine": routine,
    "implementation_file": "srcfv/prepro/bc_wall_viscous.f90",
    "implementation_evidence": "subroutine bc_wall_viscous_adia_2d ... ! extrap dt/dn = 0 and dp/dn = 0 o2 ; ghost velocity = -interior (no-slip)",
    "ambiguous": condition == "ambiguous",
    "recovery_wall_temperature_K_from_profiles": t_rec,
    "note": ("No wall temperature is imposed; the wall settles near the adiabatic recovery temperature "
             "(mean of extrapolated profile wall values). The project notes doc does not state the wall "
             "condition; this comes from the card. LST disturbance BC on this wall: u'=v'=0, dT'/dy=0."),
}
path = CASE / "Wksp" / "dnc_5" / "wall_condition.json"
path.write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
