#!/usr/bin/env python

'''
Coarse flat-plate card. Same plate, Mach, temperature, and unit Reynolds
number as card_bl2d_fv_npz.py, with 150 by 75 points.

Output goes to Wksp/dnc_5_coarse so the 300 by 150 files stay in place.
xini is 0.012 m because the 5th-order ghost cells would otherwise reach
negative x on this coarser spacing. It is still a flat plate.
'''

import os
import sys

source = os.path.join(os.path.dirname(os.path.abspath(__file__)), "card_bl2d_fv_npz.py")
text = open(source).read()
replacements = (
    ("im    = 300   # X discretization", "im    = 150   # X discretization"),
    ("jm    = 150  # Y discretization ", "jm    = 75   # Y discretization "),
    ("xini  = 0.0060  # beginning ", "xini  = 0.0120  # beginning "),
    ("treename = 'tree300x150'", "treename = 'tree150x75'"),
    ("ite     = 2", "ite     = 10"),
    ("dphys['Mach']     = 1  ", "dphys['Mach']     = 4.5"),
    ("out_dir = 'Wksp/'", "out_dir = 'Wksp/dnc_5_coarse'"),
    (
        "out_dir += '%s_%i' %(sch, order)\nos.system('mkdir -p %s' % out_dir)",
        "os.system('mkdir -p %s' % out_dir)",
    ),
)
for old, new in replacements:
    if old not in text:
        sys.stderr.write("coarse card pattern missing: %r\n" % old)
        sys.exit(1)
    text = text.replace(old, new, 1)
if os.environ.get("COARSE_CHECK_ONLY") == "1":
    sys.stdout.write("patterns ok\n")
    sys.exit(0)
# Execute the patched card in this process so paths and imports match a direct run.
globals_dict = {"__name__": "__main__", "__file__": source}
exec(compile(text, source, "exec"), globals_dict)
