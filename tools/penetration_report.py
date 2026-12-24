"""Share of grasps that would fail a penetration criterion (max hand-object penetration in DGA's own hand model,
from tools/inspect_grasps.py), per arm and threshold. DexGraspNet counts > 1 mm (0.1 cm) as a failure.
usage: python tools/penetration_report.py"""
import re, glob
import numpy as np
R = __file__.rsplit("/tools/", 1)[0]
LABEL = {"orig": "DGA (original)", "handle": "+ handle", "palm": "+ handle + palm", "rl": "+ handle + ring/little",
         "thumb": "+ handle + thumb", "all": "all terms", "no_palm": "all - palm", "no_rl": "all - ring/little", "no_thumb": "all - thumb"}
TH = [1, 3, 5, 10, 15]
print(f"{'arm':24s} {'n':>4s} {'median pen':>11s} " + " ".join(f"{'>' + str(t) + 'mm':>7s}" for t in TH))
for arm, lab in LABEL.items():
    pen = []
    for f in sorted(glob.glob(f"{R}/grasps/c/{arm}_s*.inspect.txt")):
        pen += [float(m[1]) for m in (re.search(r"max_pen=\s*([\d.]+)mm", l) for l in open(f)) if m]
    if not pen:
        continue
    pen = np.array(pen)
    print(f"{lab:24s} {len(pen):4d} {np.median(pen):9.1f}mm " + " ".join(f"{100 * np.mean(pen > t):6.0f}%" for t in TH))
