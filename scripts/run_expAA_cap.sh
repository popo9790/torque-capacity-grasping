#!/bin/bash
# Exp AA fix (error 18): res_z/capD_{base,cap}_<hand>.npz already existed from scripts/run_capdiag.sh (variant D: tol 0.5 mm,
# 3 points per link), so run_expAA.sh skipped them. Standard capacity (tol 1.5 mm, Shadow 1000 points) of the base and cap
# arms here as res_z/capAA_<arm>_<hand>.npz; the rec arm's res_z/capD_rec_<hand>.npz (computed fresh by run_expAA.sh) is correct.
R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$R/../logs; cd $R; source ~/miniconda3/etc/profile.d/conda.sh; conda activate dga
for h in shadow allegro leap dex3 mano; do for a in base cap; do f=res_z/capAA_${a}_$h.npz
  [ -f $f ] || python tools/torque_capacity_hf.py grasps/z/${a}_${h}_test.npz $f --center -0.0307 0.0244 0.0236 2>&1 | grep -v Warn >> $L/run_expAA_cap.out; done; done
echo "expAA_cap done" >> $L/run_expAA_cap.out
