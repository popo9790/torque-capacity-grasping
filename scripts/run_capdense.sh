#!/bin/bash
# Exploratory re-analysis (2026-12-17): Shadow capacity at 1000 surface points per link (300 was under-sampled: corr 0.82-0.85
# with >= 400 points, which agree at 0.98-0.99; the refinement used 400). Exp X, Y, Z Shadow sets.
R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$R/../logs; cd $R; source ~/miniconda3/etc/profile.d/conda.sh; conda activate dga
cap() { [ -f $2 ] || python tools/torque_capacity_hf.py $1 $2 --max_pts 1000 "${@:3}" 2>&1 | grep -v Warn >> $L/run_capdense.out; }
cap grasps/x/gen_shadow_test.npz res_x/capK_gen_shadow.npz
for a in base cap; do cap grasps/y/${a}_shadow_test.npz res_y/capK_${a}_shadow.npz
  cap grasps/z/${a}_shadow_test.npz res_z/capK_${a}_shadow.npz --center -0.0307 0.0244 0.0236; done
echo "capdense done" >> $L/run_capdense.out
