#!/bin/bash
# Diagnosis (2026-12-17, exploratory): why does the capacity objective rarely raise Q (A8.39 / A8.40)? Capacity variants with
# force / gap diagnostics on the Exp Y (grip) and Exp Z (drill) arms and the Exp X base sets. No simulation.
#   A tol 1.5 mm, 1 point per link (the original)   B tol 0.5 mm   C tol 0.2 mm   D tol 0.5 mm, up to 3 one-sided points per link
R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$R/../logs; cd $R; source ~/miniconda3/etc/profile.d/conda.sh; conda activate dga
cap() { [ -f $2 ] || python tools/torque_capacity_hf.py $1 $2 "${@:3}" 2>&1 | grep -v Warn >> $L/run_capdiag.out; }
for v in "A:--tol 0.0015" "B:--tol 0.0005" "C:--tol 0.0002" "D:--tol 0.0005 --multi 3"; do n=${v%%:*}; o=${v#*:}
  for h in shadow allegro leap dex3 mano; do for a in base cap; do
    cap grasps/z/${a}_${h}_test.npz res_z/cap${n}_${a}_${h}.npz $o --center -0.0307 0.0244 0.0236
    cap grasps/y/${a}_${h}_test.npz res_y/cap${n}_${a}_${h}.npz $o; done
    cap grasps/x/gen_${h}_test.npz res_x/cap${n}_gen_${h}.npz $o; done; done
echo "capdiag done" >> $L/run_capdiag.out
