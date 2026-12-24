#!/bin/bash
# Step 2 (2026-12-18, exploratory): capacity with a fingertip limit, validity on the original-Dexonomy sets (Exp X grip gen_,
# Exp Z drill base_) and the Exp AA arms. T5 / T3: fingertip normal force <= 50 % / 30 % of the total; TM: fingertip friction 0.5.
R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$R/../logs; cd $R; source ~/miniconda3/etc/profile.d/conda.sh; conda activate dga
cap() { [ -f $2 ] || python tools/torque_capacity_hf.py $1 $2 "${@:3}" 2>&1 | grep -v Warn >> $L/run_captip.out; }
V=("T5:--tip_cap 0.5" "T3:--tip_cap 0.3" "TM:--tip_mu 0.5")
grip() { for v in "${V[@]}"; do for h in shadow allegro leap dex3 mano; do cap grasps/x/gen_${h}_test.npz res_x/cap${v%%:*}_gen_$h.npz ${v#*:}; done; done; }
drill() { for v in "${V[@]}"; do for h in shadow allegro leap dex3 mano; do for a in base rec; do
  cap grasps/z/${a}_${h}_test.npz res_z/cap${v%%:*}_${a}_$h.npz ${v#*:} --center -0.0307 0.0244 0.0236; done; done; done; }
grip & drill & wait
echo "captip done" >> $L/run_captip.out
