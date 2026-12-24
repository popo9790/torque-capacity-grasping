#!/bin/bash
# Convergence trace of the Exp AA refinement (2026-12-18, geometry only): losses and the in-loop capacity every 10 steps
# (offref_trace), Exp AA setting at 800 and 1600 steps, calibration grasps (res_cal2/raw_<hand>.npz). Allegro left out.
R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$R/../logs; O=$R/res_cal2; cd $R; source ~/miniconda3/etc/profile.d/conda.sh; conda activate dga
run() { local st=$1; for hw in "shadow 100" "leap 100" "dex3 100" "mano 30"; do read h W <<< "$hw"; o=$O/trace${st}_$h; [ -f $o.npz ] && continue
  python tools/refine_official.py $O/raw_$h.npz $o.npz --hand $h --w_cap $W --pose_reg_scale 3 --cap_dq 0.3 --cap_reach 0.01 --w_recruit 3 --steps $st > $o.log 2>&1 || echo "FAIL $st $h" >> $L/run_trace.out
  echo "$(date +%H:%M) done $st $h" >> $L/run_trace.out; done; }
run 800 & run 1600 & wait
echo "trace done" >> $L/run_trace.out
