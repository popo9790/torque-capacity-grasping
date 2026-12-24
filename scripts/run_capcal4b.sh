#!/bin/bash
# Step 3 rerun, one stream (2026-12-18, calibration, geometry only): the Exp AA setting (X3) with the fingertip limit in the refinement LP.
# Exp W grip grasps, 128 per hand (res_cal2/raw_<hand>.npz). Capacity evaluated standard (.cap.npz) and with the same limit (.capT.npz).
R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$R/../logs; O=$R/res_cal2; cd $R; source ~/miniconda3/etc/profile.d/conda.sh; conda activate dga
run() { local n=$1 tc=$2; for hw in "shadow 100" "allegro 100" "leap 100" "dex3 100" "mano 30"; do read h W <<< "$hw"; o=$O/${n}_$h; [ -f $o.capT.npz ] && continue
  python tools/refine_official.py $O/raw_$h.npz $o.npz --hand $h --w_cap $W --pose_reg_scale 3 --cap_dq 0.3 --cap_reach 0.01 --w_recruit 3 --steps 800 --cap_tip_cap $tc > $o.log 2>&1 || { echo "FAIL $n $h" >> $L/run_capcal4.out; continue; }
  python tools/torque_capacity_hf.py $o.npz $o.cap.npz > /dev/null 2>&1; python tools/torque_capacity_hf.py $o.npz $o.capT.npz --tip_cap $tc > /dev/null 2>&1
  echo "$(date +%H:%M) done $n $h" >> $L/run_capcal4.out; done; }
run X3T5 0.5; run X3T3 0.3   # sequential: two parallel streams + the IsaacLab sim ran out of GPU memory
echo "capcal4b done" >> $L/run_capcal4.out
