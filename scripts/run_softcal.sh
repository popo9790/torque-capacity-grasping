#!/bin/bash
# Calibration of weighted (soft) contacts for the capacity gradient (2026-12-19, geometry only; user: 0/1 contacts may make the
# gradient unstable). Exp AA setting (pose_reg 3, joint 0.3 rad, 800 steps) with refine_official --cap_soft:
#   S15: sigma 1.5 mm, range 5 mm, no recruitment   S30: sigma 3 mm, range 10 mm, no recruitment   S15R: S15 + recruitment (10 mm, w 3)
# vs X3 (the Exp AA setting, res_cal2/X3_<hand>). Calibration grasps res_cal2/raw_<hand>.npz, one stream (the protocol-B sim runs).
R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$R/../logs; O=$R/res_cal2; cd $R; source ~/miniconda3/etc/profile.d/conda.sh; conda activate dga
for v in "S15:--cap_soft 0.0015 --cap_soft_range 0.005" "S30:--cap_soft 0.003 --cap_soft_range 0.01" "S15R:--cap_soft 0.0015 --cap_soft_range 0.005 --cap_reach 0.01 --w_recruit 3"; do n=${v%%:*}
  for hw in "shadow 100" "allegro 100" "leap 100" "dex3 100" "mano 30"; do read h W <<< "$hw"; o=$O/${n}_$h; [ -f $o.cap.npz ] && continue
    python tools/refine_official.py $O/raw_$h.npz $o.npz --hand $h --w_cap $W --pose_reg_scale 3 --cap_dq 0.3 --steps 800 ${v#*:} > $o.log 2>&1 || { echo "FAIL $n $h" >> $L/run_softcal.out; continue; }
    python tools/torque_capacity_hf.py $o.npz $o.cap.npz > /dev/null 2>&1; echo "$(date +%H:%M) done $n $h" >> $L/run_softcal.out; done; done
echo "softcal done" >> $L/run_softcal.out
