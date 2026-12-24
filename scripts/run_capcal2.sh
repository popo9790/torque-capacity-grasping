#!/bin/bash
# Calibration (2026-12-17, geometry only, no simulation): can the refinement raise the capacity by ~1 SD (the size of the
# blind top-third selection) with (L) a looser hand-pose / joint regulariser and (R) prospective contacts + recruitment of the
# links the LP loads? Exp W original grasps (grip), 128 per hand (seed 0), as the earlier weight calibration. Not test data.
R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$R/../logs; O=$R/res_cal2; cd $R
source ~/miniconda3/etc/profile.d/conda.sh; conda activate dga
for hw in "shadow 100" "allegro 100" "leap 100" "dex3 100" "mano 30"; do read h W <<< "$hw"
  [ -f $O/raw_$h.npz ] || python - grasps/w/base_${h}_raw.npz $O/raw_$h.npz <<'PY'
import sys, numpy as np
d = dict(np.load(sys.argv[1], allow_pickle=True)); N = len(d["qpos"]); idx = np.sort(np.random.default_rng(0).choice(N, min(128, N), replace=False))
np.savez(sys.argv[2], **{k: (v[idx] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in d.items()})
PY
  for v in "ref:--w_cap 0" "cap:--w_cap $W" "L:--w_cap $W --pose_reg_scale 3 --cap_dq 0.3" "R1:--w_cap $W --cap_reach 0.01 --w_recruit 1" \
           "LR1:--w_cap $W --pose_reg_scale 3 --cap_dq 0.3 --cap_reach 0.01 --w_recruit 1" "LR3:--w_cap $W --pose_reg_scale 3 --cap_dq 0.3 --cap_reach 0.01 --w_recruit 3"; do
    n=${v%%:*}; o=$O/${n}_$h; [ -f $o.cap.npz ] && continue
    python tools/refine_official.py $O/raw_$h.npz $o.npz --hand $h ${v#*:} > $o.log 2>&1 || { echo "FAIL $n $h" >> $L/run_capcal2.out; continue; }
    python tools/torque_capacity_hf.py $o.npz $o.cap.npz > /dev/null 2>&1; echo "$(date +%H:%M) done $n $h" >> $L/run_capcal2.out; done; done
echo "capcal2 done" >> $L/run_capcal2.out
