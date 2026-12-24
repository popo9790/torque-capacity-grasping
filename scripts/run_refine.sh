#!/bin/bash
# Option A: DGA samples (9 arms x 512, unfiltered) -> physical refinement (no task terms) -> clean torque test with the
# drill held while the fingers close (released at 1.0 s), torque ramp 0->5 Nm from 1.5 s.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs
log() { echo "$(date +%H:%M) $*" >> $L/run_refine.out; }
source ~/miniconda3/etc/profile.d/conda.sh; cd $R; mkdir -p res_ref
ARMS="orig handle palm rl thumb all no_palm no_rl no_thumb"
conda activate dga
for arm in $ARMS; do [ -f grasps/c/${arm}_ref.npz ] || python tools/refine_grasps.py grasps/c/${arm}_raw.npz grasps/c/${arm}_ref.npz > $L/refine_$arm.log 2>&1
  log "refined $arm $(grep 'max penetration median' $L/refine_$arm.log)"; done
conda activate rpl_isaaclab
for arm in $ARMS; do python tools/convert_grasps_official.py grasps/c/${arm}_ref.npz grasps/c/${arm}_refoff.npz > /dev/null
  python3 - $arm <<'EOF'
import sys, numpy as np
arm = sys.argv[1]; d = dict(np.load(f"grasps/c/{arm}_refoff.npz", allow_pickle=True)); N = len(d["qpos"])
for c, i in enumerate(range(0, N, 128)):
    np.savez(f"grasps/c/{arm}_refoff_c{c}.npz", **{k: (v[i:i + 128] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in d.items()})
EOF
done
cd $B/IsaacLab
T="--hold_drill"
for arm in $ARMS; do for c in 0 1 2 3; do G=$R/grasps/c/${arm}_refoff_c$c.npz
  for cond in "g_pos --sign 1" "g_neg --sign -1" "w_pos --sign 1 --weightless" "w_neg --sign -1 --weightless"; do set -- $cond; tag=$1; shift
    ./isaaclab.sh -p $R/tools/torque_test.py --grasps $G $T --out $R/res_ref/${arm}_${tag}_d0.3_c$c.npz "$@" > $L/ref_test.log 2>&1 || log "FAIL $arm $tag c$c"; done; done
  log "tested $arm"; done
for arm in orig handle all; do for d in 0.0 0.1 0.2; do for c in 0 1 2 3; do G=$R/grasps/c/${arm}_refoff_c$c.npz
  for cond in "g_pos --sign 1" "g_neg --sign -1"; do set -- $cond; tag=$1; shift
    ./isaaclab.sh -p $R/tools/torque_test.py --grasps $G $T --delta $d --out $R/res_ref/${arm}_${tag}_d${d}_c$c.npz "$@" > $L/ref_test.log 2>&1 || log "FAIL sens $arm $d $tag c$c"; done; done; done; log "sensitivity $arm"; done
for arm in $ARMS; do for cond in "g_pos --sign 1" "g_neg --sign -1"; do set -- $cond; tag=$1; shift
  ./isaaclab.sh -p $R/tools/torque_test.py --grasps $R/grasps/c/${arm}_refoff_c0.npz $T --log_forces --out $R/res_ref/forces_${arm}_${tag}.npz "$@" > $L/ref_test.log 2>&1 || log "FAIL forces $arm $tag"; done; done
log "refine pipeline done"
