#!/bin/bash
# Experiment N: the hand-agnostic structure objective v2 (tools/refine_official.py --w_struct W --struct_v 2: all nearby chains
# wrap with non-last links + contacts spread along the handle axis; no forced opposition; wrap reach 0.18 x mean chain length)
# on three hands, paired with the standard refinement of the SAME generated grasps. Pre-registered 2026-12-10 before running.
#  weight per hand, chosen on 64-grasp calibration subsets WITHOUT torque results (largest of 0.3/1/3/10 with <= 2 % grasps
#  penetrating > 1 mm and median hand motion <= standard + 3 mm): Shadow 10, Allegro 1, LEAP 0.3.
#  grasps: Shadow = Exp I raw Dexonomy grasps (fc, seeds 121/122; base arm = fcbase, torque iv2), Allegro = Exp K (seeds
#  141/142; base, torque kv2), LEAP = Exp L (seeds 151/152; base, torque l). Same tests (static screen, uniform-squeeze torque
#  +-x with squeeze directions v2, 6-direction push). Hypothesis: v2 > base (paired by source grasp; and at equal S_min).
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs
log() { echo "$(date +%H:%M) $*" >> $L/run_expN.out; }
source ~/miniconda3/etc/profile.d/conda.sh
GRIPOBJ="--object usd:$R/assets/usd/grip_r20_h120/grip_r20_h120.usd --object_friction 1.3 1.1"
sim() { ( cd $B/IsaacLab; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/tools/torque_test.py --gravity_ramp 0.3 --squeeze_dirs v2 $GRIPOBJ "$@" > $L/expN_test.log 2>&1 ) || log "FAIL $*"
        local n=$(grep -c collisionStackSize $L/expN_test.log); [ "$n" -gt 0 ] && log "OVERFLOW ($n) in: $*"
        local c=$(grep -c "Cuda context manager error" $L/expN_test.log); [ "$c" -gt 0 ] && log "CUDA ERROR ($c) in: $*"; }
csim() { local H=$1 OUT=$2; shift 2; [ -f $OUT ] && return; conda activate dga; local nk=$(python $R/tools/chunk_grasps.py split $H --size 200); local parts=""
  for ((k=0; k<nk; k++)); do [ -f ${OUT%.npz}_k$k.npz ] || sim --grasps ${H%.npz}_k$k.npz "$@" --out ${OUT%.npz}_k$k.npz; parts="$parts ${OUT%.npz}_k$k.npz"; done
  conda activate dga; python $R/tools/chunk_grasps.py merge $OUT $parts > /dev/null; rm -f $parts ${H%.npz}_k*.npz; }
run_arm() {  # D hand W raw out_arm
  local D=$1 HAND=$2 W=$3 RAW=$4 A=$5; local G=$R/grasps/$D RES=$R/res_$D; cd $R; conda activate dga
  if [ ! -f $G/${A}_offref.npz ]; then
    local nk=$(python tools/chunk_grasps.py split $RAW --size 256); local parts=""
    local RH=$HAND; [ "$HAND" = official ] && RH=shadow     # refine_official.py names the Shadow hand "shadow"
    for ((k=0; k<nk; k++)); do python tools/refine_official.py ${RAW%.npz}_k$k.npz $G/${A}_k$k.npz --hand $RH --w_struct $W --struct_v 2 >> $L/expN_ref_$A.log 2>&1; parts="$parts $G/${A}_k$k.npz"; done
    python tools/chunk_grasps.py cat $G/${A}_offref.npz $parts >> $L/run_expN.out || { log "refine failed for $A"; exit 1; }
    rm -f $parts ${RAW%.npz}_k*.npz
  fi
  python - $G/${A}_offref.npz <<'PY'
import sys, numpy as np
f = sys.argv[1]; d = dict(np.load(f, allow_pickle=True)); N = len(d["qpos"])
for c, i in enumerate(range(0, N, 128)):
    np.savez(f.replace(".npz", f"_c{c}.npz"), **{k: (v[i:i + 128] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in d.items()})
PY
  for f in $G/${A}_offref_c*.npz; do c=$(basename $f .npz); [ -f $RES/screen_$c.npz ] || sim --hand $HAND --grasps $f --delta 0.0 --sign 1 --out $RES/screen_$c.npz; done
  conda activate dga
  python - $D $A <<'PY'
import sys, numpy as np
D, a = sys.argv[1], sys.argv[2]; g = dict(np.load(f"grasps/{D}/{a}_offref.npz", allow_pickle=True)); N = len(g["qpos"]); idx = []
for c in range((N + 127) // 128):
    z = np.load(f"res_{D}/screen_{a}_offref_c{c}.npz"); gi, ff, k = z["grasp_idx"], z["first_fail_row"], int(z["rows_before_motor"])
    idx += [128 * c + i for i in range(gi.max() + 1) if np.median(((ff >= 0) & (ff < k))[gi == i].astype(float)) <= 0.5]
idx = np.array(idx, int)
np.savez(f"grasps/{D}/{a}_held.npz", **{k: (v[idx] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in g.items()}, held_src_idx=idx)
print(a, len(idx), "/", N)
PY
  log "$D $A: generated $(python -c "import numpy as np; print(len(np.load('$G/${A}_offref.npz')['qpos']))"), held $(python -c "import numpy as np; print(len(np.load('$G/${A}_held.npz')['qpos']))")"
  for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg); csim $G/${A}_held.npz $RES/${A}_n_unisq_torque_$t.npz --hand $HAND --delta 0.05 --k_scale 0.05 --sign $sg --tau_max 3 --t_ramp 6; done
  for d in "px:1 0 0" "nx:-1 0 0" "py:0 1 0" "ny:0 -1 0" "pz:0 0 1" "nz:0 0 -1"; do csim $G/${A}_held.npz $RES/${A}_n_force_${d%%:*}.npz --hand $HAND --delta 0.0 --force_dir ${d#*:} --tau_max 40 --t_ramp 4; done
  log "tested $D $A"; }
run_arm dtq official 10 $R/grasps/dtq/fc_s121_i_off.npz fcv2_s121
run_arm dtq official 10 $R/grasps/dtq/fc_s122_i_off.npz fcv2_s122
run_arm lp leap 0.3 $R/grasps/lp/s151_raw.npz v2_s151
run_arm lp leap 0.3 $R/grasps/lp/s152_raw.npz v2_s152
run_arm al allegro 1 $R/grasps/al/s141_raw.npz v2_s141
run_arm al allegro 1 $R/grasps/al/s142_raw.npz v2_s142
log "expN done"
