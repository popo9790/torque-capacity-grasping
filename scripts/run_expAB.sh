#!/bin/bash
# Experiment AB (pre-registered 2026-12-19, design REPORT A8.49): more refinement steps. The SAME source grasps as the Exp AA
# rec test set (grasps/z/raw_<hand>.npz rows held_src_idx[test_idx]) refined again with the Exp AA setting but 1600 steps
# ("r16"); NO static screen (every grasp tested; a drop counts as Q = 0). Tested with protocol B (A8.47: torque test and grip
# stability under each grasp's capacity-LP squeeze pose, fallback 10 mm contacts -> none). Five hands. Output res_ab/.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs; G=$R/grasps/z; GA=$G/ab; O=$R/res_ab
log() { echo "$(date +%H:%M) $*" >> $L/run_expAB.out; }
source ~/miniconda3/etc/profile.d/conda.sh; mkdir -p $GA $O
sim() { ( cd $B/IsaacLab; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/tools/torque_test.py --gravity_ramp 0.3 --squeeze_dirs v2 "$@" > $L/expAB_test.log 2>&1 ) || log "FAIL $*"
        local n=$(grep -c collisionStackSize $L/expAB_test.log); [ "$n" -gt 0 ] && log "OVERFLOW ($n) in: $*"; }
tsim() { local H=$1 T=$2 OUT=$3; shift 3; [ -f $OUT ] && return; conda activate dga
  local nk=$(python $R/tools/chunk_grasps.py split $H --size 300); python $R/tools/chunk_grasps.py split $T --size 300 > /dev/null; local parts=""
  for ((k=0; k<nk; k++)); do [ -f ${OUT%.npz}_k$k.npz ] || sim --grasps ${H%.npz}_k$k.npz --target ${T%.npz}_k$k.npz "$@" --out ${OUT%.npz}_k$k.npz; parts="$parts ${OUT%.npz}_k$k.npz"; done
  conda activate dga; python $R/tools/chunk_grasps.py merge $OUT $parts > /dev/null; rm -f $parts ${H%.npz}_k*.npz ${T%.npz}_k*.npz; }
cd $R
HANDS=("shadow official 100" "allegro allegro 100" "leap leap 100" "dex3 dex3 100" "mano mano 30")
# 1. refinement (1600 steps) of the rec test set's source grasps
for hs in "${HANDS[@]}"; do read h SH W <<< "$hs"; A=r16_$h; conda activate dga; [ -f $GA/${A}_test.npz ] && continue
  python - $G/raw_$h.npz $G/rec_${h}_held.npz $G/rec_${h}_test.npz $GA/src_$h.npz <<'PY'
import sys, numpy as np
raw = dict(np.load(sys.argv[1], allow_pickle=True)); hd = np.load(sys.argv[2], allow_pickle=True); t = np.load(sys.argv[3], allow_pickle=True)
src = hd["held_src_idx"][t["test_idx"]] if "held_src_idx" in hd.files else t["test_idx"]; N = len(raw["qpos"])
np.savez(sys.argv[4], **{k: (v[src] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in raw.items()}, ab_src_raw_idx=src)
PY
  nk=$(python tools/chunk_grasps.py split $GA/src_$h.npz --size 256); parts=""
  for ((k=0; k<nk; k++)); do [ -f $GA/${A}_k$k.npz ] || python tools/refine_official.py $GA/src_${h}_k$k.npz $GA/${A}_k$k.npz --hand $h --w_cap $W \
      --cap_center -0.0307 0.0244 0.0236 --pose_reg_scale 3 --cap_dq 0.3 --cap_reach 0.01 --w_recruit 3 --steps 1600 >> $L/expAB_ref_$A.log 2>&1; parts="$parts $GA/${A}_k$k.npz"; done
  python tools/chunk_grasps.py cat $GA/${A}_test.npz $parts > /dev/null || { log "refine failed $A"; exit 1; }; rm -f $parts $GA/src_${h}_k*.npz
  log "refined $A ($(python -c "import numpy as np; print(len(np.load('$GA/${A}_test.npz')['qpos']))") grasps)"; done
# 2. protocol-B squeeze targets for every arm before any test
for hs in "${HANDS[@]}"; do read h SH W <<< "$hs"; A=r16_$h; conda activate dga; [ -f $GA/${A}_bal.npz ] && continue
  python tools/torque_capacity_hf.py $GA/${A}_test.npz $O/cap15_$A.npz --center -0.0307 0.0244 0.0236 --squeeze_out $GA/${A}_t15 2>&1 | grep -v Warn >> $L/run_expAB.out
  python tools/torque_capacity_hf.py $GA/${A}_test.npz $O/cap100_$A.npz --center -0.0307 0.0244 0.0236 --tol 0.01 --squeeze_out $GA/${A}_t100 2>&1 | grep -v Warn >> $L/run_expAB.out
  python tools/merge_squeeze.py $GA/${A}_t15 $GA/${A}_t100 $GA/$A >> $L/run_expAB.out; done
log "targets done"
# 3. torque test and pushes (protocol B)
for hs in "${HANDS[@]}"; do read h SH W <<< "$hs"; A=r16_$h; cp $GA/${A}_test.npz $GA/${A}_grasps.npz
  for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg)
    tsim $GA/${A}_grasps.npz $GA/${A}_bal.npz $O/${A}_unisq_torque_$t.npz --hand $SH --solver_iters 128 --copies 2 --k_scale 0.05 --tau_max 6 --t_ramp 12 --sign $sg; done; log "T $A"
  for d in "px:1 0 0" "nx:-1 0 0" "py:0 1 0" "ny:0 -1 0" "pz:0 0 1" "nz:0 0 -1"; do
    tsim $GA/${A}_grasps.npz $GA/${A}_bal.npz $O/${A}_force_${d%%:*}.npz --hand $SH --solver_iters 128 --copies 1 --k_scale 0.05 --force_dir ${d#*:} --tau_max 100 --t_ramp 6; done
  rm -f $GA/${A}_grasps.npz; log "P $A"; done
log "expAB done"
