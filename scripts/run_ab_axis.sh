#!/bin/bash
# Exp AB grasps (A8.49: the Exp AA rec test set's SOURCE grasps refined again with the Exp AA setting but 1600 steps, "r16";
# no static screen, every grasp tested, a drop counts as Q = 0) tested with protocol B about another torque axis (A8.50).
# Source rows: grasps/z/rec_<hand>_test.npz carries held_src_idx (= held_src_idx[test_idx] of the held file; MANO, not
# screened: test_idx) into grasps/z/raw_<hand>.npz (share/for_softcap/for_softcap.tgz). Refinement objective about OBJ_AXIS
# (default = AXIS, the tested axis; refine_official.py --cap_axis; Exp AB itself: x). Output arm name: r16 (OBJ_AXIS x) / r16<axis>.
# usage: AXIS=y TAU_MAX=10 T_RAMP=20 [GPU=2] [HANDS=...] [RUN_GPU=...] scripts/run_ab_axis.sh   [OBJ_AXIS=x|y|z] (then protocol B via run_sqb_axis.sh, ARMS=<arm>)
HANDS=${HANDS:-"shadow allegro leap dex3 mano"}; AXIS=${AXIS:-y}; OBJ_AXIS=${OBJ_AXIS:-$AXIS}
case $OBJ_AXIS in x) OAV="1 0 0"; ARM=r16;; y) OAV="0 1 0"; ARM=r16y;; z) OAV="0 0 1"; ARM=r16z;; esac
R=${R:-$(cd "$(dirname "$0")/.." && pwd)}; G=$R/grasps/z; L=${L:-$R/../logs}; mkdir -p $L $G/ab; OUT=$L/run_ab_$AXIS.out
log() { echo "$(date '+%m-%d %H:%M') $*" >> $OUT; }
source ${CONDA_SH:-~/miniconda3/etc/profile.d/conda.sh}; conda activate dga; cd $R
[ -n "$GPU" ] && export CUDA_VISIBLE_DEVICES=$GPU   # refinement (torch "cuda") on this card only
declare -A W=([shadow]=100 [allegro]=100 [leap]=100 [dex3]=100 [mano]=30)
refine() { local h=$1 A=${ARM}_$1; [ -f $G/${A}_test.npz ] && return
  python - $G/raw_$h.npz $G/rec_${h}_test.npz $G/ab/src_$h.npz <<'PY'
import sys, os, numpy as np
raw = dict(np.load(sys.argv[1], allow_pickle=True)); t = np.load(sys.argv[2], allow_pickle=True)
src = t["held_src_idx"] if "held_src_idx" in t.files else t["test_idx"]; N = len(raw["qpos"])
m = str(raw["mesh"]); raw["mesh"] = m if os.path.exists(m) else os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(sys.argv[1])))), "assets", m[m.index("ycb/"):])
np.savez(sys.argv[3], **{k: (v[src] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in raw.items()}, ab_src_raw_idx=src)
PY
  local nk=$(python tools/chunk_grasps.py split $G/ab/src_$h.npz --size 256) parts=""
  for ((k=0; k<nk; k++)); do [ -f $G/ab/${A}_k$k.npz ] || OMP_NUM_THREADS=4 python tools/refine_official.py $G/ab/src_${h}_k$k.npz $G/ab/${A}_k$k.npz --hand $h --w_cap ${W[$h]} \
      --cap_center -0.0307 0.0244 0.0236 --pose_reg_scale 3 --cap_dq 0.3 --cap_reach 0.01 --w_recruit 3 --steps 1600 --cap_axis $OAV >> $L/ab_ref_$A.log 2>&1; parts="$parts $G/ab/${A}_k$k.npz"; done
  python tools/chunk_grasps.py cat $G/${A}_test.npz $parts > /dev/null || { log "refine failed $A"; return 1; }; rm -f $parts $G/ab/src_${h}_k*.npz
  log "refined $A ($(python -c "import numpy as np; print(len(np.load('$G/${A}_test.npz')['qpos']))") grasps)"; }
for h in $HANDS; do refine $h & done; wait     # five hands in parallel (4 threads each)
for h in $HANDS; do [ -f $G/${ARM}_${h}_test.npz ] || { log "missing ${ARM}_$h: stop"; exit 1; }; done
unset CUDA_VISIBLE_DEVICES; log "refinement done -> protocol B axis $AXIS"
ARMS=$ARM HANDS="$HANDS" AXIS=$AXIS bash $R/scripts/run_sqb_axis.sh; log "ab axis $AXIS done"
