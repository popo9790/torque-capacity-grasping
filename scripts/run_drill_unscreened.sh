#!/bin/bash
# Drill, unscreened arms (same design as the stick blender, scripts/run_blender.sh): the same random <= 500 raw grasps (seed 0) of
# grasps/z/raw_<hand>.npz (Exp Z raw, seed 701) refined twice, base (standard) and r16y (Exp AA objective, 1600 steps, capacity
# about y), NO static screen (every grasp tested, a drop counts as Q = 0), protocol B about y (torque 0 -> 10 N m over 20 s).
# Makes the drill comparable with the blender: the existing drill arms were screened (base / cap / rec) or come from the screened
# rec set's sources (r16y, Exp AB design). Outputs grasps/zu/, res_sqb_y_u/.
# usage: GPU=<card> [RUN_GPU=<sandbox launcher>] [HANDS="..."] scripts/run_drill_unscreened.sh
R=${R:-$(cd "$(dirname "$0")/.." && pwd)}; L=${L:-$R/../logs}; G=$R/grasps/zu; mkdir -p $L $G; OUT=$L/run_drill_unscreened.out
DCOM="-0.0307 0.0244 0.0236"   # drill PhysX centre of mass (not CC: conda activate sets CC)
HANDS=${HANDS:-"shadow allegro leap dex3 mano"}
log() { echo "$(date '+%m-%d %H:%M') $*" >> $OUT; }
source ${CONDA_SH:-~/miniconda3/etc/profile.d/conda.sh}
cuda() { if [ -n "$GPU" ]; then CUDA_VISIBLE_DEVICES=$GPU "$@"; else "$@"; fi; }
declare -A W=([shadow]=100 [allegro]=100 [leap]=100 [dex3]=100 [mano]=30)
cd $R; conda activate dga
for H in $HANDS; do [ -f $G/src_$H.npz ] || python - $R/grasps/z/raw_$H.npz $G/src_$H.npz <<'PY'
import sys, os, numpy as np
d = dict(np.load(sys.argv[1], allow_pickle=True)); N = len(d["qpos"]); idx = np.sort(np.random.default_rng(0).choice(N, min(500, N), replace=False))
m = str(d["mesh"]); d["mesh"] = m if os.path.exists(m) else os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(sys.argv[1])))), "assets", m[m.index("ycb/"):])
np.savez(sys.argv[2], **{k: (v[idx] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in d.items()}, ab_src_raw_idx=idx)
PY
done
refine() { local H=$1 arm A OPT nk k parts; conda activate dga
  for arm in base r16y; do A=${arm}_$H; [ -f $G/${A}_test.npz ] && continue
    OPT=""; [ $arm = r16y ] && OPT="--w_cap ${W[$H]} --cap_center $DCOM --cap_axis 0 1 0 --pose_reg_scale 3 --cap_dq 0.3 --cap_reach 0.01 --w_recruit 3 --steps 1600"
    cp $G/src_$H.npz $G/src_${A}.npz; nk=$(python tools/chunk_grasps.py split $G/src_${A}.npz --size 256); parts=""
    for ((k=0; k<nk; k++)); do [ -f $G/${A}_k$k.npz ] || OMP_NUM_THREADS=4 cuda python tools/refine_official.py $G/src_${A}_k$k.npz $G/${A}_k$k.npz --hand $H $OPT >> $L/du_ref_$A.log 2>&1; parts="$parts $G/${A}_k$k.npz"; done
    python tools/chunk_grasps.py cat $G/${A}_test.npz $parts > /dev/null || { log "refine failed $A"; return 1; }; rm -f $parts $G/src_${A}*.npz
    log "refined $A ($(python -c "import numpy as np; print(len(np.load('$G/${A}_test.npz')['qpos']))") grasps)"; done; }
for h in $HANDS; do refine $h & done; wait
for h in $HANDS; do for a in base r16y; do [ -f $G/${a}_${h}_test.npz ] || { log "missing ${a}_$h: stop"; exit 1; }; done; done
log "refinement done -> protocol B"
GDIR=$G ARMS="base r16y" HANDS="$HANDS" AXIS=y TAU_MAX=10 T_RAMP=20 TAG=_u bash $R/scripts/run_sqb_axis.sh
log "drill unscreened done"
