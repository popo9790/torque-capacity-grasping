#!/bin/bash
# Abstract grip (ribbed cylinder r 20 mm, h 120 mm, axis = object y; friction 1.3 / 1.1; 0.895 kg = DRILL_MASS), same design as the
# stick blender (scripts/run_blender.sh) and the unscreened drill (run_drill_unscreened.sh): the same random <= 500 raw grasps (seed 0)
# of the Exp Y grip grasps (grasps/scg/raw_<hand>.npz = grasps/y/raw_<hand>.npz minus the 128 calibration grasps, seed 601) refined
# twice, base (standard) and r16y (Exp AA objective, 1600 steps, capacity about y = the grip axis, moment reference = origin = grip
# centre), NO static screen (a drop counts as Q = 0), protocol B about y (torsion about the grip axis; torque 0 -> 10 N m over 20 s).
# Earlier grip experiments twisted about x (perpendicular to the grip). Outputs grasps/gu/, res_sqb_y_g/.
# usage: GPU=<card> [RUN_GPU=<sandbox launcher>] [HANDS="..."] [PHASE=refine|test (default both)] [REF_ARMS="base r16y" (r16x: about x; r16xy: weakest of 0/45/90/135 deg; A8.57)] [SRC=<dir with raw_<hand>.npz>]
#        scripts/run_grip_r16y.sh
R=${R:-$(cd "$(dirname "$0")/.." && pwd)}; L=${L:-$R/../logs}; G=$R/grasps/gu; SRC=${SRC:-$R/grasps/scg}; mkdir -p $L $G; OUT=$L/run_grip_r16y.out
USDP=$R/assets/usd/grip_r20_h120/grip_r20_h120.usd; OBJ_ARGS="--object usd:$USDP --object_friction 1.3 1.1"
HANDS=${HANDS:-"shadow allegro leap dex3 mano"}; PHASE=${PHASE:-all}
log() { echo "$(date '+%m-%d %H:%M') $*" >> $OUT; }
source ${CONDA_SH:-~/miniconda3/etc/profile.d/conda.sh}
cuda() { if [ -n "$GPU" ]; then CUDA_VISIBLE_DEVICES=$GPU "$@"; else "$@"; fi; }
declare -A W=([shadow]=100 [allegro]=100 [leap]=100 [dex3]=100 [mano]=30)
cd $R; conda activate dga
if [ $PHASE != test ]; then
for H in $HANDS; do [ -f $G/src_$H.npz ] || python - $SRC/raw_$H.npz $G/src_$H.npz $R <<'PY'
import sys, os, numpy as np
d = dict(np.load(sys.argv[1], allow_pickle=True)); N = len(d["qpos"]); idx = np.sort(np.random.default_rng(0).choice(N, min(500, N), replace=False))
m = str(d["mesh"]); d["mesh"] = m if os.path.exists(m) else os.path.join(sys.argv[3], "assets", m[m.index("cylinder/"):])
np.savez(sys.argv[2], **{k: (v[idx] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in d.items()}, ab_src_raw_idx=idx)
PY
[ -f $G/src_$H.npz ] || { log "no source $SRC/raw_$H.npz: stop"; exit 1; }; done
refine() { local H=$1 arm A OPT nk k parts; conda activate dga
  for arm in ${REF_ARMS:-base r16y}; do A=${arm}_$H; [ -f $G/${A}_test.npz ] && continue
    OPT=""; [ $arm = r16y ] && OPT="--w_cap ${W[$H]} --cap_axis 0 1 0 --pose_reg_scale 3 --cap_dq 0.3 --cap_reach 0.01 --w_recruit 3 --steps 1600"
    [ $arm = r16x ] && OPT="--w_cap ${W[$H]} --cap_axis 1 0 0 --pose_reg_scale 3 --cap_dq 0.3 --cap_reach 0.01 --w_recruit 3 --steps 1600"   # A8.57: same, about x
    [ $arm = r16xy ] && OPT="--w_cap ${W[$H]} --cap_axes_deg 0 45 90 135 --pose_reg_scale 3 --cap_dq 0.3 --cap_reach 0.01 --w_recruit 3 --steps 1600"   # A8.57: weakest of 4 normalised axes
    cp $G/src_$H.npz $G/src_${A}.npz; nk=$(python tools/chunk_grasps.py split $G/src_${A}.npz --size 256); parts=""
    for ((k=0; k<nk; k++)); do [ -f $G/${A}_k$k.npz ] || OMP_NUM_THREADS=4 cuda python tools/refine_official.py $G/src_${A}_k$k.npz $G/${A}_k$k.npz --hand $H $OPT >> $L/gu_ref_$A.log 2>&1; parts="$parts $G/${A}_k$k.npz"; done
    python tools/chunk_grasps.py cat $G/${A}_test.npz $parts > /dev/null || { log "refine failed $A"; return 1; }; rm -f $parts $G/src_${A}*.npz
    log "refined $A ($(python -c "import numpy as np; print(len(np.load('$G/${A}_test.npz')['qpos']))") grasps)"; done; }
for h in $HANDS; do refine $h & done; wait
for h in $HANDS; do for a in ${REF_ARMS:-base r16y}; do [ -f $G/${a}_${h}_test.npz ] || { log "missing ${a}_$h: stop"; exit 1; }; done; done
log "refinement done"
fi
[ $PHASE = refine ] && exit 0
GDIR=$G ARMS="base r16y" HANDS="$HANDS" AXIS=y TAU_MAX=10 T_RAMP=20 TAG=_g OBJ_ARGS="$OBJ_ARGS" CAP_CENTER="0 0 0" bash $R/scripts/run_sqb_axis.sh
log "grip r16y done"
