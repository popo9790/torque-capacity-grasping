#!/bin/bash
# Mixed torque direction on the abstract grip (A8.57): every grasp gets its own direction u = (cos th, sin th, 0) in the
# object x-y plane (y = grip axis, x = the side-tilt axis of the earlier grip experiments), th ~ U[0, 180 deg) drawn per source
# row (seed [57, hand index]), the same th for the same row in every arm; tested +u and -u (Q = min of the two, as protocol B).
#   1. arms on the A8.54 rows (grasps/gu): base, r16y (capacity about y) and r16x (the same objective about x, 1600 steps)
#   2. grasps/gmix/<arm>_<hand>_test.npz = grasps/gu/<arm>_<hand>_test.npz + key tq_dir [N, 3]
#   3. protocol B with AXIS=mix AXIS_KEY=tq_dir (squeeze LP and torque about each grasp's own u; 0 -> 10 N m over 20 s),
#      torque only (SKIP_PUSH=1: no pushes in this first pass). Outputs res_sqb_mix_gmix/.
#   r16xy (A8.57 addition): refine with REF=r16xy PHASE=refine, then ARMS=r16xy PHASE=test (same theta per row, same TAG).
# Analysis: tools/mix_analysis.py. usage: GPU=<card> [RUN_GPU=<sandbox launcher>] [HANDS="..."] [ARMS="base r16x r16y"] [REF=r16x] [PHASE=all|refine|test] scripts/run_grip_mix.sh
R=${R:-$(cd "$(dirname "$0")/.." && pwd)}; L=${L:-$R/../logs}; G=$R/grasps/gmix; mkdir -p $G $L; OUT=$L/run_grip_mix.out
HANDS=${HANDS:-"shadow allegro leap dex3 mano"}; ARMS=${ARMS:-"base r16x r16y"}; REF=${REF:-r16x}; PHASE=${PHASE:-all}
log() { echo "$(date '+%m-%d %H:%M') $*" >> $OUT; }
source ${CONDA_SH:-~/miniconda3/etc/profile.d/conda.sh}
if [ $PHASE != test ]; then log "start: refine $REF ($HANDS)"
REF_ARMS="$REF" PHASE=refine HANDS="$HANDS" bash $R/scripts/run_grip_r16y.sh || { log "refine $REF failed: stop"; exit 1; }
log "refined $REF ($HANDS)"; [ $PHASE = refine ] && exit 0; fi
conda activate dga; cd $R
for h in $HANDS; do for a in $ARMS; do [ -f $R/grasps/gu/${a}_${h}_test.npz ] || { log "missing ${a}_$h: stop"; exit 1; }; done; done
python - $R/grasps/gu $G "$HANDS" "$ARMS" <<'PY' >> $OUT || { log "direction files failed: stop"; exit 1; }
import sys, os, numpy as np
src, dst, hands, arms = sys.argv[1], sys.argv[2], sys.argv[3].split(), sys.argv[4].split()
HI = {h: i for i, h in enumerate(["shadow", "allegro", "leap", "dex3", "mano"])}
for h in hands:
    Ns = {a: len(np.load(f"{src}/{a}_{h}_test.npz")["qpos"]) for a in arms}; assert len(set(Ns.values())) == 1, Ns
    N = Ns[arms[0]]; th = np.random.default_rng([57, HI[h]]).uniform(0, np.pi, N)
    u = np.stack([np.cos(th), np.sin(th), np.zeros(N)], 1)
    for a in arms:
        if os.path.exists(f"{dst}/{a}_{h}_test.npz"): continue
        d = dict(np.load(f"{src}/{a}_{h}_test.npz", allow_pickle=True)); np.savez(f"{dst}/{a}_{h}_test.npz", **d, tq_dir=u, tq_theta=th)
    print(f"{h}: {N} rows, theta median {np.degrees(np.median(th)):.0f} deg")
PY
log "direction files done"
GDIR=$G ARMS="$ARMS" HANDS="$HANDS" AXIS=mix AXIS_KEY=tq_dir TAU_MAX=10 T_RAMP=20 TAG=_gmix SKIP_PUSH=1 \
  OBJ_ARGS="--object usd:$R/assets/usd/grip_r20_h120/grip_r20_h120.usd --object_friction 1.3 1.1" CAP_CENTER="0 0 0" bash $R/scripts/run_sqb_axis.sh
log "grip mix done"
