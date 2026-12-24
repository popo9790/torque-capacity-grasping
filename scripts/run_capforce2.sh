#!/bin/bash
# Diagnosis (2026-12-18, exploratory, Exp AA Allegro: capacity up 0.82 SD but no Q gain; same design as run_capforce.sh): do the links the capacity LP loads carry the force in
# the simulation? Exp Z drill, Shadow (capacity objective raised capacity but not Q) and MANO (raised both), base and cap
# arms. Per-link contact force logged during the torque ramp (tools/torque_test.py --log_forces, protocol C solver, 1 copy,
# both torque directions); LP per-link forces of the same grasps (tools/torque_capacity_hf.py, tol 1.5 mm = the capacity
# used in Exp Z). Analysis: tools/capforce_analysis.py.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs; G=$R/grasps/z; O=$R/res_capforce
log() { echo "$(date +%H:%M) $*" >> $L/run_capforce2.out; }
source ~/miniconda3/etc/profile.d/conda.sh; mkdir -p $O
TQ="--solver_iters 128 --copies 1 --delta 0.05 --k_scale 0.05 --tau_max 6 --t_ramp 12 --log_forces"
sim() { ( cd $B/IsaacLab; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/tools/torque_test.py --gravity_ramp 0.3 --squeeze_dirs v2 "$@" > $L/capforce2_test.log 2>&1 ) || log "FAIL $*"
        local n=$(grep -c collisionStackSize $L/capforce2_test.log); [ "$n" -gt 0 ] && log "OVERFLOW ($n) in: $*"; }
csim() { local H=$1 OUT=$2 CS=$3; shift 3; [ -f $OUT ] && return; conda activate dga; local nk=$(python $R/tools/chunk_grasps.py split $H --size $CS); local parts=""
  for ((k=0; k<nk; k++)); do [ -f ${OUT%.npz}_k$k.npz ] || sim --grasps ${H%.npz}_k$k.npz "$@" --out ${OUT%.npz}_k$k.npz; parts="$parts ${OUT%.npz}_k$k.npz"; done
  conda activate dga; python $R/tools/chunk_grasps.py merge $OUT $parts > /dev/null; rm -f $parts ${H%.npz}_k*.npz; }
cd $R
for h in allegro; do SH=allegro; for a in base rec; do
  conda activate dga; [ -f $O/lp_${a}_$h.npz ] || python tools/torque_capacity_hf.py $G/${a}_${h}_test.npz $O/lp_${a}_$h.npz --center -0.0307 0.0244 0.0236 2>&1 | grep -v Warn >> $L/run_capforce2.out
  for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg); csim $G/${a}_${h}_test.npz $O/f_${a}_${h}_$t.npz 250 --hand $SH $TQ --sign $sg; done
  log "done $a $h"; done; done
log "capforce2 done"
