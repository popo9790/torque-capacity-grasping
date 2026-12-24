#!/bin/bash
# Squeeze poses from the capacity LP (2026-12-18, exploratory; approach 2 of notes/open_issues_20261218.md): does the torque
# test's uniform squeeze (all flexion joints +0.05 rad) hide what the capacity promises (Exp AA: Allegro capacity +0.82 SD,
# no Q gain)? Like Dexonomy's squeeze pose: target = grasp pose + tau / K, tau = sum_i J_i^T F_i of the LP contact forces,
# K = finger stiffness x 0.05 (the torque test's k_scale). Three targets per grasp (tools/torque_capacity_hf.py --squeeze_out):
#   pos: forces of the +tau optimum   neg: of the -tau optimum   bal: their moment-free mix (tau- F+ + tau+ F-)/(tau+ + tau-)
# Grasps without an LP solution keep the grasp pose as target. Exp Z / AA test sets, Shadow and Allegro, base and rec arms.
# Torque +-x at protocol C (as Exp Z / AA, uniform-squeeze results in res_z). Pushes unchanged (robot hands push without
# squeeze). Analysis: tools/squeeze_analysis.py.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs; G=$R/grasps/z; O=$R/res_sq
log() { echo "$(date +%H:%M) $*" >> $L/run_squeeze.out; }
source ~/miniconda3/etc/profile.d/conda.sh; mkdir -p $O $G/sq
C="--solver_iters 128 --copies 2"; TQ="--k_scale 0.05 --tau_max 6 --t_ramp 12"
sim() { ( cd $B/IsaacLab; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/tools/torque_test.py --gravity_ramp 0.3 --squeeze_dirs v2 "$@" > $L/squeeze_test.log 2>&1 ) || log "FAIL $*"
        local n=$(grep -c collisionStackSize $L/squeeze_test.log); [ "$n" -gt 0 ] && log "OVERFLOW ($n) in: $*"; }
# grasps and targets split into the same chunks (chunk_grasps.py splits in order)
tsim() { local H=$1 T=$2 OUT=$3; shift 3; [ -f $OUT ] && return; conda activate dga
  local nk=$(python $R/tools/chunk_grasps.py split $H --size 300); python $R/tools/chunk_grasps.py split $T --size 300 > /dev/null; local parts=""
  for ((k=0; k<nk; k++)); do [ -f ${OUT%.npz}_k$k.npz ] || sim --grasps ${H%.npz}_k$k.npz --target ${T%.npz}_k$k.npz "$@" --out ${OUT%.npz}_k$k.npz; parts="$parts ${OUT%.npz}_k$k.npz"; done
  conda activate dga; python $R/tools/chunk_grasps.py merge $OUT $parts > /dev/null; rm -f $parts ${H%.npz}_k*.npz ${T%.npz}_k*.npz; }
cd $R
for hs in "shadow official" "allegro allegro"; do read h SH <<< "$hs"; for a in base rec; do A=${a}_$h; conda activate dga
  [ -f $G/sq/${A}_bal.npz ] || python tools/torque_capacity_hf.py $G/${A}_test.npz $O/cap_$A.npz --center -0.0307 0.0244 0.0236 --squeeze_out $G/sq/$A 2>&1 | grep -v Warn >> $L/run_squeeze.out
  for v in bal pos neg; do cp $G/${A}_test.npz $G/sq/${A}_${v}_grasps.npz
    for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg); tsim $G/sq/${A}_${v}_grasps.npz $G/sq/${A}_$v.npz $O/${v}_${A}_C_unisq_torque_$t.npz --hand $SH $C $TQ --sign $sg; done
    rm -f $G/sq/${A}_${v}_grasps.npz; log "done $v $A"; done; done; done
log "squeeze done"
