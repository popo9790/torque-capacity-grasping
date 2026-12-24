#!/bin/bash
# Protocol B (2026-12-18; user decision: the optimisation assumes freely distributed contact forces, so the tests should
# too). The hand closes onto each grasp's OWN squeeze pose computed from the capacity LP (as Dexonomy's squeeze pose):
# target = grasp pose + tau / K, tau = joint torques of the moment-free mix of the +tau / -tau LP optima ("bal"),
# K = finger stiffness x 0.05; fallback tools/merge_squeeze.py (1.5 mm contacts -> 10 mm contacts -> no squeeze).
# Both the torque test and the grip stability (six pushes, 100 N over 6 s) use this squeeze. Exp Z / AA test sets,
# arms base (standard refinement), cap (Exp Z capacity term), rec (Exp AA objective); Shadow, Allegro, LEAP, Dex3-1, MANO
# (Allegro added back by the user before the run). Protocol-C solver, torque 2 copies, pushes 1 copy. Output res_sqb/. Analysis tools/sqb_analysis.py.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs; G=$R/grasps/z; O=$R/res_sqb
log() { echo "$(date +%H:%M) $*" >> $L/run_sqb.out; }
source ~/miniconda3/etc/profile.d/conda.sh; mkdir -p $O $G/sqb
sim() { ( cd $B/IsaacLab; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/tools/torque_test.py --gravity_ramp 0.3 --squeeze_dirs v2 "$@" > $L/sqb_test.log 2>&1 ) || log "FAIL $*"
        local n=$(grep -c collisionStackSize $L/sqb_test.log); [ "$n" -gt 0 ] && log "OVERFLOW ($n) in: $*"; }
tsim() { local H=$1 T=$2 OUT=$3; shift 3; [ -f $OUT ] && return; conda activate dga
  local nk=$(python $R/tools/chunk_grasps.py split $H --size 300); python $R/tools/chunk_grasps.py split $T --size 300 > /dev/null; local parts=""
  for ((k=0; k<nk; k++)); do [ -f ${OUT%.npz}_k$k.npz ] || sim --grasps ${H%.npz}_k$k.npz --target ${T%.npz}_k$k.npz "$@" --out ${OUT%.npz}_k$k.npz; parts="$parts ${OUT%.npz}_k$k.npz"; done
  conda activate dga; python $R/tools/chunk_grasps.py merge $OUT $parts > /dev/null; rm -f $parts ${H%.npz}_k*.npz ${T%.npz}_k*.npz; }
cd $R
# 1. squeeze targets for every arm first (before any test)
for h in shadow allegro leap dex3 mano; do for a in base cap rec; do A=${a}_$h; conda activate dga; [ -f $G/sqb/${A}_bal.npz ] && continue
  python tools/torque_capacity_hf.py $G/${A}_test.npz $O/cap15_$A.npz --center -0.0307 0.0244 0.0236 --squeeze_out $G/sqb/${A}_t15 2>&1 | grep -v Warn >> $L/run_sqb.out
  python tools/torque_capacity_hf.py $G/${A}_test.npz $O/cap100_$A.npz --center -0.0307 0.0244 0.0236 --tol 0.01 --squeeze_out $G/sqb/${A}_t100 2>&1 | grep -v Warn >> $L/run_sqb.out
  python tools/merge_squeeze.py $G/sqb/${A}_t15 $G/sqb/${A}_t100 $G/sqb/$A >> $L/run_sqb.out; done; done
log "targets done"
# 2. torque test, then 3. pushes, per arm
for hs in "shadow official" "allegro allegro" "leap leap" "dex3 dex3" "mano mano"; do read h SH <<< "$hs"; for a in base rec cap; do A=${a}_$h
  cp $G/${A}_test.npz $G/sqb/${A}_grasps.npz
  for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg)
    tsim $G/sqb/${A}_grasps.npz $G/sqb/${A}_bal.npz $O/${A}_unisq_torque_$t.npz --hand $SH --solver_iters 128 --copies 2 --k_scale 0.05 --tau_max 6 --t_ramp 12 --sign $sg; done
  log "T $A"
  for d in "px:1 0 0" "nx:-1 0 0" "py:0 1 0" "ny:0 -1 0" "pz:0 0 1" "nz:0 0 -1"; do
    tsim $G/sqb/${A}_grasps.npz $G/sqb/${A}_bal.npz $O/${A}_force_${d%%:*}.npz --hand $SH --solver_iters 128 --copies 1 --k_scale 0.05 --force_dir ${d#*:} --tau_max 100 --t_ramp 6; done
  rm -f $G/sqb/${A}_grasps.npz; log "P $A"; done; done
log "sqb done"
