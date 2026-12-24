#!/bin/bash
# Allegro left out (user, 2026-12-18). Approach 1 of the grip-stability fix (2026-12-18, exploratory): pushes under the SAME squeeze as the torque test (all hands
# --delta 0.05 --k_scale 0.05; before: robot hands pushed without squeeze, MANO with it) and a higher ceiling (100 N over
# 6 s, before 40 N over 4 s). Six world directions, protocol-C solver, 1 copy. Exp AA base / rec arms first, then the Exp Z
# cap arms. Output res_z/<arm>_<hand>_SQ_force_<dir>.npz (the old res_z/<arm>_<hand>_C_force_* are kept).
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs; G=$R/grasps/z
log() { echo "$(date +%H:%M) $*" >> $L/run_pushsq.out; }
source ~/miniconda3/etc/profile.d/conda.sh
sim() { ( cd $B/IsaacLab; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/tools/torque_test.py --gravity_ramp 0.3 --squeeze_dirs v2 "$@" > $L/pushsq_test.log 2>&1 ) || log "FAIL $*"
        local n=$(grep -c collisionStackSize $L/pushsq_test.log); [ "$n" -gt 0 ] && log "OVERFLOW ($n) in: $*"; }
csim() { local H=$1 OUT=$2 CS=$3; shift 3; [ -f $OUT ] && return; conda activate dga; local nk=$(python $R/tools/chunk_grasps.py split $H --size $CS); local parts=""
  for ((k=0; k<nk; k++)); do [ -f ${OUT%.npz}_k$k.npz ] || sim --grasps ${H%.npz}_k$k.npz "$@" --out ${OUT%.npz}_k$k.npz; parts="$parts ${OUT%.npz}_k$k.npz"; done
  conda activate dga; python $R/tools/chunk_grasps.py merge $OUT $parts > /dev/null; rm -f $parts ${H%.npz}_k*.npz; }
cd $R
for a in rec cap; do for hs in "shadow official" "leap leap" "dex3 dex3" "mano mano"; do read h SH <<< "$hs"; A=${a}_$h
  cp $G/${A}_test.npz $G/${A}_pushsq.npz
  for d in "px:1 0 0" "nx:-1 0 0" "py:0 1 0" "ny:0 -1 0" "pz:0 0 1" "nz:0 0 -1"; do
    csim $G/${A}_pushsq.npz $R/res_z/${A}_SQ_force_${d%%:*}.npz 300 --hand $SH --solver_iters 128 --copies 1 --force_dir ${d#*:} --tau_max 100 --t_ramp 6 --delta 0.05 --k_scale 0.05; done
  rm -f $G/${A}_pushsq.npz; log "P-SQ $A"; done; done
log "pushsq2 done"
