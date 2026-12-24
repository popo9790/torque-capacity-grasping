#!/bin/bash
# Solver-convergence check (2026-12-11 evening): the MANO port showed Q under the uniform squeeze rising with solver position
# iterations (16 -> 64 -> 128: median 0.36 -> 1.50 -> 2.28) and with link inertia (x10: 2.58). Same check on every hand,
# 64 random held grasps each (seed 0; Shadow Exp D fc_s81, Allegro K base_s141, LEAP L base_s151, Dex3-1 Q base_s191, MANO seed-99
# test grasps), +x torque, squeeze v2 delta 0.05, 2 copies: conditions it16 (default), it64, it128, in10 (inertia x10, 16 its).
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs
log() { echo "$(date +%H:%M) $*" >> $L/run_conv.out; }
source ~/miniconda3/etc/profile.d/conda.sh; conda activate rpl_isaaclab; cd $B/IsaacLab
GRIPOBJ="--object usd:$R/assets/usd/grip_r20_h120/grip_r20_h120.usd --object_friction 1.3 1.1"
for h in shadow allegro leap dex3 mano; do H=$([ $h = shadow ] && echo official || echo $h)
  for c in "it16:" "it64:--solver_iters 64" "it128:--solver_iters 128" "in10:--inertia_scale 10"; do n=${c%%:*}; o=${c#*:}
    [ -f $R/res_conv/${h}_$n.npz ] && continue
    ./isaaclab.sh -p $R/tools/torque_test.py --hand $H --gravity_ramp 0.3 --squeeze_dirs v2 $GRIPOBJ --grasps $R/res_conv/${h}_64.npz --delta 0.05 --k_scale 0.05 --sign 1 --tau_max 3 --t_ramp 6 --copies 2 $o --out $R/res_conv/${h}_$n.npz > $L/conv_test.log 2>&1 || log "FAIL $h $n"
    k=$(grep -cE "collisionStackSize|Cuda context manager error" $L/conv_test.log); [ "$k" -gt 0 ] && log "SIM ERROR ($k) $h $n"
    log "$h $n $(grep -oE 'median tolerance.*%' $L/conv_test.log)"; done; done
log "conv done"
