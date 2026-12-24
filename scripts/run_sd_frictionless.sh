#!/bin/bash
# A8.61: truly frictionless screwdriver test. PhysX averages hand and object friction (combine mode "average"), so the earlier
# "object friction 0" runs (A8.59 D2, cvx0/sdf0) were really mu ~ 0.5. Here hand AND object friction are 0. Same first 100 base
# grasps as run_sd_collider.sh, torque +y 0 -> 30 N m over 60 s, 2 copies, --log_q. F0: gravity as before; F0W: weightless.
# usage: H=<shadow|mano> GPU=<card> RUN_GPU=<sandbox launcher> OUTD=<dir> scripts/run_sd_frictionless.sh
R=${R:-$(cd "$(dirname "$0")/.." && pwd)}; N=phillips_screwdriver; OUTD=${OUTD:-$R/res_sd_collider}; W=$OUTD/grasps; h=$H
source ${CONDA_SH:-${HOME}/miniconda3/etc/profile.d/conda.sh}; conda activate dga; cd $R
U=$R/assets/usd/$N/$N.usd; declare -A SHN=([shadow]=official [mano]=mano)
[ -f $W/base_${h}_test.npz ] || { echo "FAIL no grasps $h" >> $OUTD/status_f0; exit 1; }
run() { local tag=$1; shift; local o=$OUTD/${tag}_$h.npz LG=$OUTD/logs/${tag}_$h.log; [ -f $o ] && return
  REPO=$R GPU=$GPU $RUN_GPU $LG tools/torque_test.py --gravity_ramp 0.3 --squeeze_dirs v2 --torque_axis y --object usd:$U --mass 0.0978 \
    --grasps $W/base_${h}_test.npz --target $W/base_${h}_bal.npz --hand ${SHN[$h]} --solver_iters 128 --copies 2 --k_scale 0.05 \
    --tau_max 30 --t_ramp 60 --sign 1 --log_q --hand_friction 0 0 --object_friction 0 0 --out $o "$@"
  grep -q "^\[run_gpu\] exit 0" $LG || echo "FAIL $tag $h" >> $OUTD/status_f0; }
run f0; run f0w --weightless
echo "$(date '+%m-%d %H:%M') frictionless $h done" >> $OUTD/status_f0
