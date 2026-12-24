#!/bin/bash
# A8.62: screwdriver protocol B at low friction (hand AND object at mu; PhysX averages the two) so that Q is not set by the test
# ceiling (A8.61: at mu 1 the friction grip self-locks). Stage 1, calibration: Shadow base and r16y, first 100 A8.56 grasps each
# (A8.56 squeeze poses), +y, 0 -> 10 N m over 20 s, 2 copies, mu in MU_GRID (one mu per GPU at a time). Rule fixed before the
# results: the largest mu with a capped share (median copy at 10 N m) <= 10% in both arms, else 0.1. Stage 2: full protocol B
# at that mu (A8.56 test sets and squeeze poses, torque both directions 10 N m / 20 s, six pushes 100 N, pushes at the same mu),
# hands split over the two GPUs. Outputs res_sd_mu/ (calibration, chosen mu, logs) and res_sqb_y_sdmu/; analysis:
#   GDIR=grasps/tool_phillips_screwdriver/scrmu python tools/sqb_analysis.py y _sdmu base:r16y
# usage: GPUS="4 5" RUN_GPU=<sandbox launcher> scripts/run_sd_mu.sh
R=${R:-$(cd "$(dirname "$0")/.." && pwd)}; N=phillips_screwdriver; G=$R/grasps/tool_$N; S0=$G/scr/sqb_y_sd; GM=$G/scrmu; SM=$GM/sqb_y_sdmu
D=$R/res_sd_mu; W=$D/grasps; L=$D/logs; mkdir -p $W $L $SM $R/res_sqb_y_sdmu; read GA GB <<< "$GPUS"; MU_GRID=${MU_GRID:-"0.1 0.2 0.3 0.4"}
export CONDA_SH=${CONDA_SH:-${HOME}/miniconda3/etc/profile.d/conda.sh}; source $CONDA_SH; conda activate dga; cd $R
U=$R/assets/usd/$N/$N.usd; ST=$D/status; log() { echo "$(date '+%m-%d %H:%M') $*" >> $ST; }
# stage 1
for a in base r16y; do for k in test bal; do [ -f $W/${a}_shadow_$k.npz ] || python - $S0/${a}_shadow_$k.npz $W/${a}_shadow_$k.npz <<'PY'
import sys, numpy as np
d = dict(np.load(sys.argv[1], allow_pickle=True)); M = len(d["qpos"]); idx = np.arange(min(100, M))
np.savez(sys.argv[2], **{k: (v[idx] if np.ndim(v) and len(v) == M and k != "joint_names" else v) for k, v in d.items()})
PY
done; done
cal() { local mu=$1 gpu=$2; for a in base r16y; do local o=$D/cal_mu${mu}_$a.npz LG=$L/cal_mu${mu}_$a.log; [ -f $o ] && continue
  REPO=$R GPU=$gpu $RUN_GPU $LG tools/torque_test.py --gravity_ramp 0.3 --squeeze_dirs v2 --torque_axis y --object usd:$U --mass 0.0978 \
    --grasps $W/${a}_shadow_test.npz --target $W/${a}_shadow_bal.npz --hand official --solver_iters 128 --copies 2 --k_scale 0.05 \
    --tau_max 10 --t_ramp 20 --sign 1 --hand_friction $mu $mu --object_friction $mu $mu --out $o
  grep -q "^\[run_gpu\] exit 0" $LG || log "FAIL cal mu $mu $a"; done; }
set -- $MU_GRID
while [ $# -gt 0 ]; do cal $1 $GA & P1=$!; [ -n "$2" ] && { cal $2 $GB & P2=$!; wait $P2; }; wait $P1; shift; shift; done
MU=$(python - $D $MU_GRID 2>> $ST <<'PY'
import sys, os, numpy as np
D, grid = sys.argv[1], sys.argv[2:]; ok = []
for mu in grid:
    sh = []
    for a in ("base", "r16y"):
        f = f"{D}/cal_mu{mu}_{a}.npz"
        if not os.path.exists(f): sh.append(1.0); continue
        z = np.load(f); g = z["grasp_idx"]; assert (z["max_pos"] > 0).all(), f"{f}: frozen rows"
        Q = np.array([np.median(z["tolerance"][g == i]) for i in range(g.max() + 1)])
        sh.append(np.mean(Q >= 10 - 1e-6))
        print(f"mu {mu} {a}: capped {sh[-1]:.0%}  Q=0 {np.mean(Q == 0):.0%}  Q<1 {np.mean(Q < 1):.0%}  median Q {np.median(Q):.2f}  mean Q {Q.mean():.2f}", file=sys.stderr)
    if max(sh) <= 0.10: ok.append(float(mu))
print(max(ok) if ok else 0.1)
PY
)
[ -n "$MU" ] || { log "FAIL choosing mu"; exit 1; }
log "calibration done: chosen mu $MU"; echo $MU > $D/mu
# stage 2: A8.56 test sets and squeeze poses (run_sqb_axis.sh skips the LP when the files exist)
for f in $S0/*_test.npz $S0/*_bal.npz; do b=$(basename $f); case $b in *_t15_*|*_t100_*) continue;; esac; ln -sfn $f $SM/$b; done
for f in $R/res_sqb_y_sd/cap15_*.npz $R/res_sqb_y_sd/cap100_*.npz; do ln -sfn $f $R/res_sqb_y_sdmu/$(basename $f); done
sq() { GPU=$1 HANDS="$2" GDIR=$GM ARMS="base r16y" AXIS=y TAU_MAX=10 T_RAMP=20 TAG=_sdmu L=$L RUN_GPU=$RUN_GPU \
  OBJ_ARGS="--object usd:$U --mass 0.0978 --hand_friction $MU $MU --object_friction $MU $MU" CAP_CENTER="0 0.044 0" CAP_MASS=0.0978 \
  bash $R/scripts/run_sqb_axis.sh; }
sq $GA "shadow dex3" & P1=$!; sq $GB "allegro leap mano" & P2=$!; wait $P1 $P2
grep -q FAIL $L/run_sqb_y_sdmu.out && log "FAIL in stage 2 (see logs/run_sqb_y_sdmu.out)"
log "stage 2 done (mu $MU)"
