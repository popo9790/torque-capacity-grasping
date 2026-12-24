#!/bin/bash
# Protocol B (scripts/run_sqb.sh, A8.47) about another object axis. Same squeeze-pose construction, but the capacity LP that
# makes each grasp's squeeze pose uses the tested axis (torque_capacity_hf.py --axis), the torque test applies the reaction
# torque about that axis (torque_test.py --torque_axis), and the pushes (grip stability) use the same axis-specific squeeze.
# Exp Z / AA test sets (grasps/z/<arm>_<hand>_test.npz), arms base / cap / rec, five hands. Outputs res_sqb_<axis>/.
# usage: AXIS=y [GPU=2] [ARMS="base rec cap"] [HANDS="shadow allegro leap dex3 mano"] [NMAX=0 (all; >0 = first N grasps, pilot)]
#        [TAU_MAX=6] [T_RAMP=12 (torque ramp time; keep TAU_MAX / T_RAMP = 0.5 N m/s as protocol B)] [TAG=] [SKIP_PUSH=1 (pilot: torque only)] scripts/run_sqb_axis.sh
#   TQ_EXTRA="<torque_test.py args>": extra arguments for the torque test only (e.g. --rotate_dps 36, A8.60). Existing result
#   files are skipped, so a rerun without SKIP_PUSH adds the pushes to a torque-only run.
#   other objects: GDIR=<grasp dir with <arm>_<hand>_test.npz> OBJ_ARGS="--object usd:<usd> --mass <kg>" CAP_CENTER="x y z"
#   (moment reference, object frame) CAP_MASS=<kg> (capacity LP weight). Defaults: the drill (grasps/z, COM -0.0307 0.0244 0.0236).
#   simulator launch: RUN_GPU=<sandbox launcher> (this machine: envlogs/run_gpu.sh, one-GPU sandbox), else IsaacLab's
#   isaaclab.sh in $ISAACLAB (default ../IsaacLab next to the repo).
AXIS=${AXIS:-y}; ARMS=${ARMS:-"base rec cap"}; HANDS=${HANDS:-"shadow allegro leap dex3 mano"}; NMAX=${NMAX:-0}; TAU_MAX=${TAU_MAX:-6}; T_RAMP=${T_RAMP:-12}
R=${R:-$(cd "$(dirname "$0")/.." && pwd)}; ISAACLAB=${ISAACLAB:-$R/../IsaacLab}; G=${GDIR:-$R/grasps/z}; O=$R/res_sqb_${AXIS}${TAG}; S=$G/sqb_${AXIS}${TAG}
L=${L:-$R/../logs}; mkdir -p $O $S $L; OUT=$L/run_sqb_${AXIS}${TAG}.out
CAPC=${CAP_CENTER:-"-0.0307 0.0244 0.0236"}; CAPM=${CAP_MASS:+--mass $CAP_MASS}
case $AXIS in x) AV="1 0 0";; y) AV="0 1 0";; z) AV="0 0 1";; mix) AV="1 0 0";; esac
# AXIS=mix: per-grasp torque direction from key $AXIS_KEY ([N, 3], object frame) of the test files, for the squeeze LP and
# the torque test (A8.57); --torque_axis x is then only a placeholder. TQA = the --torque_axis value passed to the simulator.
TQA=$([ $AXIS = mix ] && echo x || echo $AXIS); AK=${AXIS_KEY:+--axis_key $AXIS_KEY}
[ $AXIS = mix ] && [ -z "$AXIS_KEY" ] && { echo "AXIS=mix needs AXIS_KEY"; exit 1; }
log() { echo "$(date '+%m-%d %H:%M') $*" >> $OUT; }
source ${CONDA_SH:-~/miniconda3/etc/profile.d/conda.sh}
sim() { local LG=$L/sqb_${AXIS}${TAG}_test_g${GPU:-0}.log   # per GPU: parallel instances (HANDS split) do not share a log
  if [ -n "$RUN_GPU" ]; then REPO=$R GPU=$GPU $RUN_GPU $LG tools/torque_test.py --gravity_ramp 0.3 --squeeze_dirs v2 --torque_axis $TQA $OBJ_ARGS "$@"
    grep -q "^\[run_gpu\] exit 0" $LG || log "FAIL $*"
  else ( cd $ISAACLAB; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/tools/torque_test.py --gravity_ramp 0.3 --squeeze_dirs v2 --torque_axis $TQA $OBJ_ARGS "$@" > $LG 2>&1 ) || log "FAIL $*"; fi
  local n=$(grep -c collisionStackSize $LG); [ "$n" -gt 0 ] && log "OVERFLOW ($n) in: $*"; true; }
tsim() { local H=$1 T=$2 OUTF=$3; shift 3; [ -f $OUTF ] && return; conda activate dga
  local nk=$(python $R/tools/chunk_grasps.py split $H --size 300); python $R/tools/chunk_grasps.py split $T --size 300 > /dev/null; local parts=""
  for ((k=0; k<nk; k++)); do [ -f ${OUTF%.npz}_k$k.npz ] || sim --grasps ${H%.npz}_k$k.npz --target ${T%.npz}_k$k.npz "$@" --out ${OUTF%.npz}_k$k.npz; parts="$parts ${OUTF%.npz}_k$k.npz"; done
  conda activate dga; python $R/tools/chunk_grasps.py merge $OUTF $parts > /dev/null; rm -f $parts ${H%.npz}_k*.npz ${T%.npz}_k*.npz; }
cd $R; conda activate dga
# capacity LP (torch "cuda"): with GPU set, keep it on that card (else it lands on GPU 0)
cap_lp() { if [ -n "$GPU" ]; then CUDA_VISIBLE_DEVICES=$GPU python tools/torque_capacity_hf.py "$@"; else python tools/torque_capacity_hf.py "$@"; fi; }
# 0. test grasps (pilot: the first NMAX)
for h in $HANDS; do for a in $ARMS; do A=${a}_$h; [ -f $S/${A}_test.npz ] && continue
  python - $G/${A}_test.npz $S/${A}_test.npz $NMAX <<'PY'
import sys, numpy as np
d = dict(np.load(sys.argv[1], allow_pickle=True)); N = len(d["qpos"]); n = int(sys.argv[3]) or N; idx = np.arange(min(n, N))
np.savez(sys.argv[2], **{k: (v[idx] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in d.items()})
PY
done; done
# 1. squeeze targets about this axis for every arm first (before any test)
for h in $HANDS; do for a in $ARMS; do A=${a}_$h; [ -f $S/${A}_bal.npz ] && continue
  cap_lp $S/${A}_test.npz $O/cap15_$A.npz --axis $AV $AK --center $CAPC $CAPM --squeeze_out $S/${A}_t15 2>&1 | grep -v Warn >> $OUT
  cap_lp $S/${A}_test.npz $O/cap100_$A.npz --axis $AV $AK --center $CAPC $CAPM --tol 0.01 --squeeze_out $S/${A}_t100 2>&1 | grep -v Warn >> $OUT
  python tools/merge_squeeze.py $S/${A}_t15 $S/${A}_t100 $S/$A >> $OUT; done; done
log "targets done (axis $AXIS, hands $HANDS, torque 0 -> $TAU_MAX N m over $T_RAMP s)"
# 2. torque test about AXIS, then 3. pushes, per arm
declare -A SHN=([shadow]=official [allegro]=allegro [leap]=leap [dex3]=dex3 [mano]=mano)
for h in $HANDS; do SH=${SHN[$h]}; for a in $ARMS; do A=${a}_$h
  cp $S/${A}_test.npz $S/${A}_grasps.npz
  for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg)
    tsim $S/${A}_grasps.npz $S/${A}_bal.npz $O/${A}_unisq_torque_$t.npz --hand $SH --solver_iters 128 --copies 2 --k_scale 0.05 --tau_max $TAU_MAX --t_ramp $T_RAMP --sign $sg $AK $TQ_EXTRA; done
  log "T $A"
  [ -n "$SKIP_PUSH" ] && { rm -f $S/${A}_grasps.npz; continue; }
  for d in "px:1 0 0" "nx:-1 0 0" "py:0 1 0" "ny:0 -1 0" "pz:0 0 1" "nz:0 0 -1"; do
    tsim $S/${A}_grasps.npz $S/${A}_bal.npz $O/${A}_force_${d%%:*}.npz --hand $SH --solver_iters 128 --copies 1 --k_scale 0.05 --force_dir ${d#*:} --tau_max 100 --t_ramp 6; done
  rm -f $S/${A}_grasps.npz; log "P $A"; done; done
log "sqb axis $AXIS done"
