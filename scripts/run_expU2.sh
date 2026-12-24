#!/bin/bash
# Experiment U2: possible interactions inside the structure objective and with the test. Pre-registered 2026-12-13 ~04:20
# before running (user approved); starts after scripts/run_expU.sh, same grasps (first seed per hand), same tests.
# Arms (tools/refine_official.py):
#   regU  = the structure arms' looser joint regulariser (dq 0.3 rad) and selection, NO structure terms
#           (--w_struct 1 --struct_v 2 --struct_terms none): is part of the v2 / wrap gain just the looser regulariser?
#   v2sel = v2 exactly as in Exp N / Q / S (both terms, span target 0.8, same per-hand weight: Shadow 10, Allegro 1, LEAP 0.3,
#           Dex3-1 10, MANO 10) but best-iterate selection by the structure credit only, touch count as a tie-break
#           (--select_touch 0): does the "more touching bodies" selection push v2 toward stability?
# Tests (as Exp U): static screen at 16 iterations (not MANO); torque +-x and 6-direction pushes at protocol C.
# Contact forces: +x torque at C with --log_forces, 1 copy, on 300 random tested grasps (seed 0) per arm and hand for base,
#   v2, wrapU, regU, v2sel (+ spanU, wsU on Shadow / MANO): total hand-object normal force at the torque onset.
# Hypotheses: (1) regU vs base: small; v2 and wrapU beat regU (paired Q; Q at equal S_min); (2) v2sel vs v2: higher Q at
#   equal S_min; (3) at equal total grip force (Q ~ arm + grip force), the wrap arms' advantage over base shrinks.
# FIX 2026-12-13 11:30 (script bug, design unchanged): Exp U's and this script's pushes for the robot hands omitted --delta, so
#   torque_test.py's default 0.3 rad squeeze (stiff hand) was used instead of the pre-registered no-squeeze push (Exp T used
#   --delta 0.0). Found from the data (Shadow wrapU: most S_min = 0 while Q ~ 2.4). The bad Exp U push files are moved to
#   res_*/bad_delta03/ and re-run here first with --delta 0.0; MANO pushes (explicit --delta 0.05) were correct.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs
log() { echo "$(date +%H:%M) $*" >> $L/run_expU2.out; }
source ~/miniconda3/etc/profile.d/conda.sh
log "waiting for Exp U"; while pgrep -f "^/bin/bash scripts/run_expU.sh" > /dev/null; do sleep 60; done
GRIPOBJ="--object usd:$R/assets/usd/grip_r20_h120/grip_r20_h120.usd --object_friction 1.3 1.1"
C="--solver_iters 128 --copies 2"; TQ="--delta 0.05 --k_scale 0.05 --tau_max 6 --t_ramp 12"
sim() { ( cd $B/IsaacLab; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/tools/torque_test.py --gravity_ramp 0.3 --squeeze_dirs v2 $GRIPOBJ "$@" > $L/expU2_test.log 2>&1 ) || log "FAIL $*"
        local n=$(grep -c collisionStackSize $L/expU2_test.log); [ "$n" -gt 0 ] && log "OVERFLOW ($n) in: $*"
        local c=$(grep -c "Cuda context manager error" $L/expU2_test.log); [ "$c" -gt 0 ] && log "CUDA ERROR ($c) in: $*"; }
csim() { local H=$1 OUT=$2 CS=$3; shift 3; [ -f $OUT ] && return; conda activate dga; local nk=$(python $R/tools/chunk_grasps.py split $H --size $CS); local parts=""
  for ((k=0; k<nk; k++)); do [ -f ${OUT%.npz}_k$k.npz ] || sim --grasps ${H%.npz}_k$k.npz "$@" --out ${OUT%.npz}_k$k.npz; parts="$parts ${OUT%.npz}_k$k.npz"; done
  conda activate dga; python $R/tools/chunk_grasps.py merge $OUT $parts > /dev/null; rm -f $parts ${H%.npz}_k*.npz; }
# dir sim-hand refine-hand raw arm-prefix seed v2-weight base-arm v2-arm
HANDS=("dtq official shadow $R/grasps/dtq/fc_s121_i_off.npz fc s121 10 fcbase_s121 fcv2_s121" "al allegro allegro $R/grasps/al/s141_raw.npz - s141 1 base_s141 v2_s141"
       "lp leap leap $R/grasps/lp/s151_raw.npz - s151 0.3 base_s151 v2_s151" "d3 dex3 dex3 $R/grasps/d3/s191_raw.npz - s191 10 base_s191 v2_s191"
       "mn mano mano $R/grasps/mn/s201_raw.npz - s201 10 base_s201 v2_s201")
opts() { case $1 in regU) echo "--w_struct 1 --struct_v 2 --struct_terms none";; v2sel) echo "--w_struct $2 --struct_v 2 --select_touch 0";; esac; }
cd $R
# re-run the Exp U robot-hand pushes without squeeze
for h in "${HANDS[@]}"; do read D SH RH RAW PF SD W BA VA <<< "$h"; [ "$PF" = - ] && PF=""; G=$R/grasps/$D; [ $D = mn ] && continue
  AU="${PF}wrapU_$SD"; [ $D = dtq ] && AU="$AU ${PF}spanU_$SD ${PF}wsU_$SD"
  for A in $AU; do conda activate dga; mkdir -p $R/res_$D/bad_delta03
    for d in px nx py ny pz nz; do f=$R/res_$D/${A}_C_force_$d.npz; [ -f $f ] && python - $f <<'PY' && mv $f $R/res_$D/bad_delta03/
import sys, numpy as np; sys.exit(0 if eval(str(np.load(sys.argv[1], allow_pickle=True)["args"]))["delta"] == 0.3 else 1)
PY
    done
    for d in "px:1 0 0" "nx:-1 0 0" "py:0 1 0" "ny:0 -1 0" "pz:0 0 1" "nz:0 0 -1"; do
      csim $G/${A}_held.npz $R/res_$D/${A}_C_force_${d%%:*}.npz 300 --hand $SH --solver_iters 128 --copies 1 --delta 0.0 --force_dir ${d#*:} --tau_max 40 --t_ramp 4; done; log "P (re-run, no squeeze) $D $A"; done; done
log "Exp U pushes re-run done"
for h in "${HANDS[@]}"; do read D SH RH RAW PF SD W BA VA <<< "$h"; [ "$PF" = - ] && PF=""; G=$R/grasps/$D
  for a in regU v2sel; do A=${PF}${a}_${SD}; conda activate dga
    if [ ! -f $G/${A}_offref.npz ]; then nk=$(python tools/chunk_grasps.py split $RAW --size 256); parts=""
      for ((k=0; k<nk; k++)); do python tools/refine_official.py ${RAW%.npz}_k$k.npz $G/${A}_k$k.npz --hand $RH $(opts $a $W) >> $L/expU2_ref_$A.log 2>&1; parts="$parts $G/${A}_k$k.npz"; done
      python tools/chunk_grasps.py cat $G/${A}_offref.npz $parts > /dev/null || { log "refine failed $A"; exit 1; }
      rm -f $parts ${RAW%.npz}_k*.npz; log "refined $A: $(grep '^\[after\]' $L/expU2_ref_$A.log | head -1 | cut -c1-110)"; fi
    H=$G/${A}_held.npz
    if [ $D = mn ]; then H=$G/${A}_offref.npz
    elif [ ! -f $H ]; then nk=$(python tools/chunk_grasps.py split $G/${A}_offref.npz --size 200)
      for ((k=0; k<nk; k++)); do f=$R/res_$D/screenU_${A}_c$k.npz; [ -f $f ] || sim --hand $SH --grasps $G/${A}_offref_k$k.npz --delta 0.0 --sign 1 --out $f; done
      conda activate dga; rm -f $G/${A}_offref_k*.npz; python tools/held_from_screen.py $G/${A}_offref.npz $R/res_$D/screenU_${A} 200 $H >> $L/run_expU2.out; fi
    for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg); csim $H $R/res_$D/${A}_C_unisq_torque_$t.npz 300 --hand $SH $C $TQ --sign $sg; done; log "T $D $A"; done; done
log "torque done"
for h in "${HANDS[@]}"; do read D SH RH RAW PF SD W BA VA <<< "$h"; [ "$PF" = - ] && PF=""; G=$R/grasps/$D
  for a in regU v2sel; do A=${PF}${a}_${SD}; H=$G/${A}_held.npz; SQ="--delta 0.0"; [ $D = mn ] && { H=$G/${A}_offref.npz; SQ="--delta 0.05 --k_scale 0.05"; }
    for d in "px:1 0 0" "nx:-1 0 0" "py:0 1 0" "ny:0 -1 0" "pz:0 0 1" "nz:0 0 -1"; do
      csim $H $R/res_$D/${A}_C_force_${d%%:*}.npz 300 --hand $SH --solver_iters 128 --copies 1 --force_dir ${d#*:} --tau_max 40 --t_ramp 4 $SQ; done; log "P $D $A"; done; done
log "pushes done"
# contact forces on 300-grasp subsets
for h in "${HANDS[@]}"; do read D SH RH RAW PF SD W BA VA <<< "$h"; [ "$PF" = - ] && PF=""; G=$R/grasps/$D
  AR="$BA $VA ${PF}wrapU_$SD ${PF}regU_$SD ${PF}v2sel_$SD"; { [ $D = dtq ] || [ $D = mn ]; } && AR="$AR ${PF}spanU_$SD ${PF}wsU_$SD"
  for A in $AR; do H=$G/${A}_held.npz; [ $D = mn ] && H=$G/${A}_offref.npz; S=$G/${A}_sub300.npz; conda activate dga
    python - $H $S <<'PY'
import sys, numpy as np
d = dict(np.load(sys.argv[1], allow_pickle=True)); N = len(d["qpos"]); idx = np.sort(np.random.default_rng(0).choice(N, min(300, N), replace=False))
np.savez(sys.argv[2], **{k: (v[idx] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in d.items()}, sub_idx=idx)
PY
    f=$R/res_$D/${A}_CF_unisq_torque_pos.npz; [ -f $f ] || sim --hand $SH --grasps $S --solver_iters 128 --copies 1 $TQ --sign 1 --log_forces --out $f; log "F $D $A"; done; done
log "expU2 done"
