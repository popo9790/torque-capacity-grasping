#!/bin/bash
# Experiment U: which part of the v2 structure objective is torque-SPECIFIC? 2x2 ablation of the two power-wrap terms on five
# hands. Pre-registered 2026-12-13 before running (user approved).
# Finding behind it: the v2 span term (target 0.8 x mean chain length) was barely active -- base grasps already exceed 0.8 for
#   74 % (LEAP) / 94 % (MANO) and on seed-99 MANO grasps v2 == wrap-only exactly -- so v2 tested mostly the wrap term; and at
#   equal converged S_min v2 helped only Dex3-1 (A8.30), while the span DESCRIPTOR predicts Q at equal S_min on 4 data sets.
# Arms (same generated grasps, first seed of each hand; tools/refine_official.py --struct_v 2 --struct_terms ...):
#   base (exists), v2 (exists; wrap + span 0.8), and NEW:  wrapU = wrap only;  spanU = span only with a binding target;
#   wsU = wrap + binding span.  Binding span target per hand = 1.25 x the 90th percentile of the base grasps' span (geometry
#   only, no torque data): Shadow 1.046, Allegro 0.873, LEAP 1.096, Dex3-1 1.011, MANO 1.619.
#   Weight per new arm and hand: the Exp N rule on the first 64 generated grasps (no torque data): largest of 0.3/1/3/10 with
#   <= 2 % penetrating > 1 mm and median hand motion <= base + 3 mm. All structure arms share the looser joint regulariser.
# Grasps: Shadow Exp I/N fc s121 (678), Allegro s141 (2099), LEAP s151 (2146), Dex3-1 s191 (1148), MANO s201 (1051).
# Tests as Exp S/T: static screen as the existing held sets (16 iterations, no squeeze, 4 copies; MANO: none, all grasps tested);
#   torque +-x at the converged protocol C (128 its, 6 N m cap, 12 s ramp, squeeze v2 0.05, 2 copies); 6-direction pushes at C
#   (1 copy; no squeeze, stiff hand; MANO with the squeeze). Outputs suffix C; screens res_*/screenU_<arm>_c<k>.npz.
# Primary hypothesis (per hand, then pooled over hands): spanU shifts the torque-vs-stability frontier UP relative to wrapU
#   (arm effect on Q at equal S_min: regression Q ~ arm + S_min (+ S_min^2) over held grasps, and 1-to-1 matching |dS| <= 1 N),
#   while wrapU raises S_min more than spanU (paired by source grasp). Secondary: each arm vs base (paired Q over all generated
#   grasps, and at equal S_min); wsU vs wrapU (does a binding span add a torque-specific gain on top of the wrap?).
# AMENDMENT 2026-12-13 ~03:45, before ANY test of the new arms (only refinement calibrations had run): the manipulation check
#   failed for the span term. On the 64 calibration grasps the binding span target moved span only on Shadow (0.57 -> 0.70) and
#   MANO (0.96 -> 1.23); Allegro 0.56 -> 0.58, LEAP 0.84 -> 0.84, Dex3-1 0.67 -> 0.69. Also tried (no torque data): annealed
#   soft-contact width (6 / 12 mm -> 2 mm), continuous selection credit min(span / target, 1) (--span_sat soft), and a 3x / 10x
#   looser hand-pose regulariser (--pose_reg_scale): hand rotation stays ~1 deg and span <= 0.59 / 0.84 / 0.73. Conclusion: the
#   axial spread is set by the hand's pose relative to the handle (a re-grasp), which local refinement cannot change on these
#   hands -> it belongs in the generator (proposed separately). Amended design:
#   - wrapU (wrap only, calibrated weights) on all five hands: wrap-only vs base, and vs v2;
#   - spanU / wsU (span with --span_sat soft, weights re-calibrated by the same rule) on Shadow and MANO only: the full 2x2 there.
#   Hypotheses unchanged (primary: spanU vs wrapU frontier shift, now on Shadow and MANO).
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs
log() { echo "$(date +%H:%M) $*" >> $L/run_expU.out; }
source ~/miniconda3/etc/profile.d/conda.sh
GRIPOBJ="--object usd:$R/assets/usd/grip_r20_h120/grip_r20_h120.usd --object_friction 1.3 1.1"
C="--solver_iters 128 --copies 2"; TQ="--delta 0.05 --k_scale 0.05 --tau_max 6 --t_ramp 12"
sim() { ( cd $B/IsaacLab; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/tools/torque_test.py --gravity_ramp 0.3 --squeeze_dirs v2 $GRIPOBJ "$@" > $L/expU_test.log 2>&1 ) || log "FAIL $*"
        local n=$(grep -c collisionStackSize $L/expU_test.log); [ "$n" -gt 0 ] && log "OVERFLOW ($n) in: $*"
        local c=$(grep -c "Cuda context manager error" $L/expU_test.log); [ "$c" -gt 0 ] && log "CUDA ERROR ($c) in: $*"; }
csim() { local H=$1 OUT=$2 CS=$3; shift 3; [ -f $OUT ] && return; conda activate dga; local nk=$(python $R/tools/chunk_grasps.py split $H --size $CS); local parts=""
  for ((k=0; k<nk; k++)); do [ -f ${OUT%.npz}_k$k.npz ] || sim --grasps ${H%.npz}_k$k.npz "$@" --out ${OUT%.npz}_k$k.npz; parts="$parts ${OUT%.npz}_k$k.npz"; done
  conda activate dga; python $R/tools/chunk_grasps.py merge $OUT $parts > /dev/null; rm -f $parts ${H%.npz}_k*.npz; }
# hand: dir sim-hand refine-hand raw arm-prefix span-target
HANDS=("dtq official shadow $R/grasps/dtq/fc_s121_i_off.npz fc s121 1.046" "al allegro allegro $R/grasps/al/s141_raw.npz '' s141 0.873"
       "lp leap leap $R/grasps/lp/s151_raw.npz '' s151 1.096" "d3 dex3 dex3 $R/grasps/d3/s191_raw.npz '' s191 1.011" "mn mano mano $R/grasps/mn/s201_raw.npz '' s201 1.619")
arms() { case $1 in dtq|mn) echo "wrapU spanU wsU";; *) echo "wrapU";; esac; }
opts() { case $1 in wrapU) echo "--struct_v 2 --struct_terms wrap";; spanU) echo "--struct_v 2 --struct_terms span --span_target $2 --span_sat soft";; wsU) echo "--struct_v 2 --struct_terms both --span_target $2 --span_sat soft";; esac; }
cd $R; conda activate dga
# step 1: weight calibration (first 64 generated grasps, no torque data)
for h in "${HANDS[@]}"; do read D SH RH RAW PF SD ST <<< "$h"; PF=${PF//\'/}; CAL=$L/expU_cal_${D}
  [ -f $CAL.txt ] && continue
  python - $RAW $CAL.raw.npz <<'PY'
import sys, numpy as np
d = dict(np.load(sys.argv[1], allow_pickle=True)); N = len(d["qpos"])
np.savez(sys.argv[2], **{k: (v[:64] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in d.items()})
PY
  python tools/refine_official.py $CAL.raw.npz $CAL.base.npz --hand $RH > /dev/null 2>&1
  for a in wrapU spanU wsU; do for w in 0.3 1 3 10; do python tools/refine_official.py $CAL.raw.npz $CAL.$a.$w.npz --hand $RH --w_struct $w $(opts $a $ST) > /dev/null 2>&1; done; done
  python - $CAL > $CAL.txt <<'PY'
import sys, numpy as np
c = sys.argv[1]; b = np.median(np.load(f"{c}.base.npz")["offref_dtrans_mm"])
for a in ("wrapU", "spanU", "wsU"):
    ok = [w for w in ("0.3", "1", "3", "10") if np.mean(np.load(f"{c}.{a}.{w}.npz")["offref_pen_after"] > 1.0) <= 0.02 and np.median(np.load(f"{c}.{a}.{w}.npz")["offref_dtrans_mm"]) <= b + 3.0]
    print(a, ok[-1] if ok else "0.3", "base_motion %.1f" % b, " ".join(f"{w}:{np.mean(np.load(f'{c}.{a}.{w}.npz')['offref_pen_after'] > 1.0):.0%}/{np.median(np.load(f'{c}.{a}.{w}.npz')['offref_dtrans_mm']):.1f}mm" for w in ("0.3", "1", "3", "10")))
PY
  log "calibration $D: $(tr '\n' ';' < $CAL.txt)"; done
# step 2: refinement of all generated grasps
for h in "${HANDS[@]}"; do read D SH RH RAW PF SD ST <<< "$h"; PF=${PF//\'/}; G=$R/grasps/$D
  for a in $(arms $D); do A=${PF}${a}_${SD}; [ -f $G/${A}_offref.npz ] && continue
    W=$(grep "^$a " $L/expU_cal_${D}.txt | cut -d' ' -f2); nk=$(python tools/chunk_grasps.py split $RAW --size 256); parts=""
    for ((k=0; k<nk; k++)); do python tools/refine_official.py ${RAW%.npz}_k$k.npz $G/${A}_k$k.npz --hand $RH --w_struct $W $(opts $a $ST) >> $L/expU_ref_$A.log 2>&1; parts="$parts $G/${A}_k$k.npz"; done
    python tools/chunk_grasps.py cat $G/${A}_offref.npz $parts > /dev/null || { log "refine failed $A"; exit 1; }
    rm -f $parts ${RAW%.npz}_k*.npz; log "refined $A (w $W): $(grep '^\[after\]' $L/expU_ref_$A.log | head -1 | cut -c1-110)"; done; done
# step 3: static screen (not MANO) -> held sets
for h in "${HANDS[@]}"; do read D SH RH RAW PF SD ST <<< "$h"; PF=${PF//\'/}; G=$R/grasps/$D; [ $D = mn ] && continue
  for a in $(arms $D); do A=${PF}${a}_${SD}; [ -f $G/${A}_held.npz ] && continue
    conda activate dga; nk=$(python tools/chunk_grasps.py split $G/${A}_offref.npz --size 200)
    for ((k=0; k<nk; k++)); do f=$R/res_$D/screenU_${A}_c$k.npz; [ -f $f ] || sim --hand $SH --grasps $G/${A}_offref_k$k.npz --delta 0.0 --sign 1 --out $f; done
    conda activate dga; rm -f $G/${A}_offref_k*.npz; python tools/held_from_screen.py $G/${A}_offref.npz $R/res_$D/screenU_${A} 200 $G/${A}_held.npz >> $L/run_expU.out; done; done
log "screens done"
# step 4: torque at C
for h in "${HANDS[@]}"; do read D SH RH RAW PF SD ST <<< "$h"; PF=${PF//\'/}; G=$R/grasps/$D
  for a in $(arms $D); do A=${PF}${a}_${SD}; H=$G/${A}_held.npz; [ $D = mn ] && H=$G/${A}_offref.npz
    for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg); csim $H $R/res_$D/${A}_C_unisq_torque_$t.npz 300 --hand $SH $C $TQ --sign $sg; done; log "T $D $A"; done; done
log "torque done"
# step 5: pushes at C
for h in "${HANDS[@]}"; do read D SH RH RAW PF SD ST <<< "$h"; PF=${PF//\'/}; G=$R/grasps/$D
  for a in $(arms $D); do A=${PF}${a}_${SD}; H=$G/${A}_held.npz; SQ="--delta 0.0"; [ $D = mn ] && { H=$G/${A}_offref.npz; SQ="--delta 0.05 --k_scale 0.05"; }   # --delta 0.0 added 2026-12-13 (error 16: the first run used the 0.3 default; re-run in run_expU2.sh)
    for d in "px:1 0 0" "nx:-1 0 0" "py:0 1 0" "ny:0 -1 0" "pz:0 0 1" "nz:0 0 -1"; do
      csim $H $R/res_$D/${A}_C_force_${d%%:*}.npz 300 --hand $SH --solver_iters 128 --copies 1 --force_dir ${d#*:} --tau_max 40 --t_ramp 4 $SQ; done; log "P $D $A"; done; done
log "expU done"
