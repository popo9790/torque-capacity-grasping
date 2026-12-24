#!/bin/bash
# Experiments S (phase 2) and T: everything at the CONVERGED solver protocol "C" (error 15 / A8.28): --solver_iters 128,
# torque cap 6 N m with a 12 s ramp (0.5 N m/s as before), uniform squeeze v2 delta 0.05 k_scale 0.05, 2 copies per grasp,
# chunks of 300 grasps. Output suffix "C". Pre-registered 2026-12-12 ~01:40 before running (user approved the plan).
#
# Step 0, push convergence: 64-grasp subsets of res_conv/ (Shadow, LEAP), 6-direction push (delta 0, 40 N cap, 4 s) at 16 vs
#   128 iterations, 1 copy. Rule: if S_min's rank correlation (16 vs 128) is < 0.8 on either hand, pushes are re-run at C for
#   the Exp T sets (step 3); otherwise the existing S_min is kept for the equal-S_min matching.
# Step 1, Exp S phase 2 = MANO (grasps of scripts/run_expS_gen.sh: base / v2 x seeds 201 / 202, 2039 per arm):
#   NO static screen (same-model grasps touch without preload: the no-squeeze screen holds ~5 % even at 128 iterations) --
#   every refined grasp gets the torque test; "held" = held until the torque onset in both directions (stage 1);
#   Q = min(+x, -x) with drops 0. Pushes WITH the squeeze (delta 0.05; deviation: no-squeeze pushes would drop ~all) at C, 1 copy.
#   Hypotheses: (1) v2 > base, paired by source grasp and at equal S_min; (2) per Exp R / A8.27 the transferable structure
#   predicts Q controlling S_min and template: prox negative, span positive; opposition is NOT predicted to help.
# Step 2, Exp T = re-validation of the main claims at C, torque +-x on the existing held sets (static screens and held sets
#   kept: the 16-iteration screen holds nearly the same grasps, LEAP subset 88 % vs 92 %):
#   Shadow Exp D (8 arms; C1 / C4 rule), Exp N / Q pairs (C3 v2 objective): Shadow fcbase / fcv2 s121-122, Allegro base / v2
#   s141-142, LEAP base / v2 s151-152, Dex3-1 base / v2 s191-192; Shadow Exp E (same-hand descriptors).
#   Hypotheses: the conclusions of A8.23 / A8.24 / A8.26 / A8.27 keep their direction (rule arms > plain at equal S_min; v2 >
#   base paired; descriptor signs). Any reversal is reported as such.
# Step 3: pushes at C for the Exp T sets, only if step 0 says so.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs
log() { echo "$(date +%H:%M) $*" >> $L/run_expT.out; }
source ~/miniconda3/etc/profile.d/conda.sh
GRIPOBJ="--object usd:$R/assets/usd/grip_r20_h120/grip_r20_h120.usd --object_friction 1.3 1.1"
C="--solver_iters 128 --copies 2"; TQ="--delta 0.05 --k_scale 0.05 --tau_max 6 --t_ramp 12"
sim() { ( cd $B/IsaacLab; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/tools/torque_test.py --gravity_ramp 0.3 --squeeze_dirs v2 $GRIPOBJ "$@" > $L/expT_test.log 2>&1 ) || log "FAIL $*"
        local n=$(grep -c collisionStackSize $L/expT_test.log); [ "$n" -gt 0 ] && log "OVERFLOW ($n) in: $*"
        local c=$(grep -c "Cuda context manager error" $L/expT_test.log); [ "$c" -gt 0 ] && log "CUDA ERROR ($c) in: $*"; }
csim() { local H=$1 OUT=$2; shift 2; [ -f $OUT ] && return; conda activate dga; local nk=$(python $R/tools/chunk_grasps.py split $H --size 300); local parts=""
  for ((k=0; k<nk; k++)); do [ -f ${OUT%.npz}_k$k.npz ] || sim --grasps ${H%.npz}_k$k.npz "$@" --out ${OUT%.npz}_k$k.npz; parts="$parts ${OUT%.npz}_k$k.npz"; done
  conda activate dga; python $R/tools/chunk_grasps.py merge $OUT $parts > /dev/null; rm -f $parts ${H%.npz}_k*.npz; }
tq() { local D=$1 HAND=$2 A=$3 H=$4; for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg); csim $H $R/res_$D/${A}_C_unisq_torque_$t.npz --hand $HAND $C $TQ --sign $sg; done; log "T $D $A"; }
push() { local D=$1 HAND=$2 A=$3 H=$4; shift 4; for d in "px:1 0 0" "nx:-1 0 0" "py:0 1 0" "ny:0 -1 0" "pz:0 0 1" "nz:0 0 -1"; do   # extra args: squeeze
  csim $H $R/res_$D/${A}_C_force_${d%%:*}.npz --hand $HAND --solver_iters 128 --copies 1 --force_dir ${d#*:} --tau_max 40 --t_ramp 4 "$@"; done; log "P $D $A"; }
# (pushes as in the original protocol: no squeeze, default stiff hand k_scale 1; MANO: squeeze delta 0.05 at k_scale 0.05)
# step 0
for h in shadow leap; do HH=$([ $h = shadow ] && echo official || echo $h); for it in 16 128; do for d in "px:1 0 0" "nx:-1 0 0" "py:0 1 0" "ny:0 -1 0" "pz:0 0 1" "nz:0 0 -1"; do
  f=$R/res_conv/${h}_push_it${it}_${d%%:*}.npz; [ -f $f ] || sim --hand $HH --grasps $R/res_conv/${h}_64.npz --solver_iters $it --copies 1 --delta 0.0 --force_dir ${d#*:} --tau_max 40 --t_ramp 4 --out $f; done; done; done
conda activate dga; cd $R
python - > $L/expT_step0.txt <<'PY'
import numpy as np, sys
from scipy.stats import spearmanr
sys.path.insert(0, "tools"); from two_stage import load
bad, msg = False, []
for h in ("shadow", "leap"):
    S = {it: np.min(np.stack([load([f"res_conv/{h}_push_it{it}_{d}.npz"])[0] for d in ("px", "nx", "py", "ny", "pz", "nz")]), 0) for it in (16, 128)}
    r = spearmanr(S[16], S[128])[0]; bad |= r < 0.8; msg.append(f"{h} S_min {S[16].mean():.1f} -> {S[128].mean():.1f} N rho {r:+.2f}")
print("yes" if bad else "no", "; ".join(msg))
PY
PUSH=$(cut -d' ' -f1 $L/expT_step0.txt); log "step 0: re-run pushes = $(cat $L/expT_step0.txt)"
# step 1: MANO
for a in base_s201 v2_s201 base_s202 v2_s202; do tq mn mano $a $R/grasps/mn/${a}_offref.npz; done
# step 2: Exp T torque
for a in fc_s81 fc_s82 tqb_s81 tqb_s82 fcst_s81 fcst_s82 tqbst_s81 tqbst_s82; do tq dtq official $a $R/grasps/dtq/${a}_held.npz; done
for a in fcbase_s121 fcv2_s121 fcbase_s122 fcv2_s122; do tq dtq official $a $R/grasps/dtq/${a}_held.npz; done
for a in base_s141 v2_s141 base_s142 v2_s142; do tq al allegro $a $R/grasps/al/${a}_held.npz; done
for a in base_s151 v2_s151 base_s152 v2_s152; do tq lp leap $a $R/grasps/lp/${a}_held.npz; done
for a in base_s191 v2_s191 base_s192 v2_s192; do tq d3 dex3 $a $R/grasps/d3/${a}_held.npz; done
for a in fc_s81 fc_s82 tqb_s81 tqb_s82 fcst_s81 fcst_s82 tqbst_s81 tqbst_s82; do tq dtqo official $a $R/grasps/dtqo/${a}_held.npz; done
log "expT torque done"
# MANO pushes (with squeeze)
for a in base_s201 v2_s201 base_s202 v2_s202; do push mn mano $a $R/grasps/mn/${a}_offref.npz --delta 0.05 --k_scale 0.05; done
# step 3
if [ "$PUSH" = yes ]; then
  for a in fc_s81 fc_s82 tqb_s81 tqb_s82 fcst_s81 fcst_s82 tqbst_s81 tqbst_s82 fcbase_s121 fcv2_s121 fcbase_s122 fcv2_s122; do push dtq official $a $R/grasps/dtq/${a}_held.npz --delta 0.0; done
  for a in base_s141 v2_s141 base_s142 v2_s142; do push al allegro $a $R/grasps/al/${a}_held.npz --delta 0.0; done
  for a in base_s151 v2_s151 base_s152 v2_s152; do push lp leap $a $R/grasps/lp/${a}_held.npz --delta 0.0; done
  for a in base_s191 v2_s191 base_s192 v2_s192; do push d3 dex3 $a $R/grasps/d3/${a}_held.npz --delta 0.0; done
  for a in fc_s81 fc_s82 tqb_s81 tqb_s82 fcst_s81 fcst_s82 tqbst_s81 tqbst_s82; do push dtqo official $a $R/grasps/dtqo/${a}_held.npz --delta 0.0; done
fi
log "expT done"
