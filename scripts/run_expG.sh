#!/bin/bash
# (2026-12-10 03:30: torque / push runs chunked to <= 200 grasps after a collision-stack overflow at 476 grasps)
# Experiment G: screened structure templates (grip). Pre-registered 2026-12-10 before running (commit of this file):
#  A. screening: 24 candidate templates (tools/mine_templates.py --rule hf2 --qmin 1.5 --k 24 --start 60 --tag TWC, pool =
#     Exp D + F grasps, held, Q >= 1.5, hand-agnostic rule) -> each template: Dexonomy 3 epochs (150 inits), seed 95,
#     force-closure task, no filter -> official hand + refine -> static screen -> uniform-squeeze torque +-x.
#     Keep templates with >= 10 held grasps and mean Q >= 1.3; if fewer than 3 pass, the top 3 by mean Q (>= 10 held).
#  B. final, fresh seeds 101/102: fc (templates 2+3, 25 epochs) vs tws (selected templates, ~2400 inits in total);
#     tests: uniform-squeeze torque +-x and 6-direction push (S_min). Also validates the refined hand-agnostic rule
#     HF2+ = opp >= 120 & prox_opp <= 0.45 & leaf_rest <= 0.4 & n_rest >= 3 (tools/handfree_features.py) on all Exp G grasps.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs; X=$R/third_party/Dexonomy; G=$R/grasps/dtq; RES=$R/res_dtq
log() { echo "$(date +%H:%M) $*" >> $L/run_expG.out; }
source ~/miniconda3/etc/profile.d/conda.sh; export MUJOCO_GL=egl
SIMOBJ="--object usd:$R/assets/usd/grip_r20_h120/grip_r20_h120.usd --object_friction 1.3 1.1"
sim() { ( cd $B/IsaacLab; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/tools/torque_test.py --gravity_ramp 0.3 $SIMOBJ "$@" > $L/expG_test.log 2>&1 ) || log "FAIL $*"
        local n=$(grep -c collisionStackSize $L/expG_test.log); [ "$n" -gt 0 ] && log "OVERFLOW ($n) in: $*"; }
csim() {  # chunked sim: csim <held.npz> <out.npz> <sim args...>  (<= 200 grasps per run, merged)
  local H=$1 OUT=$2; shift 2; conda activate dga; local nk=$(python $R/tools/chunk_grasps.py split $H --size 200); local parts=""
  for ((k=0; k<nk; k++)); do sim --grasps ${H%.npz}_k$k.npz "$@" --out ${OUT%.npz}_k$k.npz; parts="$parts ${OUT%.npz}_k$k.npz"; done
  conda activate dga; python $R/tools/chunk_grasps.py merge $OUT $parts > /dev/null; rm -f $parts ${H%.npz}_k*.npz; }
prep() {  # $1 arm, $2.. exp dirs: convert -> official -> refine -> chunks -> static screen -> held
  local arm=$1; shift; cd $R; conda activate dexonomy
  [ -f $G/${arm}_held.npz ] && { log "$arm: reuse held set"; return; }
  python tools/convert_dexonomy.py "$@" --asset grip --mesh assets/cylinder/grip_r20_h120.obj --use grasp --out $G/${arm}_grasp_raw.npz 2>&1 | grep -v Warp | tail -1 | cut -c1-80 >> $L/run_expG.out
  conda activate rpl_isaaclab; python tools/convert_grasps_official.py $G/${arm}_grasp_raw.npz $G/${arm}_grasp_off.npz > /dev/null
  conda activate dga; python tools/refine_official.py $G/${arm}_grasp_off.npz $G/${arm}_offref.npz > $L/expG_ref_$arm.log 2>&1
  python tools/select_torque_grasps.py $G/${arm}_offref.npz --axis 0 1 0 --center 0 0 0 --scores $G/${arm}_offscores.npz > /dev/null 2>&1
  python - $G/${arm}_offref.npz <<'PY'
import sys, numpy as np
f = sys.argv[1]; d = dict(np.load(f, allow_pickle=True)); N = len(d["qpos"])
for c, i in enumerate(range(0, N, 128)):
    np.savez(f.replace(".npz", f"_c{c}.npz"), **{k: (v[i:i + 128] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in d.items()})
PY
  for f in $G/${arm}_offref_c*.npz; do c=$(basename $f .npz); sim --grasps $f --delta 0.0 --sign 1 --out $RES/screen_$c.npz; done
  conda activate dexonomy
  python - $arm <<'PY'
import sys, numpy as np
a = sys.argv[1]; g = dict(np.load(f"grasps/dtq/{a}_offref.npz", allow_pickle=True)); N = len(g["qpos"]); idx = []
for c in range((N + 127) // 128):
    z = np.load(f"res_dtq/screen_{a}_offref_c{c}.npz"); gi, ff, k = z["grasp_idx"], z["first_fail_row"], int(z["rows_before_motor"])
    idx += [128 * c + i for i in range(gi.max() + 1) if np.median(((ff >= 0) & (ff < k))[gi == i].astype(float)) <= 0.5]
idx = np.array(idx, int)
np.savez(f"grasps/dtq/{a}_held.npz", **{k: (v[idx] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in g.items()}, held_src_idx=idx)
PY
  log "$arm: generated $(python -c "import numpy as np; print(len(np.load('$G/${arm}_offref.npz')['qpos']))"), held $(python -c "import numpy as np; print(len(np.load('$G/${arm}_held.npz')['qpos']))")"
}
torque() { for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg); csim $G/${1}_held.npz $RES/${1}_g_unisq_torque_$t.npz --delta 0.05 --k_scale 0.05 --sign $sg --tau_max 3 --t_ramp 6; done; }
push6() { for d in "px:1 0 0" "nx:-1 0 0" "py:0 1 0" "ny:0 -1 0" "pz:0 0 1" "nz:0 0 -1"; do csim $G/${1}_held.npz $RES/${1}_g_force_${d%%:*}.npz --delta 0.0 --force_dir ${d#*:} --tau_max 40 --t_ramp 4; done; }
gen() {  # $1 exp prefix, $2 cfg, $3 epochs, $4.. templates -> echoes exp dirs
  local pre=$1 cfg=$2 ep=$3; shift 3; local out=""
  conda activate dexonomy; cd $X
  for t in "$@"; do e=${pre}_${t%%_*}; C="hand=shadow exp_name=$e n_worker=8"
    [ -d output/${e}_shadow/grasp_data ] || { timeout 3600 dexrun op=init $C tmpl_name=$t 'init_gpu=[0]' "op.object.cfg_path=assets/object/DGN_grip/$cfg/**/floating/*.npy" op.epoch=$ep op.filter.general.n_final=50 > $L/expG_${e}_init.log 2>&1
      timeout 3600 dexrun op=grasp $C > $L/expG_${e}_grasp.log 2>&1; }
    out="$out $X/output/${e}_shadow"; done
  echo $out
}
# ---- A. screening ----
TWC=$(ls $X/assets/hand/shadow/init_tmpl | grep _TWC_ | sed 's/.npy//' | sort -n | tr '\n' ' ')
export DEXO_SEED=95; EXPS=$(gen dtqg_scr scene_cfg 3 $TWC); log "screening generation done"
prep twc_scr $EXPS; torque twc_scr
cd $R; conda activate dga
python - <<'PY' >> $L/run_expG.out
import sys, numpy as np; sys.path.insert(0, "tools"); from two_stage import two_stage
h = np.load("grasps/dtq/twc_scr_held.npz", allow_pickle=True); tm = np.array([str(t) for t in h["tmpl"]])
r = two_stage(["res_dtq/twc_scr_g_unisq_torque_pos.npz"], ["res_dtq/twc_scr_g_unisq_torque_neg.npz"]); q = np.where(r["held"], r["both"], 0)
g = np.load("grasps/dtq/twc_scr_offref.npz", allow_pickle=True); gt = np.array([str(t) for t in g["tmpl"]])
stats = sorted([(t, (tm == t).sum(), q[tm == t].mean() if (tm == t).any() else 0.0, (gt == t).sum()) for t in sorted(set(gt))], key=lambda x: -x[2])
for t, n, m, ng in stats: print(f"  screen {t:12s} generated {ng:3d} held {n:3d} meanQ {m:.2f}")
sel = [t for t, n, m, _ in stats if n >= 10 and m >= 1.3]
if len(sel) < 3: sel = [t for t, n, m, _ in stats if n >= 10][:3]
open("grasps/dtq/twc_selected.txt", "w").write(" ".join(sel)); print("  selected:", sel)
PY
SEL=$(cat $G/twc_selected.txt); NS=$(echo $SEL | wc -w); EP=$(( (48 + NS - 1) / NS )); log "selected $NS templates, $EP epochs each: $SEL"
# ---- B. final ----
for arm in tws_s101 fc_s101 tws_s102 fc_s102; do export DEXO_SEED=${arm##*_s}
  if [[ $arm == fc_* ]]; then EXPS=$(gen dtqg_$arm scene_cfg 25 2_Small_Diameter 3_Medium_Wrap); else EXPS=$(gen dtqg_$arm scene_cfg $EP $SEL); fi
  prep $arm $EXPS; torque $arm; push6 $arm; log "tested $arm"; done
log "expG done"
