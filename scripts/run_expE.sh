#!/bin/bash
# Experiment E = Exp D with the SAME hand model in the generator and the evaluator: Dexonomy runs on hand=shadow_off
# (menagerie kinematics + the IsaacLab official hand's collision shapes and J0/J1 coupling, no self-collision;
# tools/make_dexonomy_official_hand.py), so the structure rule in the sampler sees the contacts the evaluation hand makes.
# 2x2: load-aware (tqb) x four-condition structure rule in Dexonomy, grip seeds 81/82 (paired with Exp D); rule arms 250
# epochs, others 25. Pipeline as Exp D (official refine is now a ~1 mm touch-up). Generation runs first; the IsaacLab tests
# wait for Exp D to finish. Outputs grasps/dtqo/, res_dtqo/<arm>_e_*.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs; X=$R/third_party/Dexonomy; G=$R/grasps/dtqo; RES=$R/res_dtqo
mkdir -p $G $RES; log() { echo "$(date +%H:%M) $*" >> $L/run_expE.out; }
source ~/miniconda3/etc/profile.d/conda.sh; export MUJOCO_GL=egl
SIMOBJ="--object usd:$R/assets/usd/grip_r20_h120/grip_r20_h120.usd --object_friction 1.3 1.1"
sim() { ( cd $B/IsaacLab; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/tools/torque_test.py --gravity_ramp 0.3 $SIMOBJ "$@" > $L/expE_test.log 2>&1 ) || log "FAIL $*"
        n=$(grep -c collisionStackSize $L/expE_test.log); [ "$n" -gt 0 ] && log "OVERFLOW ($n) in: $*"; }
declare -A CFG=( [fc]=scene_cfg [tqb]=scene_cfg_tqb [fcst]=scene_cfg_fcst [tqbst]=scene_cfg_tqbst )
ARMS="fcst_s81 tqbst_s81 fc_s81 tqb_s81 fcst_s82 tqbst_s82 fc_s82 tqb_s82"
for arm in $ARMS; do
  export DEXO_SEED=${arm##*_s}; g=${arm%%_*}; EP=$([[ $g == *st ]] && echo 250 || echo 25); exps=""; ninit=0
  conda activate dexonomy; cd $X
  for t in 2_Small_Diameter 3_Medium_Wrap; do e=dtqe_${arm}_${t%%_*}; C="hand=shadow_off exp_name=$e n_worker=8"
    [ -d output/${e}_shadow_off/grasp_data ] || { timeout 3600 dexrun op=init $C tmpl_name=$t 'init_gpu=[0]' "op.object.cfg_path=assets/object/DGN_grip/${CFG[$g]}/**/floating/*.npy" op.epoch=$EP op.filter.general.n_final=50 > $L/expE_${e}_init.log 2>&1
      timeout 3600 dexrun op=grasp $C > $L/expE_${e}_grasp.log 2>&1; }
    ni=$(find output/${e}_shadow_off/init_data -name '*.npy' | wc -l); ninit=$((ninit + ni)); exps="$exps $X/output/${e}_shadow_off"
    log "$e: epoch $EP init $ni grasp $(find output/${e}_shadow_off/grasp_data -name '*.npy' 2>/dev/null | wc -l) rule-rejected $(grep -c 'structure rule' $L/expE_${e}_grasp.log)"; done
  cd $R; python tools/convert_dexonomy.py $exps --asset grip --mesh assets/cylinder/grip_r20_h120.obj --use grasp --out $G/${arm}_grasp_raw.npz 2>&1 | grep -v Warp | tail -1 >> $L/run_expE.out
  conda activate rpl_isaaclab; python tools/convert_grasps_official.py $G/${arm}_grasp_raw.npz $G/${arm}_grasp_off.npz > /dev/null
  conda activate dga; python tools/refine_official.py $G/${arm}_grasp_off.npz $G/${arm}_offref.npz > $L/expE_ref_$arm.log 2>&1; grep -E "before\] max|after" $L/expE_ref_$arm.log | cut -c1-150 | sed "s/^/$arm /" >> $L/run_expE.out
  python tools/select_torque_grasps.py $G/${arm}_grasp_off.npz --axis 0 1 0 --center 0 0 0 --scores $G/${arm}_rawscores.npz 2>&1 | grep -v Warn | sed "s/^/$arm official rule (unrefined): /" >> $L/run_expE.out
  python tools/select_torque_grasps.py $G/${arm}_offref.npz --axis 0 1 0 --center 0 0 0 --scores $G/${arm}_offscores.npz 2>&1 | grep -v Warn | sed "s/^/$arm official rule: /" >> $L/run_expE.out
  python - $G/${arm}_offref.npz $ninit <<'PY'
import sys, numpy as np
f = sys.argv[1]; d = dict(np.load(f, allow_pickle=True)); N = len(d["qpos"]); d["n_init"] = int(sys.argv[2]); np.savez(f, **d)
for c, i in enumerate(range(0, N, 128)):
    np.savez(f.replace(".npz", f"_c{c}.npz"), **{k: (v[i:i + 128] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in d.items()})
PY
done
log "generation done; waiting for Exp D"
while pgrep -f "^/bin/bash scripts/run_expD.sh" > /dev/null; do sleep 60; done   # match the script process only
for arm in $ARMS; do
  for f in $G/${arm}_offref_c*.npz; do c=$(basename $f .npz); sim --grasps $f --delta 0.0 --sign 1 --out $RES/screen_$c.npz; done
  conda activate dexonomy
  python - $arm <<'PY'
import sys, numpy as np
a = sys.argv[1]; g = dict(np.load(f"grasps/dtqo/{a}_offref.npz", allow_pickle=True)); N = len(g["qpos"]); idx = []
for c in range((N + 127) // 128):
    z = np.load(f"res_dtqo/screen_{a}_offref_c{c}.npz"); gi, ff, k = z["grasp_idx"], z["first_fail_row"], int(z["rows_before_motor"])
    idx += [128 * c + i for i in range(gi.max() + 1) if np.median(((ff >= 0) & (ff < k))[gi == i].astype(float)) <= 0.5]
idx = np.array(idx, int)
np.savez(f"grasps/dtqo/{a}_held.npz", **{k: (v[idx] if np.ndim(v) and len(v) == N and k not in ("joint_names", "n_init") else v) for k, v in g.items()}, held_src_idx=idx)
print(a, "held", len(idx), "/", N)
PY
  cd $R; log "$arm: generated $(python -c "import numpy as np; print(len(np.load('$G/${arm}_offref.npz')['qpos']))"), held $(python -c "import numpy as np; print(len(np.load('$G/${arm}_held.npz')['qpos']))")"
  H=$G/${arm}_held.npz
  for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg); sim --grasps $H --delta 0.05 --k_scale 0.05 --sign $sg --tau_max 3 --t_ramp 6 --out $RES/${arm}_e_unisq_torque_$t.npz; done
  for d in "px:1 0 0" "nx:-1 0 0" "py:0 1 0" "ny:0 -1 0" "pz:0 0 1" "nz:0 0 -1"; do sim --grasps $H --delta 0.0 --force_dir ${d#*:} --tau_max 40 --t_ramp 4 --out $RES/${arm}_e_force_${d%%:*}.npz; done
  log "tested $arm"; done
log "expE done"
