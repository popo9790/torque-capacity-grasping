#!/bin/bash
# Hold-out for the pre-registered torque-resisting structure score (all of: thumb opposition >= 120 deg, thumb contact with a
# non-distal segment, finger contacts mostly non-distal (<= 50 % distal), ring finger in contact): fresh Dexonomy seeds,
# grip (51, 52) and drill (61, 62), fc and tqb. Pipeline as before; collision stack 2**30. Tests: uniform squeeze torque +-x,
# 6-direction push. Outputs res_<dtq|dtqd>/<arm>_c_*.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs; X=$R/third_party/Dexonomy
log() { echo "$(date +%H:%M) $*" >> $L/run_expC.out; }
source ~/miniconda3/etc/profile.d/conda.sh; export MUJOCO_GL=egl
sim() { ( cd $B/IsaacLab; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/tools/torque_test.py --gravity_ramp 0.3 "$@" > $L/expC_test.log 2>&1 ) || log "FAIL $*"
        n=$(grep -c collisionStackSize $L/expC_test.log); [ "$n" -gt 0 ] && log "OVERFLOW ($n) in: $*"; }
for spec in "dtq:grip:fc_s51 fc_s52 tqb_s51 tqb_s52:DGN_grip:scene_cfg:scene_cfg_tqb:--asset grip --mesh assets/cylinder/grip_r20_h120.obj:--object usd:$R/assets/usd/grip_r20_h120/grip_r20_h120.usd --object_friction 1.3 1.1" \
            "dtqd:drill:fc_s61 fc_s62 tqb_s61 tqb_s62:DGN_drill:scene_cfg_handle:scene_cfg_handle_tqb:--asset drill:"; do
  IFS=: read D OBJ ARMS ASSET CFC CTQ CONV SIMOBJ <<< "$spec"; G=$R/grasps/$D; RES=$R/res_$D
  for arm in $ARMS; do export DEXO_SEED=${arm##*_s}; cfg=$([ "${arm%%_*}" = fc ] && echo $CFC || echo $CTQ); exps=""
    conda activate dexonomy; cd $X
    for t in 2_Small_Diameter 3_Medium_Wrap; do e=dtqc_${OBJ}_${arm}_${t%%_*}; C="hand=shadow exp_name=$e n_worker=8"
      [ -d output/${e}_shadow/grasp_data ] || { timeout 3600 dexrun op=init $C tmpl_name=$t 'init_gpu=[0]' "op.object.cfg_path=assets/object/$ASSET/$cfg/**/floating/*.npy" op.epoch=25 op.filter.general.n_final=50 > $L/expC_${e}_init.log 2>&1
        timeout 3600 dexrun op=grasp $C > $L/expC_${e}_grasp.log 2>&1; }
      exps="$exps $X/output/${e}_shadow"; done
    cd $R; python tools/convert_dexonomy.py $exps $CONV --use grasp --out $G/${arm}_grasp_raw.npz 2>&1 | grep -v Warp | tail -1 >> $L/run_expC.out
    conda activate rpl_isaaclab; python tools/convert_grasps_official.py $G/${arm}_grasp_raw.npz $G/${arm}_grasp_off.npz > /dev/null
    conda activate dga; python tools/refine_official.py $G/${arm}_grasp_off.npz $G/${arm}_offref.npz > $L/expC_ref_$arm.log 2>&1
    python - $G/${arm}_offref.npz <<'PY'
import sys, numpy as np
f = sys.argv[1]; d = dict(np.load(f, allow_pickle=True)); N = len(d["qpos"])
for c, i in enumerate(range(0, N, 128)):
    np.savez(f.replace(".npz", f"_c{c}.npz"), **{k: (v[i:i + 128] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in d.items()})
PY
    for f in $G/${arm}_offref_c*.npz; do c=$(basename $f .npz); sim --grasps $f --delta 0.0 --sign 1 $SIMOBJ --out $RES/screen_$c.npz; done
    conda activate dexonomy
    python - $D $arm <<'PY'
import sys, numpy as np
D, a = sys.argv[1], sys.argv[2]; g = dict(np.load(f"grasps/{D}/{a}_offref.npz", allow_pickle=True)); N = len(g["qpos"]); idx = []
for c in range((N + 127) // 128):
    z = np.load(f"res_{D}/screen_{a}_offref_c{c}.npz"); gi, ff, k = z["grasp_idx"], z["first_fail_row"], int(z["rows_before_motor"])
    idx += [128 * c + i for i in range(gi.max() + 1) if np.median(((ff >= 0) & (ff < k))[gi == i].astype(float)) <= 0.5]
idx = np.array(idx, int)
np.savez(f"grasps/{D}/{a}_held.npz", **{k: (v[idx] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in g.items()}, held_src_idx=idx)
print(a, "held", len(idx), "/", N)
PY
    log "$D $arm: generated $(python -c "import numpy as np; print(len(np.load('$G/${arm}_offref.npz')['qpos']))"), held $(python -c "import numpy as np; print(len(np.load('$G/${arm}_held.npz')['qpos']))")"
    H=$G/${arm}_held.npz
    for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg); sim --grasps $H --delta 0.05 --k_scale 0.05 --sign $sg --tau_max 3 --t_ramp 6 $SIMOBJ --out $RES/${arm}_c_unisq_torque_$t.npz; done
    for d in "px:1 0 0" "nx:-1 0 0" "py:0 1 0" "ny:0 -1 0" "pz:0 0 1" "nz:0 0 -1"; do sim --grasps $H --delta 0.0 --force_dir ${d#*:} --tau_max 40 --t_ramp 4 $SIMOBJ --out $RES/${arm}_c_force_${d%%:*}.npz; done
    log "tested $D $arm"; done; done
log "expC done"
