#!/bin/bash
# Experiment A (2x2): load-aware (tqb) x digit-opposition filter (>= 180 - 2 atan(0.6) = 118 deg), fresh seeds 31/32.
# Torque-aware Dexonomy on the ribbed grip: task wrench in the QP (filters + squeeze pose).
# arms: fc (zero wrench) | wt (weight) | tqp (weight + 0.5 N m about +x) | tqn (weight + 0.5 N m about -x)
# templates 2_Small_Diameter + 3_Medium_Wrap, epoch 25 -> official hand + refine (+ tendon) -> squeeze target scaled
# from Dexonomy kp=5 to K=20 -> IsaacLab: static screen; held: torque (delta 0 / own squeeze K20 / uniform K20), 6-dir push.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs; X=$R/third_party/Dexonomy; G=$R/grasps/dtq
log() { echo "$(date +%H:%M) $*" >> $L/run_expA.out; }
source ~/miniconda3/etc/profile.d/conda.sh; export MUJOCO_GL=egl; mkdir -p $G $R/res_dtq
declare -A CFG=( [fc_s31]=scene_cfg [fc_s32]=scene_cfg [tqb_s31]=scene_cfg_tqb [tqb_s32]=scene_cfg_tqb [fcopp_s31]=scene_cfg_fcopp [fcopp_s32]=scene_cfg_fcopp [tqbopp_s31]=scene_cfg_tqbopp [tqbopp_s32]=scene_cfg_tqbopp [wt_s13]=scene_cfg_wt [fc]=scene_cfg [wt]=scene_cfg_wt [tqp]=scene_cfg_tqp [tqn]=scene_cfg_tqn )
conda activate dexonomy; cd $X
for arm in fc_s31 fc_s32 tqb_s31 tqb_s32 fcopp_s31 fcopp_s32 tqbopp_s31 tqbopp_s32; do exps=""; export DEXO_SEED=${arm##*_s}
  for t in 2_Small_Diameter 3_Medium_Wrap; do e=dtq_${arm}_${t%%_*}; C="hand=shadow exp_name=$e n_worker=8"
    [ -d output/${e}_shadow/grasp_data ] || { timeout 3600 dexrun op=init $C tmpl_name=$t 'init_gpu=[0]' "op.object.cfg_path=assets/object/DGN_grip/${CFG[$arm]}/**/floating/*.npy" op.epoch=25 op.filter.general.n_final=50 > $L/dtq_${e}_init.log 2>&1
      timeout 3600 dexrun op=grasp $C > $L/dtq_${e}_grasp.log 2>&1; }
    exps="$exps $X/output/${e}_shadow"; log "$e: init $(find output/${e}_shadow/init_data -name '*.npy' | wc -l) grasp $(find output/${e}_shadow/grasp_data -name '*.npy' | wc -l)"; done
  cd $R
  for u in grasp squeeze; do python tools/convert_dexonomy.py $exps --asset grip --mesh assets/cylinder/grip_r20_h120.obj --use $u --out $G/${arm}_${u}_raw.npz 2>&1 | grep -v Warp | tail -1
    conda activate rpl_isaaclab; python tools/convert_grasps_official.py $G/${arm}_${u}_raw.npz $G/${arm}_${u}_off.npz > /dev/null; conda activate dexonomy; done
  conda activate dga; python tools/refine_official.py $G/${arm}_grasp_off.npz $G/${arm}_offref.npz > $L/dtq_off_$arm.log 2>&1; log "$arm official: $(grep after $L/dtq_off_$arm.log)"
  python - $arm <<'PY'
import sys, numpy as np
a = sys.argv[1]; g = dict(np.load(f"grasps/dtq/{a}_offref.npz", allow_pickle=True))
q0 = np.load(f"grasps/dtq/{a}_grasp_off.npz")["qpos"]; qs = np.load(f"grasps/dtq/{a}_squeeze_off.npz")["qpos"]
names = [str(n) for n in g["joint_names"]]
tgt = g["qpos"] + (5.0 / 20.0) * (qs - q0)            # Dexonomy squeeze (kp 5) -> same joint torque at K = 20
for f in ["FF", "MF", "RF", "LF"]:
    tgt[:, names.index(f"robot0_{f}J0")] = (0.00805 / 0.00705) * tgt[:, names.index(f"robot0_{f}J1")]
out = dict(g); out["qpos"] = tgt; np.savez(f"grasps/dtq/{a}_sqtarget.npz", **out)
N = len(g["qpos"])
for c, i in enumerate(range(0, N, 128)):
    np.savez(f"grasps/dtq/{a}_offref_c{c}.npz", **{k: (v[i:i + 128] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in g.items()})
print(a, N, "grasps; squeeze target |dq| max median", round(float(np.degrees(np.median(np.abs(tgt - g["qpos"]).max(1)))), 2), "deg")
PY
  conda activate dexonomy; cd $X; done
cd $R; log "converted"
GRIP="--object usd:$R/assets/usd/grip_r20_h120/grip_r20_h120.usd --object_friction 1.3 1.1"
sim() { ( cd $B/IsaacLab; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/tools/torque_test.py --gravity_ramp 0.3 $GRIP "$@" > $L/dtq_test.log 2>&1 ) || log "FAIL $*"; }
for arm in fc_s31 fc_s32 tqb_s31 tqb_s32 fcopp_s31 fcopp_s32 tqbopp_s31 tqbopp_s32; do for f in $G/${arm}_offref_c*.npz; do c=$(basename $f .npz); sim --grasps $f --delta 0.0 --sign 1 --out $R/res_dtq/screen_$c.npz; done; log "screened $arm"; done
conda activate dexonomy
python - <<'PY'
import numpy as np, glob
for a in ["fc_s31", "fc_s32", "tqb_s31", "tqb_s32", "fcopp_s31", "fcopp_s32", "tqbopp_s31", "tqbopp_s32"]:
    g = dict(np.load(f"grasps/dtq/{a}_offref.npz", allow_pickle=True)); t = dict(np.load(f"grasps/dtq/{a}_sqtarget.npz", allow_pickle=True)); N = len(g["qpos"])
    idx = []
    for c in range((N + 127) // 128):
        z = np.load(f"res_dtq/screen_{a}_offref_c{c}.npz"); gi, ff, k = z["grasp_idx"], z["first_fail_row"], int(z["rows_before_motor"])
        idx += [128 * c + i for i in range(gi.max() + 1) if np.median(((ff >= 0) & (ff < k))[gi == i].astype(float)) <= 0.5]
    idx = np.array(idx, int)
    for src, nm in [(g, "held"), (t, "held_sqtarget")]:
        np.savez(f"grasps/dtq/{a}_{nm}.npz", **{k: (v[idx] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in src.items()}, held_src_idx=idx)
    print(a, "held", len(idx), "/", N)
PY
log "held: $(for a in fc_s31 fc_s32 tqb_s31 tqb_s32 fcopp_s31 fcopp_s32 tqbopp_s31 tqbopp_s32; do python -c "import numpy as np; print('$a', len(np.load('grasps/dtq/${a}_held.npz')['qpos']), end=' ')"; done)"
for arm in fc_s31 fc_s32 tqb_s31 tqb_s32 fcopp_s31 fcopp_s32 tqbopp_s31 tqbopp_s32; do H=$G/${arm}_held.npz
  for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg)
    sim --grasps $H --delta 0.0 --sign $sg --tau_max 3 --t_ramp 6 --out $R/res_dtq/${arm}_d0_torque_$t.npz
    sim --grasps $H --target $G/${arm}_held_sqtarget.npz --k_scale 0.05 --sign $sg --tau_max 3 --t_ramp 6 --out $R/res_dtq/${arm}_ownsq_torque_$t.npz
    sim --grasps $H --delta 0.05 --k_scale 0.05 --sign $sg --tau_max 3 --t_ramp 6 --out $R/res_dtq/${arm}_unisq_torque_$t.npz; done
  for d in "px:1 0 0" "nx:-1 0 0" "py:0 1 0" "ny:0 -1 0" "pz:0 0 1" "nz:0 0 -1"; do sim --grasps $H --delta 0.0 --force_dir ${d#*:} --tau_max 40 --t_ramp 4 --out $R/res_dtq/${arm}_force_${d%%:*}.npz; done
  log "tested $arm"; done
log "expA done"
