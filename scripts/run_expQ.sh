#!/bin/bash
# Experiment Q: a fourth embodiment, Unitree Dex3-1 (3 fingers / 7 joints; Dexonomy unitree_g1 model -> USD via convert_mjcf.py
# --fix-base + tools/fix_mjcf_usd.py; exact FK mapping; torque limit 0.76 N m; squeeze closing directions checked on seed-99
# grasps: index/middle 0-1 +, thumb 1-2 -, thumb 0 excluded). Pre-registered 2026-12-11 before running:
#  generation: Dexonomy hand=unitree_g1, templates 1_Large_Diameter, 3_Medium_Wrap (100 epochs each), 6_Prismatic_4_Finger
#    (50 epochs; low yields on the seed-99 test), grip, fresh seeds 191/192 -> tools/convert_dexonomy_hand.py --hand dex3.
#  refinement of the same grasps: base, and the hand-agnostic structure objective v2 (--w_struct 10 --struct_v 2; weight chosen
#    on the seed-99 grasps by the Exp N rule: largest of 0.3/1/3/10 with <= 2 % penetrating > 1 mm and median motion <= base + 3 mm).
#  tests: standard (gravity-ramp static screen; held: uniform-squeeze torque +-x, squeeze v2; 6-direction push).
#  hypotheses: (1) the hand-agnostic descriptors / HF score / HF2 predict Q (HF2+ and HF4 need >= 3 other chains, impossible
#    on a 3-finger hand: not testable); (2) v2 objective > base (paired by source grasp, and at equal S_min).
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs; X=$R/third_party/Dexonomy; G=$R/grasps/d3; RES=$R/res_d3
log() { echo "$(date +%H:%M) $*" >> $L/run_expQ.out; }
source ~/miniconda3/etc/profile.d/conda.sh; export MUJOCO_GL=egl
GRIPOBJ="--object usd:$R/assets/usd/grip_r20_h120/grip_r20_h120.usd --object_friction 1.3 1.1"
sim() { ( cd $B/IsaacLab; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/tools/torque_test.py --hand dex3 --gravity_ramp 0.3 --squeeze_dirs v2 $GRIPOBJ "$@" > $L/expQ_test.log 2>&1 ) || log "FAIL $*"
        local n=$(grep -c collisionStackSize $L/expQ_test.log); [ "$n" -gt 0 ] && log "OVERFLOW ($n) in: $*"
        local c=$(grep -c "Cuda context manager error" $L/expQ_test.log); [ "$c" -gt 0 ] && log "CUDA ERROR ($c) in: $*"; }
csim() { local H=$1 OUT=$2; shift 2; [ -f $OUT ] && return; conda activate dga; local nk=$(python $R/tools/chunk_grasps.py split $H --size 200); local parts=""
  for ((k=0; k<nk; k++)); do [ -f ${OUT%.npz}_k$k.npz ] || sim --grasps ${H%.npz}_k$k.npz "$@" --out ${OUT%.npz}_k$k.npz; parts="$parts ${OUT%.npz}_k$k.npz"; done
  conda activate dga; python $R/tools/chunk_grasps.py merge $OUT $parts > /dev/null; rm -f $parts ${H%.npz}_k*.npz; }
for s in 191 192; do export DEXO_SEED=$s; exps=""; conda activate dexonomy; cd $X
  [ -f $G/v2_s${s}_offref.npz ] && continue
  for spec in 1_Large_Diameter:100 3_Medium_Wrap:100 6_Prismatic_4_Finger:50; do t=${spec%%:*}; ep=${spec##*:}; e=d3q_s${s}_${t%%_*}; C="hand=unitree_g1 exp_name=$e n_worker=8"
    [ -d output/${e}_unitree_g1/grasp_data ] || { timeout 3600 dexrun op=init $C tmpl_name=$t 'init_gpu=[0]' "op.object.cfg_path=assets/object/DGN_grip/scene_cfg/**/floating/*.npy" op.epoch=$ep op.filter.general.n_final=50 > $L/expQ_${e}_init.log 2>&1
      timeout 3600 dexrun op=grasp $C > $L/expQ_${e}_grasp.log 2>&1; }
    log "$e: init $(find output/${e}_unitree_g1/init_data -name '*.npy' | wc -l) grasp $(find output/${e}_unitree_g1/grasp_data -name '*.npy' 2>/dev/null | wc -l)"
    exps="$exps $X/output/${e}_unitree_g1"; done
  cd $R; python tools/convert_dexonomy_hand.py --hand dex3 $exps --out $G/s${s}_raw.npz 2>&1 | grep -v Warp | tail -1 >> $L/run_expQ.out
  conda activate dga; nk=$(python tools/chunk_grasps.py split $G/s${s}_raw.npz --size 256); pb=""; pv=""
  for ((k=0; k<nk; k++)); do
    python tools/refine_official.py $G/s${s}_raw_k$k.npz $G/base_s${s}_k$k.npz --hand dex3 >> $L/expQ_ref_base_$s.log 2>&1
    python tools/refine_official.py $G/s${s}_raw_k$k.npz $G/v2_s${s}_k$k.npz --hand dex3 --w_struct 10 --struct_v 2 >> $L/expQ_ref_v2_$s.log 2>&1
    pb="$pb $G/base_s${s}_k$k.npz"; pv="$pv $G/v2_s${s}_k$k.npz"; done
  python tools/chunk_grasps.py cat $G/base_s${s}_offref.npz $pb >> $L/run_expQ.out || { log "refine failed"; exit 1; }
  python tools/chunk_grasps.py cat $G/v2_s${s}_offref.npz $pv >> $L/run_expQ.out || { log "refine failed"; exit 1; }
  rm -f $pb $pv $G/s${s}_raw_k*.npz
done
for a in base_s191 v2_s191 base_s192 v2_s192; do cd $R; conda activate dga
  python - $G/${a}_offref.npz <<'PY'
import sys, numpy as np
f = sys.argv[1]; d = dict(np.load(f, allow_pickle=True)); N = len(d["qpos"])
for c, i in enumerate(range(0, N, 128)):
    np.savez(f.replace(".npz", f"_c{c}.npz"), **{k: (v[i:i + 128] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in d.items()})
PY
  for f in $G/${a}_offref_c*.npz; do c=$(basename $f .npz); [ -f $RES/screen_$c.npz ] || sim --grasps $f --delta 0.0 --sign 1 --out $RES/screen_$c.npz; done
  conda activate dga
  python - $a <<'PY'
import sys, numpy as np
a = sys.argv[1]; g = dict(np.load(f"grasps/d3/{a}_offref.npz", allow_pickle=True)); N = len(g["qpos"]); idx = []
for c in range((N + 127) // 128):
    z = np.load(f"res_d3/screen_{a}_offref_c{c}.npz"); gi, ff, k = z["grasp_idx"], z["first_fail_row"], int(z["rows_before_motor"])
    idx += [128 * c + i for i in range(gi.max() + 1) if np.median(((ff >= 0) & (ff < k))[gi == i].astype(float)) <= 0.5]
idx = np.array(idx, int)
np.savez(f"grasps/d3/{a}_held.npz", **{k: (v[idx] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in g.items()}, held_src_idx=idx)
print(a, len(idx), "/", N)
PY
  log "$a: generated $(python -c "import numpy as np; print(len(np.load('$G/${a}_offref.npz')['qpos']))"), held $(python -c "import numpy as np; print(len(np.load('$G/${a}_held.npz')['qpos']))")"
  H=$G/${a}_held.npz
  for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg); csim $H $RES/${a}_q_unisq_torque_$t.npz --delta 0.05 --k_scale 0.05 --sign $sg --tau_max 3 --t_ramp 6; done
  for d in "px:1 0 0" "nx:-1 0 0" "py:0 1 0" "ny:0 -1 0" "pz:0 0 1" "nz:0 0 -1"; do csim $H $RES/${a}_q_force_${d%%:*}.npz --delta 0.0 --force_dir ${d#*:} --tau_max 40 --t_ramp 4; done
  log "tested $a"; done
log "expQ done"
