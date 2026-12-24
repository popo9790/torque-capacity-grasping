#!/bin/bash
# Setup (regenerable): IsaacLab dir: ./isaaclab.sh -p source/standalone/tools/convert_mjcf.py <menagerie>/leap_hand/right_hand.xml
#   <repo>/assets/usd/leap_hand/leap_right.usd --fix-base, then ./isaaclab.sh -p <repo>/tools/fix_mjcf_usd.py <that usd>
#   (defaultPrim, angular joint drives, physics material); Dexonomy LEAP wrap template:
#   python tools/synth_wrap_template.py --hand leap --name 1_Large_Diameter --contacts if_md if_ds mf_md mf_ds rf_md rf_ds th_ds palm
#   then dexrun op=tmpl hand=leap; menagerie sparse checkout needs wonik_allegro and leap_hand.
# Experiment L: a third embodiment, the LEAP Hand (menagerie leap_hand -> USD via IsaacLab convert_mjcf.py; same collision
# geometry in Dexonomy and IsaacLab, so the FK mapping is exact). Pre-registered 2026-12-10 before running:
#  generation: Dexonomy hand=leap, templates 1_Large_Diameter (synthesised by tools/synth_wrap_template.py, 100 epochs: low
#    yield), 4_Adducted_Thumb and fingertip_large (25 epochs), grip, fresh seeds 151/152 -> tools/convert_dexonomy_hand.py.
#  base / struct refinement of the same grasps (tools/refine_official.py --hand leap [--w_struct 3 --struct_dq 0.3]).
#  (amended 18:40 before any experiment grasp was simulated: the "drops everything" was a broken USD -- revolute joints had a
#   linear-axis drive, so the fingers never actuated; fixed by tools/fix_mjcf_usd.py. With working joints the standard
#   no-squeeze screen holds 16 % of the seed-99 test grasps, so LEAP now uses EXACTLY the Shadow / Allegro protocol:
#   gravity-ramp static screen -> held grasps: uniform-squeeze torque +-x and 6-direction push.)
#  (19:35: squeeze closing directions v2 -- see rl/common.py; the first torque runs with v1 kept as *_v1.npz)
#  hypotheses as Exp K: hand-agnostic rules HF2 / HF2+ / HF4 / HF score predict Q; struct > base.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs; X=$R/third_party/Dexonomy; G=$R/grasps/lp; RES=$R/res_lp
log() { echo "$(date +%H:%M) $*" >> $L/run_expL.out; }
source ~/miniconda3/etc/profile.d/conda.sh; export MUJOCO_GL=egl
GRIPOBJ="--object usd:$R/assets/usd/grip_r20_h120/grip_r20_h120.usd --object_friction 1.3 1.1"
sim() { ( cd $B/IsaacLab; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/tools/torque_test.py --hand leap --gravity_ramp 0.3 $GRIPOBJ "$@" > $L/expL_test.log 2>&1 ) || log "FAIL $*"
        local n=$(grep -c collisionStackSize $L/expL_test.log); [ "$n" -gt 0 ] && log "OVERFLOW ($n) in: $*"
        local c=$(grep -c "Cuda context manager error" $L/expL_test.log); [ "$c" -gt 0 ] && log "CUDA ERROR ($c) in: $*"; }
csim() { local H=$1 OUT=$2; shift 2; [ -f $OUT ] && return; conda activate dga; local nk=$(python $R/tools/chunk_grasps.py split $H --size 200); local parts=""
  for ((k=0; k<nk; k++)); do [ -f ${OUT%.npz}_k$k.npz ] || sim --grasps ${H%.npz}_k$k.npz "$@" --out ${OUT%.npz}_k$k.npz; parts="$parts ${OUT%.npz}_k$k.npz"; done
  conda activate dga; python $R/tools/chunk_grasps.py merge $OUT $parts > /dev/null; rm -f $parts ${H%.npz}_k*.npz; }
rm -f $RES/sanity.npz
log "waiting for Exp K"; while pgrep -f "^/bin/bash scripts/run_expK.sh" > /dev/null; do sleep 60; done
# sanity check of the LEAP simulation alone on the GPU (242 test grasps, seed 99): abort if the run crashed or is degenerate
sim --grasps $G/sanity_ref.npz --delta 0.05 --k_scale 0.05 --sign 1 --tau_max 3 --t_ramp 6 --out $RES/sanity.npz
conda activate dga
python - <<'PY' >> $L/run_expL.out || { log "sanity check failed; abort"; exit 1; }
import numpy as np; z = np.load("res_lp/sanity.npz"); fr = ((z["max_rot"] == 0) & (z["max_pos"] == 0)).mean(); cap = (z["tolerance"] >= 3.0).mean()
print(f"sanity: frozen {fr:.2f}, capped {cap:.2f}, dropped before motor {((z['first_fail_row'] >= 0) & (z['first_fail_row'] < int(z['rows_before_motor']))).mean():.2f}")
dr = ((z['first_fail_row'] >= 0) & (z['first_fail_row'] < int(z['rows_before_motor']))).mean()
assert fr < 0.05 and cap < 0.95 and dr < 0.98
PY
grep -q "CUDA ERROR" $L/run_expL.out && { log "CUDA error in sanity run; abort"; exit 1; }
for s in 151 152; do export DEXO_SEED=$s; exps=""; conda activate dexonomy; cd $X
  [ -f $G/struct_s${s}_offref.npz ] && continue
  for spec in 1_Large_Diameter:100 4_Adducted_Thumb:25 fingertip_large:25; do t=${spec%%:*}; ep=${spec##*:}; e=lpl_s${s}_${t%%_*}; C="hand=leap exp_name=$e n_worker=8"
    [ -d output/${e}_leap/grasp_data ] || { timeout 3600 dexrun op=init $C tmpl_name=$t 'init_gpu=[0]' "op.object.cfg_path=assets/object/DGN_grip/scene_cfg/**/floating/*.npy" op.epoch=$ep op.filter.general.n_final=50 > $L/expL_${e}_init.log 2>&1
      timeout 3600 dexrun op=grasp $C > $L/expL_${e}_grasp.log 2>&1; }
    log "$e: init $(find output/${e}_leap/init_data -name '*.npy' | wc -l) grasp $(find output/${e}_leap/grasp_data -name '*.npy' 2>/dev/null | wc -l)"
    exps="$exps $X/output/${e}_leap"; done
  cd $R; python tools/convert_dexonomy_hand.py --hand leap $exps --out $G/s${s}_raw.npz 2>&1 | grep -v Warp | tail -1 >> $L/run_expL.out
  conda activate dga; nk=$(python tools/chunk_grasps.py split $G/s${s}_raw.npz --size 256); pb=""; ps=""
  for ((k=0; k<nk; k++)); do
    python tools/refine_official.py $G/s${s}_raw_k$k.npz $G/base_s${s}_k$k.npz --hand leap >> $L/expL_ref_base_$s.log 2>&1
    python tools/refine_official.py $G/s${s}_raw_k$k.npz $G/struct_s${s}_k$k.npz --hand leap --w_struct 3 --struct_dq 0.3 >> $L/expL_ref_struct_$s.log 2>&1
    pb="$pb $G/base_s${s}_k$k.npz"; ps="$ps $G/struct_s${s}_k$k.npz"; done
  python tools/chunk_grasps.py cat $G/base_s${s}_offref.npz $pb >> $L/run_expL.out; python tools/chunk_grasps.py cat $G/struct_s${s}_offref.npz $ps >> $L/run_expL.out
  rm -f $pb $ps $G/s${s}_raw_k*.npz
done
for a in base_s151 struct_s151 base_s152 struct_s152; do cd $R; conda activate dga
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
a = sys.argv[1]; g = dict(np.load(f"grasps/lp/{a}_offref.npz", allow_pickle=True)); N = len(g["qpos"]); idx = []
for c in range((N + 127) // 128):
    z = np.load(f"res_lp/screen_{a}_offref_c{c}.npz"); gi, ff, k = z["grasp_idx"], z["first_fail_row"], int(z["rows_before_motor"])
    idx += [128 * c + i for i in range(gi.max() + 1) if np.median(((ff >= 0) & (ff < k))[gi == i].astype(float)) <= 0.5]
idx = np.array(idx, int)
np.savez(f"grasps/lp/{a}_held.npz", **{k: (v[idx] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in g.items()}, held_src_idx=idx)
PY
  log "$a: generated $(python -c "import numpy as np; print(len(np.load('$G/${a}_offref.npz')['qpos']))"), held $(python -c "import numpy as np; print(len(np.load('$G/${a}_held.npz')['qpos']))")"
  H=$G/${a}_held.npz
  for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg); csim $H $RES/${a}_l_unisq_torque_$t.npz --delta 0.05 --k_scale 0.05 --sign $sg --tau_max 3 --t_ramp 6; done
  for d in "px:1 0 0" "nx:-1 0 0" "py:0 1 0" "ny:0 -1 0" "pz:0 0 1" "nz:0 0 -1"; do csim $H $RES/${a}_l_force_${d%%:*}.npz --delta 0.0 --force_dir ${d#*:} --tau_max 40 --t_ramp 4; done
  log "tested $a"; done
log "expL done"
