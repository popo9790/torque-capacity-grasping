#!/bin/bash
# Experiment K: a second embodiment, the IsaacLab Allegro Hand (4 fingers x 4 joints, 0.7 N m per joint).
# Pre-registered 2026-12-10 before running (nothing of this design was tuned on Allegro torque results):
#  generation: Dexonomy hand=allegro, templates 1_Large_Diameter + 6_Prismatic_4_Finger + 10_Power_Disk (25 epochs each),
#    force-closure task on the grip, fresh seeds 141/142 -> tools/convert_dexonomy_allegro.py (FK-fitted mapping).
#  two refinements of the SAME grasps on the IsaacLab Allegro geometry (tools/refine_official.py --hand allegro, 3000
#    surface points per link): base, and struct (--w_struct 3 --struct_dq 0.3, the hand-agnostic power-grasp objective).
#  tests: gravity-ramp static screen -> uniform-squeeze torque +-x (k_scale 0.05, delta 0.05) and 6-direction push.
#  hypotheses (Shadow-derived, thresholds unchanged): (1) the hand-agnostic rules HF2 (opp >= 120 & prox_opp <= 0.45),
#    HF2+ and HF4 and the exploration-fitted HF score predict Q on Allegro grasps (Q ~ rule + S_min + arm);
#    (2) struct > base (paired by source grasp; and at equal S_min).
#  contact tolerance 1.5 mm. (15:20: refinement chunked to 256 grasps after a GPU out-of-memory; design unchanged)
#   Outputs grasps/al/, res_al/<arm>_k_*.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs; X=$R/third_party/Dexonomy; G=$R/grasps/al; RES=$R/res_al
log() { echo "$(date +%H:%M) $*" >> $L/run_expK.out; }
source ~/miniconda3/etc/profile.d/conda.sh; export MUJOCO_GL=egl
GRIPOBJ="--object usd:$R/assets/usd/grip_r20_h120/grip_r20_h120.usd --object_friction 1.3 1.1"
sim() { ( cd $B/IsaacLab; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/tools/torque_test.py --hand allegro --gravity_ramp 0.3 $GRIPOBJ "$@" > $L/expK_test.log 2>&1 ) || log "FAIL $*"
        local n=$(grep -c collisionStackSize $L/expK_test.log); [ "$n" -gt 0 ] && log "OVERFLOW ($n) in: $*"; }
csim() { local H=$1 OUT=$2; shift 2; conda activate dga; local nk=$(python $R/tools/chunk_grasps.py split $H --size 200); local parts=""
  for ((k=0; k<nk; k++)); do sim --grasps ${H%.npz}_k$k.npz "$@" --out ${OUT%.npz}_k$k.npz; parts="$parts ${OUT%.npz}_k$k.npz"; done
  conda activate dga; python $R/tools/chunk_grasps.py merge $OUT $parts > /dev/null; rm -f $parts ${H%.npz}_k*.npz; }
for s in 141 142; do export DEXO_SEED=$s; exps=""; conda activate dexonomy; cd $X
  [ -f $G/struct_s${s}_offref.npz ] && continue      # generation + refinement already done
  for t in 1_Large_Diameter 6_Prismatic_4_Finger 10_Power_Disk; do e=alk_s${s}_${t%%_*}; C="hand=allegro exp_name=$e n_worker=8"
    [ -d output/${e}_allegro/grasp_data ] || { timeout 3600 dexrun op=init $C tmpl_name=$t 'init_gpu=[0]' "op.object.cfg_path=assets/object/DGN_grip/scene_cfg/**/floating/*.npy" op.epoch=25 op.filter.general.n_final=50 > $L/expK_${e}_init.log 2>&1
      timeout 3600 dexrun op=grasp $C > $L/expK_${e}_grasp.log 2>&1; }
    log "$e: init $(find output/${e}_allegro/init_data -name '*.npy' | wc -l) grasp $(find output/${e}_allegro/grasp_data -name '*.npy' 2>/dev/null | wc -l)"
    exps="$exps $X/output/${e}_allegro"; done
  cd $R; python tools/convert_dexonomy_allegro.py $exps --out $G/s${s}_raw.npz 2>&1 | grep -v Warp | tail -1 >> $L/run_expK.out
  conda activate dga   # refine in chunks of 256 grasps (3000 surface points per Allegro link)
  nk=$(python tools/chunk_grasps.py split $G/s${s}_raw.npz --size 256); pb=""; ps=""
  for ((k=0; k<nk; k++)); do
    python tools/refine_official.py $G/s${s}_raw_k$k.npz $G/base_s${s}_k$k.npz --hand allegro >> $L/expK_ref_base_$s.log 2>&1
    python tools/refine_official.py $G/s${s}_raw_k$k.npz $G/struct_s${s}_k$k.npz --hand allegro --w_struct 3 --struct_dq 0.3 >> $L/expK_ref_struct_$s.log 2>&1
    pb="$pb $G/base_s${s}_k$k.npz"; ps="$ps $G/struct_s${s}_k$k.npz"; done
  python tools/chunk_grasps.py cat $G/base_s${s}_offref.npz $pb >> $L/run_expK.out; python tools/chunk_grasps.py cat $G/struct_s${s}_offref.npz $ps >> $L/run_expK.out
  rm -f $pb $ps $G/s${s}_raw_k*.npz
  grep -h after $L/expK_ref_base_$s.log $L/expK_ref_struct_$s.log | head -2 | cut -c1-140 >> $L/run_expK.out
done
for a in base_s141 struct_s141 base_s142 struct_s142; do
  cd $R; conda activate dga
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
a = sys.argv[1]; g = dict(np.load(f"grasps/al/{a}_offref.npz", allow_pickle=True)); N = len(g["qpos"]); idx = []
for c in range((N + 127) // 128):
    z = np.load(f"res_al/screen_{a}_offref_c{c}.npz"); gi, ff, k = z["grasp_idx"], z["first_fail_row"], int(z["rows_before_motor"])
    idx += [128 * c + i for i in range(gi.max() + 1) if np.median(((ff >= 0) & (ff < k))[gi == i].astype(float)) <= 0.5]
idx = np.array(idx, int)
np.savez(f"grasps/al/{a}_held.npz", **{k: (v[idx] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in g.items()}, held_src_idx=idx)
PY
  log "$a: generated $(python -c "import numpy as np; print(len(np.load('$G/${a}_offref.npz')['qpos']))"), held $(python -c "import numpy as np; print(len(np.load('$G/${a}_held.npz')['qpos']))")"
  H=$G/${a}_held.npz
  for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg); csim $H $RES/${a}_k_unisq_torque_$t.npz --delta 0.05 --k_scale 0.05 --sign $sg --tau_max 3 --t_ramp 6; done
  for d in "px:1 0 0" "nx:-1 0 0" "py:0 1 0" "ny:0 -1 0" "pz:0 0 1" "nz:0 0 -1"; do csim $H $RES/${a}_k_force_${d%%:*}.npz --delta 0.0 --force_dir ${d#*:} --tau_max 40 --t_ramp 4; done
  log "tested $a"; done
log "expK done"
