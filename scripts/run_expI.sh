#!/bin/bash
# Experiment I: the torque-resisting structure as an OPTIMIZATION objective (pre-registered 2026-12-10 before running).
# tools/refine_official.py --w_struct 3 --struct_dq 0.3 (hand-agnostic power-grasp terms: a chain opposes the others
# >= 120 deg, it touches with its non-last links, the other chains wrap with their non-last links) vs the standard
# refinement, on the SAME generated grasps (paired). Inputs: fresh grip seeds 121/122, (a) Dexonomy original templates
# (fc, 25 epochs), (b) the templates selected in Exp G (tws). Arms: fc_base, fc_struct, tws_base, tws_struct.
# Hypotheses: struct > base in Q (paired by source grasp, and at equal S_min), rule satisfaction up.
# Then Experiment M (mechanism): per-body contact forces (--log_forces) during the +x torque ramp for the Exp D grip
# grasps (seeds 81/82, 8 arms) and the Exp C drill grasps (seeds 61/62): which links carry the normal force in grasps
# with / without the structure. Waits for Exp H. Outputs grasps/dtq/<arm>_i_*, res_dtq/<arm>_i_*, res_*/<arm>_m_forces.npz.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs; X=$R/third_party/Dexonomy; G=$R/grasps/dtq; RES=$R/res_dtq
log() { echo "$(date +%H:%M) $*" >> $L/run_expI.out; }
source ~/miniconda3/etc/profile.d/conda.sh; export MUJOCO_GL=egl
GRIPOBJ="--object usd:$R/assets/usd/grip_r20_h120/grip_r20_h120.usd --object_friction 1.3 1.1"
sim() { ( cd $B/IsaacLab; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/tools/torque_test.py --gravity_ramp 0.3 "$@" > $L/expI_test.log 2>&1 ) || log "FAIL $*"
        local n=$(grep -c collisionStackSize $L/expI_test.log); [ "$n" -gt 0 ] && log "OVERFLOW ($n) in: $*"; }
csim() {  # chunked sim: csim <held.npz> <out.npz> <sim args...>  (<= 200 grasps per run, merged)
  local H=$1 OUT=$2; shift 2; conda activate dga; local nk=$(python $R/tools/chunk_grasps.py split $H --size 200); local parts=""
  for ((k=0; k<nk; k++)); do sim --grasps ${H%.npz}_k$k.npz "$@" --out ${OUT%.npz}_k$k.npz; parts="$parts ${OUT%.npz}_k$k.npz"; done
  conda activate dga; python $R/tools/chunk_grasps.py merge $OUT $parts > /dev/null; rm -f $parts ${H%.npz}_k*.npz; }
gen() { local pre=$1 ep=$2; shift 2; local out=""; conda activate dexonomy; cd $X
  for t in "$@"; do e=${pre}_${t%%_*}; C="hand=shadow exp_name=$e n_worker=8"
    [ -d output/${e}_shadow/grasp_data ] || { timeout 3600 dexrun op=init $C tmpl_name=$t 'init_gpu=[0]' "op.object.cfg_path=assets/object/DGN_grip/scene_cfg/**/floating/*.npy" op.epoch=$ep op.filter.general.n_final=50 > $L/expI_${e}_init.log 2>&1
      timeout 3600 dexrun op=grasp $C > $L/expI_${e}_grasp.log 2>&1; }
    out="$out $X/output/${e}_shadow"; done; echo $out; }
# ---- generation + both refinements (GPU-light; runs while Exp G/H simulate) ----
while [ ! -f $G/twc_selected.txt ]; do sleep 60; done
SEL=$(cat $G/twc_selected.txt); NS=$(echo $SEL | wc -w); EP=$(( (48 + NS - 1) / NS ))
for src in fc_s121 fc_s122 tws_s121 tws_s122; do export DEXO_SEED=${src##*_s}
  if [[ $src == fc_* ]]; then EXPS=$(gen dtqi_$src 25 2_Small_Diameter 3_Medium_Wrap); else EXPS=$(gen dtqi_$src $EP $SEL); fi
  cd $R; conda activate dexonomy; python tools/convert_dexonomy.py $EXPS --asset grip --mesh assets/cylinder/grip_r20_h120.obj --use grasp --out $G/${src}_i_raw.npz 2>&1 | grep -v Warp | tail -1 | cut -c1-60 >> $L/run_expI.out
  conda activate rpl_isaaclab; python tools/convert_grasps_official.py $G/${src}_i_raw.npz $G/${src}_i_off.npz > /dev/null
  conda activate dga
  g=${src%%_*}; s=${src##*_}
  python tools/refine_official.py $G/${src}_i_off.npz $G/${g}base_${s}_offref.npz > $L/expI_ref_${g}base_$s.log 2>&1
  python tools/refine_official.py $G/${src}_i_off.npz $G/${g}struct_${s}_offref.npz --w_struct 3 --struct_dq 0.3 > $L/expI_ref_${g}struct_$s.log 2>&1
  for v in base struct; do a=${g}${v}_${s}
    python tools/select_torque_grasps.py $G/${a}_offref.npz --axis 0 1 0 --center 0 0 0 --scores $G/${a}_offscores.npz 2>&1 | grep -v Warn | sed "s/^/$a rule: /" >> $L/run_expI.out
    python - $G/${a}_offref.npz <<'PY'
import sys, numpy as np
f = sys.argv[1]; d = dict(np.load(f, allow_pickle=True)); N = len(d["qpos"])
for c, i in enumerate(range(0, N, 128)):
    np.savez(f.replace(".npz", f"_c{c}.npz"), **{k: (v[i:i + 128] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in d.items()})
PY
  done; done
log "generation + refinement done; waiting for Exp H"
while pgrep -f "^/bin/bash scripts/run_expH.sh" > /dev/null || pgrep -f "^/bin/bash scripts/run_expG.sh" > /dev/null; do sleep 60; done
# ---- Exp I simulations ----
for a in fcbase_s121 fcstruct_s121 twsbase_s121 twsstruct_s121 fcbase_s122 fcstruct_s122 twsbase_s122 twsstruct_s122; do
  for f in $G/${a}_offref_c*.npz; do c=$(basename $f .npz); sim --grasps $f --delta 0.0 --sign 1 $GRIPOBJ --out $RES/screen_$c.npz; done
  cd $R; conda activate dga
  python - $a <<'PY'
import sys, numpy as np
a = sys.argv[1]; g = dict(np.load(f"grasps/dtq/{a}_offref.npz", allow_pickle=True)); N = len(g["qpos"]); idx = []
for c in range((N + 127) // 128):
    z = np.load(f"res_dtq/screen_{a}_offref_c{c}.npz"); gi, ff, k = z["grasp_idx"], z["first_fail_row"], int(z["rows_before_motor"])
    idx += [128 * c + i for i in range(gi.max() + 1) if np.median(((ff >= 0) & (ff < k))[gi == i].astype(float)) <= 0.5]
idx = np.array(idx, int)
np.savez(f"grasps/dtq/{a}_held.npz", **{k: (v[idx] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in g.items()}, held_src_idx=idx)
PY
  log "$a: generated $(python -c "import numpy as np; print(len(np.load('$G/${a}_offref.npz')['qpos']))"), held $(python -c "import numpy as np; print(len(np.load('$G/${a}_held.npz')['qpos']))")"
  H=$G/${a}_held.npz
  for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg); csim $H $RES/${a}_i_unisq_torque_$t.npz --delta 0.05 --k_scale 0.05 --sign $sg --tau_max 3 --t_ramp 6 $GRIPOBJ; done
  for d in "px:1 0 0" "nx:-1 0 0" "py:0 1 0" "ny:0 -1 0" "pz:0 0 1" "nz:0 0 -1"; do csim $H $RES/${a}_i_force_${d%%:*}.npz --delta 0.0 --force_dir ${d#*:} --tau_max 40 --t_ramp 4 $GRIPOBJ; done
  log "tested $a"; done
log "expI done"
# ---- Exp M: contact forces during the torque ramp ----
for a in fc_s81 fc_s82 tqb_s81 tqb_s82 fcst_s81 fcst_s82 tqbst_s81 tqbst_s82; do
  csim $G/${a}_held.npz $RES/${a}_m_forces.npz --delta 0.05 --k_scale 0.05 --sign 1 --tau_max 3 --t_ramp 6 $GRIPOBJ --copies 2 --log_forces; log "forces $a"; done
for a in fc_s61 fc_s62 tqb_s61 tqb_s62; do
  csim $R/grasps/dtqd/${a}_held.npz $R/res_dtqd/${a}_m_forces.npz --delta 0.05 --k_scale 0.05 --sign 1 --tau_max 3 --t_ramp 6 --copies 2 --log_forces; log "forces $a"; done
log "expM done"
