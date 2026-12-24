#!/bin/bash
# Experiment H (stage 2, real drill): does the grip-derived torque structure transfer to the drill?
# arms (drill handle, fresh seeds 111/112): fc (Dexonomy templates 2+3, 25 epochs) | fcst (+ structure rule in the
# sampler, drill handle axis, 250 epochs) | tws (the templates selected on the GRIP in Exp G, unchanged, ~2400 inits) |
# DGA (existing official-refined drill sets grasps/c/{orig,all}_offref.npz, DGA original / all energy terms) re-tested
# with the current protocol. Tests: gravity-ramp static screen -> uniform-squeeze torque +-x, 6-direction push.
# Waits for Exp G (needs grasps/dtq/twc_selected.txt). Outputs grasps/dtqd/<arm>_*, res_dtqd/<arm>_h_*.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs; X=$R/third_party/Dexonomy; G=$R/grasps/dtqd; RES=$R/res_dtqd
log() { echo "$(date +%H:%M) $*" >> $L/run_expH.out; }
source ~/miniconda3/etc/profile.d/conda.sh; export MUJOCO_GL=egl
AX="--axis 0.075 -0.996 0.041 --center -0.007 0.002 0.023"
sim() { ( cd $B/IsaacLab; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/tools/torque_test.py --gravity_ramp 0.3 "$@" > $L/expH_test.log 2>&1 ) || log "FAIL $*"
        local n=$(grep -c collisionStackSize $L/expH_test.log); [ "$n" -gt 0 ] && log "OVERFLOW ($n) in: $*"; }
csim() {  # chunked sim: csim <held.npz> <out.npz> <sim args...>  (<= 200 grasps per run, merged)
  local H=$1 OUT=$2; shift 2; conda activate dga; local nk=$(python $R/tools/chunk_grasps.py split $H --size 200); local parts=""
  for ((k=0; k<nk; k++)); do sim --grasps ${H%.npz}_k$k.npz "$@" --out ${OUT%.npz}_k$k.npz; parts="$parts ${OUT%.npz}_k$k.npz"; done
  conda activate dga; python $R/tools/chunk_grasps.py merge $OUT $parts > /dev/null; rm -f $parts ${H%.npz}_k*.npz; }
chunk_screen() {  # $1 arm (needs $G/<arm>_offref.npz)
  local arm=$1; cd $R; conda activate dga
  python tools/select_torque_grasps.py $G/${arm}_offref.npz $AX --scores $G/${arm}_offscores.npz > /dev/null 2>&1
  python - $G/${arm}_offref.npz <<'PY'
import sys, numpy as np
f = sys.argv[1]; d = dict(np.load(f, allow_pickle=True)); N = len(d["qpos"])
for c, i in enumerate(range(0, N, 128)):
    np.savez(f.replace(".npz", f"_c{c}.npz"), **{k: (v[i:i + 128] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in d.items()})
PY
  for f in $G/${arm}_offref_c*.npz; do c=$(basename $f .npz); sim --grasps $f --delta 0.0 --sign 1 --out $RES/screen_$c.npz; done
  python - $arm <<'PY'
import sys, numpy as np
a = sys.argv[1]; g = dict(np.load(f"grasps/dtqd/{a}_offref.npz", allow_pickle=True)); N = len(g["qpos"]); idx = []
for c in range((N + 127) // 128):
    z = np.load(f"res_dtqd/screen_{a}_offref_c{c}.npz"); gi, ff, k = z["grasp_idx"], z["first_fail_row"], int(z["rows_before_motor"])
    idx += [128 * c + i for i in range(gi.max() + 1) if np.median(((ff >= 0) & (ff < k))[gi == i].astype(float)) <= 0.5]
idx = np.array(idx, int)
np.savez(f"grasps/dtqd/{a}_held.npz", **{k: (v[idx] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in g.items()}, held_src_idx=idx)
PY
  log "$arm: generated $(python -c "import numpy as np; print(len(np.load('$G/${arm}_offref.npz')['qpos']))"), held $(python -c "import numpy as np; print(len(np.load('$G/${arm}_held.npz')['qpos']))")"
}
tests() { local H=$G/${1}_held.npz
  for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg); csim $H $RES/${1}_h_unisq_torque_$t.npz --delta 0.05 --k_scale 0.05 --sign $sg --tau_max 3 --t_ramp 6; done
  for d in "px:1 0 0" "nx:-1 0 0" "py:0 1 0" "ny:0 -1 0" "pz:0 0 1" "nz:0 0 -1"; do csim $H $RES/${1}_h_force_${d%%:*}.npz --delta 0.0 --force_dir ${d#*:} --tau_max 40 --t_ramp 4; done
  log "tested $1"; }
gen_prep() {  # $1 arm, $2 cfg, $3 epochs, $4.. templates
  local arm=$1 cfg=$2 ep=$3; shift 3; local exps=""; conda activate dexonomy; cd $X
  for t in "$@"; do e=dtqh_${arm}_${t%%_*}; C="hand=shadow exp_name=$e n_worker=8"
    [ -d output/${e}_shadow/grasp_data ] || { timeout 3600 dexrun op=init $C tmpl_name=$t 'init_gpu=[0]' "op.object.cfg_path=assets/object/DGN_drill/$cfg/**/floating/*.npy" op.epoch=$ep op.filter.general.n_final=50 > $L/expH_${e}_init.log 2>&1
      timeout 3600 dexrun op=grasp $C > $L/expH_${e}_grasp.log 2>&1; }
    exps="$exps $X/output/${e}_shadow"; done
  cd $R; python tools/convert_dexonomy.py $exps --asset drill --use grasp --out $G/${arm}_grasp_raw.npz 2>&1 | grep -v Warp | tail -1 | cut -c1-80 >> $L/run_expH.out
  conda activate rpl_isaaclab; python tools/convert_grasps_official.py $G/${arm}_grasp_raw.npz $G/${arm}_grasp_off.npz > /dev/null
  conda activate dga; python tools/refine_official.py $G/${arm}_grasp_off.npz $G/${arm}_offref.npz > $L/expH_ref_$arm.log 2>&1
}
log "waiting for Exp G"; while pgrep -f "^/bin/bash scripts/run_expG.sh" > /dev/null; do sleep 60; done
[ -f $R/grasps/dtq/twc_selected.txt ] || { log "no selected templates; abort"; exit 1; }
SEL=$(cat $R/grasps/dtq/twc_selected.txt); NS=$(echo $SEL | wc -w); EP=$(( (48 + NS - 1) / NS )); log "grip-selected templates ($NS, $EP epochs each): $SEL"
for a in orig all; do cp $R/grasps/c/${a}_offref.npz $G/dga${a}_offref.npz; chunk_screen dga$a; tests dga$a; done
for arm in tws_s111 fc_s111 fcst_s111 tws_s112 fc_s112 fcst_s112; do export DEXO_SEED=${arm##*_s}
  case ${arm%%_*} in fc) gen_prep $arm scene_cfg_handle 25 2_Small_Diameter 3_Medium_Wrap;; fcst) gen_prep $arm scene_cfg_handle_fcst 250 2_Small_Diameter 3_Medium_Wrap;; tws) gen_prep $arm scene_cfg_handle $EP $SEL;; esac
  chunk_screen $arm; tests $arm; done
log "expH done"
