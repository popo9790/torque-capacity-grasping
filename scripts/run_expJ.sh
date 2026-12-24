#!/bin/bash
# Experiment J: structure templates mined and screened ON THE DRILL (Exp H: the rule transfers from the grip to the drill,
# the grip templates do not). Pre-registered 2026-12-10 before running, same procedure as Exp G:
#  pool = drill grasps of Exp H (fc / fcst / tws, seeds 111/112) and Exp C (fc / tqb, seeds 61/62): held, Q >= 1.5,
#  hand-agnostic rule HF2 (drill handle axis) -> 24 candidates (farthest point) -> screening on the drill handle, seed 115,
#  3 epochs each, keep >= 10 held and mean Q >= 1.3 (else top 3) -> final fresh seeds 131/132: fc vs twsd.
# Waits for Exp I/M. Outputs grasps/dtqd/<arm>_*, res_dtqd/<arm>_j_*.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs; X=$R/third_party/Dexonomy; G=$R/grasps/dtqd; RES=$R/res_dtqd
log() { echo "$(date +%H:%M) $*" >> $L/run_expJ.out; }
source ~/miniconda3/etc/profile.d/conda.sh; export MUJOCO_GL=egl
AX="--axis 0.075 -0.996 0.041 --center -0.007 0.002 0.023"
sim() { ( cd $B/IsaacLab; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/tools/torque_test.py --gravity_ramp 0.3 "$@" > $L/expJ_test.log 2>&1 ) || log "FAIL $*"
        local n=$(grep -c collisionStackSize $L/expJ_test.log); [ "$n" -gt 0 ] && log "OVERFLOW ($n) in: $*"; }
csim() { local H=$1 OUT=$2; shift 2; conda activate dga; local nk=$(python $R/tools/chunk_grasps.py split $H --size 200); local parts=""
  for ((k=0; k<nk; k++)); do sim --grasps ${H%.npz}_k$k.npz "$@" --out ${OUT%.npz}_k$k.npz; parts="$parts ${OUT%.npz}_k$k.npz"; done
  conda activate dga; python $R/tools/chunk_grasps.py merge $OUT $parts > /dev/null; rm -f $parts ${H%.npz}_k*.npz; }
gen_prep() { local arm=$1 cfg=$2 ep=$3; shift 3; local exps=""; conda activate dexonomy; cd $X
  for t in "$@"; do e=dtqj_${arm}_${t%%_*}; C="hand=shadow exp_name=$e n_worker=8"
    [ -d output/${e}_shadow/grasp_data ] || { timeout 3600 dexrun op=init $C tmpl_name=$t 'init_gpu=[0]' "op.object.cfg_path=assets/object/DGN_drill/$cfg/**/floating/*.npy" op.epoch=$ep op.filter.general.n_final=50 > $L/expJ_${e}_init.log 2>&1
      timeout 3600 dexrun op=grasp $C > $L/expJ_${e}_grasp.log 2>&1; }
    exps="$exps $X/output/${e}_shadow"; done
  cd $R; python tools/convert_dexonomy.py $exps --asset drill --use grasp --out $G/${arm}_grasp_raw.npz 2>&1 | grep -v Warp | tail -1 | cut -c1-60 >> $L/run_expJ.out
  conda activate rpl_isaaclab; python tools/convert_grasps_official.py $G/${arm}_grasp_raw.npz $G/${arm}_grasp_off.npz > /dev/null
  conda activate dga; python tools/refine_official.py $G/${arm}_grasp_off.npz $G/${arm}_offref.npz > $L/expJ_ref_$arm.log 2>&1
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
  log "$arm: generated $(python -c "import numpy as np; print(len(np.load('$G/${arm}_offref.npz')['qpos']))"), held $(python -c "import numpy as np; print(len(np.load('$G/${arm}_held.npz')['qpos']))")"; }
torque() { for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg); csim $G/${1}_held.npz $RES/${1}_j_unisq_torque_$t.npz --delta 0.05 --k_scale 0.05 --sign $sg --tau_max 3 --t_ramp 6; done; }
push6() { for d in "px:1 0 0" "nx:-1 0 0" "py:0 1 0" "ny:0 -1 0" "pz:0 0 1" "nz:0 0 -1"; do csim $G/${1}_held.npz $RES/${1}_j_force_${d%%:*}.npz --delta 0.0 --force_dir ${d#*:} --tau_max 40 --t_ramp 4; done; log "tested $1"; }
log "waiting for Exp H/I"; while pgrep -f "^/bin/bash scripts/run_exp[HI].sh" > /dev/null; do sleep 60; done
cd $R; conda activate dga
python tools/mine_templates.py --dir dtqd $AX --sources fc_s111:h fc_s112:h fcst_s111:h fcst_s112:h tws_s111:h tws_s112:h fc_s61:c fc_s62:c tqb_s61:c tqb_s62:c \
  --rule hf2 --qmin 1.5 --k 24 --start 90 --tag TWD 2>&1 | grep -v Warn | cut -c1-90 >> $L/run_expJ.out
TWD=$(ls $X/assets/hand/shadow/init_tmpl | grep _TWD_ | sed 's/.npy//' | sort -n | tr '\n' ' ')
export DEXO_SEED=115; gen_prep twd_scr scene_cfg_handle 3 $TWD; torque twd_scr
conda activate dga
python - <<'PY' >> $L/run_expJ.out
import sys, numpy as np; sys.path.insert(0, "tools"); from two_stage import two_stage
h = np.load("grasps/dtqd/twd_scr_held.npz", allow_pickle=True); tm = np.array([str(t) for t in h["tmpl"]])
r = two_stage(["res_dtqd/twd_scr_j_unisq_torque_pos.npz"], ["res_dtqd/twd_scr_j_unisq_torque_neg.npz"]); q = np.where(r["held"], r["both"], 0)
g = np.load("grasps/dtqd/twd_scr_offref.npz", allow_pickle=True); gt = np.array([str(t) for t in g["tmpl"]])
stats = sorted([(t, (tm == t).sum(), q[tm == t].mean() if (tm == t).any() else 0.0, (gt == t).sum()) for t in sorted(set(gt))], key=lambda x: -x[2])
for t, n, m, ng in stats: print(f"  screen {t:12s} generated {ng:3d} held {n:3d} meanQ {m:.2f}")
sel = [t for t, n, m, _ in stats if n >= 10 and m >= 1.3]
if len(sel) < 3: sel = [t for t, n, m, _ in stats if n >= 10][:3]
open("grasps/dtqd/twd_selected.txt", "w").write(" ".join(sel)); print("  selected:", sel)
PY
SEL=$(cat $G/twd_selected.txt); NS=$(echo $SEL | wc -w); EP=$(( (48 + NS - 1) / NS )); log "selected $NS drill templates, $EP epochs each: $SEL"
for arm in twsd_s131 fc_s131 twsd_s132 fc_s132; do export DEXO_SEED=${arm##*_s}
  if [[ $arm == fc_* ]]; then gen_prep $arm scene_cfg_handle 25 2_Small_Diameter 3_Medium_Wrap; else gen_prep $arm scene_cfg_handle $EP $SEL; fi
  torque $arm; push6 $arm; done
log "expJ done"
