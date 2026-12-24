#!/bin/bash
# Scale-up of the torque-term crossover on the ribbed grip: tqp / tqn seeds 16-63 (3072 more each, 4096 in total).
# Lane S: sampling. Lanes P / N: per 512-batch refine -> official -> static screen (IsaacLab runs serialised by a lock).
# Then: held grasps (seeds 0-63) -> actuation-aware capacity + torque-resisting squeeze targets -> crossover tests.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs; G=$R/grasps/tq; LOCK=$L/isaaclab.lock
log() { echo "$(date +%H:%M) $*" >> $L/run_tq_big.out; }
source ~/miniconda3/etc/profile.d/conda.sh; cd $R
M=assets/cylinder/grip_r20_h120.obj; C=ckpts/DexGraspNet.pth
GRIP="--object usd:$R/assets/usd/grip_r20_h120/grip_r20_h120.usd --object_friction 1.3 1.1"
declare -A SIGN=( [tqp]=1 [tqn]=-1 )
sim() { ( flock 9; cd $B/IsaacLab; conda activate rpl_isaaclab; ./isaaclab.sh -p $R/tools/torque_test.py --gravity_ramp 0.3 $GRIP "$@" > $L/tqbig_test_$$.log 2>&1 ) 9>$LOCK; }
lane() {  # $1 = arm
  local a=$1
  for b in 0 1 2 3 4 5; do s0=$((16 + 8 * b))
    until [ $(ls $G/${a}_s$((s0 + 7)).npz 2>/dev/null | wc -l) -eq 1 ]; do sleep 30; done; sleep 5
    conda activate dga
    python - $a $s0 $b <<'PY'
import sys, numpy as np
a, s0, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
ds = [dict(np.load(f"grasps/tq/{a}_s{s}.npz", allow_pickle=True)) for s in range(s0, s0 + 8)]
out = {k: (np.concatenate([d[k] for d in ds]) if np.ndim(ds[0][k]) and len(ds[0][k]) == 64 and k != "joint_names" else ds[0][k]) for k in ds[0]}
np.savez(f"grasps/tq/{a}_b{b}_raw.npz", **out)
PY
    python tools/refine_grasps.py $G/${a}_b${b}_raw.npz $G/${a}_b${b}_ref.npz > $L/tqbig_ref_${a}_$b.log 2>&1
    conda activate rpl_isaaclab; python tools/convert_grasps_official.py $G/${a}_b${b}_ref.npz $G/${a}_b${b}_refoff.npz > /dev/null
    conda activate dga; python tools/refine_official.py $G/${a}_b${b}_refoff.npz $G/${a}_b${b}_offref.npz > $L/tqbig_off_${a}_$b.log 2>&1
    python - $a $b <<'PY'
import sys, numpy as np
a, b = sys.argv[1], sys.argv[2]; d = dict(np.load(f"grasps/tq/{a}_b{b}_offref.npz", allow_pickle=True)); N = len(d["qpos"])
for c, i in enumerate(range(0, N, 128)):
    np.savez(f"grasps/tq/{a}_b{b}_offref_c{c}.npz", **{k: (v[i:i + 128] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in d.items()})
PY
    for c in 0 1 2 3; do sim --grasps $G/${a}_b${b}_offref_c$c.npz --delta 0.0 --sign 1 --out $R/res_tq/screen_${a}_b${b}_c$c.npz; done
    log "$a batch $b screened"; done
  log "$a lane done"; }
( conda activate dga
  for a in tqp tqn; do for s in $(seq 16 63); do
    [ -f $G/${a}_s$s.npz ] || python dga/sample_drill.py --mesh $M --ckpt $C --k 64 --seed $s --out $G/${a}_s$s.npz --opt --generic --w_attract 0 --w_off 0 --w_torque 10 --torque_sign ${SIGN[$a]} > /dev/null 2>&1
  done; log "sampled $a"; done ) &
lane tqp & lane tqn &
wait
# --- held grasps over seeds 0-63
conda activate dexonomy
python - <<'PY'
import numpy as np, os
def held_of(f):
    z = np.load(f); g, ff, k = z["grasp_idx"], z["first_fail_row"], int(z["rows_before_motor"])
    return np.array([np.median(((ff >= 0) & (ff < k))[g == i].astype(float)) <= 0.5 for i in range(g.max() + 1)])
for a in ["tqp", "tqn"]:
    parts = []
    srcs = [(f"grasps/tq/{a}_offref.npz", [f"res_tq/screen_{a}_c{c}.npz" for c in range(8)], "s0-15")] + \
           [(f"grasps/tq/{a}_b{b}_offref.npz", [f"res_tq/screen_{a}_b{b}_c{c}.npz" for c in range(4)], f"b{b}") for b in range(6)]
    keep = []
    for gf, sf, tag in srcs:
        h = np.concatenate([held_of(f) for f in sf]); d = dict(np.load(gf, allow_pickle=True)); N = len(d["qpos"])
        idx = np.where(h)[0]; keep.append({k: (v[idx] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in d.items()})
        print(a, tag, "held", len(idx), "/", N)
    out = {k: (np.concatenate([p[k] for p in keep]) if np.ndim(keep[0][k]) and len(keep[0][k]) == len(keep[0]["qpos"]) and k != "joint_names" else keep[0][k]) for k in keep[0]}
    np.savez(f"grasps/tq/{a}_heldall.npz", **out); print(a, "held total", len(out["qpos"]))
PY
log "held collected: $(python -c "import numpy as np; print({a: len(np.load(f'grasps/tq/{a}_heldall.npz')['qpos']) for a in ['tqp','tqn']})")"
conda activate dga
for a in tqp tqn; do python tools/torque_lp_official.py $G/${a}_heldall.npz --out_prefix $G/${a}_heldall --k_scale 0.05 --design_torque 1.0 > $L/tqbig_lp_$a.log 2>&1; done
for a in tqp tqn; do for sg in 1 -1; do t=$([ $sg = 1 ] && echo pos || echo neg)
  sim --grasps $G/${a}_heldall.npz --delta 0.0 --sign $sg --tau_max 3 --t_ramp 6 --out $R/res_tq/big_${a}_torque_$t.npz
  sim --grasps $G/${a}_heldall.npz --delta 0.05 --k_scale 0.05 --sign $sg --tau_max 3 --t_ramp 6 --out $R/res_tq/big_${a}_sq_torque_$t.npz
  for tgt in pos neg; do sim --grasps $G/${a}_heldall.npz --target $G/${a}_heldall_tqtarget_$tgt.npz --k_scale 0.05 --sign $sg --tau_max 3 --t_ramp 6 --out $R/res_tq/big_${a}_tgt${tgt}_torque_$t.npz; done
  done
  for d in "px:1 0 0" "nx:-1 0 0" "py:0 1 0" "ny:0 -1 0" "pz:0 0 1" "nz:0 0 -1"; do sim --grasps $G/${a}_heldall.npz --delta 0.0 --force_dir ${d#*:} --tau_max 20 --t_ramp 4 --out $R/res_tq/big_${a}_force_${d%%:*}.npz; done
  log "tested $a"; done
log "tq big done"
