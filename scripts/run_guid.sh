#!/bin/bash
# Small experiment: does adding a torque-related term to DGA's guidance give better grasps?
# Arms (same seeds 4-7, base settings of v2/v3 web10: --handle --opt --w_web 10 --w_opp 3 --w_attract 0.5):
#   control  (no new term; = v3 web10_s4..s7)   wrap: --w_wrap 0.3 --w_cnt 0.02   torque: --w_torque 3   both: all three
# Each arm: inspect -> geometric filter (handle, >= 15 contacts, < 15 mm) -> official hand -> (<= 100 grasps)
# -> probe contacts + metrics -> B2 and sw1-MLP (zero-shot) under the single-gear-change protocol.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs
log() { echo "$(date +%H:%M) $*" >> $L/run_guid.out; }
source ~/miniconda3/etc/profile.d/conda.sh
cd $R; M=assets/ycb/035_power_drill/google_16k/textured.obj; C=ckpts/DexGraspNet.pth; mkdir -p grasps/g
declare -A EXTRA=( [wrap]="--w_wrap 0.3 --w_cnt 0.02" [torque]="--w_torque 3" [both]="--w_wrap 0.3 --w_cnt 0.02 --w_torque 3" )
conda activate dga
log "generate"
for arm in wrap torque both; do for seed in 4 5 6 7; do out=g/${arm}_s$seed
  [ -f grasps/$out.npz ] || python dga/sample_drill.py --mesh $M --ckpt $C --k 64 --seed $seed --out grasps/$out.npz --handle --opt \
      --w_web 10 --w_opp 3 --w_attract 0.5 ${EXTRA[$arm]} 2>&1 | grep -E "energy" >> $L/run_guid.out
  python tools/inspect_grasps.py $R/grasps/$out.npz $R/grasps/$out.png > grasps/$out.inspect.txt 2>&1; done; log "$arm generated"; done
until grep -q "gen done" $L/gen_v3.out 2>/dev/null; do sleep 60; done
for s in 4 5 6 7; do for x in npz inspect.txt; do cp grasps/v3/web10_s$s.$x grasps/g/control_s$s.$x; done; done
for arm in control wrap torque both; do
  python3 - $arm <<'EOF' >> $L/run_guid.out
import re, sys, numpy as np, glob
arm = sys.argv[1]; parts = []; n_raw = 0
for f in sorted(glob.glob(f"grasps/g/{arm}_s*.inspect.txt")):
    n = f.replace(".inspect.txt", "")
    r = {int(m[1]): (int(m[2]), float(m[3]), m[4]) for m in (re.match(r"grasp\s+(\d+): contacts=\s*(\d+)\s+max_pen=\s*([\d.]+)mm\s+region=(\S+)", l) for l in open(f)) if m}
    ids = [k for k, v in r.items() if v[2] == "handle" and v[0] >= 15 and v[1] < 15]
    d = dict(np.load(n + ".npz", allow_pickle=True)); K = len(d["qpos"]); n_raw += K
    parts.append({k: (v[ids] if np.ndim(v) and v.shape[0] == K else v) for k, v in d.items()} | {"src": np.array([f"{n}:{i}" for i in ids])})
keys = [k for k in parts[0] if np.ndim(parts[0][k]) and parts[0][k].shape[0] == len(parts[0]["qpos"])]
out = {k: (np.concatenate([p[k] for p in parts]) if k in keys else parts[0][k]) for k in parts[0]}
n = len(out["qpos"]); sel = np.sort(np.random.default_rng(0).choice(n, min(n, 100), replace=False))
out = {k: (v[sel] if k in keys else v) for k, v in out.items()}
np.savez(f"grasps/g/{arm}_pool.npz", **out); print(f"{arm}: {n}/{n_raw} pass the geometric filter, using {len(sel)}")
EOF
done
conda activate rpl_isaaclab
for arm in control wrap torque both; do python tools/convert_grasps_official.py grasps/g/${arm}_pool.npz grasps/g/${arm}_official.npz > /dev/null; done
log "pools ready; waiting for run_v3"
until grep -q "v3 pipeline done" $L/run_v3.out; do sleep 120; done
EV="--hand official --obs_mode proprio --policy_start stable --pairs --switch_s 2.0 --levels 0.5 1 1.5 2.5 --filter_env_collisions"
MLP=$(grep -o "\-> .*" $L/sw1_train_mlp.log | head -1 | cut -c4-)/model_best.pt
for arm in control wrap torque both; do
  cd $B/IsaacLab
  ./isaaclab.sh -p $R/tools/probe_contacts.py --grasps $R/grasps/g/${arm}_official.npz --copies 4 --out $R/res_handle/contacts_g_$arm.npz > $L/probe_g_$arm.log 2>&1
  (cd $R && python tools/grasp_metrics.py res_handle/contacts_g_$arm.npz res_handle/grasp_metrics_g_$arm.npz --no_outcomes >> $L/run_guid.out 2>&1)
  ./isaaclab.sh -p $R/rl/eval.py --scripted zero $EV --grasps $R/grasps/g/${arm}_official.npz --out $R/res_rl/g_${arm}_zero.npz > $L/g_${arm}_zero.log 2>&1
  log "B2  $arm $(grep '\[eval\]' $L/g_${arm}_zero.log)"
  ./isaaclab.sh -p $R/rl/eval.py --variant mlp --ckpt $MLP $EV --grasps $R/grasps/g/${arm}_official.npz --out $R/res_rl/g_${arm}_mlp.npz > $L/g_${arm}_mlp.log 2>&1
  log "MLP $arm $(grep '\[eval\]' $L/g_${arm}_mlp.log)"
done
log "guid pipeline done"
