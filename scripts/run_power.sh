#!/bin/bash
# Step 5 (guidance): DGA with power-grasp terms. Arms (8 seeds 4-11, base: --handle --opt --w_web 10 --w_opp 3 --w_attract 0.5):
#   control = v3 web10_s4..11 (already sampled)  wrap: --w_wrap 0.3 --w_cnt 0.02 (s4-7 exist)
#   power: --w_palm 20 --w_rl 20   power_wrap: --w_palm 20 --w_rl 20 --w_wrap 0.15 --w_cnt 0.01
# -> geometric filter (handle, >= 15 contacts, < 15 mm) -> official hand -> weightless 5 Nm ramps (+x, -x), weight +x ramp,
#    contact probe (archetype features).
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs
log() { echo "$(date +%H:%M) $*" >> $L/run_power.out; }
source ~/miniconda3/etc/profile.d/conda.sh; conda activate dga; cd $R; mkdir -p grasps/p
M=assets/ycb/035_power_drill/google_16k/textured.obj; C=ckpts/DexGraspNet.pth; BASE="--handle --opt --w_web 10 --w_opp 3 --w_attract 0.5"
declare -A EX=( [wrap]="--w_wrap 0.3 --w_cnt 0.02" [power]="--w_palm 20 --w_rl 20" [power_wrap]="--w_palm 20 --w_rl 20 --w_wrap 0.15 --w_cnt 0.01" )
for s in 4 5 6 7 8 9 10 11; do for x in npz inspect.txt; do cp -n grasps/v3/web10_s$s.$x grasps/p/control_s$s.$x; done
  [ $s -le 7 ] && for x in npz inspect.txt; do cp -n grasps/g/wrap_s$s.$x grasps/p/wrap_s$s.$x; done; done
for arm in wrap power power_wrap; do for s in 4 5 6 7 8 9 10 11; do out=p/${arm}_s$s
  [ -f grasps/$out.npz ] || python dga/sample_drill.py --mesh $M --ckpt $C --k 64 --seed $s --out grasps/$out.npz $BASE ${EX[$arm]} > /dev/null 2>&1
  [ -s grasps/$out.inspect.txt ] || python tools/inspect_grasps.py $R/grasps/$out.npz $R/grasps/$out.png > grasps/$out.inspect.txt 2>&1
  log "$out $(grep -c 'region=' grasps/$out.inspect.txt)"; done; done
conda activate rpl_isaaclab
python3 - <<'EOF' >> $L/run_power.out 2>&1
import re, numpy as np, glob
for arm in ["control", "wrap", "power", "power_wrap"]:
    parts = []; n_raw = 0
    for f in sorted(glob.glob(f"grasps/p/{arm}_s*.inspect.txt")):
        n = f.replace(".inspect.txt", "")
        r = {int(m[1]): (int(m[2]), float(m[3]), m[4]) for m in (re.match(r"grasp\s+(\d+): contacts=\s*(\d+)\s+max_pen=\s*([\d.]+)mm\s+region=(\S+)", l) for l in open(f)) if m}
        ids = [k for k, v in r.items() if v[2] == "handle" and v[0] >= 15 and v[1] < 15]
        d = dict(np.load(n + ".npz", allow_pickle=True)); K = len(d["qpos"]); n_raw += K
        parts.append({k: (v[ids] if np.ndim(v) and v.shape[0] == K else v) for k, v in d.items()} | {"src": np.array([f"{n}:{i}" for i in ids])})
    keys = [k for k in parts[0] if np.ndim(parts[0][k]) and parts[0][k].shape[0] == len(parts[0]["qpos"])]
    o = {k: (np.concatenate([p[k] for p in parts]) if k in keys else parts[0][k]) for k in parts[0]}
    np.savez(f"grasps/p/{arm}_pool.npz", **o); print(f"{arm}: {len(o['qpos'])}/{n_raw} pass the geometric filter")
EOF
for arm in control wrap power power_wrap; do python tools/convert_grasps_official.py grasps/p/${arm}_pool.npz grasps/p/${arm}_official.npz > /dev/null; done
cd $B/IsaacLab
EV="--scripted zero --hand official --obs_mode proprio --policy_start stable --ramp 5.0 --profiles 4 --filter_env_collisions --reref_at_motor"
for arm in control wrap power power_wrap; do G=$R/grasps/p/${arm}_official.npz
  ./isaaclab.sh -p $R/rl/eval.py $EV --weightless --torque_sign 1 --grasps $G --out $R/res_study/p_${arm}_pos.npz > $L/p_${arm}_pos.log 2>&1; log "$arm pos $?"
  ./isaaclab.sh -p $R/rl/eval.py $EV --weightless --torque_sign -1 --grasps $G --out $R/res_study/p_${arm}_neg.npz > $L/p_${arm}_neg.log 2>&1; log "$arm neg $?"
  ./isaaclab.sh -p $R/rl/eval.py $EV --torque_sign 1 --grasps $G --out $R/res_study/p_${arm}_w.npz > $L/p_${arm}_w.log 2>&1; log "$arm weight $?"
  ./isaaclab.sh -p $R/tools/probe_contacts.py --grasps $G --copies 4 --weightless --out $R/res_study/p_${arm}_probe.npz > $L/p_${arm}_probe.log 2>&1
  (cd $R && python tools/grasp_metrics.py res_study/p_${arm}_probe.npz res_study/p_${arm}_metrics.npz --no_outcomes > /dev/null 2>&1); log "$arm probe $?"
done
log "power done"
