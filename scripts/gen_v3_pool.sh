#!/bin/bash
# New DGA handle-grasp pool (same settings as v2_pool, new seeds 4-11): sample, inspect, keep handle grasps with
# >= 15 contacts and < 15 mm penetration, merge, convert to the official hand.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate dga
cd ${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
P=$PWD; M=assets/ycb/035_power_drill/google_16k/textured.obj; C=ckpts/DexGraspNet.pth; L=../logs/gen_v3.out
for seed in 4 5 6 7 8 9 10 11; do for w in 10 30; do out=v3/web${w}_s$seed; o=$([ $w = 10 ] && echo 3 || echo 5)
  [ -f grasps/$out.npz ] || python dga/sample_drill.py --mesh $M --ckpt $C --k 64 --seed $seed --out grasps/$out.npz --handle --opt --w_web $w --w_opp $o --w_attract 0.5 > /dev/null 2>&1
  python tools/inspect_grasps.py $P/grasps/$out.npz $P/grasps/$out.png > grasps/$out.inspect.txt 2>&1
  echo "$(date +%H:%M) $out $(grep 'region counts' grasps/$out.inspect.txt)" >> $L; done; done
cd grasps && python3 - <<'EOF' >> ../$L 2>&1
import re, numpy as np, glob
parts=[]
for f in sorted(glob.glob("v3/web*_s*.inspect.txt")):
    n=f.replace(".inspect.txt","")
    r={int(m[1]):(int(m[2]),float(m[3]),m[4]) for m in (re.match(r"grasp\s+(\d+): contacts=\s*(\d+)\s+max_pen=\s*([\d.]+)mm\s+region=(\S+)",l) for l in open(f)) if m}
    ids=[k for k,v in r.items() if v[2]=="handle" and v[0]>=15 and v[1]<15]
    d=dict(np.load(n+".npz",allow_pickle=True)); K=len(d["qpos"])
    parts.append({k:(v[ids] if np.ndim(v) and v.shape[0]==K else v) for k,v in d.items()}|{"src":np.array([f"{n}:{i}" for i in ids])})
keys=[k for k in parts[0] if np.ndim(parts[0][k]) and parts[0][k].shape[0]==len(parts[0]["qpos"])]
out={k:(np.concatenate([p[k] for p in parts]) if k in keys else parts[0][k]) for k in parts[0]}
np.savez("v3_pool.npz",**out); print("pool", len(out["qpos"]), "from", 64*len(parts), "samples")
EOF
cd .. && conda activate rpl_isaaclab && python tools/convert_grasps_official.py grasps/v3_pool.npz grasps/v3_pool_official.npz >> $L 2>&1
echo "$(date +%H:%M) gen done" >> $L
