#!/bin/bash
# Clean protocol (no filtering, static grip, one squeeze parameter). Lane A: sample the missing arms. Lane B: test arms
# as soon as their 8 batches (seeds 4-11, 64 grasps each = 512) exist.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs
log() { echo "$(date +%H:%M) $*" >> $L/run_clean.out; }
source ~/miniconda3/etc/profile.d/conda.sh; cd $R; mkdir -p grasps/c res_clean
M=assets/ycb/035_power_drill/google_16k/textured.obj; C=ckpts/DexGraspNet.pth
H="--handle --opt --w_web 10 --w_opp 3 --w_attract 0.5"
declare -A ARGS=( [orig]="--opt" [palm]="$H --w_palm 20" [rl]="$H --w_rl 20" [thumb]="$H --w_thumb 20"
                  [all]="$H --w_palm 20 --w_rl 20 --w_thumb 20" [no_palm]="$H --w_rl 20 --w_thumb 20" [no_rl]="$H --w_palm 20 --w_thumb 20" )
# existing raw samples
for s in 4 5 6 7 8 9 10 11; do cp -n grasps/v3/web10_s$s.npz grasps/c/handle_s$s.npz; cp -n grasps/p/power_s$s.npz grasps/c/no_thumb_s$s.npz; done
( conda activate dga
  for arm in all orig palm rl thumb no_palm no_rl; do for s in 4 5 6 7 8 9 10 11; do
    [ -f grasps/c/${arm}_s$s.npz ] || python dga/sample_drill.py --mesh $M --ckpt $C --k 64 --seed $s --out grasps/c/${arm}_s$s.npz ${ARGS[$arm]} > /dev/null 2>&1
  done; log "sampled $arm"; done ) &
conda activate rpl_isaaclab
for arm in handle no_thumb all orig palm rl thumb no_palm no_rl; do
  until [ $(ls grasps/c/${arm}_s*.npz 2>/dev/null | wc -l) -eq 8 ] && { [ $arm = handle ] || [ $arm = no_thumb ] || grep -q "sampled $arm" $L/run_clean.out; }; do sleep 30; done
  python3 - $arm <<'EOF'
import sys, numpy as np, glob
arm = sys.argv[1]; parts = [dict(np.load(f, allow_pickle=True)) for f in sorted(glob.glob(f"grasps/c/{arm}_s*.npz"))]
K = len(parts[0]["qpos"]); keys = [k for k, v in parts[0].items() if np.ndim(v) and v.shape[0] == K]
o = {k: (np.concatenate([p[k] for p in parts]) if k in keys else parts[0][k]) for k in parts[0]}
np.savez(f"grasps/c/{arm}_raw.npz", **o)
EOF
  python tools/convert_grasps_official.py grasps/c/${arm}_raw.npz grasps/c/${arm}_off.npz > /dev/null
  python3 - $arm <<'EOF'
import sys, numpy as np
arm = sys.argv[1]; d = dict(np.load(f"grasps/c/{arm}_off.npz", allow_pickle=True)); N = len(d["qpos"])
for c, i in enumerate(range(0, N, 128)):
    np.savez(f"grasps/c/{arm}_off_c{c}.npz", **{k: (v[i:i + 128] if np.ndim(v) and len(v) == N and k != "joint_names" else v) for k, v in d.items()})
EOF
  cd $B/IsaacLab
  for c in 0 1 2 3; do G=$R/grasps/c/${arm}_off_c$c.npz
    for cond in "g_pos --sign 1" "g_neg --sign -1" "w_pos --sign 1 --weightless" "w_neg --sign -1 --weightless"; do set -- $cond; tag=$1; shift
      ./isaaclab.sh -p $R/tools/torque_test.py --grasps $G --out $R/res_clean/${arm}_${tag}_d0.3_c$c.npz "$@" > $L/clean_${arm}_${tag}_c$c.log 2>&1 || log "FAIL $arm $tag c$c"; done
  done
  log "tested $arm $(grep -h torque_test $L/clean_${arm}_g_pos_c*.log | awk '{print $6}' | tr '\n' ' ')"
  cd $R
done
cd $B/IsaacLab
for arm in orig handle all; do for d in 0.0 0.1 0.2; do for c in 0 1 2 3; do G=$R/grasps/c/${arm}_off_c$c.npz
  for cond in "g_pos --sign 1" "g_neg --sign -1"; do set -- $cond; tag=$1; shift
    ./isaaclab.sh -p $R/tools/torque_test.py --grasps $G --delta $d --out $R/res_clean/${arm}_${tag}_d${d}_c$c.npz "$@" > $L/clean_sens.log 2>&1 || log "FAIL sens $arm $d $tag c$c"; done; done; done; log "sensitivity $arm"; done
for arm in orig handle palm rl thumb all no_palm no_rl no_thumb; do for cond in "g_pos --sign 1" "g_neg --sign -1"; do set -- $cond; tag=$1; shift
  ./isaaclab.sh -p $R/tools/torque_test.py --grasps $R/grasps/c/${arm}_off_c0.npz --log_forces --out $R/res_clean/forces_${arm}_${tag}.npz "$@" > $L/clean_forces.log 2>&1 || log "FAIL forces $arm $tag"; done; done
log "clean done"
