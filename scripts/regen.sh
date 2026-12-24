#!/bin/bash
# Re-run the DGA batches that failed (GPU out of memory when several samplers ran at once), one at a time, then
# finish the guidance experiment (wrap arm) and the grasp-selection test.
source ~/miniconda3/etc/profile.d/conda.sh; conda activate dga
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs; cd $R
M=assets/ycb/035_power_drill/google_16k/textured.obj; C=ckpts/DexGraspNet.pth
log() { echo "$(date +%H:%M) $*" >> $L/regen.out; }
for seed in 4 5 6 7; do out=g/wrap_s$seed
  python dga/sample_drill.py --mesh $M --ckpt $C --k 64 --seed $seed --out grasps/$out.npz --handle --opt --w_web 10 --w_opp 3 --w_attract 0.5 --w_wrap 0.3 --w_cnt 0.02 2>&1 | grep -E "energy|Error" >> $L/regen.out
  python tools/inspect_grasps.py $R/grasps/$out.npz $R/grasps/$out.png > grasps/$out.inspect.txt 2>&1; log "$out $(ls grasps/$out.npz 2>&1)"; done
for seed in 4 5 6 7 8 9 10 11; do for w in 10 30; do out=v3/web${w}_s$seed; o=$([ $w = 10 ] && echo 3 || echo 5)
  [ -f grasps/$out.npz ] || python dga/sample_drill.py --mesh $M --ckpt $C --k 64 --seed $seed --out grasps/$out.npz --handle --opt --w_web $w --w_opp $o --w_attract 0.5 > /dev/null 2>&1
  [ -f grasps/$out.inspect.txt ] && grep -q "region counts" grasps/$out.inspect.txt || python tools/inspect_grasps.py $R/grasps/$out.npz $R/grasps/$out.png > grasps/$out.inspect.txt 2>&1
  log "$out $(grep -c 'region=' grasps/$out.inspect.txt)"; done; done
log "regen done"
