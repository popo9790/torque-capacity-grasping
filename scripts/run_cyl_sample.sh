#!/bin/bash
# Original DGA (--opt) grasps on a plain cylinder handle (r 2 cm, h 12 cm, axis = mesh y), 4 x 64.
B=${WORKSPACE_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}; R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$B/logs
source ~/miniconda3/etc/profile.d/conda.sh; conda activate dga; cd $R; mkdir -p grasps/cyl
for s in 0 1 2 3; do python dga/sample_drill.py --mesh assets/cylinder/cyl_r20_h120.obj --ckpt ckpts/DexGraspNet.pth --k 64 --seed $s --opt --out grasps/cyl/orig_s$s.npz > $L/cyl_sample_s$s.log 2>&1; echo "$(date +%H:%M) seed $s" >> $L/cyl_sample.out; done
echo "cyl sample done" >> $L/cyl_sample.out
