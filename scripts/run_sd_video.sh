#!/bin/bash
# Screwdriver videos (A8.59 follow-up): film chosen A8.56 grasps under the 30 N m protocol (torque +y, 0 -> 30 N m over 60 s,
# the A8.56 squeeze targets, 1 copy), each from two opposite cameras. Runs: Shadow (base capped / base early fail /
# r16y capped), MANO (base capped), Shadow base capped with object friction 0 (groove lock).
# usage: GPU=<card> RUN_GPU=<sandbox launcher> VD=<video dir> scripts/run_sd_video.sh
R=${R:-$(cd "$(dirname "$0")/.." && pwd)}; N=phillips_screwdriver; GS=$R/grasps/tool_$N/scr/sqb_y_sd
VD=${VD:-$R/../videos_sd}; W=$VD/grasps; mkdir -p $W; L=$VD/logs; mkdir -p $L
source ${CONDA_SH:-${HOME}/miniconda3/etc/profile.d/conda.sh}; conda activate dga; cd $R
# subset: name  hand-sim  [arm:grasp ...] (each grasp twice: two cameras)
mk() { python - $GS $W/$1 "${@:2}" <<'PY'
import sys, numpy as np
GS, out, picks = sys.argv[1], sys.argv[2], [p.split(":") for p in sys.argv[3:]]
for kind in ("test", "bal"):
    parts = []
    for A, i in picks:
        d = dict(np.load(f"{GS}/{A}_{kind}.npz", allow_pickle=True)); M = len(d["qpos"])
        parts.append({k: v[[int(i), int(i)]] for k, v in d.items() if np.ndim(v) and len(v) == M and k != "joint_names"} | {k: v for k, v in d.items() if not (np.ndim(v) and len(v) == M) or k == "joint_names"})
    keys = set.intersection(*(set(p) for p in parts))
    np.savez(f"{out}_{kind}.npz", **{k: (np.concatenate([p[k] for p in parts]) if np.ndim(parts[0][k]) and len(parts[0][k]) == 2 and k != "joint_names" else parts[0][k]) for k in keys})
print(out, picks)
PY
}
run() { local name=$1 hand=$2; shift 2; local LG=$L/$name.log; [ -f $VD/$name/done ] && return
  REPO=$R GPU=$GPU $RUN_GPU $LG tools/torque_test.py --gravity_ramp 0.3 --squeeze_dirs v2 --torque_axis y \
    --object usd:$R/assets/usd/$N/$N.usd --mass 0.0978 --grasps $W/${name%_f0}_test.npz --target $W/${name%_f0}_bal.npz \
    --hand $hand --solver_iters 128 --copies 1 --k_scale 0.05 --tau_max 30 --t_ramp 60 --sign 1 --out $VD/$name/res.npz \
    --video_dir $VD/$name --cam_center 0 0.044 0 --cam_offsets 0.16 0.14 0.10 -0.16 -0.14 0.10 --video_speed 2 "$@"
  grep -q "^\[run_gpu\] exit 0" $LG && touch $VD/$name/done || echo "FAIL $name" >> $VD/status; }
mkdir -p $VD/shadow $VD/mano $VD/shadow_f0
mk shadow base_shadow:1 base_shadow:14 r16y_shadow:4; mk mano base_mano:1
run shadow official --record_envs 0 1 2 3 4 5 --video_labels "Shadow base g1 (A8.56 capped, LP 1.0 Nm) view A" "Shadow base g1 view B" \
  "Shadow base g14 (early fail) view A" "Shadow base g14 view B" "Shadow r16y g4 (capped) view A" "Shadow r16y g4 view B"
run mano mano --record_envs 0 1 --video_labels "MANO base g1 (capped, LP 7.2 Nm) view A" "MANO base g1 view B"
run shadow_f0 official --object_friction 0 0 --record_envs 0 1 --video_labels "Shadow base g1, object friction 0, view A" "Shadow base g1, friction 0, view B"
echo "$(date '+%m-%d %H:%M') sd videos done" >> $VD/status
