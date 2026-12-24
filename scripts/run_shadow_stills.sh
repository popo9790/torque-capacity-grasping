#!/bin/bash
# Overview stills, one per tool, of the Shadow hand holding it (drill, abstract grip, stick blender, phillips screwdriver): one
# representative base grasp (held, Q and S_min near the held medians of protocol B about y), at the protocol-B squeeze pose, weight
# on (t = 1.45 s, before the torque), 4 cameras around the whole tool (azimuth 45/135/225/315 deg, elevation 25 deg; pick one).
# usage: GPU=<card> RUN_GPU=<sandbox launcher> OUTD=<dir> scripts/run_shadow_stills.sh
R=${R:-$(cd "$(dirname "$0")/.." && pwd)}; OUTD=${OUTD:-$R/../stills}; W=$OUTD/grasps; mkdir -p $W $OUTD/logs
source ${CONDA_SH:-${HOME}/miniconda3/etc/profile.d/conda.sh}; conda activate dga; cd $R
# tool | grasp dir | base idx | object args | camera distance [m] | look-at = tool bounding-box centre (object frame)
TOOLS=("drill|grasps/z/sqb_y|211||0.60|-0.046 0.010 0.026"
       "grip|grasps/gu/sqb_y_g|377|--object usd:$R/assets/usd/grip_r20_h120/grip_r20_h120.usd --object_friction 1.3 1.1 --object_color 0.95 0.45 0.19|0.52|0 0 0"
       "blender|grasps/bl/sqb_y_bl|306|--object usd:$R/assets/usd/stick_blender/stick_blender.usd --mass 0.86 --object_color 0.95 0.45 0.19|0.80|0 -0.004 0"
       "screwdriver|grasps/tool_phillips_screwdriver/scr/sqb_y_sd|191|--object usd:$R/assets/usd/phillips_screwdriver/phillips_screwdriver.usd --mass 0.0978 --object_color 0.95 0.45 0.19|0.52|0 0.011 0")
for T in "${TOOLS[@]}"; do IFS='|' read -r name gd ib oa d cc <<< "$T"; [ -f $OUTD/$name/done ] && continue
  python - $gd $W/$name $ib <<'PY'
import sys, numpy as np
gd, out, i = sys.argv[1], sys.argv[2], int(sys.argv[3])
for kind in ("test", "bal"):
    d = dict(np.load(f"{gd}/base_shadow_{kind}.npz", allow_pickle=True)); M = len(d["qpos"])
    np.savez(f"{out}_{kind}.npz", **{k: (v[[i] * 4] if np.ndim(v) and len(v) == M and k != "joint_names" else v) for k, v in d.items()})
PY
  OFF=$(python -c "import math; d=$d; e=math.radians(25); print(' '.join(f'{d*math.cos(e)*math.cos(math.radians(a)):.4f} {d*math.cos(e)*math.sin(math.radians(a)):.4f} {d*math.sin(e):.4f}' for a in (45,135,225,315)))")
  LG=$OUTD/logs/$name.log; mkdir -p $OUTD/$name
  REPO=$R GPU=$GPU $RUN_GPU $LG tools/torque_test.py --gravity_ramp 0.3 --squeeze_dirs v2 --torque_axis y $oa \
    --grasps $W/${name}_test.npz --target $W/${name}_bal.npz --hand official --solver_iters 128 --copies 1 --k_scale 0.05 \
    --tau_max 0.01 --t_ramp 0.1 --out $OUTD/$name/res.npz --video_dir $OUTD/$name --record_envs 0 1 2 3 \
    --cam_aim object --cam_center $cc --cam_offsets $OFF --cam_res 1920 1440 --snap_at 1.45 --env_spacing 4
  grep -q "^\[run_gpu\] exit 0" $LG && touch $OUTD/$name/done || echo "FAIL $name" >> $OUTD/status
done
echo "$(date '+%m-%d %H:%M') stills done" >> $OUTD/status
