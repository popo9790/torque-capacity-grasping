#!/bin/bash
# Screwdriver diagnosis (A8.59): why do grasps hold 10 N m about the handle axis when the capacity LP gives ~1 N m?
# Base grasps of Shadow and MANO that hit the 10 N m cap in every row of A8.56 (first NDIAG of them), +y torque, 1 copy:
#   D1 = the A8.56 setting with contact forces logged (sum of |F| x handle radius bounds the torque contacts can carry),
#   D2 = the same with object friction 0 (only geometric interlock, grooves or penetration, can then resist the torque).
# usage: GPU=<card> RUN_GPU=<sandbox launcher> [NDIAG=100] scripts/run_sd_diag.sh  -> res_sd_diag/
R=$(cd "$(dirname "$0")/.." && pwd); N=phillips_screwdriver; NDIAG=${NDIAG:-100}
GS=$R/grasps/tool_phillips_screwdriver/scr/sqb_y_sd; O=$R/res_sd_diag; L=${L:-$R/../logs}; mkdir -p $O; OUT=$L/run_sd_diag.out
source ${CONDA_SH:-~/miniconda3/etc/profile.d/conda.sh}; conda activate dga; cd $R
log() { echo "$(date '+%m-%d %H:%M') $*" >> $OUT; }
for h in shadow mano; do A=base_$h
  python - $R/res_sqb_y_sd/${A}_unisq_torque_pos.npz $R/res_sqb_y_sd/${A}_unisq_torque_neg.npz $GS/${A}_test.npz $GS/${A}_bal.npz $O/${A}_g.npz $O/${A}_t.npz $NDIAG <<'PY'
import sys, numpy as np
p, n = (np.load(f) for f in sys.argv[1:3]); G = int(p["grasp_idx"].max()) + 1
full = np.ones(G, bool)
for z in (p, n): np.logical_and.at(full, z["grasp_idx"], z["tolerance"] >= 10.0 - 1e-6)
idx = np.flatnonzero(full)[:int(sys.argv[7])]; print(f"{sys.argv[5]}: {full.sum()} of {G} capped in every row, using {len(idx)}")
for src, dst in ((sys.argv[3], sys.argv[5]), (sys.argv[4], sys.argv[6])):
    d = dict(np.load(src, allow_pickle=True)); M = len(d["qpos"])
    out = {k: (v[idx] if np.ndim(v) and len(v) == M and k != "joint_names" else v) for k, v in d.items()}; out["diag_src_idx"] = idx; np.savez(dst, **out)
PY
done >> $OUT
declare -A SHN=([shadow]=official [mano]=mano)
for h in shadow mano; do A=base_$h
  for run in D1 D2; do F=$O/${A}_$run.npz; [ -f $F ] && continue; X=$([ $run = D1 ] && echo --log_forces || echo "--object_friction 0 0")
    LG=$L/sd_diag_${A}_$run.log
    REPO=$R GPU=$GPU $RUN_GPU $LG tools/torque_test.py --gravity_ramp 0.3 --squeeze_dirs v2 --torque_axis y --object usd:$R/assets/usd/$N/$N.usd --mass 0.0978 \
      --grasps $O/${A}_g.npz --target $O/${A}_t.npz --hand ${SHN[$h]} --solver_iters 128 --copies 1 --k_scale 0.05 --tau_max 10 --t_ramp 20 --sign 1 $X --out $F
    grep -q "^\[run_gpu\] exit 0" $LG && log "$run $A done" || log "FAIL $run $A"; done; done
log "sd diag done"
