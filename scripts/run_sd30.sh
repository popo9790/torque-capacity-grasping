#!/bin/bash
# Screwdriver protocol B with a 30 N m ceiling (A8.59): retest only the A8.56 grasps with a row at the 10 N m cap, torque
# 0 -> 30 N m over 60 s (the same 0.5 N m/s), the same squeeze poses (copied from A8.56), torque only; then merge with the
# A8.56 rows of the other grasps and A8.56's pushes -> res_sqb_y_sd30m/ (analysis: GDIR=grasps/tool_phillips_screwdriver/scr
# python tools/sqb_analysis.py y _sd30m base:r16y).
# usage: GPU=<card> RUN_GPU=<sandbox launcher> [HANDS=...] scripts/run_sd30.sh
R=${R:-$(cd "$(dirname "$0")/.." && pwd)}; N=phillips_screwdriver; G=$R/grasps/tool_$N; GS=$G/scr; G3=$G/scr30
HANDS=${HANDS:-"shadow allegro leap dex3 mano"}; L=${L:-$R/../logs}
mkdir -p $G3/sqb_y_sd30 $R/res_sqb_y_sd30; source ${CONDA_SH:-~/miniconda3/etc/profile.d/conda.sh}; conda activate dga; cd $R
for h in $HANDS; do for a in base r16y; do A=${a}_$h; [ -f $G3/${A}_test.npz ] && continue
  python - $R/res_sqb_y_sd $GS/sqb_y_sd $G3 $R/res_sqb_y_sd30 $A <<'PY'
import sys, numpy as np
RO, SO, G3, R3, A = sys.argv[1:6]
p, n = (np.load(f"{RO}/{A}_unisq_torque_{s}.npz") for s in ("pos", "neg")); G = int(p["grasp_idx"].max()) + 1
hit = np.zeros(G, bool)
for z in (p, n): np.logical_or.at(hit, z["grasp_idx"], z["tolerance"] >= 10.0 - 1e-6)
idx = np.flatnonzero(hit); print(f"{A}: retest {len(idx)} of {G}")
def sub(src, dst):
    d = dict(np.load(src, allow_pickle=True)); M = len(d["qpos"]) if "qpos" in d else len(d["cap"])
    out = {k: (v[idx] if np.ndim(v) and len(v) == M and k != "joint_names" else v) for k, v in d.items()}; out["sd30_src_idx"] = idx; np.savez(dst, **out)
sub(f"{SO}/{A}_test.npz", f"{G3}/{A}_test.npz"); sub(f"{SO}/{A}_bal.npz", f"{G3}/sqb_y_sd30/{A}_bal.npz")
for c in ("cap15", "cap100"): sub(f"{RO}/{c}_{A}.npz", f"{R3}/{c}_{A}.npz")
PY
done; done >> $L/run_sqb_y_sd30.out
GDIR=$G3 ARMS="base r16y" HANDS="$HANDS" AXIS=y TAU_MAX=30 T_RAMP=60 TAG=_sd30 SKIP_PUSH=1 L=$L \
  OBJ_ARGS="--object usd:$R/assets/usd/$N/$N.usd --mass 0.0978" CAP_CENTER="0 0.044 0" CAP_MASS=0.0978 bash $R/scripts/run_sqb_axis.sh
conda activate dga; python tools/sd30_merge.py >> $L/run_sqb_y_sd30.out 2>&1
echo "$(date '+%m-%d %H:%M') sd30 all done ($HANDS)" >> $L/run_sqb_y_sd30.out
