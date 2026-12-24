#!/bin/bash
# Protocol B about the handle axis (y) on the YCB phillips screwdriver (A8.55 screen -> A8.56), screened design as the drill
# (A8.50-A8.51): each arm's own held set from scripts/run_tool_screen.sh (grasps/tool_phillips_screwdriver/<arm>_<hand>_held.npz)
# is its test set; torque 0 -> 10 N m over 20 s both directions, six pushes 100 N; moment reference = hull COM, weight 97.8 g.
# Outputs res_sqb_y_sd/. Analysis: GDIR=grasps/tool_phillips_screwdriver/scr python tools/sqb_analysis.py y _sd base:r16y
# usage: GPU=<card> [RUN_GPU=<sandbox launcher>] [HANDS="..."] scripts/run_screwdriver_sqb.sh
R=${R:-$(cd "$(dirname "$0")/.." && pwd)}; N=phillips_screwdriver; G=$R/grasps/tool_$N; GS=$G/scr; mkdir -p $GS
for f in $G/*_held.npz; do b=$(basename $f _held.npz); ln -sfn ../${b}_held.npz $GS/${b}_test.npz; done
GDIR=$GS ARMS="base r16y" AXIS=y TAU_MAX=10 T_RAMP=20 TAG=_sd OBJ_ARGS="--object usd:$R/assets/usd/$N/$N.usd --mass 0.0978" \
  CAP_CENTER="0 0.044 0" CAP_MASS=0.0978 bash $R/scripts/run_sqb_axis.sh
