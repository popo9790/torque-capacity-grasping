#!/bin/bash
# Grip, torque direction turning during the test (A8.60): the A8.57 grasps (grasps/gmix), start direction tq_dir, the torque
# direction turns about the object z axis at ROT_DPS deg/s (default 36) from torque onset; magnitude 0 -> 10 N m over 20 s,
# both signs; the A8.57 squeeze poses and capacity files are copied (identical), torque only. S_min: A8.57's pushes (linked
# after they exist). Output res_sqb_mix_grot/.
# usage: GPU=<card> RUN_GPU=<sandbox launcher> [HANDS=...] [ARMS="base r16x r16y r16xy"] [ROT_DPS=36] scripts/run_grip_rot.sh
R=${R:-$(cd "$(dirname "$0")/.." && pwd)}; G=$R/grasps/gmix; L=${L:-$R/../logs}
HANDS=${HANDS:-"shadow allegro leap dex3 mano"}; ARMS=${ARMS:-"base r16x r16y r16xy"}; ROT_DPS=${ROT_DPS:-36}
S0=$G/sqb_mix_gmix; S=$G/sqb_mix_grot; O0=$R/res_sqb_mix_gmix; O=$R/res_sqb_mix_grot; mkdir -p $S $O
for h in $HANDS; do for a in $ARMS; do A=${a}_$h
  for f in $S0/${A}_test.npz $S0/${A}_bal.npz; do [ -f $S/$(basename $f) ] || cp $f $S/; done
  for c in cap15 cap100; do [ -f $O/${c}_$A.npz ] || cp $O0/${c}_$A.npz $O/; done; done; done
GDIR=$G AXIS=mix AXIS_KEY=tq_dir ARMS="$ARMS" HANDS="$HANDS" TAU_MAX=10 T_RAMP=20 TAG=_grot SKIP_PUSH=1 L=$L TQ_EXTRA="--rotate_dps $ROT_DPS" \
  OBJ_ARGS="--object usd:$R/assets/usd/grip_r20_h120/grip_r20_h120.usd --object_friction 1.3 1.1" CAP_CENTER="0 0 0" bash $R/scripts/run_sqb_axis.sh
echo "$(date '+%m-%d %H:%M') grip rot done ($HANDS)" >> $L/run_sqb_mix_grot.out
