#!/bin/bash
# Direction 1 (2026-12-15): mechanical torque capacity (tools/torque_capacity_hf.py) for every converged data set, to test
# whether it predicts Q at equal S_min across hands (before writing it into Dexonomy's optimisation). No simulation.
R=${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}; L=$R/../logs; cd $R; source ~/miniconda3/etc/profile.d/conda.sh; conda activate dga
cap() { [ -f $2 ] || python tools/torque_capacity_hf.py $1 $2 2>&1 | grep -v Warn >> $L/run_capacity.out; }
for h in shadow allegro leap dex3 mano; do for a in base jreg jall; do cap grasps/w/${a}_${h}_test.npz res_w/capHF_${a}_${h}.npz; done; for a in fc hfV; do cap grasps/v/${a}_${h}_test.npz res_v/capHF_${a}_${h}.npz; done; done
for a in fc_s81 fc_s82 tqb_s81 tqb_s82 fcst_s81 fcst_s82 tqbst_s81 tqbst_s82; do cap grasps/dtq/${a}_held.npz res_dtq/capHF_${a}.npz; cap grasps/dtqo/${a}_held.npz res_dtqo/capHF_${a}.npz; done
for a in base_s141 base_s142; do cap grasps/al/${a}_held.npz res_al/capHF_${a}.npz; done
for a in base_s151 base_s152; do cap grasps/lp/${a}_held.npz res_lp/capHF_${a}.npz; done
for a in base_s191 base_s192; do cap grasps/d3/${a}_held.npz res_d3/capHF_${a}.npz; done
for a in base_s201 base_s202; do cap grasps/mn/${a}_offref.npz res_mn/capHF_${a}.npz; done
echo "capacity done" >> $L/run_capacity.out
