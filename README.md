# Torque-Aware Grasp Refinement: Grasps that Resist Tool Torque

**Sheng-You Chien, I-Hsuan Chu, Chia-Heng Hsu, Kuan-Ting Wu**  
National Taiwan University · Group 19 · **115-1 Robot Perception and Learning (Final Project)**

Motorized handheld tools (e.g., power drills, stick blenders) exert reaction torque on the grasping hand once activated. Existing static grasp generators do not account for this self-induced disturbance. We formulate a hand-agnostic **mechanical torque-capacity linear program (LP)**, optimize grasps with its **envelope-theorem dual gradient + prospective link recruitment (`rec`)**, and evaluate across **five dexterous/human hands** (Shadow, Allegro, LEAP, Dex3-1, MANO) under **Protocol B** (consistent LP-computed squeeze pose for both torque ramps and 6-direction grip-stability pushes).

![DGA baseline contact sheet](results/videos/contact_sheet.png)

## Key Results (Protocol B)

Both torque tolerance **Q** (±τ ramp) and grip stability **S_min** (6-direction pushes up to 100 N) use each grasp's own LP-computed squeeze pose (`q_tgt = q + τ_J / (0.05 K)`). We report both raw Q and **equal-stability ΔQ** (OLS controlling `S_min + S_min²` and fair 1-to-1 matched pairs `|ΔS_min| ≤ 1 N`).

### Drill, Chuck Axis (`±x`, Optimized — A8.48)

| Hand | Mean Q (base → rec) ↑ | Med. S_min (base → rec) ↑ | Equal-Stab ΔQ, Reg (t) ↑ | Paired Ratio ↑ | Significant? |
|---|---:|---:|---:|---:|:---:|
| Shadow (5F) | 2.10 → **3.77** | 16.0 → **46.4 N** | +0.44 (3.1) | 1.08× | Yes |
| Allegro (4F) | 1.45 → 1.88 | 13.1 → 17.8 N | +0.11 (1.3) | 1.05× | No |
| LEAP (4F) | 0.87 → 1.51 | 7.8 → 10.4 N | +0.36 (5.3) | 1.39× | Yes |
| Dex3-1 (3F) | 0.47 → 1.09 | 9.7 → 18.1 N | +0.38 (11.3) | **1.70×** | Yes |
| MANO (Human) | 1.83 → **4.12** | 35.7 → **72.9 N** | **+1.47** (14.8) | 1.50× | Yes |
| **Pooled (5 hands)** | — | — | **+0.52 (t = 13.7)** | — | **4 / 5** |

*For reference, the earlier capacity objective (`cap`, tighter pose limits, no recruitment) only worked on MANO (+0.70, t = 8.1) on the x-axis and 0/5 hands on the y-axis (+0.02, t = 1.1).*

### Drill, Unseen Handle Axis (`±y`, Not Optimized — A8.50)

| Hand | Mean Q (base → rec) ↑ | Med. S_min (base → rec) ↑ | Equal-Stab ΔQ, Reg (t) ↑ | Paired Ratio ↑ | Significant? |
|---|---:|---:|---:|---:|:---:|
| Shadow (5F) | 0.95 → 2.37 | 14.3 → **46.7 N** | **+0.63** (6.0) | 1.61× | Yes |
| Allegro (4F) | 0.87 → 1.18 | 13.1 → 16.9 N | +0.07 (1.1) | 1.03× | No |
| LEAP (4F) | 0.55 → 0.90 | 7.8 → 10.3 N | +0.14 (3.7) | 1.21× | Yes |
| Dex3-1 (3F) | 0.32 → 0.59 | 9.7 → 18.1 N | +0.13 (7.7) | 1.36× | Yes |
| MANO (Human) | 1.01 → **2.63** | 33.6 → **71.9 N** | +0.25 (2.6) | **1.67×** | Yes |
| **Pooled (5 hands)** | — | — | **+0.20 (t = 7.0)** | — | **4 / 5** |

### Additional Experiments

- **1600 refinement steps (`r16x`, Exp AB / A8.58):** Equal-stability pooled **+0.63 N·m (t = 16.5)**, 4/5 hands significant (Allegro turns significant: +0.24, t = 2.7; Shadow drops slightly: +0.26, t = 1.9).
- **Abstract ribbed grip, mixed `x–y` plane (A8.57):** `r16x`, `r16y`, and 4-axis min `r16xy` all outperform `base` across fixed directions at equal stability (4/5 hands, t = 3.6–5.2).
- **Rotating torque direction, 36°/s (A8.60):** `r16xy` achieves pooled paired **+0.33 N·m (t = 24.4)** and equal-stability **+0.13 N·m (t = 4.8)**.
- **Stick blender (A8.52) & unscreened drill control (A8.53):** On the round friction stick blender, `r16y` improves paired ΔQ **+0.32 N·m (t = 51.9)** largely via hold rate (Dex3-1 `S_min = 0` drops 90% → 4%). On the unscreened drill, equal-stability matches the screened drill (**+0.19 N·m, t = 6.3**).

### Regression Curves (`Q` vs. `S_min`, Protocol B, Drill `x`-axis)

| Shadow (5F) | Dex3-1 (3F) | MANO (Human) |
|:---:|:---:|:---:|
| ![Shadow](report_figs/a8_48/q_vs_s_x_shadow.png) | ![Dex3-1](report_figs/a8_48/q_vs_s_x_dex3.png) | ![MANO](report_figs/a8_48/q_vs_s_x_mano.png) |

Additional plots for LEAP and Allegro are available in `report_figs/a8_48/`.

## Repository Structure

```text
├── assets/          # Hand geometry (.npz), abstract ribbed cylinder, stick blender mesh
├── configs/         # Tool configuration YAML files
├── dga/             # DexGrasp-Anything baseline sampling wrapper
├── patches/         # Patches for third-party Dexonomy integration
├── report_figs/     # Protocol B Q-vs-S_min regression curves (A8.48)
├── results/         # Baseline contact sheet
├── rl/              # IsaacLab drill/tool environment & RL scripts
├── scripts/         # Reproducible experiment launchers (env-var configured)
├── setup/           # Asset download & conda environment setup scripts
├── sim/             # Asset conversion (SDF/USD) & simulation runners
└── tools/           # Core LP (torque_capacity_hf.py), optimization (refine_official.py),
                     # analysis (sqb_analysis.py, mix_analysis.py), and plotting tools
```

## Method Overview

1. **Torque-Capacity LP (`tools/torque_capacity_hf.py`):** One deepest contact point per hand link within 1.5 mm (`μ = 1.0`, 8-sided friction pyramid). Solves two LPs (`+t̂` and `−t̂`) maximizing `τ` subject to static force/torque equilibrium against tool weight and per-joint motor torque limits `|Jᵀ f|_j ≤ τ_max_j`; takes `τ* = min(τ⁺, τ⁻)`.
2. **Optimization (`tools/refine_official.py`):** Minimizes penetration, touch, pose regularizer (`pose_reg_scale = 3`, `cap_dq = 0.3 rad`), envelope-theorem dual surrogate of `−τ*`, and prospective link recruitment (`cap_reach = 10 mm`, `w_recruit = 3`) over 800 Adam steps with tendon projection.
3. **Evaluation (`scripts/run_sqb.sh`, `tools/torque_test.py`):** Computes each grasp's LP squeeze pose (`--squeeze_out`), then runs `±τ` torque ramps and 6-direction pushes (`100 N`) in IsaacLab.

## Quick Start

Two conda environments are used:
- **IsaacLab env** (`rpl_isaaclab`): IsaacLab **1.4.1** + Isaac Sim **4.2**
- **`dga` env**: Python 3.10, PyTorch 2.4.1+cu121, SciPy (HiGHS LP), `pointops` / `CSDF` / `pytorch3d`

```bash
# 1. Download YCB drill mesh & third-party assets
bash setup/download_assets.sh

# 2. Compute torque capacity & LP squeeze targets (dga env)
conda activate dga
python tools/torque_capacity_hf.py grasps/z/rec_shadow_test.npz res_sqb/cap_rec_shadow.npz \
    --squeeze_out grasps/z/sqb/rec_shadow

# 3. Run Protocol B (torque test ±x + 6-direction push stability)
# Configure WORKSPACE_DIR / CONDA_SH env vars if your layout differs from defaults
bash scripts/run_sqb.sh

# 4. Analyze & plot Q vs. S_min
python tools/sqb_analysis.py x
python tools/plot_q_vs_s.py x
python tools/plot_q_vs_s_reg.py x   # equal-S_min regression lines
```

## Notes on Environment Variables

Shell scripts under `scripts/` accept environment variables such as `WORKSPACE_DIR`, `REPO_DIR`, and `CONDA_SH` so no user-specific absolute paths are hardcoded.
