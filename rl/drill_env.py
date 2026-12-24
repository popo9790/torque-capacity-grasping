"""DirectRLEnv: keep holding a drill under unknown, time-varying reaction torque about its chuck axis.

Every episode replays the sim/drill_test.py pipeline for one DGA handle-baseline grasp, so a zero action is exactly the
static baseline B2:
    [0, 0.3 s) settle at the DGA joint angles  -> [0.3, 1.0 s) ramp to the close target q_close (both with gravity
    compensation) -> gravity on, policy in control -> motor on at t_on -> random gear changes.
Action (29), applied only after the close phase:
    24 joint-target residuals:  target = q_close + 0.3 rad * a          (same implicit PD as drill_test.py)
     5 per-finger grip levels:  finger torque limit = effort * clip(1 + a, grip_min, 1)   (same mechanism as the
                                slip-reactive baseline)
    a = 0  ->  target q_close at full effort  ==  static baseline.
Observation (policy, 113): joint pos (unscaled), joint vel, q - q_close, last action, drill displacement & rotation
    (axis-angle, drill body frame) from its pose at the end of the close phase, drill lin / ang velocity.
    variant "oracle" appends the current motor torque (1).
Critic state: policy obs + [torque, friction, mass] (asymmetric actor-critic for every variant).
"""
from __future__ import annotations

import math
import numpy as np
import torch

import omni.isaac.lab.sim as sim_utils
from omni.isaac.lab.actuators import ImplicitActuatorCfg
from omni.isaac.lab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from omni.isaac.lab.envs import DirectRLEnv, DirectRLEnvCfg
from omni.isaac.lab.scene import InteractiveSceneCfg
from omni.isaac.lab.sim import PhysxCfg, SimulationCfg
from omni.isaac.lab.utils import configclass
from omni.isaac.lab.utils import math as M

from common import (CHUCK_POINT, REPO, USD, DRILL_Z, DRILL_MASS, STIFFNESS, DAMPING, SHADOW_EFFORT, FLEX, R_WD, make_profiles, make_pair_profiles,
                    official_hand_cfg, OFFICIAL_FLEX, allegro_hand_cfg, ALLEGRO_FLEX, leap_hand_cfg, LEAP_FLEX,
                    OFFICIAL_FLEX_V1, ALLEGRO_FLEX_V1, LEAP_FLEX_V1, dex3_hand_cfg, DEX3_FLEX, mano_hand_cfg, MANO_FLEX)


@configclass
class DrillEnvCfg(DirectRLEnvCfg):
    decimation = 4
    episode_length_s = 6.0
    action_space = 29
    observation_space = 113
    state_space = 116
    variant: str = "mlp"  # mlp | lstm | oracle (adds the torque) | rma_teacher (adds torque, friction, mass)
    hand: str = "dga"     # dga: DGA sr_grasp_description hand | official: IsaacLab official Shadow Hand | allegro: IsaacLab Allegro
    # full: policy sees the drill pose/velocity (113-d). proprio: hand sensing only -- joint pos/vel, offset from the
    # closed posture, previous action, measured joint torque (PhysX projected joint forces, ~ tendon force sensing);
    # no drill state (125-d). Reward, success and the critic still use the drill state (training / evaluation only).
    obs_mode: str = "full"
    oracle_tau: str = "true"  # diagnostic: "zero" feeds the oracle a torque of 0 (tests whether it uses the input)
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 240, render_interval=4, gravity=(0.0, 0.0, -9.81),
        physx=PhysxCfg(solver_type=1, bounce_threshold_velocity=0.2,
                       gpu_max_rigid_contact_count=2**23, gpu_max_rigid_patch_count=2**21,
                       gpu_collision_stack_size=2**30))  # 2**26 overflowed at 1024 envs; 2**28 still overflowed with ~950 envs on the SDF grip (2026-12-09)
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=1024, env_spacing=1.0, replicate_physics=True)
    robot_cfg: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Hand",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{USD}/shadowhand/shadowhand.usd",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, max_depenetration_velocity=1.0),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False, solver_position_iteration_count=16, solver_velocity_iteration_count=4)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.3)),
        actuators={
            "wrist": ImplicitActuatorCfg(joint_names_expr=["WRJ.*"], stiffness=STIFFNESS * 5, damping=DAMPING * 5,
                                         effort_limit={k: v for k, v in SHADOW_EFFORT.items() if k.startswith("WR")}),
            "fingers": ImplicitActuatorCfg(joint_names_expr=["(FF|MF|RF|LF|TH)J.*"], stiffness=STIFFNESS, damping=DAMPING,
                                           effort_limit={k: v for k, v in SHADOW_EFFORT.items() if not k.startswith("WR")}),
        })
    drill_cfg: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Drill",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{USD}/drill_sdf/drill.usd",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1.0, solver_position_iteration_count=16,
                                                         solver_velocity_iteration_count=4),
            mass_props=sim_utils.MassPropertiesCfg(mass=DRILL_MASS)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, DRILL_Z)))
    grasps: str = f"{REPO}/grasps/dga_handle_baseline.npz"
    close_delta: float = 0.3
    grasps_target: str = ""   # optional grasp file (same grasps, same joint order) whose qpos is the close target
                              # (e.g. balanced squeeze, tools/balance_grasps.py); replaces close_delta
    object: str = "drill"     # drill | cylinder:<radius>:<height> (plain handle, axis = body y, upright like the handle)
                              # | usd:<path> (any object USD in its mesh frame, e.g. sim/convert_mesh_sdf.py output)
    gravity_ramp_s: float = 0.0  # > 0: object weightless and free while the hand closes (it can settle into the grasp),
                                 # then its weight is faded in over this time (instead of holding it fixed and dropping it)
    eval_force_dir: tuple = ()   # eval: instead of the motor torque, push the object with a world-frame force along this
                                 # direction whose magnitude follows the same ramp (static-stability test, no torque)
    object_friction: tuple = ()  # (static, dynamic) friction of the object only (e.g. rubber grip); () = same as the hand
    hand_friction: tuple = ()    # (static, dynamic) friction of the hand only; () = the randomized/eval value. PhysX averages the two
                                 # materials (combine mode "average"), so a frictionless contact needs both hand and object at 0
    drill_mass: float = 0.0   # > 0: override the drill mass [kg] (inertia scaled with it); 0 = real 0.895 kg
    effort_override: float = 0.0       # allegro / leap: all finger joints' torque limit [N m] (0 = the hand's default)
    thumb_effort_override: float = 0.0 # allegro / leap: thumb joints' torque limit [N m] (0 = as the other joints)
    nonflex_stiffness: float = 0.0     # leap diagnosis: stiffness of the joints outside the squeeze (0 = as the others)
    solver_iters: int = 0              # diagnosis: hand + object solver position iterations (0 = the cfg's 16)
    inertia_scale: float = 0.0         # diagnosis: multiply the hand's link inertias (all bodies but the root) at runtime (0 = off)
    squeeze_dirs: str = "v2"  # closing directions of the squeeze: v2 (checked per joint, 2026-12-10) | v1 (earlier experiments)
    k_scale: float = 1.0      # finger stiffness x k_scale, damping x sqrt(k_scale) (compliant fingers; wrist unchanged)
    pos_scale: float = 0.3
    grip_min: float = 0.1
    # timeline / torque schedule (training)
    t_settle: float = 0.3
    t_close: float = 0.7
    t_on_range: tuple = (1.5, 2.5)
    # when the policy takes over: "close" = right after the close phase (gravity release; earlier runs),
    # "motor" = at motor onset. Before that every method holds the static closed posture (= B2), so all methods
    # face the same weight-holding phase and only the response to the reaction torque differs.
    policy_start: str = "close"
    # "stable": takeover flag, independent of the motor. After gravity release the static grip holds until the drill
    # has moved less than stable_dp [m] and stable_dr [deg] over the last stable_hold_s (pose change over a window, not
    # the instantaneous velocity, which jitters with the contacts), at least stable_min_s after release;
    # the flag then latches and the policy is in control. Fallback: takeover at motor onset if it never fires
    # (such trials are excluded from evaluation as not satisfying the precondition).
    stable_min_s: float = 0.2
    stable_hold_s: float = 0.1
    stable_dp: float = 0.001
    stable_dr: float = 0.5
    seg_range: tuple = (0.6, 1.5)
    torque_range: tuple = (0.0, 0.4)
    train_n_switch: int = -1   # gear changes per training episode after the first level; -1 = unlimited (every seg_range)
    filter_env_collisions: bool = False  # disable collisions between environments (new experiments)
    ramp_s: float = 0.05
    friction_range: tuple = (0.8, 1.2)
    # evaluation protocol (matches drill_test.py --schedule steps): env i -> grasp i // n_profiles, profile i % n_profiles
    eval_mode: bool = False
    eval_levels: tuple = (0.05, 0.1, 0.2, 0.3)
    eval_profiles: int = 4
    eval_t_on: float = 2.0
    eval_t_motor: float = 4.0
    eval_seed: int = 0
    eval_pairs: bool = False     # single gear change: one profile per ordered level pair, switch at eval_switch_s
    eval_switch_s: float = 2.0
    eval_ramp_max: float = 0.0
    gcomp_after_takeover: bool = False
    weightless: bool = False  # test: the drill's weight stays compensated for the whole episode (torque only)
    pregrasp_open: float = 0.0  # start with the flexion joints opened by this much [rad] (pregrasp), then close to the
                                # DGA pose + close_delta, so the fingers approach the drill from outside
    hold_drill_until_release: bool = False  # the drill is held at its initial pose (as if resting on a support)
                                            # while the hand settles and closes; released at the end of the close phase
    torque_bench: bool = False  # torque bench: the drill sits on a revolute joint about its chuck axis (PhysX joint to
                                # the world), so it can only rotate about that axis; use with weightless + hold
                                # and scene.replicate_physics = False (the world anchors differ per env)
    torque_sign: float = 1.0  # direction of the motor reaction torque about the chuck axis (+1: +x, -1: reversed)
    torque_axis: int = 0      # object-frame axis of the reaction torque: 0 = x (chuck axis, default, all experiments to 2026-12-19),
                              # 1 = y (along the handle: twisting about the handle), 2 = z (nodding forward / back)
    reref_at_motor: bool = False  # test: re-reference the pose error to the drill pose at motor onset (pure torque)
    contact_report: bool = False  # enable PhysX contact reporting on the hand bodies (tools/probe_contacts.py)
    motor_flag_obs: bool = False  # policy also observes whether the motor is on (0/1), not its torque: the robot
                                  # presses the trigger itself, so it knows when the motor starts  # diagnostic: weightless drill from takeover until motor onset   # > 0: capacity test, torque rises linearly 0 -> eval_ramp_max over the motor run
    terminate_on_fail: bool = True
    record_envs: tuple = ()  # env ids to film (needs --enable_cameras); cameras are created in _setup_scene
    cam_res: tuple = (1280, 960)
    object_color: tuple = ()  # render only: (r, g, b) preview-surface colour bound to a usd: object (stills; untextured meshes)
    cam_offset: tuple = (0.34, 0.32, 0.22)  # camera position relative to the drill origin (palm side) [m]
    # reward
    # v2 (default): terminate at the evaluation thresholds (2 cm / 10 deg at any step) and penalize the pose error
    #     quadratically relative to them, so the policy is trained for "held well the whole time".
    # v1: the first version (terminate at 5 cm / 30 deg, linear penalties); kept to reproduce earlier results.
    reward_version: str = "v2"
    fail_pos: float = 0.02
    fail_rot_deg: float = 10.0
    w_rot_q: float = 0.5   # v2: w * (rot / fail_rot)^2
    w_pos_q: float = 0.5   # v2: w * (pos / fail_pos)^2
    w_rot: float = 1.0
    w_pos: float = 10.0
    w_angvel: float = 0.05
    w_effort: float = 0.05
    w_action_rate: float = 0.01
    alive: float = 0.5
    fail_penalty: float = 10.0


class DrillEnv(DirectRLEnv):
    cfg: DrillEnvCfg

    def __init__(self, cfg: DrillEnvCfg, render_mode=None, **kwargs):
        n_base = (125 if cfg.obs_mode == "proprio" else 113) + int(cfg.motor_flag_obs)
        cfg.observation_space = n_base + {"oracle": 1, "rma_teacher": 3}.get(cfg.variant, 0)
        super().__init__(cfg, render_mode, **kwargs)
        self.num_states = cfg.state_space  # RslRlVecEnvWrapper looks for this to enable the asymmetric critic
        dev, N = self.device, self.num_envs
        names = self.hand.joint_names
        self.J = len(names)
        g = np.load(cfg.grasps, allow_pickle=True)
        dga = [str(n) for n in g["joint_names"]]; perm = [dga.index(n) for n in names]
        self.G = len(g["qpos"])
        lim = self.hand.root_physx_view.get_dof_limits().to(dev)[0]  # [J,2]
        self.q_lo, self.q_hi = lim[:, 0], lim[:, 1]
        v1 = cfg.squeeze_dirs == "v1"
        if cfg.hand == "official":  # signed: the official thumb THJ1/THJ0 (and, v2, THJ3) close in the negative direction
            flex = torch.tensor([(OFFICIAL_FLEX_V1 if v1 else OFFICIAL_FLEX).get(n, 0.0) for n in names], device=dev, dtype=torch.float32)
        elif cfg.hand in ("allegro", "leap", "dex3", "mano"):
            FX = {("allegro", True): ALLEGRO_FLEX_V1, ("allegro", False): ALLEGRO_FLEX, ("leap", True): LEAP_FLEX_V1, ("leap", False): LEAP_FLEX,
                  ("dex3", True): DEX3_FLEX, ("dex3", False): DEX3_FLEX,
                  ("mano", True): MANO_FLEX, ("mano", False): MANO_FLEX}[(cfg.hand, v1)]
            flex = torch.tensor([FX.get(n, 0.0) for n in names], device=dev, dtype=torch.float32)
        else:
            flex = torch.tensor([n in FLEX for n in names], device=dev, dtype=torch.float32)
        self.flex = flex  # closing direction per joint (used by the scripted squeeze baseline)
        q0 = torch.tensor(g["qpos"][:, perm], device=dev, dtype=torch.float32)
        self.g_qclose = torch.clamp(q0 + cfg.close_delta * flex, self.q_lo, self.q_hi)             # [G,J]
        if cfg.grasps_target:
            gt = np.load(cfg.grasps_target, allow_pickle=True)
            assert [str(n) for n in gt["joint_names"]] == dga and len(gt["qpos"]) == self.G, "target file must match the grasps"
            self.g_qclose = torch.clamp(torch.tensor(gt["qpos"][:, perm], device=dev, dtype=torch.float32), self.q_lo, self.q_hi)
        self.g_qpos = q0                                                                           # [G,J]
        R_wd = torch.tensor(R_WD, device=dev, dtype=torch.float32)
        self.R_wd = R_wd
        self.q_wd = M.quat_from_matrix(R_wd).unsqueeze(0)
        hp = torch.tensor(g["hand_pos"], device=dev, dtype=torch.float32)
        hr = torch.tensor(g["hand_rot"], device=dev, dtype=torch.float32)
        self.g_hand_p = (R_wd @ hp.T).T                       # offset from drill origin, world axes
        self.g_hand_q = M.quat_from_matrix(R_wd.unsqueeze(0) @ hr)
        self.effort = self.hand.root_physx_view.get_dof_max_forces().to(dev)[0].clone()  # [J]
        ks, kd = cfg.k_scale, math.sqrt(cfg.k_scale)
        self.Kp = torch.where(torch.tensor(["WR" in n for n in names], device=dev),
                              torch.tensor(STIFFNESS * 5, device=dev), torch.tensor(STIFFNESS * ks, device=dev))
        self.Kd = torch.where(torch.tensor(["WR" in n for n in names], device=dev),
                              torch.tensor(DAMPING * 5, device=dev), torch.tensor(DAMPING * kd, device=dev))
        # actuated finger joints (the official hand's distal J0 joints are passive, tendon-driven: effort limit 0)
        self.fing = torch.tensor(["WR" not in n for n in names], device=dev) & (self.effort > 0)
        self.effort_norm = self.effort.clamp(min=0.5)  # scale for measured joint torques (passive joints have limit 0)
        # joint -> finger group (FF, MF, RF, LF, TH) for the grip actions; wrist joints are not scaled
        fg = torch.zeros(self.J, 5, device=dev)
        for j, n in enumerate(names):
            for k, pre in enumerate(["FF", "MF", "RF", "LF", "TH"]):
                if n.replace("robot0_", "").startswith(pre):
                    fg[j, k] = 1.0
        self.finger_group = fg
        self.n_settle = int(round(cfg.t_settle / cfg.sim.dt)); self.n_close = int(round(cfg.t_close / cfg.sim.dt))
        # per-env buffers
        z = lambda *s: torch.zeros(*s, device=dev)
        self.gidx = torch.zeros(N, dtype=torch.long, device=dev)
        self.q_close = z(N, self.J); self.q_start = z(N, self.J); self.q_target = z(N, self.J)
        self.actions = z(N, 29); self.prev_actions = z(N, 29)
        self.lim_now = self.effort.unsqueeze(0).repeat(N, 1)
        self.ref_pos = z(N, 3); self.ref_quat = z(N, 4); self.ref_quat[:, 0] = 1
        self.tau_now = z(N); self.tau_tgt = z(N); self.next_switch = z(N); self.t_on = z(N)
        self.n_events = torch.zeros(N, dtype=torch.long, device=dev)  # torque level draws since motor onset
        self.friction = torch.ones(N, device=dev)
        self.mass = self.drill.root_physx_view.get_masses().to(dev).sum(-1)
        self.tau_applied = z(N, self.J)
        self.ref_set = torch.zeros(N, dtype=torch.bool, device=dev)
        self.taken = torch.zeros(N, dtype=torch.bool, device=dev); self.calm_t = z(N)
        self.reref_done = torch.zeros(N, dtype=torch.bool, device=dev)
        self.take_step = torch.full((N,), -1, dtype=torch.long, device=dev)
        self.pose_hist = None  # drill pose over the last stable_hold_s (control steps), for the takeover flag
        if cfg.eval_mode:
            n_motor = int(round(cfg.eval_t_motor / cfg.sim.dt))
            if cfg.eval_ramp_max > 0:
                lin = (np.arange(1, n_motor + 1) / n_motor * cfg.eval_ramp_max).astype(np.float32)
                seq = np.repeat(lin[None], cfg.eval_profiles, 0); self.eval_switch = [[] for _ in range(cfg.eval_profiles)]
            elif cfg.eval_pairs:
                seq, self.eval_pair_levels, sw = make_pair_profiles(list(cfg.eval_levels), n_motor, cfg.eval_switch_s)
                self.eval_switch = [[sw] for _ in range(len(seq))]
                assert cfg.eval_profiles == len(seq), "eval_profiles must equal the number of level pairs"
            else:
                seq, self.eval_switch = make_profiles(list(cfg.eval_levels), cfg.eval_profiles, n_motor, seed=cfg.eval_seed)
            self.eval_seq = torch.tensor(seq, device=dev)  # [P, n_motor] per physics step
        # friction randomization (per env, fixed)
        lo, hi = cfg.friction_range if not cfg.eval_mode else (1.0, 1.0)
        self.friction = lo + (hi - lo) * torch.rand(N, device=dev)
        if cfg.inertia_scale:
            I = self.hand.root_physx_view.get_inertias().clone(); I[:, 1:] *= cfg.inertia_scale
            self.hand.root_physx_view.set_inertias(I, torch.arange(N, dtype=torch.int32))
        for asset in (self.hand, self.drill):
            mat = asset.root_physx_view.get_material_properties()
            f = self.friction.cpu().view(-1, 1).expand(-1, mat.shape[1])
            mat[..., 0] = f; mat[..., 1] = f; mat[..., 2] = 0.0
            if asset is self.drill and cfg.object_friction:
                mat[..., 0], mat[..., 1] = float(cfg.object_friction[0]), float(cfg.object_friction[1])
            if asset is self.hand and cfg.hand_friction:
                mat[..., 0], mat[..., 1] = float(cfg.hand_friction[0]), float(cfg.hand_friction[1])
            asset.root_physx_view.set_material_properties(mat, torch.arange(N, dtype=torch.int32))
        self.phys_step = torch.zeros(N, dtype=torch.long, device=dev)  # physics steps since reset
        # finished-episode statistics (read by rl/train.py for the convergence check)
        self.ep_ret = torch.zeros(N, device=dev); self.ep_len = torch.zeros(N, dtype=torch.long, device=dev)
        self.last_fail = torch.zeros(N, dtype=torch.bool, device=dev)
        self.done_returns, self.done_fails = [], []

    # ------------------------------------------------------------------ scene
    def _setup_scene(self):
        if self.cfg.hand == "official":
            self.cfg.robot_cfg = official_hand_cfg("/World/envs/env_.*/Hand", stiffness=STIFFNESS * self.cfg.k_scale,
                                                   damping=DAMPING * math.sqrt(self.cfg.k_scale))
            self.cfg.robot_cfg.actuators["wrist"].stiffness = STIFFNESS * 5   # k_scale: fingers only, wrist stays stiff
            self.cfg.robot_cfg.actuators["wrist"].damping = DAMPING * 5
        elif self.cfg.hand in ("allegro", "leap", "dex3", "mano"):
            mk = {"allegro": allegro_hand_cfg, "leap": leap_hand_cfg, "dex3": dex3_hand_cfg, "mano": mano_hand_cfg}[self.cfg.hand]
            self.cfg.robot_cfg = mk("/World/envs/env_.*/Hand", stiffness=STIFFNESS * self.cfg.k_scale, damping=DAMPING * math.sqrt(self.cfg.k_scale),
                                    effort=self.cfg.effort_override or None, thumb_effort=self.cfg.thumb_effort_override or None,
                                    **({"nonflex_stiffness": self.cfg.nonflex_stiffness} if self.cfg.nonflex_stiffness else {}))
        if self.cfg.contact_report:
            self.cfg.robot_cfg.spawn.activate_contact_sensors = True
        if self.cfg.solver_iters:
            self.cfg.robot_cfg.spawn.articulation_props.solver_position_iteration_count = self.cfg.solver_iters
            self.cfg.drill_cfg.spawn.rigid_props.solver_position_iteration_count = self.cfg.solver_iters
        self.hand = Articulation(self.cfg.robot_cfg)
        if self.cfg.torque_bench:  # spawn the drill upright, at the pose the bench joint is built for
            q = M.quat_from_matrix(torch.tensor(R_WD, dtype=torch.float32)[None])[0].tolist()
            self.cfg.drill_cfg.init_state.rot = tuple(q)
        if self.cfg.object.startswith("cylinder"):
            _, r, h = self.cfg.object.split(":")
            sp = self.cfg.drill_cfg.spawn
            self.cfg.drill_cfg.spawn = sim_utils.CylinderCfg(radius=float(r), height=float(h), axis="Y", rigid_props=sp.rigid_props,
                                                             mass_props=sp.mass_props, collision_props=sim_utils.CollisionPropertiesCfg())
        if self.cfg.object.startswith("usd:"):
            sp = self.cfg.drill_cfg.spawn
            self.cfg.drill_cfg.spawn = sim_utils.UsdFileCfg(usd_path=self.cfg.object[4:], rigid_props=sp.rigid_props, mass_props=sp.mass_props)
            if self.cfg.object_color:
                self.cfg.drill_cfg.spawn.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(self.cfg.object_color), roughness=0.45)
        if self.cfg.drill_mass > 0:
            self.cfg.drill_cfg.spawn.mass_props = sim_utils.MassPropertiesCfg(mass=self.cfg.drill_mass)
        self.drill = RigidObject(self.cfg.drill_cfg)
        self.scene.clone_environments(copy_from_source=False)
        if self.cfg.filter_env_collisions:
            self.scene.filter_collisions(global_prim_paths=[])
        self.scene.articulations["robot"] = self.hand
        self.scene.rigid_objects["drill"] = self.drill
        if self.cfg.torque_bench:
            self._add_bench_joints()
        self.cams = {}
        if self.cfg.record_envs:
            from omni.isaac.lab.sensors import Camera, CameraCfg
            for e in self.cfg.record_envs:
                w, h = self.cfg.cam_res
                self.cams[e] = Camera(CameraCfg(prim_path=f"/World/Cams/cam_{e}", update_period=0, height=h, width=w,
                                                data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(
                                                    focal_length=24.0, clipping_range=(0.01, 10.0))))
        if self.cfg.record_envs:  # render-only lighting: grey-blue backdrop + a key light so the grey hand reads
            dome = sim_utils.DomeLightCfg(intensity=700.0, color=(0.42, 0.46, 0.52))
            dome.func("/World/Light", dome)
            key = sim_utils.DistantLightCfg(intensity=2200.0, angle=2.0)
            key.func("/World/KeyLight", key, orientation=(0.85, 0.25, -0.35, 0.3))
        else:
            sim_utils.DomeLightCfg(intensity=2500.0).func("/World/Light", sim_utils.DomeLightCfg(intensity=2500.0))

    def _add_bench_joints(self):
        """Torque bench: a PhysX revolute joint between the world and each drill, about the chuck axis (mesh x) through
        CHUCK_POINT, at the drill's initial pose. The drill can then only rotate about the chuck axis."""
        import omni.usd
        from pxr import Gf, UsdPhysics
        stage = omni.usd.get_context().get_stage()
        q = M.quat_from_matrix(torch.tensor(R_WD, dtype=torch.float32)[None])[0].tolist()   # drill orientation (w,x,y,z)
        qi = Gf.Quatf(q[0], -q[1], -q[2], -q[3])
        a_w = np.array(R_WD) @ np.array(CHUCK_POINT)
        org = self.scene.env_origins.cpu().numpy()
        for e in range(self.num_envs):
            root = stage.GetPrimAtPath(f"/World/envs/env_{e}/Drill")
            body = next((p for p in [root] + list(root.GetAllChildren()) if p.HasAPI(UsdPhysics.RigidBodyAPI)), root)
            j = UsdPhysics.RevoluteJoint.Define(stage, f"/World/envs/env_{e}/BenchJoint")
            j.CreateBody1Rel().SetTargets([body.GetPath()])
            j.CreateAxisAttr("X")
            A = org[e] + np.array([0.0, 0.0, DRILL_Z]) + a_w                # axis point, world frame (body0 = world)
            j.CreateLocalPos0Attr(Gf.Vec3f(*A.tolist())); j.CreateLocalRot0Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            j.CreateLocalPos1Attr(Gf.Vec3f(*CHUCK_POINT)); j.CreateLocalRot1Attr(qi)   # frame1 aligned with world at start

    # ------------------------------------------------------------------ action
    def _closed(self):
        return self.phys_step >= self.n_settle + self.n_close

    def _motor_on(self):
        t = self.phys_step.float() * self.physics_dt
        t_on = torch.full_like(t, self.cfg.eval_t_on) if self.cfg.eval_mode else self.t_on
        return t >= t_on - 1e-6

    def _active(self):
        if self.cfg.policy_start == "close":
            return self._closed()
        if self.cfg.policy_start == "motor":
            return self._closed() & self._motor_on()
        return self.taken | (self._closed() & self._motor_on())

    def _update_takeover(self):
        """policy_start == "stable": latch the takeover flag (called once per control step, before the action)."""
        if self.cfg.policy_start != "stable":
            return
        t_rel = (self.phys_step - self.n_settle - self.n_close).float() * self.physics_dt  # time since gravity release
        k = max(1, int(round(self.cfg.stable_hold_s / self.step_dt)))
        pos, quat = self.drill.data.root_pos_w, self.drill.data.root_quat_w
        if self.pose_hist is None:
            self.pose_hist = [(pos.clone(), quat.clone())] * (k + 1)
        self.pose_hist = self.pose_hist[1:] + [(pos.clone(), quat.clone())]
        p0, q0 = self.pose_hist[0]
        dpos = (pos - p0).norm(dim=-1); drot = torch.rad2deg(M.quat_error_magnitude(quat, q0))
        self.calm_t = torch.where(self._closed(), self.calm_t + self.step_dt, torch.zeros_like(self.calm_t))  # time closed
        calm = (dpos < self.cfg.stable_dp) & (drot < self.cfg.stable_dr) & (self.calm_t >= self.cfg.stable_hold_s - 1e-6)
        fire = (~self.taken) & calm & (t_rel >= self.cfg.stable_min_s - 1e-6)
        self.take_step = torch.where(fire, self.phys_step, self.take_step)
        self.taken |= fire

    def _pre_physics_step(self, actions):
        self.prev_actions = self.actions.clone()
        self._update_takeover()
        act = actions.clamp(-1.0, 1.0)
        self.actions = torch.where(self._active().unsqueeze(1), act, torch.zeros_like(act))
        g = (1.0 + self.actions[:, 24:]).clamp(self.cfg.grip_min, 1.0)          # [N,5]
        scale = (1.0 - self.finger_group.sum(-1)).unsqueeze(0) + g @ self.finger_group.T  # [N,J]: 1 for wrist
        lim = self.effort.unsqueeze(0) * scale
        if not torch.equal(lim, self.lim_now):
            self.lim_now = lim
            self.hand.write_joint_effort_limit_to_sim(lim)
        self._update_torque_schedule()

    def _apply_action(self):
        # tau = clip( clip(V, +-effort) + a * effort ),  V = K (q_close - q) - D qd  (what the static baseline's PD gives).
        # Realised through the implicit PD: target = q + (tau + D qd) / K, so PhysX computes K(target - q) - D qd = tau.
        # With a = 0 and V unsaturated the target is exactly q_close, i.e. identical to sim/drill_test.py.
        i = self.phys_step
        settle = (i < self.n_settle).unsqueeze(1)
        a_close = ((i - self.n_settle + 1).float() / self.n_close).clamp(0, 1).unsqueeze(1)  # as drill_test (i+1)/n
        q_ramp = self.q_start + a_close * (self.q_close - self.q_start)
        q_pol = (self.q_close + self.cfg.pos_scale * self.actions[:, :self.J]).clamp(self.q_lo, self.q_hi)
        self.q_target = torch.where(settle, self.q_start, torch.where(self._active().unsqueeze(1), q_pol, q_ramp))
        self.hand.set_joint_position_target(self.q_target)
        q, qd = self.hand.data.joint_pos, self.hand.data.joint_vel  # torque estimate (implicit PD, clipped)
        t_est = self.Kp * (self.q_target - q) - self.Kd * qd
        self.tau_applied = torch.maximum(torch.minimum(t_est, self.lim_now), -self.lim_now)
        # drill wrench: gravity compensation during settle, motor torque about body x
        t = self.phys_step.float() * self.physics_dt
        gcomp = (~self._closed()).float()
        if self.cfg.gravity_ramp_s > 0:
            t_rel = (self.phys_step - self.n_settle - self.n_close).float() * self.physics_dt
            gcomp = (1.0 - t_rel / self.cfg.gravity_ramp_s).clamp(0.0, 1.0)
        if self.cfg.weightless:
            gcomp = torch.ones_like(gcomp)
        if self.cfg.gcomp_after_takeover:  # fade the compensation in after takeover and out before motor onset (0.2 s each)
            tt = self.phys_step.float() * self.physics_dt
            t_on = torch.full_like(tt, self.cfg.eval_t_on) if self.cfg.eval_mode else self.t_on
            up = ((tt - self.take_step.float() * self.physics_dt) / 0.2).clamp(0, 1)
            down = ((t_on - tt) / 0.2).clamp(0, 1)
            fac = torch.where(self.taken, torch.minimum(up, down), torch.zeros_like(tt))
            gcomp = torch.maximum(gcomp, fac)
        qd = self.drill.data.root_quat_w
        f_w = torch.zeros(self.num_envs, 3, device=self.device); f_w[:, 2] = gcomp * self.mass * 9.81
        f_b = M.quat_rotate_inverse(qd, f_w)
        if self.cfg.eval_mode:
            k = (self.phys_step - int(round(self.cfg.eval_t_on / self.physics_dt))).clamp(0, self.eval_seq.shape[1] - 1)
            on = self.phys_step >= int(round(self.cfg.eval_t_on / self.physics_dt))
            self.tau_now = torch.where(on, self.eval_seq[torch.arange(self.num_envs, device=self.device) % self.cfg.eval_profiles, k],
                                       torch.zeros_like(self.tau_now))
        t_b = torch.zeros(self.num_envs, 3, device=self.device); t_b[:, self.cfg.torque_axis] = self.cfg.torque_sign * self.tau_now
        if getattr(self, "torque_dirs", None) is not None:   # per-env direction (torque_test.py --axis_key)
            t_b = self.cfg.torque_sign * self.tau_now.unsqueeze(1) * self.torque_dirs
        if self.cfg.eval_force_dir:   # static-stability test: ramped push instead of the motor torque
            d = torch.tensor(self.cfg.eval_force_dir, device=self.device, dtype=torch.float32); d = d / d.norm()
            f_b = f_b + M.quat_rotate_inverse(qd, self.tau_now.unsqueeze(1) * d.unsqueeze(0)); t_b = torch.zeros_like(t_b)
        self.drill.set_external_force_and_torque(f_b.unsqueeze(1), t_b.unsqueeze(1))
        if self.cfg.hold_drill_until_release:  # keep the drill fixed until the close phase ends
            hold = ~self._closed()
            if hold.any():
                ids = hold.nonzero().squeeze(-1)
                self.drill.write_root_state_to_sim(self.drill_init_state[ids], ids)
        self.phys_step += 1
        # reference pose = drill pose at the end of the settle phase
        if self.cfg.reref_at_motor:
            jm = self._motor_on() & ~self.reref_done
            if jm.any():
                self.ref_pos[jm] = self.drill.data.root_pos_w[jm]; self.ref_quat[jm] = self.drill.data.root_quat_w[jm]
                self.reref_done |= jm
        just = (~self.ref_set) & self._closed()
        if just.any():
            self.ref_pos[just] = self.drill.data.root_pos_w[just]; self.ref_quat[just] = self.drill.data.root_quat_w[just]
            self.ref_set |= just

    def _update_torque_schedule(self):
        if self.cfg.eval_mode:
            return
        t = self.phys_step.float() * self.physics_dt
        on = t >= self.t_on
        sw = on & (t >= self.next_switch)
        if self.cfg.train_n_switch >= 0:  # first draw = starting level, then at most train_n_switch changes
            sw &= self.n_events <= self.cfg.train_n_switch
        if sw.any():
            lo, hi = self.cfg.torque_range
            self.tau_tgt[sw] = lo + (hi - lo) * torch.rand(int(sw.sum()), device=self.device)
            a, b = self.cfg.seg_range
            self.next_switch[sw] = t[sw] + a + (b - a) * torch.rand(int(sw.sum()), device=self.device)
            self.n_events[sw] += 1
        step = (self.cfg.torque_range[1] / max(self.cfg.ramp_s, 1e-3)) * self.step_dt
        self.tau_now = torch.where(on, self.tau_now + (self.tau_tgt - self.tau_now).clamp(-step, step), torch.zeros_like(self.tau_now))

    # ------------------------------------------------------------------ obs / reward / done
    def _drill_err(self):
        dp = self.drill.data.root_pos_w - self.ref_pos
        dq = M.quat_mul(M.quat_conjugate(self.ref_quat), self.drill.data.root_quat_w)
        aa = M.axis_angle_from_quat(dq)
        return dp, aa

    def _get_observations(self):
        dp, aa = self._drill_err()
        settled = self.ref_set.float().unsqueeze(1)
        q = self.hand.data.joint_pos
        obs = torch.cat([
            2 * (q - self.q_lo) / (self.q_hi - self.q_lo) - 1,
            0.1 * self.hand.data.joint_vel,
            10.0 * (q - self.q_close),
            self.actions,
            10.0 * dp * settled, aa * settled,
            self.drill.data.root_lin_vel_w,
            0.1 * M.quat_rotate_inverse(self.drill.data.root_quat_w, self.drill.data.root_ang_vel_w),
        ], -1)
        priv = torch.stack([self.tau_now, self.friction, self.mass], -1)
        critic = torch.cat([obs, priv], -1)
        if self.cfg.obs_mode == "proprio":  # hand sensing only: drop the drill terms, add measured joint torques
            jt = self.hand.root_physx_view.get_dof_projected_joint_forces().to(self.device) / self.effort_norm
            obs = torch.cat([obs[:, :101], jt.clamp(-5.0, 5.0)], -1)
        if self.cfg.motor_flag_obs:
            obs = torch.cat([obs, self._motor_on().float().unsqueeze(1)], -1)
        if self.cfg.variant == "oracle":
            tau_obs = self.tau_now if self.cfg.oracle_tau == "true" else torch.zeros_like(self.tau_now)
            pol = torch.cat([obs, tau_obs.unsqueeze(1)], -1)
        elif self.cfg.variant == "rma_teacher":  # RMA teacher: privileged extrinsics go through an encoder (rl/rma.py)
            pol = torch.cat([obs, priv], -1)
        else:
            pol = obs
        return {"policy": pol, "critic": critic}

    def _get_rewards(self):
        dp, aa = self._drill_err()
        settled = self.ref_set.float()
        pos_e, rot_e = dp.norm(dim=-1) * settled, aa.norm(dim=-1) * settled
        w = self.drill.data.root_ang_vel_w.norm(dim=-1)
        eff = (self.tau_applied.abs()[:, self.fing] / self.effort[self.fing]).mean(-1)
        rate = (self.actions - self.prev_actions).pow(2).mean(-1)
        fail = self._failed()
        if self.cfg.reward_version == "v1":
            pose_pen = self.cfg.w_rot * rot_e + self.cfg.w_pos * pos_e
        else:
            pose_pen = (self.cfg.w_rot_q * (rot_e / math.radians(self.cfg.fail_rot_deg)) ** 2
                        + self.cfg.w_pos_q * (pos_e / self.cfg.fail_pos) ** 2)
        r = settled * (self.cfg.alive - pose_pen - self.cfg.w_angvel * w
             - self.cfg.w_effort * eff - self.cfg.w_action_rate * rate) - self.cfg.fail_penalty * fail.float()
        self.ep_ret += r; self.ep_len += 1
        self.extras["log"] = {"rot_err_deg": torch.rad2deg(rot_e).mean().item(), "pos_err_cm": 100 * pos_e.mean().item(),
                              "effort": eff.mean().item(), "tau": self.tau_now.mean().item(), "fail": fail.float().mean().item()}
        return r

    def _failed(self):
        dp, aa = self._drill_err()
        return self.ref_set & ((dp.norm(dim=-1) > self.cfg.fail_pos) | (aa.norm(dim=-1) > math.radians(self.cfg.fail_rot_deg)))

    def _get_dones(self):
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        fail = self._failed() if self.cfg.terminate_on_fail else torch.zeros_like(time_out)
        self.last_fail = fail.clone()
        return fail, time_out

    def pop_episode_stats(self):
        """Returns (returns, failed) of the episodes finished since the last call, then clears them."""
        r = torch.cat(self.done_returns) if self.done_returns else torch.zeros(0, device=self.device)
        f = torch.cat(self.done_fails) if self.done_fails else torch.zeros(0, dtype=torch.bool, device=self.device)
        self.done_returns, self.done_fails = [], []
        return r, f

    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = self.hand._ALL_INDICES
        fin = env_ids[self.ep_len[env_ids] > 0]
        if len(fin):
            self.done_returns.append(self.ep_ret[fin].clone()); self.done_fails.append(self.last_fail[fin].clone())
        self.ep_ret[env_ids] = 0; self.ep_len[env_ids] = 0
        super()._reset_idx(env_ids)
        n = len(env_ids); dev = self.device
        if self.cfg.eval_mode:
            gi = (env_ids // self.cfg.eval_profiles) % self.G
        else:
            gi = torch.randint(0, self.G, (n,), device=dev)
        self.gidx[env_ids] = gi
        self.q_close[env_ids] = self.g_qclose[gi]
        org = self.scene.env_origins[env_ids]
        p_d = org + torch.tensor([0, 0, DRILL_Z], device=dev)
        z6 = torch.zeros(n, 6, device=dev)
        st = torch.cat([p_d, self.q_wd.expand(n, -1), z6], -1)
        self.drill.write_root_state_to_sim(st, env_ids)
        if not hasattr(self, "drill_init_state"):
            self.drill_init_state = torch.zeros(self.num_envs, 13, device=dev)
        self.drill_init_state[env_ids] = st
        self.hand.write_root_pose_to_sim(torch.cat([p_d + self.g_hand_p[gi], self.g_hand_q[gi]], -1), env_ids)
        q_start = self.g_qpos[gi]
        if self.cfg.pregrasp_open > 0:
            q_start = torch.clamp(q_start - self.cfg.pregrasp_open * self.flex, self.q_lo, self.q_hi)
        self.hand.write_joint_state_to_sim(q_start, torch.zeros(n, self.J, device=dev), None, env_ids)
        self.hand.set_joint_position_target(q_start, None, env_ids)
        self.q_start[env_ids] = q_start
        self.actions[env_ids] = 0; self.prev_actions[env_ids] = 0
        self.phys_step[env_ids] = 0; self.ref_set[env_ids] = False
        self.taken[env_ids] = False; self.calm_t[env_ids] = 0; self.take_step[env_ids] = -1
        self.reref_done[env_ids] = False
        if not torch.equal(self.lim_now[env_ids], self.effort.unsqueeze(0).expand(n, -1)):
            self.lim_now[env_ids] = self.effort
            self.hand.write_joint_effort_limit_to_sim(self.lim_now[env_ids], None, env_ids)
        self.tau_now[env_ids] = 0; self.tau_tgt[env_ids] = 0
        a, b = self.cfg.t_on_range
        self.t_on[env_ids] = a + (b - a) * torch.rand(n, device=dev)
        self.next_switch[env_ids] = self.t_on[env_ids]
        self.n_events[env_ids] = 0
