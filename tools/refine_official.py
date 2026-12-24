"""Physical refinement of official-hand grasps against the official hand's OWN collision geometry (run in the `dga` env).

The grasps were generated / refined with other hand models (DGA sr_description meshes, MuJoCo menagerie); the
IsaacLab official hand uses capsules and a large flat palm box, so they penetrate it (hundreds of N at release).
Here the hand pose (root translation, rotation) and joints are adjusted with the official FK (rl/official_fk.py,
exact vs the simulator) and collision-surface points:
  e_pen   = sum (1000 * relu(sdf + margin))^2            no point inside, nor closer than margin
  e_touch = sum_bodies_in_reach (1000 * relu(-max_sdf - touch))^2   bodies within --reach at the start end within touch
  e_reg   = |dt / 5 mm|^2 + |dR / 0.05|^2 + |dq / 0.1|^2
(sdf > 0 inside; cached grid as tools/refine_grasps.py). The distal joints are kept in the tendon band
(J0 ~ 1.14 J1, see tendon_project), as the simulated hand enforces it. Keeps per grasp the iterate with the most touching bodies
among those with max penetration <= 0.3 mm (else the least penetrating one).
Optional thumb opposition (--w_opp > 0; computed on THIS hand's geometry, which is where it predicts torque capacity):
  e_opp = (10 * relu(cos(thumb, fingers) - cos(--opp_deg)))^2 + (1000 * relu(-max_sdf_thumb - touch))^2
  with soft contact weights exp(-(relu(-sdf) / 2 mm)^2) and the contact directions projected on the plane normal to the
  handle axis (--opp_axis / --opp_center); best-iterate selection then prefers opposed grasps.

Optional torque-resisting STRUCTURE objective (--w_struct > 0; hand-agnostic: chains = kinematic paths from the palm,
"last link" = kinematic leaf; the opposing chain is the one most opposed to the others at the start). Power-grasp terms:
  e_opp   (10 * relu(cos(opposing chain, other chains) - cos 120 deg))^2        (soft contact weights as above)
  e_root  (1000 * relu(-max_sdf over the opposing chain's non-last links - touch))^2   (oppose with the root half)
  e_wrap  sum over the other chains within --wrap_reach: (1000 * relu(-max_sdf over their non-last links - touch))^2
          (wrap with proximal / middle phalanges, more chains in contact)
  with a looser joint regulariser (|dq / --struct_dq|^2) and best-iterate selection by the number of these satisfied.
Version 2 (--struct_v 2; no forced opposition, from the cross-embodiment result A8.20): power-wrap terms only --
  e_wrap  over ALL chains within --wrap_reach (incl. the thumb): non-last links touch the object
  e_span  (relu(--span_target - axial extent of the soft contacts / mean chain length))^2 x 100: contacts spread along
          the handle axis (lever arm against the tilting moment); best-iterate selection by wrap fraction + span.
  --struct_terms wrap | span keeps only one of the two (Exp U ablation; same looser regulariser either way).
usage: python tools/refine_official.py grasps/c/all_refoff.npz grasps/c/all_offref.npz [--margin 0.0005] [--w_struct 1]
"""
import argparse, os, sys
import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(REPO, "rl"))
from official_fk import OfficialFK
ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("dst")
ap.add_argument("--steps", type=int, default=400); ap.add_argument("--margin", type=float, default=0.0005)
ap.add_argument("--reach", type=float, default=0.005); ap.add_argument("--touch", type=float, default=0.001)
ap.add_argument("--w_touch", type=float, default=0.3); ap.add_argument("--w_reg", type=float, default=1.0)
ap.add_argument("--report_only", action="store_true")
ap.add_argument("--w_opp", type=float, default=0.0, help="thumb-opposition term weight (0 = off)")
ap.add_argument("--opp_deg", type=float, default=None, help="opposition threshold; default 180 - 2 atan(mu) (friction-cone bound)")
ap.add_argument("--mu", type=float, default=0.6, help="friction coefficient behind the opposition threshold (Dexonomy's QP value)")
ap.add_argument("--opp_axis", type=float, nargs=3, default=(0.0, 1.0, 0.0))
ap.add_argument("--opp_center", type=float, nargs=3, default=(0.0, 0.0, 0.0))
ap.add_argument("--hand", default="shadow", choices=["shadow", "allegro", "leap", "dex3", "mano"], help="evaluation hand (IsaacLab asset)")
ap.add_argument("--w_struct", type=float, default=0.0, help="structure objective weight (0 = off)")
ap.add_argument("--wrap_reach", type=float, default=None, help="absolute override [m] of the wrap reach")
ap.add_argument("--wrap_reach_rel", type=float, default=0.18, help="wrap reach as a fraction of the hand's mean chain length "
                "(0.18 x 111 mm = 20 mm on the Shadow Hand, the earlier absolute value)")
ap.add_argument("--struct_dq", type=float, default=0.3)
ap.add_argument("--struct_v", type=int, default=1, choices=[1, 2]); ap.add_argument("--span_target", type=float, default=0.8)
ap.add_argument("--span_sigma0", type=float, default=0.002, help="v2 span term: soft-contact width [m] at the start, annealed "
                "linearly to 2 mm over the first 70 %% of the steps (0.002 = constant, the original); selection always uses 2 mm")
ap.add_argument("--span_sat", default="hard", choices=["hard", "soft"], help="best-iterate selection credit for the span: hard = "
                "1 if span >= target (original), soft = min(span / target, 1) (Exp U: targets above what most grasps reach)")
ap.add_argument("--pose_reg_scale", type=float, default=1.0, help="x the hand-pose regulariser widths (5 mm, 0.05 rad)")
ap.add_argument("--struct_terms", default="both", choices=["both", "wrap", "span", "none"], help="v2 only: which power-wrap terms (Exp U "
                "ablation; none = only the looser joint regulariser and selection of the structure arms)")
ap.add_argument("--select_touch", type=int, default=1, choices=[0, 1], help="best-iterate selection among penetration-free iterates: "
                "1 = touching-body count + 100 x structure credit (original); 0 = structure credit, touch count only as a tie-break")
ap.add_argument("--w_cap", type=float, default=0.0, help="mechanical torque-capacity objective (A8.36-A8.37; LP of "
                "tools/torque_capacity_hf.py, envelope-theorem gradient; 0 = off)")
ap.add_argument("--cap_center", type=float, nargs=3, default=(0.0, 0.0, 0.0), help="moment reference = the tool's centre of mass "
                "in the object frame (grip: origin; drill: PhysX COM (-0.0307, 0.0244, 0.0236))")
ap.add_argument("--cap_axis", type=float, nargs=3, default=(1.0, 0.0, 0.0), help="torque axis of the capacity objective, object frame "
                "(default x = the drill chuck axis, all experiments to 2026-12-19; y = along the handle, A8.50+)")
ap.add_argument("--cap_axes_deg", type=float, nargs="+", default=None, help="several capacity axes in the object x-y plane, angle from x [deg] (e.g. 0 45 90 135; A8.57 r16xy): the objective is the weakest of them (both signs), each divided by its median over this file's starting grasps and multiplied by the mean of those medians (so the units stay ~N m); overrides --cap_axis")
ap.add_argument("--cap_mass", type=float, default=0.0, help="tool mass for the weight in the capacity LP [kg] (0 = the drill, rl/common.py DRILL_MASS)")
ap.add_argument("--cap_every", type=int, default=10); ap.add_argument("--cap_mu", type=float, default=1.0); ap.add_argument("--cap_tol", type=float, default=0.0015)
ap.add_argument("--cap_tip_cap", type=float, default=1.0, help="fingertip limit in the capacity LP: normal force on the last link of "
                "every finger <= this share of the total normal force (1 = off; same as torque_capacity_hf.py --tip_cap)")
ap.add_argument("--cap_tip_mu", type=float, default=None, help="friction coefficient at fingertip contacts in the capacity LP (default --cap_mu)")
ap.add_argument("--cap_soft", type=float, default=0.0, help="weighted (soft) contacts for the capacity GRADIENT: sigma [m]; every link "
                "within --cap_soft_range enters the LP with its normal force <= w * --cap_soft_nmax, w = 1 within 0.5 mm, exp(-((gap-0.5mm)/sigma)^2) "
                "beyond, so the capacity changes smoothly with the gap and the bound's dual pulls useful links closer. The capacity used for "
                "the iterate selection and output stays the hard one (contacts within --cap_tol). 0 = off")
ap.add_argument("--cap_soft_range", type=float, default=0.005); ap.add_argument("--cap_soft_nmax", type=float, default=100.0)
ap.add_argument("--cap_dq", type=float, default=0.1, help="joint regulariser width [rad] with --w_cap (0.1 = the standard refinement)")
ap.add_argument("--cap_reach", type=float, default=0.0, help="prospective contacts: links within this gap [m] enter a second LP (as if "
                "touching) that only decides which links --w_recruit pulls; capacity, gradient and selection stay at --cap_tol (0 = off)")
ap.add_argument("--w_recruit", type=float, default=0.0, help="with --cap_reach: pull the not-yet-touching links that the prospective "
                "LP loads onto the surface, weighted by their share of its force: share * (1000 * relu(gap - touch))^2; the capacity gradient "
                "itself always comes from the real contacts (within --cap_tol)")
args = ap.parse_args()
if args.opp_deg is None:
    args.opp_deg = float(180.0 - 2.0 * np.degrees(np.arctan(args.mu)))
if args.w_struct > 0 and args.w_opp == 0:
    args.w_opp = 0.0   # the structure objective has its own (chain-generic) opposition term
dev = "cuda"
g = dict(np.load(args.src, allow_pickle=True)); K = len(g["qpos"])
sys.path.insert(0, os.path.join(REPO, "tools"))
from sdf_grid import load_sdf
sdf = load_sdf(str(g["mesh"]), dev)          # object's own grid (drill: assets/drill_sdf_20.npz)


GEOM = f"{REPO}/assets/official_hand_geom.npz" if args.hand == "shadow" else f"{REPO}/assets/official_hand_geom_{args.hand}.npz"
fk = OfficialFK(dev, path=GEOM, max_pts_per_body=400 if args.hand == "shadow" else 3000)   # Allegro links are large meshes: dense sampling
keep_body = torch.tensor([b not in ("robot0_forearm", "robot0_hand_mount") for b in fk.body_names], device=dev)
sel = keep_body[fk.pt_body]; pb = fk.pt_body[sel]; nb = len(fk.body_names)
names = [str(n) for n in g["joint_names"]]; perm = [names.index(j) for j in fk.joint_names]; inv = [fk.joint_names.index(n) for n in names]
q0 = torch.tensor(g["qpos"][:, perm], device=dev).float()
# fixed tendons of the official hand (USD physxTendon): length 0.00705 * J0 - 0.00805 * J1 limited to +-0.001
# (J0 ~ 1.14 J1 +- 8 deg; in the simulation J0 settles at the centre). The grasps come from hand models without this
# coupling; project J0 onto J0 = (0.00805 / 0.00705) J1.
TEN = [(fk.joint_names.index(f"robot0_{f}J1"), fk.joint_names.index(f"robot0_{f}J0")) for f in ["FF", "MF", "RF", "LF"]] if args.hand == "shadow" else []


def tendon_project(q, band=0.0):  # the simulated tendon pulls J0 to the band centre (measured)
    q = q.clone()
    for i1, i0 in TEN:
        L = (0.00705 * q[:, i0] - 0.00805 * q[:, i1]).clamp(-band, band)
        q[:, i0] = (L + 0.00805 * q[:, i1]) / 0.00705
    return torch.max(torch.min(q, fk.q_hi), fk.q_lo)


q_orig = q0.clone(); q0 = tendon_project(q0)
print(f"[tendon] J0 changed by projection: median {np.degrees((q0 - q_orig).abs().amax(1).median().item()):.1f} deg, "
      f"max {np.degrees((q0 - q_orig).abs().max().item()):.1f} deg", flush=True)
t0 = torch.tensor(g["hand_pos"], device=dev).float(); R0 = torch.tensor(g["hand_rot"], device=dev).float()


def r6_to_R(r):
    a, b = F.normalize(r[:, :3], dim=-1), r[:, 3:]
    b = F.normalize(b - (a * b).sum(-1, keepdim=True) * a, dim=-1)
    return torch.stack([a, b, torch.cross(a, b, dim=-1)], -1)


def body_sdf(t, R, q, with_points=False):
    Tr = torch.eye(4, device=dev).repeat(K, 1, 1); Tr[:, :3, :3] = R; Tr[:, :3, 3] = t
    P, _ = fk.surface_points(fk.body_poses(Tr, q)); s = sdf(P[:, sel])
    smax = torch.full((K, nb), -1.0, device=dev).scatter_reduce(1, pb.expand(K, -1), s, "amax")
    return (s, smax, P[:, sel]) if with_points else (s, smax)


th_pt = torch.tensor([("robot0_th" in fk.body_names[b]) or fk.body_names[b].startswith("thumb") for b in pb.tolist()], device=dev)
fi_pt = torch.tensor([any(fk.body_names[b].startswith(f"robot0_{x}") for x in ("ff", "mf", "rf", "lf")) and "metacarpal" not in fk.body_names[b]
                      for b in pb.tolist()], device=dev)
th_body = torch.tensor(["robot0_th" in b for b in fk.body_names], device=dev)
_ax = torch.tensor(args.opp_axis, device=dev).float(); _ax = _ax / _ax.norm(); _c = torch.tensor(args.opp_center, device=dev).float()
_e1 = torch.linalg.cross(_ax, torch.tensor([1.0, 0, 0] if abs(float(_ax[0])) < 0.9 else [0, 0, 1.0], device=dev)); _e1 = _e1 / _e1.norm()
_e2 = torch.linalg.cross(_ax, _e1); COS_T = float(np.cos(np.radians(args.opp_deg)))


def opposition(s, P):
    """cos of the angle around the handle axis between the soft-contact-weighted thumb and finger directions [K]."""
    v = P - _c; u = torch.stack([(v * _e1).sum(-1), (v * _e2).sum(-1)], -1); u = u / (u.norm(dim=-1, keepdim=True) + 1e-9)
    wc = torch.exp(-(torch.relu(-s) / 0.002) ** 2)
    dt = ((wc * th_pt).unsqueeze(-1) * u).sum(1); df = ((wc * fi_pt).unsqueeze(-1) * u).sum(1)
    return (dt * df).sum(-1) / (dt.norm(dim=-1) * df.norm(dim=-1) + 1e-6)


# kinematic chains for the structure objective
_bn = [b.replace("robot0_", "") for b in fk.body_names]; _palm = [i for i, b in enumerate(_bn) if b in ("palm", "palm_link", "rh_palm") or b.endswith("palm_link")][0]
_npts = torch.bincount(fk.pt_body, minlength=nb).tolist()
_kids = {i: [j for j, p in enumerate(fk.parent) if p == i] for i in range(nb)}
chain_of = torch.full((nb,), -1, device=dev, dtype=torch.long); _roots = []
for r_ in _kids[_palm]:
    st_ = [r_]; c_ = len(_roots); _roots.append(r_)
    while st_:
        b_ = st_.pop(); chain_of[b_] = c_; st_ += _kids[b_]
NC = len(_roots)
# last link of a chain = no descendant with collision geometry (e.g. Allegro's BioTac tip frames have none)
def _desc_pts(i):
    return sum(_npts[j] + _desc_pts(j) for j in _kids[i])
is_leaf = torch.tensor([chain_of[i].item() >= 0 and _npts[i] > 0 and _desc_pts(i) == 0 for i in range(nb)], device=dev)
pt_chain = chain_of[pb]
with torch.no_grad():   # mean chain length (root origin -> farthest collision point, zero pose): the hand's length scale
    _T0 = fk.body_poses(torch.eye(4, device=dev)[None], torch.zeros(1, len(fk.joint_names), device=dev)); _P0, _pb0 = fk.surface_points(_T0)
    L_CHAIN = float(np.mean([(_P0[0, chain_of[_pb0] == c] - _T0[0, _roots[c], :3, 3]).norm(dim=-1).max().item() for c in range(NC)]))
if args.wrap_reach is None:
    args.wrap_reach = args.wrap_reach_rel * L_CHAIN


def chain_dirs(s, P):
    """soft-contact-weighted mean contact direction (around the handle axis) per chain [K, NC, 2] and weight [K, NC]."""
    v = P - _c; u = torch.stack([(v * _e1).sum(-1), (v * _e2).sum(-1)], -1); u = u / (u.norm(dim=-1, keepdim=True) + 1e-9)
    wc = torch.exp(-(torch.relu(-s) / 0.002) ** 2)
    D = torch.stack([((wc * (pt_chain == c)).unsqueeze(-1) * u).sum(1) for c in range(NC)], 1)
    W = torch.stack([(wc * (pt_chain == c)).sum(1) for c in range(NC)], 1)
    return D, W


SPAN_SIG = [0.002]


def _span(s, P, sig):
    wc = torch.exp(-(torch.relu(-s) / sig) ** 2) * (pt_chain >= 0)
    ax = ((P - _c) * _ax).sum(-1)                                                   # axial coordinate of every point
    hi = torch.logsumexp((ax / 0.003) + torch.log(wc + 1e-6), 1) * 0.003; lo = -torch.logsumexp((-ax / 0.003) + torch.log(wc + 1e-6), 1) * 0.003
    return (hi - lo) / L_CHAIN


def struct_terms_v2(s, smax, P, wrap_mask):
    """no forced opposition: all nearby chains wrap with their non-last links; soft contacts spread along the axis."""
    nl = smax.masked_fill(is_leaf.expand(K, -1) | (chain_of < 0).expand(K, -1), -1.0)
    nl_ch = torch.stack([nl.masked_fill((chain_of != c).expand(K, -1), -1.0).amax(1) for c in range(NC)], 1)
    wrap_gap = (torch.relu(-nl_ch - args.touch).pow(2) * wrap_mask).sum(1)
    span = _span(s, P, 0.002); span_l = span if SPAN_SIG[0] <= 0.002 else _span(s, P, SPAN_SIG[0])   # loss: annealed width
    uw, us = float(args.struct_terms in ("both", "wrap")), float(args.struct_terms in ("both", "span"))
    e = uw * 1e6 * wrap_gap + us * 100.0 * torch.relu(args.span_target - span_l).pow(2)
    sp_ok = (span / args.span_target).clamp(max=1.0) if args.span_sat == "soft" else (span >= args.span_target).float()
    sat = uw * ((nl_ch > -0.0015) & wrap_mask).float().sum(1) / wrap_mask.sum(1).clamp(min=1) + us * sp_ok
    return e, sat, span


def struct_terms(s, smax, P, opp_chain, wrap_mask):
    D, W = chain_dirs(s, P); idx = torch.arange(K, device=dev)
    d_opp = D[idx, opp_chain]; d_rest = D.sum(1) - d_opp
    cos_o = (d_opp * d_rest).sum(-1) / (d_opp.norm(dim=-1) * d_rest.norm(dim=-1) + 1e-6)
    nl = smax.masked_fill(is_leaf.expand(K, -1) | (chain_of < 0).expand(K, -1), -1.0)          # non-last chain links
    nl_ch = torch.stack([nl.masked_fill((chain_of != c).expand(K, -1), -1.0).amax(1) for c in range(NC)], 1)   # [K, NC]
    root_gap = torch.relu(-nl_ch[idx, opp_chain] - args.touch)
    wrap_gap = (torch.relu(-nl_ch - args.touch) * wrap_mask).sum(1) if False else (torch.relu(-nl_ch - args.touch).pow(2) * wrap_mask).sum(1)
    e = (10 * torch.relu(cos_o - COS_T)).pow(2) + (root_gap * 1000).pow(2) + wrap_mask.new_tensor(1e6) * wrap_gap
    sat = (cos_o <= COS_T).float() + (nl_ch[idx, opp_chain] > -0.0015).float() + ((nl_ch > -0.0015) & wrap_mask).float().sum(1) / wrap_mask.sum(1).clamp(min=1)
    return e, sat, cos_o


with torch.no_grad():
    s_init, smax_init = body_sdf(t0, R0, q0)
pen0 = s_init.clamp(min=0).amax(1) * 1000
worst_body = smax_init.argmax(1)
print(f"[before] max penetration median {pen0.median():.1f} mm (p90 {pen0.quantile(0.9):.1f}); share > 1 mm {100 * (pen0 > 1).float().mean():.0f}%; "
      f"bodies touching (|d| < 1.5 mm or inside) median {((smax_init > -0.0015)).sum(1).float().median():.0f}", flush=True)
bc = np.bincount(worst_body.cpu().numpy(), minlength=nb)
print("[before] deepest body:", ", ".join(f"{fk.body_names[i].replace('robot0_', '')} {100 * bc[i] / K:.0f}%" for i in np.argsort(-bc)[:6]), flush=True)
if args.report_only:
    sys.exit(0)

reach = (smax_init > -args.reach)
if args.w_struct > 0:
    with torch.no_grad():
        _s, _smax, _P = body_sdf(t0, R0, q0, with_points=True); _D, _W = chain_dirs(_s, _P)
        _cos = torch.stack([((_D[:, c] * (_D.sum(1) - _D[:, c])).sum(-1) / (_D[:, c].norm(dim=-1) * (_D.sum(1) - _D[:, c]).norm(dim=-1) + 1e-6)) for c in range(NC)], 1)
        _cos = _cos.masked_fill(_W < 1e-3, 2.0); opp_chain = _cos.argmin(1)          # most opposed chain that touches
        ch_near = torch.stack([_smax.masked_fill((chain_of != c).expand(K, -1), -1.0).amax(1) for c in range(NC)], 1) > -args.wrap_reach
        wrap_mask = ch_near & (torch.arange(NC, device=dev)[None] != opp_chain[:, None]) if args.struct_v == 1 else ch_near
    print(f"[struct] mean chain length {L_CHAIN * 1000:.0f} mm -> wrap reach {args.wrap_reach * 1000:.0f} mm; opposition threshold {args.opp_deg:.1f} deg (mu {args.mu})", flush=True)
    print(f"[struct] opposing chain: " + ", ".join(f"{_bn[_roots[c]]} {100 * (opp_chain == c).float().mean():.0f}%" for c in range(NC))
          + f"; other chains within {args.wrap_reach * 1000:.0f} mm: median {wrap_mask.sum(1).float().median():.0f}", flush=True)
# ---- mechanical torque-capacity objective (--w_cap; same LP as tools/torque_capacity_hf.py) ----
if args.w_cap > 0:
    import re as _re
    from scipy.optimize import linprog
    sys.path.insert(0, os.path.join(REPO, "rl")); import common as _cm
    _EFF = {"shadow": _cm.SHADOW_EFFORT, "allegro": {".*": _cm.ALLEGRO_EFFORT}, "leap": {".*": _cm.LEAP_EFFORT}, "dex3": {".*": _cm.DEX3_EFFORT},
            "mano": _cm.MANO_EFFORT}[args.hand]
    TMAX = np.array([next((v for k_, v in _EFF.items() if _re.search(k_, j)), 1.0) for j in fk.joint_names])
    WG = (args.cap_mass or _cm.DRILL_MASS) * 9.81 * (np.array(_cm.R_WD).T @ np.array([0.0, 0.0, -1.0])); TQ = np.array(args.cap_axis, float) / np.linalg.norm(args.cap_axis); CC = np.array(args.cap_center, float)
    ANG = np.linspace(0, 2 * np.pi, 8, endpoint=False); TQt = torch.tensor(TQ, device=dev).float()
    if args.cap_axes_deg:
        assert args.cap_soft == 0, "--cap_axes_deg is not implemented with --cap_soft"
        TQS = [np.array([np.cos(np.radians(a)), np.sin(np.radians(a)), 0.0]) for a in args.cap_axes_deg]
    else:
        TQS = [TQ]
    AXF = np.ones(len(TQS))   # per-axis factor (mean median / median), set from the starting grasps


def _edges(n, tip=False):
    t1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0]); t1 /= np.linalg.norm(t1); t2 = np.cross(n, t1)
    mu_ = args.cap_tip_mu if (tip and args.cap_tip_mu is not None) else args.cap_mu
    return np.stack([n + mu_ * (np.cos(a) * t1 + np.sin(a) * t2) for a in ANG])


def _lp(Pc, Nc, Jc, tipc=None, nb=None):
    """capacity LP of one grasp (both directions); returns tau and, for the limiting direction, contact forces [k,3],
    equality duals [6] and joint-torque duals [J] (scipy marginals = d f*/d b with f = -tau)"""
    k, E, J = len(Pc), len(ANG), Jc.shape[2]; tipc = np.zeros(k, bool) if tipc is None else tipc
    D = np.array([_edges(n, tp) for n, tp in zip(Nc, tipc)]); nv = k * E + 1; best_ = None
    Aeq0 = np.zeros((6, nv)); Ajt = np.zeros((J, nv))
    for i in range(k):
        for e in range(E):
            Aeq0[:3, i * E + e] = D[i, e]; Aeq0[3:, i * E + e] = np.cross(Pc[i] - CC, D[i, e]); Ajt[:, i * E + e] = Jc[i].T @ D[i, e]
    _lp.ax = np.zeros(len(TQS))
    for ai, sg in [(a_, s_) for a_ in range(len(TQS)) for s_ in (1.0, -1.0)]:
        Aeq = Aeq0.copy(); Aeq[3:, -1] = sg * TQS[ai]; c_ = np.zeros(nv); c_[-1] = -1.0
        Aub, bub = np.r_[Ajt, -Ajt], np.r_[TMAX, TMAX]
        if args.cap_tip_cap < 1.0 and tipc.any():   # sum_tip N <= cap * sum_all N; appended after the joint rows
            row = np.zeros(nv); row[:-1] = np.repeat(tipc.astype(float) - args.cap_tip_cap, E); Aub, bub = np.r_[Aub, row[None]], np.r_[bub, 0.0]
        if nb is not None:   # soft contacts: normal force N_i = sum_e lambda_ie <= nb_i (appended last: their duals are the last k)
            Ab = np.zeros((k, nv))
            for i in range(k):
                Ab[i, i * E:(i + 1) * E] = 1.0
            Aub, bub = np.r_[Aub, Ab], np.r_[bub, nb]
        res = linprog(c_, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=np.r_[-WG, 0, 0, 0], bounds=[(0, None)] * (nv - 1) + [(0, 50)], method="highs")
        if res.status != 0:
            _lp.ax[:] = 0.0; return 0.0, None
        _lp.ax[ai] = float(res.x[-1]) if sg > 0 else min(_lp.ax[ai], float(res.x[-1]))
        f_ = AXF[ai]   # several axes: normalised capacity; its duals (the gradient) scale with it
        if best_ is None or f_ * res.x[-1] < best_[0]:
            lam = res.x[:-1].reshape(k, E); Fc = np.einsum("ke,kec->kc", lam, D)
            yb = res.ineqlin.marginals[-k:].copy() if nb is not None else np.zeros(k)        # d(-tau)/d nb_i (<= 0)
            best_ = (float(f_ * res.x[-1]), Fc, f_ * res.eqlin.marginals.copy(), f_ * (res.ineqlin.marginals[:J] - res.ineqlin.marginals[J:2 * J]), f_ * yb)
    return best_[0], best_[1:]


CAP = {}


def soft_w_np(gap):
    return np.where(gap <= 0.0005, 1.0, np.exp(-((gap - 0.0005) / max(args.cap_soft, 1e-9)) ** 2))


def soft_w(gap):
    return torch.where(gap <= 0.0005, torch.ones_like(gap), torch.exp(-((gap - 0.0005) / max(args.cap_soft, 1e-9)) ** 2))
LEAF_NP = is_leaf.cpu().numpy()


def cap_update(t_, R_, q_):
    """contacts (deepest point per link within cap_tol, patch-averaged inward normal), Jacobians, LP per grasp"""
    with torch.no_grad():
        s_, _, P_ = body_sdf(t_, R_, q_, with_points=True)
    Pg = P_.detach().clone().requires_grad_(True); gsd, = torch.autograd.grad(sdf(Pg).sum(), Pg); Nall = F.normalize(gsd, dim=-1)
    sn, pbn = s_.cpu().numpy(), pb.cpu().numpy(); idx, nrm = [], []
    for n in range(K):
        m_ = sn[n] > -max(args.cap_tol, args.cap_reach, args.cap_soft_range if args.cap_soft > 0 else 0.0); im = np.where(m_)[0]; ii, nn = [], []
        for b in np.unique(pbn[im]):
            ib = im[pbn[im] == b]; ii.append(ib[np.argmax(sn[n, ib])]); v = Nall[n, torch.tensor(ib, device=dev)].mean(0); nn.append((v / (v.norm() + 1e-9)).cpu().numpy())
        idx.append(ii); nrm.append(nn)
    km = max(1, max(len(i) for i in idx)); IDX = torch.zeros(K, km, dtype=torch.long, device=dev); VAL = torch.zeros(K, km, dtype=torch.bool, device=dev)
    for n, ii in enumerate(idx):
        if ii:
            IDX[n, :len(ii)] = torch.tensor(ii, device=dev); VAL[n, :len(ii)] = True
    qv = q_.detach().clone().requires_grad_(True); Tr_ = torch.eye(4, device=dev).repeat(K, 1, 1); Tr_[:, :3, :3] = R_.detach(); Tr_[:, :3, 3] = t_.detach()
    Pq = fk.surface_points(fk.body_poses(Tr_, qv))[0][:, sel]; ps = torch.gather(Pq, 1, IDX[..., None].expand(-1, -1, 3))
    Jac = torch.zeros(K, km, 3, len(fk.joint_names), device=dev)
    for i in range(km):
        for c_ in range(3):
            Jac[:, i, c_], = torch.autograd.grad(ps[:, i, c_].sum(), qv, retain_graph=True)
    psn, Jn = ps.detach().cpu().numpy(), Jac.cpu().numpy(); FC = torch.zeros(K, km, 3, device=dev); YE = torch.zeros(K, 6, device=dev)
    YJ = torch.zeros(K, len(fk.joint_names), device=dev); OK = torch.zeros(K, dtype=torch.bool, device=dev); TAU = np.zeros(K)
    SH = torch.zeros(K, km, device=dev); PRO = np.zeros(K); YB = torch.zeros(K, km, device=dev); AXC = np.zeros((K, len(TQS)))
    for n in range(K):
        k = len(idx[n])
        if k < 2:
            continue
        near = np.array([sn[n, i] > -args.cap_tol for i in idx[n]]); tipn = LEAF_NP[pbn[np.array(idx[n], int)]]
        if args.cap_soft > 0:
            gap = np.maximum(0.0, -np.array([sn[n, i] for i in idx[n]])); w = soft_w_np(gap)
            ts, sols = _lp(psn[n, :k], np.array(nrm[n]), Jn[n, :k], tipn, w * args.cap_soft_nmax); PRO[n] = ts
            if sols is not None:   # gradient information from the soft LP
                Fc, ye, yj, yb = sols; FC[n, :k] = torch.tensor(Fc, device=dev).float(); YE[n] = torch.tensor(ye, device=dev).float()
                YJ[n] = torch.tensor(yj, device=dev).float(); YB[n, :k] = torch.tensor(yb, device=dev).float(); OK[n] = True
            jn = np.where(near)[0]   # the capacity itself (selection / output): hard contacts within cap_tol, no bound
            if len(jn) >= 2:
                TAU[n] = _lp(psn[n, jn], np.array(nrm[n])[jn], Jn[n, jn], tipn[jn])[0]
            if args.cap_reach > args.cap_tol and not near.all():   # recruitment as without soft contacts (prospective LP, unbounded)
                tp, solp = _lp(psn[n, :k], np.array(nrm[n]), Jn[n, :k], tipn)
                if solp is not None:
                    fn = np.linalg.norm(solp[0], axis=1) * ~near; SH[n, :k] = torch.tensor(fn / max(fn.sum(), 1e-9), device=dev).float()
            continue
        if args.cap_reach > args.cap_tol and not near.all():
            # prospective LP (links within cap_reach as if touching): only decides which links to recruit
            tp, solp = _lp(psn[n, :k], np.array(nrm[n]), Jn[n, :k], tipn); PRO[n] = tp
            if solp is not None:
                fn = np.linalg.norm(solp[0], axis=1) * ~near; SH[n, :k] = torch.tensor(fn / max(fn.sum(), 1e-9), device=dev).float()
            # capacity and its gradient from the real contacts (within cap_tol) only, as the plain capacity term
            jn = np.where(near)[0]
            if len(jn) < 2:
                continue
            tau, sol = _lp(psn[n, jn], np.array(nrm[n])[jn], Jn[n, jn], tipn[jn]); TAU[n] = tau; AXC[n] = _lp.ax
            if sol is not None:
                Fc, ye, yj, _ = sol; FC[n, torch.tensor(jn, device=dev)] = torch.tensor(Fc, device=dev).float()
                YE[n] = torch.tensor(ye, device=dev).float(); YJ[n] = torch.tensor(yj, device=dev).float(); OK[n] = True
            continue
        tau, sol = _lp(psn[n, :k], np.array(nrm[n]), Jn[n, :k], tipn); TAU[n] = PRO[n] = tau; AXC[n] = _lp.ax
        if sol is not None:
            Fc, ye, yj, _ = sol; FC[n, :k] = torch.tensor(Fc, device=dev).float(); YE[n] = torch.tensor(ye, device=dev).float(); YJ[n] = torch.tensor(yj, device=dev).float(); OK[n] = True
    CAP.update(IDX=IDX, VAL=VAL, FC=FC, YE=YE, YJ=YJ, OK=OK, SH=SH, PRO=PRO, YB=YB, AXC=AXC)
    return TAU


def cap_term(Ppts_, q_, s_=None):
    """envelope-theorem surrogate of f* = -tau*: moment part through the contact positions, joint-torque part by virtual work
    (joint torques = d/dq sum_i p_i . F_i with the LP's contact forces fixed)"""
    ps = torch.gather(Ppts_, 1, CAP["IDX"][..., None].expand(-1, -1, 3)) * CAP["VAL"][..., None]; Fc = CAP["FC"]
    mom = torch.cross(ps - torch.tensor(CC, device=dev).float(), Fc, dim=-1).sum(1)
    work = (ps * Fc).sum((1, 2)).sum(); tj, = torch.autograd.grad(work, q_, create_graph=True)
    f = -(CAP["YE"][:, 3:] * mom).sum(-1) - (CAP["YJ"] * tj).sum(-1)
    if args.cap_soft > 0 and s_ is not None:   # bound part: d(-tau)/d nb_i * nmax * w(gap_i(q)); closing a useful link's gap raises tau
        g_ = torch.relu(-torch.gather(s_, 1, CAP["IDX"])) * CAP["VAL"]
        f = f + (CAP["YB"] * args.cap_soft_nmax * soft_w(g_) * CAP["VAL"]).sum(-1)
    return torch.where(CAP["OK"], f, torch.zeros_like(f))


TRACE = []   # [step, penetration, touch, regulariser (means), capacity mean / median (current iterate), best capacity mean, max pen median mm]
r0 = torch.cat([R0[:, :, 0], R0[:, :, 1]], -1)
t, r, q = t0.clone().requires_grad_(True), r0.clone().requires_grad_(True), q0.clone().requires_grad_(True)
if args.w_cap > 0:
    if len(TQS) > 1:   # per-axis normalisation from the starting grasps (median over grasps with a positive capacity)
        cap_update(t0, R0, q0); AXC0 = CAP["AXC"]; med = np.array([np.median(c[c > 0]) if (c > 0).any() else 1.0 for c in AXC0.T])
        AXF[:] = med.mean() / np.maximum(med, 1e-6)
        print("[cap] axes " + ", ".join(f"{a:.0f} deg: median {m:.2f} N m" for a, m in zip(args.cap_axes_deg, med)) + f" -> factors {np.round(AXF, 2).tolist()}", flush=True)
    cap_start = cap_update(t0, R0, q0); bestc = dict(t=t0.clone(), r=r0.clone(), q=q0.clone(), cap=torch.full((K,), -1.0, device=dev))
    with torch.no_grad():
        pen_s = body_sdf(t0, R0, q0)[0].clamp(min=0).amax(1) * 1000; okp = pen_s <= 0.3
        bestc["cap"] = torch.where(okp, torch.tensor(cap_start, device=dev).float(), bestc["cap"])
    print(f"[cap] start: capacity median {np.median(cap_start):.2f} N m (zero {np.mean(cap_start == 0):.0%}), penetration-free {int(okp.sum())}/{K}", flush=True)
opt = torch.optim.Adam([{"params": [t], "lr": 5e-4}, {"params": [r], "lr": 5e-3}, {"params": [q], "lr": 5e-3}])
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
best = dict(t=t0.clone(), r=r0.clone(), q=q0.clone(), pen=torch.full((K,), 1e9, device=dev), touch=torch.zeros(K, device=dev))
for it in range(args.steps):
    SPAN_SIG[0] = max(0.002, args.span_sigma0 + (0.002 - args.span_sigma0) * it / (0.7 * args.steps))
    R = r6_to_R(r); s, smax, Ppts = body_sdf(t, R, q, with_points=True)
    e_pen = (torch.relu(s + args.margin) * 1000).pow(2).sum(1)
    e_touch = ((torch.relu(-smax - args.touch) * 1000).pow(2) * reach).sum(1)
    dq_s = args.struct_dq if args.w_struct > 0 else (args.cap_dq if args.w_cap > 0 else 0.1)
    e_reg = ((t - t0) / (0.005 * args.pose_reg_scale)).pow(2).sum(1) + ((r - r0) / (0.05 * args.pose_reg_scale)).pow(2).sum(1) + ((q - q0) / dq_s).pow(2).sum(1)
    loss = (e_pen + args.w_touch * e_touch + args.w_reg * e_reg).sum()
    if args.w_struct > 0:
        if args.struct_v == 1:
            e_st, sat_st, cos_st = struct_terms(s, smax, Ppts, opp_chain, wrap_mask)
        else:
            e_st, sat_st, span_st = struct_terms_v2(s, smax, Ppts, wrap_mask); cos_st = torch.zeros(K, device=dev)
        loss = loss + args.w_struct * e_st.sum()
    if args.w_opp > 0:
        cos_o = opposition(s, Ppts); th_gap = torch.relu(-smax[:, th_body].amax(1) - args.touch)
        e_opp = (10 * torch.relu(cos_o - COS_T)).pow(2) + (th_gap * 1000).pow(2)
        loss = loss + args.w_opp * e_opp.sum()
    if args.w_cap > 0:
        if it > 0 and it % args.cap_every == 0:
            tau_it = torch.tensor(cap_update(t, R, q), device=dev).float()
            TRACE.append([it, e_pen.mean().item(), e_touch.mean().item(), e_reg.mean().item(), tau_it.mean().item(), tau_it.median().item(),
                          bestc["cap"].clamp(min=0).mean().item(), (s.clamp(min=0).amax(1) * 1000).median().item()])   # every cap_every steps
            with torch.no_grad():                # capacity-based best iterate among penetration-free ones
                okp = (s.clamp(min=0).amax(1) * 1000) <= 0.3; upd = okp & (tau_it > bestc["cap"])
                bestc["cap"] = torch.where(upd, tau_it, bestc["cap"])
                for k_, v_ in (("t", t), ("r", r), ("q", q)):
                    bestc[k_][upd] = v_.detach()[upd]
        loss = loss + args.w_cap * cap_term(Ppts, q, s).sum()
        if args.w_recruit > 0:                   # pull the prospective contacts the LP loads onto the surface
            sg = torch.gather(s, 1, CAP["IDX"]); e_rec = (CAP["SH"] * CAP["VAL"] * (torch.relu(-sg - args.touch) * 1000).pow(2)).sum(1)
            loss = loss + args.w_recruit * e_rec.sum()
    with torch.no_grad():
        pen = s.clamp(min=0).amax(1) * 1000; tch = (smax > -0.0015).sum(1).float() * (1.0 if args.select_touch else 0.01)
        if args.w_struct > 0:   # prefer iterates satisfying more structure conditions among the penetration-free ones
            tch = tch + 100.0 * sat_st
        if args.w_opp > 0:      # prefer opposed (and thumb touching) iterates among the penetration-free ones
            tch = tch + 100.0 * ((cos_o <= COS_T) & (smax[:, th_body].amax(1) > -0.0015)).float()
        ok, bok = pen <= 0.3, best["pen"] <= 0.3      # penetration-free: prefer more touching bodies; else less penetration
        better = (ok & ~bok) | (ok & bok & (tch > best["touch"])) | (~ok & ~bok & (pen < best["pen"] - 1e-3))
        best["touch"] = torch.where(better, tch, best["touch"])
        for k_, v_ in (("t", t), ("r", r), ("q", q)):
            best[k_][better] = v_.detach()[better]
        best["pen"] = torch.where(better, pen, best["pen"])
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        q.data = tendon_project(q.data)
    if it % 100 == 0 or it == args.steps - 1:
        print(f"[refine] it {it} | max pen median {pen.median():.2f} mm, share > 0.5 mm {100 * (pen > 0.5).float().mean():.0f}% | "
              f"touching median {(smax > -0.0015).sum(1).float().median():.0f}"
              + (f" | thumb opposition >= {args.opp_deg:.0f} deg: {100 * (cos_o <= COS_T).float().mean():.0f}%" if args.w_opp > 0 else "")
              + (f" | struct: opp {100 * (cos_st <= COS_T).float().mean():.0f}%, conditions mean {sat_st.mean():.2f}" if args.w_struct > 0 else ""), flush=True)
if args.w_cap > 0:                 # use the capacity-best penetration-free iterate where one exists
    use = bestc["cap"] >= 0
    for k_ in ("t", "r", "q"):
        best[k_][use] = bestc[k_][use]
    cap_end = bestc["cap"].cpu().numpy()
    print(f"[cap] end: capacity median {np.median(cap_start):.2f} -> {np.median(np.where(cap_end >= 0, cap_end, cap_start)):.2f} N m "
          f"(capacity-best iterate used for {int(use.sum())}/{K})", flush=True)
with torch.no_grad():
    R = r6_to_R(best["r"]); s, smax, Ppts = body_sdf(best["t"], R, best["q"], with_points=True)
    pen = s.clamp(min=0).amax(1) * 1000; touch = (smax > -0.0015).sum(1)
    opp_deg = torch.rad2deg(torch.arccos(opposition(s, Ppts).clamp(-1, 1)))
    s0_, _, P0_ = body_sdf(t0, R0, q0, with_points=True); opp0_deg = torch.rad2deg(torch.arccos(opposition(s0_, P0_).clamp(-1, 1)))
    dR = torch.rad2deg(torch.arccos(((torch.einsum("bij,bij->b", R, R0) - 1) / 2).clamp(-1, 1)))
out = dict(g)
out.update(hand_pos=best["t"].cpu().numpy(), hand_rot=R.cpu().numpy(), qpos=best["q"][:, inv].cpu().numpy(),
           offref_pen_before=pen0.cpu().numpy(), offref_pen_after=pen.cpu().numpy(), offref_touch_after=touch.cpu().numpy(),
           offref_dtrans_mm=((best["t"] - t0).norm(dim=-1) * 1000).cpu().numpy(), offref_drot_deg=dR.cpu().numpy(),
           offref_dq_max=(best["q"] - q0).abs().amax(1).cpu().numpy(), offref_source=args.src,
           offref_tendon_dq=(q0 - q_orig).abs().amax(1).cpu().numpy(), offref_opp_deg=opp_deg.cpu().numpy(),
           offref_opp0_deg=opp0_deg.cpu().numpy(), offref_w_opp=args.w_opp, offref_w_struct=args.w_struct,
           offref_struct_terms=args.struct_terms if args.struct_v == 2 else "v1", offref_span_sigma0=args.span_sigma0, offref_span_sat=args.span_sat, offref_select_touch=args.select_touch, offref_w_cap=args.w_cap,
           offref_cap_dq=args.cap_dq, offref_cap_axis=np.array(args.cap_axis), offref_cap_axes_deg=np.array(args.cap_axes_deg or []), offref_cap_axf=AXF if args.w_cap > 0 else np.ones(1), offref_cap_mass=args.cap_mass, offref_cap_soft=args.cap_soft, offref_cap_tip_cap=args.cap_tip_cap, offref_cap_reach=args.cap_reach, offref_w_recruit=args.w_recruit,
           offref_trace=np.array(TRACE) if TRACE else np.zeros((0, 8)))
np.savez(args.dst, **out)
print(f"[after] max penetration median {pen.median():.2f} mm (p90 {pen.quantile(0.9):.2f}); share > 1 mm {100 * (pen > 1).float().mean():.0f}%; "
      f"bodies touching median {touch.float().median():.0f}; moved median {np.median(out['offref_dtrans_mm']):.1f} mm / "
      f"{np.median(out['offref_drot_deg']):.1f} deg, max joint change median {np.degrees(np.median(out['offref_dq_max'])):.1f} deg; "
      f"soft thumb opposition >= {args.opp_deg:.0f} deg: {100 * np.mean(out['offref_opp0_deg'] >= args.opp_deg):.0f}% -> {100 * np.mean(out['offref_opp_deg'] >= args.opp_deg):.0f}% -> {args.dst}", flush=True)
