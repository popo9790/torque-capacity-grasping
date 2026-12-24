"""Handle-wrap prior for DexGrasp-Anything on the YCB power drill.

Two pieces, both used by dga/sample_drill.py --handle:

1. handle_rotations(): object rotations that present the handle to DGA's fixed hand frame.
   DGA keeps the hand at identity orientation and rotates the object instead. In that hand frame
   (measured from DGA's ShadowHand model) fingers point +z, the palm faces -y, index is on +x.
   A human-like power grasp of the drill handle (forearm coming from behind the drill, roughly level):
       fingers point toward the chuck end (mesh -x)  -> mesh +x maps to hand -z (forearm behind the handle)
       motor/top end (mesh +y) on the index side     -> mesh +y maps to hand +x
       palm against the side of the handle           -> mesh +z maps to hand -y (palm on the mesh -z side,
                                                       fingers wrap the front, thumb closes on the other side)
   plus a random jitter so the samples stay diverse.
   (An earlier mapping, mesh +x -> hand +y, pointed the forearm straight into the side of the drill: the palm
   lay flat on one face of the handle and the fingers never wrapped around it.)

2. add_handle_energy(): wraps DGA's physics-guidance optimizer (optimizer=grasp_with_object) and adds
       E_attract: mean distance from the hand keypoints to the nearest handle point (pull the hand onto the handle)
       E_off:     hand surface points closer than 1 cm to a non-handle point (avoid chuck / motor / battery)
       E_web:     distance from the thumb-index web to the underside of the motor housing behind the handle.
                  This contact carries the drill's weight and its forward tipping moment, as in a human grip.
       E_opp:     thumb tip and middle fingertip on opposite sides of the handle axis (projected on the plane
                  normal to the axis), plus the thumb tip touching the handle, so the grip squeezes across it.
       E_wrap:    contacts spread around the handle axis: length of the contact-weighted mean of the unit
                  directions (perpendicular to the handle axis) from the handle axis to the hand surface points in
                  contact (0 = wrapped from all sides, 1 = all on one side), minus a soft count of hand keypoints
                  touching the handle (more links in contact). Motivated by the grasp-metric study: contact
                  coverage and the number of contacting links predict closed-loop success and fewer drops.
       E_torque:  contacts whose (inward) normal force resists the motor reaction torque about the chuck axis:
                  - sum over soft contacts of relu(-m) / 100, m = ((p - a) x (-n)) . e_chuck (sum, not mean: a mean
                    rewards removing the contacts that do not resist). Written as a positive cost TORQUE_REF - resist.
                  Motivated by the analytic torque capacity per unit grip force predicting the static capacity.
       E_palm:    the palm surface onto the handle: mean of the 10 smallest palm-point-to-handle distances.
       E_rl:      ring and little fingers on the handle: mean over {rf,lf}{middle,distal} of each link's closest
                  distance to the handle (relu beyond 3 mm).
                  Both from the grasp study: palm contact gives the highest and most symmetric torque capacity, and the
                  ring/little fingers carry the most torque in both directions (finger ablation).
       E_thumb:   thumb opposition for balance: thumb middle/distal links on the handle (relu beyond 3 mm) plus the
                  contact-weighted thumb centroid opposite the fingers' contact centroid around the handle axis
                  (relu(cos + 0.7) of the angle between their perpendicular offsets). From the grasp study: thumb
                  contact and opposition are the strongest predictors of whether the squeeze stays balanced.
   to its ERF/SPF/SRF objective. Per-point masks and the handle axis/center (model frame) are passed in data.
"""
import math

import torch
from einops import rearrange

# Handle region in the YCB 035_power_drill mesh frame (same box as tools/inspect_grasps.py "handle").
HANDLE_X = (-0.035, 0.02)
HANDLE_Y = (-0.04, 0.045)
# Underside of the motor housing right behind the handle (the "web rest"), mesh frame, outward normal pointing down.
UNDERSIDE_X = (0.0, 0.05)
UNDERSIDE_Y = (0.03, 0.065)
HANDLE_CENTER = (-0.007, 0.002, 0.023)   # PCA of the handle points
HANDLE_AXIS = (0.075, -0.996, 0.041)     # handle long axis (bottom direction)

R_HANDLE = torch.tensor([[0.0, 1.0, 0.0],
                         [0.0, 0.0, -1.0],
                         [-1.0, 0.0, 0.0]], dtype=torch.float64)  # model = R @ mesh (columns: images of mesh x, y, z)


def handle_mask(pts_mesh):
    """pts_mesh: [N,3] numpy/tensor in mesh frame -> bool tensor [N]."""
    p = torch.as_tensor(pts_mesh)
    return (p[:, 0] > HANDLE_X[0]) & (p[:, 0] < HANDLE_X[1]) & (p[:, 1] >= HANDLE_Y[0]) & (p[:, 1] < HANDLE_Y[1])


def underside_mask(pts_mesh, normals_mesh):
    p, n = torch.as_tensor(pts_mesh), torch.as_tensor(normals_mesh)
    return ((n[:, 1] < -0.5) & (p[:, 0] > UNDERSIDE_X[0]) & (p[:, 0] < UNDERSIDE_X[1])
            & (p[:, 1] > UNDERSIDE_Y[0]) & (p[:, 1] < UNDERSIDE_Y[1]))


def _axis_angle(axis, ang):
    axis = axis / axis.norm()
    K = torch.tensor([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]], dtype=torch.float64)
    return torch.eye(3, dtype=torch.float64) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def handle_rotations(k, jitter_deg=20.0, generator=None):
    """k object rotations (model = R @ mesh), R_HANDLE perturbed by a random rotation of up to jitter_deg."""
    out = []
    for _ in range(k):
        axis = torch.randn(3, dtype=torch.float64, generator=generator)
        ang = math.radians(jitter_deg) * torch.rand(1, generator=generator, dtype=torch.float64).item()
        out.append(_axis_angle(axis, ang) @ R_HANDLE)
    return torch.stack(out)


def _link_origin(hm, name):
    """World (model-frame) origin of a hand link, differentiable w.r.t. the last update_kinematics(q)."""
    p = hm.current_status[name].get_matrix()[:, :3, 3]
    if p.shape[0] == 1:
        p = p.expand(hm.batch_size, -1)
    return (torch.bmm(p.unsqueeze(1), hm.global_rotation.transpose(1, 2)).squeeze(1) + hm.global_translation) * hm.scale


CHUCK_POINT = (0.0, 0.078, 0.024)   # chuck axis (mesh frame): parallel to x through this point
CHUCK_AXIS = (1.0, 0.0, 0.0)         # motor reaction torque on the drill acts about +x
TORQUE_REF = 1.0                     # upper bound of the E_torque score (sum form); cost = TORQUE_REF - resist stays > 0


def _link_points(hm, names):
    """Surface points of the given links in the model frame (after update_kinematics), [B, P, 3]."""
    pts = []
    for n in names:
        T = hm.current_status[n].get_matrix()
        pts.append(torch.matmul(T, hm.surface_points[n].transpose(1, 2)).transpose(1, 2)[..., :3])
    p = torch.cat(pts, 1)
    if p.shape[0] == 1:
        p = p.expand(hm.batch_size, -1, -1)
    return (torch.matmul(hm.global_rotation.float(), p.float().transpose(1, 2)).transpose(1, 2)
            + hm.global_translation.unsqueeze(1)) * hm.scale


def add_handle_energy(optimizer, w_attract=1.0, w_off=1.0, off_dist=0.01, w_web=0.0, w_opp=0.0, opp_cos=-0.3,
                      w_wrap=0.0, w_cnt=0.0, w_torque=0.0, contact_sigma=0.005, log=None, w_palm=0.0, w_rl=0.0, w_thumb=0.0):
    """Monkey-patch a GraspWithObject instance so optimize() also scores handle contact."""
    base = optimizer.optimize

    def optimize(x, data, t):
        e = base(x, data, t)
        B = optimizer._BATCH_SIZE
        obj = rearrange(data["pos"].to(optimizer.device), "(b n) c -> b n c", b=B).float()
        mask = data["handle_mask"].to(optimizer.device)  # [B, N] bool
        big = 1e3
        kp = optimizer.hand_model.get_keypoints(q=x).float()  # [B, K, 3]
        d_kp = torch.cdist(kp, obj)  # [B, K, N]
        e_attract = (d_kp + (~mask).unsqueeze(1) * big).min(-1).values.mean()
        sp = optimizer.hand_model.get_surface_points(q=x).float()  # [B, P, 3]
        d_sp = torch.cdist(sp, obj)
        d_off = (d_sp + mask.unsqueeze(1) * big).min(-1).values
        e_off = torch.relu(off_dist - d_off).sum() / B
        e = e + w_attract * e_attract + w_off * e_off
        if w_web or w_opp:
            hm = optimizer.hand_model
            if w_web:  # web = midpoint of index MCP and thumb base
                web = 0.5 * (_link_origin(hm, "ffknuckle") + _link_origin(hm, "thbase"))  # [B,3]
                umask = data["underside_mask"].to(optimizer.device)
                d_web = (torch.cdist(web.unsqueeze(1), obj).squeeze(1) + (~umask) * big).min(-1).values
                e = e + w_web * d_web.mean()
            if w_opp:
                c = data["handle_center"].to(optimizer.device).float()  # [B,3]
                a = data["handle_axis"].to(optimizer.device).float()
                def perp(p):
                    v = p - c
                    return v - (v * a).sum(-1, keepdim=True) * a
                th = _link_origin(hm, "thtip"); mf = _link_origin(hm, "mftip")
                vt, vm = perp(th), perp(mf)
                cos = (vt * vm).sum(-1) / (vt.norm(dim=-1) * vm.norm(dim=-1) + 1e-6)
                d_th = (torch.cdist(th.unsqueeze(1), obj).squeeze(1) + (~mask) * big).min(-1).values
                e = e + w_opp * (torch.relu(cos - opp_cos).mean() * 0.05 + d_th.mean())
        if w_palm or w_rl:
            hm = optimizer.hand_model  # kinematics already updated for q = x by get_surface_points above
            if w_palm:
                pp = _link_points(hm, ["palm"]).float()
                dpalm = (torch.cdist(pp, obj) + (~mask).unsqueeze(1) * big).min(-1).values  # [B, Pp]
                ep = dpalm.topk(10, dim=1, largest=False).values.mean(1)
                e = e + w_palm * ep.mean()
                if log is not None: log["palm_d"] = ep.mean().item()
            if w_rl:
                ds = []
                for n in ["rfmiddle", "rfdistal", "lfmiddle", "lfdistal"]:
                    lp = _link_points(hm, [n]).float()
                    ds.append((torch.cdist(lp, obj) + (~mask).unsqueeze(1) * big).min(-1).values.min(-1).values)
                erl = torch.relu(torch.stack(ds, 1) - 0.003).mean(1)
                e = e + w_rl * erl.mean()
                if log is not None: log["rl_d"] = erl.mean().item()
        if w_thumb:
            hm = optimizer.hand_model
            c = data["handle_center"].to(optimizer.device).float().unsqueeze(1)
            a = data["handle_axis"].to(optimizer.device).float().unsqueeze(1)
            def contact_centroid(names):
                lp = _link_points(hm, names).float()
                dd = (torch.cdist(lp, obj) + (~mask).unsqueeze(1) * big).min(-1).values      # [B, P]
                w = torch.exp(-(dd / contact_sigma) ** 2) + 1e-4
                cen = (w.unsqueeze(-1) * lp).sum(1) / w.sum(1, keepdim=True)
                return cen, dd.min(-1).values
            th_c, th_d = contact_centroid(["thmiddle", "thdistal"])
            fi_c, _ = contact_centroid(["ffmiddle", "ffdistal", "mfmiddle", "mfdistal", "rfmiddle", "rfdistal", "lfmiddle", "lfdistal"])
            def perp(p):
                v = p - c[:, 0]; return v - (v * a[:, 0]).sum(-1, keepdim=True) * a[:, 0]
            vt, vf = perp(th_c), perp(fi_c)
            cos = (vt * vf).sum(-1) / (vt.norm(dim=-1) * vf.norm(dim=-1) + 1e-6)
            et = torch.relu(th_d - 0.003) + 0.02 * torch.relu(cos + 0.7)
            e = e + w_thumb * et.mean()
            if log is not None: log["th_d"] = th_d.mean().item(); log["th_cos"] = cos.mean().item()
        if w_wrap or w_cnt or w_torque:
            dmin, nn = (d_sp + (~mask).unsqueeze(1) * big).min(-1)          # nearest handle point per surface point
            wc = torch.exp(-(dmin / contact_sigma) ** 2)                      # soft contact weight [B, P]
            if w_wrap:
                c = data["handle_center"].to(optimizer.device).float().unsqueeze(1)
                a = data["handle_axis"].to(optimizer.device).float().unsqueeze(1)
                v = sp - c; v = v - (v * a).sum(-1, keepdim=True) * a
                u = v / (v.norm(dim=-1, keepdim=True) + 1e-6)
                res = (wc.unsqueeze(-1) * u).sum(1).norm(dim=-1) / (wc.sum(1) + 1e-3)
                e = e + w_wrap * res.mean()
                if log is not None: log["wrap"] = res.mean().item()
            if w_cnt:
                dk = (d_kp + (~mask).unsqueeze(1) * big).min(-1).values
                cnt = torch.exp(-(dk / (2 * contact_sigma)) ** 2).sum(1)
                e = e + w_cnt * (dk.shape[1] - cnt).mean()      # positive cost (see the note at E_torque)
                if log is not None: log["cnt"] = cnt.mean().item()
            if w_torque:
                nrm = data["normal"].to(optimizer.device).float()                 # [B, N, 3] outward, model frame
                n_c = torch.gather(nrm, 1, nn.unsqueeze(-1).expand(-1, -1, 3))  # normal at the nearest point
                p0 = data["chuck_point"].to(optimizer.device).float().unsqueeze(1)
                ax = data["chuck_axis"].to(optimizer.device).float().unsqueeze(1)
                m = (torch.cross(sp - p0, -n_c, dim=-1) * ax).sum(-1)            # torque about the chuck axis
                # total (not mean) resisting moment arm over the soft contacts, / 100 contact points: a mean would reward
                # dropping the contacts that do not resist (fewer contacts, weaker grasp)
                resist = (wc * torch.relu(-m)).sum(1) / 100.0                    # [B] metres (per 100 unit forces)
                # DGA's guidance descends |E| (torch.linalg.norm of the objective), so a reward written as "- w * r"
                # flips sign once E < 0 and the term then *reduces* r. Use a cost that stays positive instead.
                e = e + w_torque * (TORQUE_REF - resist).mean()
                if log is not None: log["torque"] = resist.mean().item()
        return e

    optimizer.optimize = optimize
    return optimizer
