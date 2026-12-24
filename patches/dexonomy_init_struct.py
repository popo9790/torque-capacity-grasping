"""Exp W ("approach 1"): torque-resisting structure inside Dexonomy's initialisation, with the finger joints free.

After the original rigid template matching and init filters, the kept candidates are optimised over the hand pose AND the
finger joint angles (starting from the template's), before Dexonomy's grasp stage closes the fingers:
  dist     the template contacts on the object surface, normals aligned (as the original matcher), contacts not inside
  pen      skeleton points (dexonomy skeleton.yaml segments, sampled) outside the object by link_radius
  self     skeleton points of different chains (and palm vs non-root links) at least 2 x link_radius apart
  reg      joint limits; |dq| / dq_scale, translation / 10 mm, rotation / 0.2 rad (stay near the template's grasp type)
  span     axial spread of the finger-chain contacts along the handle (lever arm against the tilting moment)
  couple   min(M+, M-): moments about the torque axis of unit pushes into the object at the contacts (both directions)
  root     the dist term of non-leaf finger-chain contacts x root_w
All hand-agnostic (chains / leaves from the kinematic tree, geometry from the scene task: handle_axis, handle_center,
torque_axis). A candidate whose result has a contact off the surface (> pos_thre) or penetrates keeps its original pose.
"""
import logging
import numpy as np
import torch
import mujoco
import yaml


def _quat2mat(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).view(*q.shape[:-1], 3, 3)


def _axis_angle(v):
    th = v.norm(dim=-1, keepdim=True).clamp(min=1e-9); k = v / th; K = torch.zeros(*v.shape[:-1], 3, 3, device=v.device)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0], K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -k[..., 2], k[..., 1], k[..., 2], -k[..., 0], -k[..., 1], k[..., 0]
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    return torch.eye(3, device=v.device) + s * K + (1 - c) * (K @ K)


class TorchHandFK:
    """differentiable forward kinematics of a MuJoCo hand (hinge joints, hand at the origin as in Dexonomy's vis env)."""

    def __init__(self, xml_path, device):
        m = mujoco.MjModel.from_xml_path(xml_path); self.m = m; self.device = device
        self.names = [m.body(i).name for i in range(m.nbody)]; self.parent = m.body_parentid.tolist()
        self.bpos = torch.tensor(m.body_pos, dtype=torch.float32, device=device)
        self.bR = _quat2mat(torch.tensor(m.body_quat, dtype=torch.float32, device=device))
        self.jnt = {}   # body -> list of (joint index, axis, pos)
        for j in range(m.njnt):
            assert m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE, "only hinge joints"
            self.jnt.setdefault(int(m.jnt_bodyid[j]), []).append((j, torch.tensor(m.jnt_axis[j], dtype=torch.float32, device=device),
                                                                  torch.tensor(m.jnt_pos[j], dtype=torch.float32, device=device)))
        self.lo = torch.tensor(m.jnt_range[:, 0], dtype=torch.float32, device=device); self.hi = torch.tensor(m.jnt_range[:, 1], dtype=torch.float32, device=device)
        anc = np.zeros((m.nbody, m.njnt), bool)        # anc[b, j]: joint j moves body b (on b or an ancestor)
        for b in range(m.nbody):
            p = b
            while p > 0:
                for j, _, _ in self.jnt.get(p, []):
                    anc[b, j] = True
                p = self.parent[p]
        self.anc = torch.tensor(anc, device=device)
        self.jaxis = torch.zeros(m.njnt, 3); self.janchor = torch.zeros(m.njnt, 3)

    def __call__(self, q, joints=False):
        """q [N, J] -> R [N, nb, 3, 3], t [N, nb, 3] (body frames in the hand frame); joints=True also returns the joint
        axes and anchors in the hand frame [N, J, 3] each (for contact Jacobians: axis x (p - anchor))"""
        N = q.shape[0]; R = [None] * len(self.names); t = [None] * len(self.names); JA, JP = {}, {}
        R[0] = torch.eye(3, device=self.device).expand(N, 3, 3); t[0] = torch.zeros(N, 3, device=self.device)
        for b in range(1, len(self.names)):
            p = self.parent[b]; Rb = R[p] @ self.bR[b]; tb = t[p] + torch.einsum("nij,j->ni", R[p], self.bpos[b])
            for j, ax, jp in self.jnt.get(b, []):
                JA[j] = torch.einsum("nij,j->ni", Rb, ax); JP[j] = tb + torch.einsum("nij,j->ni", Rb, jp)
                Rj = _axis_angle(ax * q[:, j:j + 1]); off = torch.einsum("nij,j->ni", Rb, jp) - torch.einsum("nij,nj->ni", Rb, torch.einsum("nij,j->ni", Rj, jp))
                Rb = Rb @ Rj; tb = tb + off
            R[b], t[b] = Rb, tb
        if joints:
            return torch.stack(R, 1), torch.stack(t, 1), torch.stack([JA[j] for j in range(len(JA))], 1), torch.stack([JP[j] for j in range(len(JP))], 1)
        return torch.stack(R, 1), torch.stack(t, 1)


# per-joint motor torque limits [N m] (copied from rl/common.py: SHADOW_EFFORT, ALLEGRO / LEAP / DEX3_EFFORT, MANO_EFFORT)
TORQUE_LIMITS = {
    "shadow": {"WRJ2": 4.785, "WRJ1": 2.175, "(FF|MF|RF|LF)J(2|1)": 0.7245, "(FF|MF|RF)J(4|3)": 0.9, "LFJ(5|4|3)": 0.9,
               "THJ5": 2.3722, "THJ4": 1.45, "THJ(3|2)": 0.99, "THJ1": 0.81},
    "allegro": {".*": 0.7}, "leap": {".*": 0.6}, "unitree_g1": {".*": 0.76},
    "mano": {"j_(index|middle|ring|pinky)1y": 0.6, "j_(index|middle|ring|pinky)1x": 2.8, "j_(index|middle|ring|pinky)2": 1.5,
             "j_(index|middle|ring|pinky)3": 0.6, "j_thumb1[yz]": 4.0, "j_thumb2": 3.0, "j_thumb3": 1.2}}


def _cap_matrices(cp, cn, Jc, tq, hc, mu, E):
    """LP matrices of the torque capacity (as tools/torque_capacity_hf.py) for a batch: cp, cn [N, k, 3] contacts and inward
    normals, Jc [N, k, 3, J] contact Jacobians. Returns A_eq [N, 6, kE] (force + moment of each friction-pyramid edge) and
    A_jt [N, J, kE] (joint torques per unit edge force)."""
    N, k, _ = cp.shape; ref = torch.where((cn[..., :1].abs() < 0.9), torch.tensor([1.0, 0, 0], device=cp.device), torch.tensor([0, 1.0, 0], device=cp.device))
    t1 = torch.nn.functional.normalize(torch.cross(cn, ref, dim=-1), dim=-1); t2 = torch.cross(cn, t1, dim=-1)
    a = torch.arange(E, device=cp.device) * (2 * np.pi / E)
    D = cn[:, :, None] + mu * (torch.cos(a)[None, None, :, None] * t1[:, :, None] + torch.sin(a)[None, None, :, None] * t2[:, :, None])   # [N,k,E,3]
    mom = torch.cross((cp - hc)[:, :, None].expand_as(D), D, dim=-1)
    A_eq = torch.cat([D, mom], -1).reshape(N, k * E, 6).transpose(1, 2)
    A_jt = torch.einsum("nkcj,nkec->njke", Jc, D).reshape(N, Jc.shape[-1], k * E)
    return A_eq, A_jt


def _cap_solve(A_eq, A_jt, W, tq, tmax):
    """both directions; returns tau (min), and for the limiting direction x*, eq / joint duals (scipy marginals = d f*/d b,
    f = -tau) for the envelope-theorem gradient"""
    from scipy.optimize import linprog
    J, nv = A_jt.shape[0], A_eq.shape[1] + 1; best = None
    for sg in (1.0, -1.0):
        Ae = np.zeros((6, nv)); Ae[:, :-1] = A_eq; Ae[3:, -1] = sg * tq
        Au = np.zeros((2 * J, nv)); Au[:J, :-1] = A_jt; Au[J:, :-1] = -A_jt
        be = np.r_[-W, 0, 0, 0]; bu = np.r_[tmax, tmax]; c = np.zeros(nv); c[-1] = -1.0
        r = linprog(c, A_ub=Au, b_ub=bu, A_eq=Ae, b_eq=be, bounds=[(0, None)] * (nv - 1) + [(0, 50)], method="highs")
        if r.status != 0:
            return 0.0, None
        tau = float(r.x[-1])
        if best is None or tau < best[0]:
            best = (tau, r.x.copy(), r.eqlin.marginals.copy(), r.ineqlin.marginals.copy(), sg)
    return best[0], best[1:]


def hand_chains(m):
    names = [m.body(i).name for i in range(m.nbody)]; palm = [i for i, n in enumerate(names) if "palm" in n][0]
    kids = {i: [j for j in range(m.nbody) if m.body_parentid[j] == i and j != i] for i in range(m.nbody)}
    below = lambda i: sum(int(m.body_geomnum[j]) + below(j) for j in kids[i])
    chain, leaf = {}, {}
    for c, r in enumerate(kids[palm]):
        st = [r]
        while st:
            b = st.pop(); chain[b] = c; leaf[b] = int(m.body_geomnum[b]) > 0 and below(b) == 0; st += kids[b]
    return palm, chain, leaf, kids


class StructJointRefiner:
    def __init__(self, cfg, xml_path, skt_path, coll_env, device):
        self.cfg = dict(cfg); self.coll_env = coll_env; self.device = device
        self.fk = TorchHandFK(xml_path, device); m = self.fk.m
        self.palm, self.chain, self.leaf, self.kids = hand_chains(m)
        skt = yaml.safe_load(open(skt_path)); P, B = [], []
        for name, segs in skt.items():
            if name not in self.fk.names:
                continue
            for s in segs:
                a, b = np.array(s[:3], float), np.array(s[3:], float)
                for f in np.linspace(0, 1, 4):
                    P.append(a + f * (b - a)); B.append(self.fk.names.index(name))
        self.skt_p = torch.tensor(np.array(P), dtype=torch.float32, device=device); self.skt_b = torch.tensor(B, device=device)
        ch = np.array([self.chain.get(int(b), -1) for b in B])
        # pairs of skeleton points to keep apart: different chains, or palm vs a non-root chain link
        root = {int(r) for r in self.kids[self.palm]}
        cand = np.array([[i, j] for i in range(len(B)) for j in range(i + 1, len(B))
                         if (ch[i] >= 0 and ch[j] >= 0 and ch[i] != ch[j]) or
                         ((ch[i] < 0) != (ch[j] < 0) and (B[i] if ch[i] >= 0 else B[j]) not in root)])
        self.pairs = torch.tensor(cand, device=device) if len(cand) else None
        hk = next((h for h in TORQUE_LIMITS if f"/{h}/" in xml_path), None)
        import re as _re
        self.tmax = np.array([next((v for k_, v in TORQUE_LIMITS[hk].items() if _re.search(k_, m.joint(j).name)), 1.0) for j in range(m.njnt)]) if hk else np.ones(m.njnt)
        logging.info(f"init joint-structure refiner: hand {hk}, torque limits {np.round(self.tmax, 2).tolist()}; {len(B)} skeleton points, {0 if self.pairs is None else len(self.pairs)} self-collision pairs, "
                     f"chains {len(self.kids[self.palm])}, cfg {self.cfg}")

    def _query_by_object(self, p_o):
        """Dexonomy's query_point takes [n_objects_loaded, h, n, 3] (mesh = flat index // (h n)): pad the candidates per
        object (self._oid) and scatter back."""
        nb = int(self.coll_env._col_mesh.shape[0]); oid = self._oid; N, k, _ = p_o.shape
        cnt = torch.bincount(oid, minlength=nb); M = int(cnt.max()); slot = torch.zeros_like(oid)
        for o in range(nb):
            mk = oid == o; slot[mk] = torch.arange(int(mk.sum()), device=oid.device)
        buf = p_o.new_zeros(nb, M, k, 3); buf = buf.index_put((oid, slot), p_o)
        cp, cn = self.coll_env.query_point(buf)
        return cp[oid, slot], cn[oid, slot]

    def _obj_query(self, p_w, obj_pose, obj_scale):
        """signed distance (outside > 0), closest point and normal in the world frame, for points [N, k, 3]"""
        R = _quat2mat(obj_pose[:, 3:]); t = obj_pose[:, :3]; s = obj_scale.view(-1, 1, 3)
        p_o = torch.einsum("nji,nkj->nki", R, p_w - t[:, None]) / s
        cp_o, cn_o = self._query_by_object(p_o)
        cp_w = torch.einsum("nij,nkj->nki", R, cp_o * s) + t[:, None]; cn_w = torch.einsum("nij,nkj->nki", R, cn_o)
        return -((p_w - cp_w) * cn_w).sum(-1), cp_w, cn_w      # Dexonomy's query normals point INTO the object

    def refine(self, data, tmpl_sample, scene_task):
        c = self.cfg; dev = self.device; N = data["grasp_pose"].shape[0]
        if N == 0:
            return data
        self._oid = data["obj_id"].long()
        names = list(tmpl_sample["hand_cbody"]); bid = torch.tensor([self.fk.names.index(n) for n in names], device=dev)
        chm = torch.tensor([self.chain.get(int(b), -1) >= 0 for b in bid], device=dev)
        nonleaf = torch.tensor([int(b) in self.chain and not self.leaf[int(b)] for b in bid], device=dev)
        wd = torch.ones(len(names), device=dev); wd[nonleaf] = float(c.get("root_w", 1.0))
        a = torch.tensor(np.asarray(scene_task["handle_axis"], np.float32), device=dev); a = a / a.norm()
        tq = torch.tensor(np.asarray(scene_task.get("torque_axis", [1.0, 0, 0]), np.float32), device=dev); tq = tq / tq.norm()
        hc = torch.tensor(np.asarray(scene_task.get("handle_center", [0.0, 0, 0]), np.float32), device=dev)
        pose0 = data["grasp_pose"]; R0 = _quat2mat(pose0[:, 3:]); t0 = pose0[:, :3]; q0 = data["grasp_qpos"].float()
        with torch.no_grad():   # contacts in their body frames at the start
            Rb, tb = self.fk(q0); Rc, tc = R0[:, None] @ Rb[:, bid], torch.einsum("nij,nkj->nki", R0, tb[:, bid]) + t0[:, None]
            cw = data["hand_cpn_w"]
            cb_p = torch.einsum("nkji,nkj->nki", Rc, cw[..., :3] - tc); cb_n = torch.einsum("nkji,nkj->nki", Rc, cw[..., 3:])
        dq = torch.zeros_like(q0, requires_grad=True); dr = torch.zeros(N, 3, device=dev, requires_grad=True); dt = torch.zeros(N, 3, device=dev, requires_grad=True)
        opt = torch.optim.Adam([{"params": [dq], "lr": float(c.get("lr_q", 1e-2))}, {"params": [dr, dt], "lr": float(c.get("lr_pose", 2e-3))}])
        rl = float(c.get("link_radius", 0.008)); tau = 0.003; S = None

        def evaluate(q, R, t):
            Rb, tb = self.fk(q); Rc = R[:, None] @ Rb[:, bid]; tc = torch.einsum("nij,nkj->nki", R, tb[:, bid]) + t[:, None]
            cp = torch.einsum("nkij,nkj->nki", Rc, cb_p) + tc; cn = torch.einsum("nkij,nkj->nki", Rc, cb_n)
            sd, cpw, cnw = self._obj_query(cp, data["obj_pose"], data["obj_scale"])
            e_dist = (1000 * ((cpw - cp) ** 2).sum(-1) * wd).mean(-1) + ((cnw - cn) ** 2).sum(-1).mean(-1) + 1000 * (torch.relu(-sd) ** 2).sum(-1) * 100
            Rs = R[:, None] @ Rb[:, self.skt_b]; ts = torch.einsum("nij,nkj->nki", R, tb[:, self.skt_b]) + t[:, None]
            sp = torch.einsum("nkij,kj->nki", Rs, self.skt_p) + ts
            ssd, _, _ = self._obj_query(sp, data["obj_pose"], data["obj_scale"])
            e_pen = 1e4 * (torch.relu(rl - ssd) ** 2).sum(-1)
            e_self = torch.zeros(N, device=dev)
            if self.pairs is not None:
                dd = (sp[:, self.pairs[:, 0]] - sp[:, self.pairs[:, 1]]).norm(dim=-1); e_self = 1e4 * (torch.relu(2 * rl - dd) ** 2).sum(-1)
            ax = ((cp - hc) * a).sum(-1)
            span = tau * (torch.logsumexp(torch.where(chm, ax, torch.full_like(ax, -1e3)) / tau, -1) + torch.logsumexp(torch.where(chm, -ax, torch.full_like(ax, -1e3)) / tau, -1))
            mom = (torch.cross(cp - hc, -cn, dim=-1) * tq).sum(-1)
            Mp = tau * torch.logsumexp(torch.where(chm, torch.relu(mom), torch.full_like(mom, -1e3)) / tau, -1)
            Mn = tau * torch.logsumexp(torch.where(chm, torch.relu(-mom), torch.full_like(mom, -1e3)) / tau, -1)
            cpl = -tau * torch.logsumexp(-torch.stack([Mp, Mn], -1) / tau, -1)
            return e_dist, e_pen, e_self, span, cpl, sd, ssd, cp, cn, cpw, cnw

        w_cap = float(c.get("w_cap", 0.0)); mu = float(c.get("mu", 1.0)); Ecap = int(c.get("edges", 8)); every = int(c.get("cap_every", 10))
        Wg = float(c.get("mass", 0.895)) * 9.81 * np.asarray(c.get("gravity_dir", [0.0, -1.0, 0.0]), float)
        tq_np = tq.cpu().numpy(); cap_state = {}

        def contact_jac(q, R, t):
            Rb, tb, ja, jp = self.fk(q, joints=True); Rc = R[:, None] @ Rb[:, bid]; tc = torch.einsum("nij,nkj->nki", R, tb[:, bid]) + t[:, None]
            cp = torch.einsum("nkij,nkj->nki", Rc, cb_p) + tc
            aw = torch.einsum("nij,nkj->nki", R, ja); pw = torch.einsum("nij,nkj->nki", R, jp) + t[:, None]
            Jc = torch.cross(aw[:, None].expand(-1, cp.shape[1], -1, -1), cp[:, :, None] - pw[:, None], dim=-1)      # [N,k,J,3]
            Jc = Jc * self.fk.anc[bid][None, :, :, None]
            return cp, Jc.transpose(-1, -2)                                                                            # [N,k,3,J]

        def cap_update(q, R, t):
            with torch.no_grad():
                cp, Jc = contact_jac(q, R, t); _, _, cnw = self._obj_query(cp, data["obj_pose"], data["obj_scale"])
                A_eq, A_jt = _cap_matrices(cp, cnw, Jc, tq, hc, mu, Ecap)
            Ae, Aj = A_eq.cpu().numpy(), A_jt.cpu().numpy(); taus = np.zeros(N); X = torch.zeros(N, Ae.shape[2], device=dev)
            Ye = torch.zeros(N, 6, device=dev); Yj = torch.zeros(N, Aj.shape[1], device=dev); ok = torch.zeros(N, dtype=torch.bool, device=dev)
            for n in range(N):
                tau, sol = _cap_solve(Ae[n], Aj[n], Wg, tq_np, self.tmax); taus[n] = tau
                if sol is not None:
                    x, ye, yu, sg = sol; X[n] = torch.tensor(x[:-1], device=dev); Ye[n] = torch.tensor(ye, device=dev)
                    J_ = Aj.shape[1]; Yj[n] = torch.tensor(yu[:J_] - yu[J_:], device=dev); ok[n] = True
            cap_state.update(X=X, Ye=Ye, Yj=Yj, ok=ok); return taus

        def cap_term(q, R, t):
            cp, Jc = contact_jac(q, R, t); _, _, cnw = self._obj_query(cp, data["obj_pose"], data["obj_scale"])
            A_eq, A_jt = _cap_matrices(cp, cnw, Jc, tq, hc, mu, Ecap)
            f = -(cap_state["Ye"] * torch.einsum("nrv,nv->nr", A_eq, cap_state["X"])).sum(-1) - (cap_state["Yj"] * torch.einsum("njv,nv->nj", A_jt, cap_state["X"])).sum(-1)
            return torch.where(cap_state["ok"], f, torch.zeros_like(f))          # envelope theorem: grad f = d(-tau*)/d theta

        with torch.no_grad():
            r0 = evaluate(q0, R0, t0); span0, cpl0 = r0[3], r0[4]
            logging.info(f"init joint-structure START: e_dist {float(r0[0].median()):.4g} e_pen {float(r0[1].median()):.4g} e_self {float(r0[2].median()):.4g} | "
                         f"contact offset max median {float((r0[9] - r0[7]).norm(dim=-1).amax(-1).median()) * 1000:.2f} mm, contact sd min median {float(r0[5].amin(-1).median()) * 1000:.2f} mm, "
                         f"skeleton sd min median {float(r0[6].amin(-1).median()) * 1000:.2f} mm")
        cap0 = cap_update(q0, R0, t0) if w_cap > 0 else None
        S = float(c.get("span_ref", 0.0)) or float(span0.median()) * 1.5
        for it in range(int(c.get("steps", 200))):
            q = q0 + dq; R = R0 @ _axis_angle(dr); t = t0 + dt
            e_dist, e_pen, e_self, span, cpl, *_ = evaluate(q, R, t)
            e_reg = (dq / float(c.get("dq_scale", 0.5))).pow(2).sum(-1) + (dt / 0.01).pow(2).sum(-1) + (dr / 0.2).pow(2).sum(-1) \
                + 100 * (torch.relu(self.fk.lo - q) ** 2 + torch.relu(q - self.fk.hi) ** 2).sum(-1)
            e_st = float(c.get("w_span", 0)) * torch.relu(S - span).pow(2) / S ** 2 + float(c.get("w_couple", 0)) * torch.relu(S / 2 - cpl).pow(2) / S ** 2
            if w_cap > 0:
                if it > 0 and it % every == 0:
                    cap_update(q.detach(), R.detach(), t.detach())
                e_st = e_st + w_cap * cap_term(q, R, t)
            loss = (e_dist + e_pen + e_self + 0.01 * e_reg + e_st).sum()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            q = (q0 + dq).clamp(self.fk.lo, self.fk.hi); R = R0 @ _axis_angle(dr); t = t0 + dt
            e_dist, e_pen, e_self, span, cpl, sd, ssd, cp, cn, cpw, cnw = evaluate(q, R, t)
            off0 = (r0[9] - r0[7]).norm(dim=-1).amax(-1)        # accept only if not worse than the original candidate
            f1 = (cpw - cp).norm(dim=-1).amax(-1) > torch.clamp(off0, min=float(c.get("pos_thre", 0.002))) + 0.001
            f2 = sd.amin(-1) < torch.clamp(r0[5].amin(-1), max=0.0) - 0.001; f3 = ssd.amin(-1) < torch.clamp(r0[6].amin(-1), max=0.0) - 0.001
            off = f1 | f2 | f3; ok = ~off
            if w_cap > 0:
                cap1 = cap_update(q, R, t)
                logging.info(f"init joint-structure capacity: median {np.median(cap0):.3f} -> {np.median(cap1):.3f} N m (all), accepted "
                             f"{np.median(cap0[ok.cpu().numpy()]) if ok.any() else float('nan'):.3f} -> {np.median(cap1[ok.cpu().numpy()]) if ok.any() else float('nan'):.3f}")
            logging.info(f"init joint-structure END: e_dist {float(e_dist.median()):.4g} e_pen {float(e_pen.median()):.4g} e_self {float(e_self.median()):.4g} | "
                         f"rejected: contact off surface {int(f1.sum())}, contact inside {int(f2.sum())}, skeleton inside {int(f3.sum())}")
            ok = ~off
            logging.info(f"init joint-structure refine: {N} candidates, accepted {int(ok.sum())}; span median {float(span0.median()):.4f} -> "
                         f"{float(span[ok].median()) if ok.any() else float('nan'):.4f} m, couple {float(cpl0.median()):.4f} -> "
                         f"{float(cpl[ok].median()) if ok.any() else float('nan'):.4f} m, max |dq| median {float((q - q0).abs().amax(-1).median()):.3f} rad")
            quat = torch.tensor(np.array([np.roll(mujoco_mat2quat(Ri), 0) for Ri in R.cpu().numpy()]), dtype=torch.float32, device=dev)
            new_pose = torch.cat([t, quat], -1)
            data["grasp_pose"] = torch.where(ok[:, None], new_pose, pose0)
            data["grasp_qpos"] = torch.where(ok[:, None], q, q0).to(data["grasp_qpos"].dtype)
            data["hand_cpn_w"] = torch.where(ok[:, None, None], torch.cat([cp, cn], -1), data["hand_cpn_w"])
            data["obj_cp_w"] = torch.where(ok[:, None, None], cpw, data["obj_cp_w"]); data["obj_cn_w"] = torch.where(ok[:, None, None], cnw, data["obj_cn_w"])
            data["st_refined"] = ok
        return data


def mujoco_mat2quat(Rm):
    q = np.zeros(4); mujoco.mju_mat2Quat(q, np.asarray(Rm, np.float64).reshape(-1)); return q
