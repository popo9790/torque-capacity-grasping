"""RMA (Kumar et al., RSS 2021; Hora, Qi et al., CoRL 2022) for the drill-holding task.

Phase 1 (teacher, trained with PPO by rl/train.py --variant rma_teacher):
    policy obs = [o_t (113), e_t (3: motor torque, friction, mass)]
    z_t = mu(e_t)                    (extrinsics encoder, 8-d)
    a_t = pi([o_t, z_t])
Phase 2 (student, rl/rma_adapt.py): freeze mu and pi, train phi on rollouts of the student itself
    z_hat_t = phi(o_{t-H+1..t}, a_{t-H..t-1})   (H = 30 control steps = 0.5 s)
    loss = || z_hat_t - mu(e_t) ||^2
"""
import torch
import torch.nn as nn
from rsl_rl.modules import ActorCritic

N_BASE = 113   # base policy observation size (see drill_env.py)
N_PRIV = 3     # motor torque, friction, mass
Z_DIM = 8
HIST = 30
N_ACT = 29


def mlp(dims, act=nn.ELU, last_act=False):
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2 or last_act:
            layers.append(act())
    return nn.Sequential(*layers)


class EncodedActor(nn.Module):
    """actor(x) with x = [o, e]: pi([o, mu(e)])."""

    def __init__(self, encoder, body, n_base=N_BASE):
        super().__init__()
        self.encoder, self.body, self.n_base = encoder, body, n_base

    def forward(self, x):
        nb = self.n_base
        return self.body(torch.cat([x[..., :nb], self.encoder(x[..., nb:nb + N_PRIV])], -1))

    def act_with_z(self, o, z):
        return self.body(torch.cat([o, z], -1))


class RMAActorCritic(ActorCritic):
    def __init__(self, num_actor_obs, num_critic_obs, num_actions, **kwargs):
        n_base = num_actor_obs - N_PRIV  # 113 (full obs) or 125 (proprio obs)
        super().__init__(n_base + Z_DIM, num_critic_obs, num_actions, **kwargs)
        self.actor = EncodedActor(mlp([N_PRIV, 64, 64, Z_DIM]), self.actor, n_base)


class AdaptationModule(nn.Module):
    def __init__(self, hist=HIST, n_in=N_BASE + N_ACT):  # n_in = n_base + N_ACT
        super().__init__()
        self.net = mlp([hist * n_in, 512, 256, Z_DIM])

    def forward(self, h):  # h: [N, H, n_in]
        return self.net(h.flatten(1))


def register():
    """Make RMAActorCritic visible to rsl_rl's OnPolicyRunner (it looks classes up by name in its module)."""
    import rsl_rl.runners.on_policy_runner as opr
    opr.RMAActorCritic = RMAActorCritic
