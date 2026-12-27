"""SAC over GR00T's steering noise (fixed k): DSRL-pi0's PixelSACLearner settings, in PyTorch, on frozen features.

Kept from DSRL-pi0 (adsrl_pi0 / jaxrl2 PixelSACLearner as configured in train_adsrl_pi0.sac_kwargs):
  tanh-Gaussian actor with w in [-b, b]; an ensemble of num_qs Q-functions reduced by their MEAN (critic_reduction
  'mean') in both the target and the actor loss; no entropy term in the backup; target networks with tau .005;
  auto temperature with target entropy -dim(w)/2; Adam with actor lr 1e-4, critic / temperature lr 3e-4.
Changed (exp35, logged): the agent sees GR00T's frozen features (policy.FEATURE_DIM) plus x_T instead of a pixel CNN,
through a LayerNorm + MLP (hidden 256, 256) per network. Optional q_bounds (lo, hi) clip the TD target to the feasible
return range (exp35 2026-12-18: without it the critic diverged to Q > 0 on OpenDrawer after 180-275k env steps).
"""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_STD_MIN, LOG_STD_MAX = -20.0, 2.0


def mlp(inp, hidden, out):
    layers, d = [nn.LayerNorm(inp)], inp
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden):
        super().__init__()
        self.net = mlp(obs_dim, hidden, 2 * act_dim)

    def forward(self, obs):
        mean, log_std = self.net(obs).chunk(2, -1)
        return mean, log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)


class Critic(nn.Module):
    """num_qs independent Q-functions, evaluated together (B,) -> (num_qs, B)."""

    def __init__(self, obs_dim, act_dim, hidden, num_qs):
        super().__init__()
        self.qs = nn.ModuleList([mlp(obs_dim + act_dim, hidden, 1) for _ in range(num_qs)])

    def forward(self, obs, act):
        x = torch.cat([obs, act], -1)
        return torch.stack([q(x).squeeze(-1) for q in self.qs])


class SACAgent:
    def __init__(self, obs_dim, act_dim, *, seed, hidden=(256, 256), num_qs=10, magnitude=2.5, discount=0.999,
                 tau=0.005, actor_lr=1e-4, critic_lr=3e-4, temp_lr=3e-4, init_temperature=1.0, q_bounds=None,
                 device="cuda"):
        torch.manual_seed(seed)
        self.device, self.magnitude, self.discount, self.tau = device, magnitude, discount, tau
        self.q_bounds = q_bounds
        self.actor = Actor(obs_dim, act_dim, hidden).to(device)
        self.critic = Critic(obs_dim, act_dim, hidden, num_qs).to(device)
        self.target_critic = copy.deepcopy(self.critic).requires_grad_(False)
        self.log_alpha = torch.tensor(float(np.log(init_temperature)), device=device, requires_grad=True)
        self.target_entropy = -act_dim / 2
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)
        self.temp_opt = torch.optim.Adam([self.log_alpha], lr=temp_lr)
        self.gen = torch.Generator(device=device).manual_seed(seed + 1)
        self.steps = 0

    def _sample(self, obs, deterministic=False, gen=None):
        mean, log_std = self.actor(obs)
        if deterministic:
            return torch.tanh(mean) * self.magnitude, None
        std = log_std.exp()
        u = mean + std * torch.randn(mean.shape, device=mean.device, generator=gen or self.gen)
        a = torch.tanh(u)
        log_p = (-0.5 * ((u - mean) / std) ** 2 - log_std - 0.5 * np.log(2 * np.pi)).sum(-1)
        log_p = log_p - torch.log(self.magnitude * (1 - a.pow(2)) + 1e-6).sum(-1)
        return a * self.magnitude, log_p

    @torch.no_grad()
    def act(self, obs, deterministic=False, gen=None):
        w, _ = self._sample(torch.as_tensor(obs, device=self.device), deterministic, gen)
        return w.cpu().numpy()

    def update(self, b):
        obs, act, rew, mask, nobs = (torch.as_tensor(b[k], device=self.device)
                                     for k in ("obs", "act", "rew", "mask", "next_obs"))
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            na, _ = self._sample(nobs)
            target = rew + self.discount * mask * self.target_critic(nobs, na).mean(0)
            if self.q_bounds is not None:
                target = target.clamp(*self.q_bounds)
        critic_loss = ((self.critic(obs, act) - target) ** 2).mean()
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()
        with torch.no_grad():
            for p, tp in zip(self.critic.parameters(), self.target_critic.parameters()):
                tp.mul_(1 - self.tau).add_(self.tau * p)
        a, log_p = self._sample(obs)
        q = self.critic(obs, a).mean(0)
        actor_loss = (alpha * log_p - q).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()
        entropy = -log_p.detach().mean()
        temp_loss = self.log_alpha.exp() * (entropy - self.target_entropy)
        self.temp_opt.zero_grad()
        temp_loss.backward()
        self.temp_opt.step()
        self.steps += 1
        return dict(critic_loss=float(critic_loss), q=float(q.mean()), entropy=float(entropy),
                    temperature=float(alpha))

    def state_dict(self):
        return dict(actor=self.actor.state_dict(), critic=self.critic.state_dict(),
                    target_critic=self.target_critic.state_dict(), log_alpha=self.log_alpha.detach().cpu(),
                    actor_opt=self.actor_opt.state_dict(), critic_opt=self.critic_opt.state_dict(),
                    temp_opt=self.temp_opt.state_dict(), gen=self.gen.get_state(), steps=self.steps)

    def load_state_dict(self, s):
        self.actor.load_state_dict(s["actor"])
        self.critic.load_state_dict(s["critic"])
        self.target_critic.load_state_dict(s["target_critic"])
        with torch.no_grad():
            self.log_alpha.copy_(s["log_alpha"])
        self.actor_opt.load_state_dict(s["actor_opt"])
        self.critic_opt.load_state_dict(s["critic_opt"])
        self.temp_opt.load_state_dict(s["temp_opt"])
        self.gen.set_state(s["gen"])
        self.steps = s["steps"]


class HybridActor(nn.Module):
    """Shared trunk -> (log pi(k) (B, K), mean (B, K, D), log_std (B, K, D)): a categorical over the flow step and one
    tanh-Gaussian w head per step (adsrl_pi0.agent.HybridPolicy, as a LayerNorm + MLP like Actor)."""

    def __init__(self, obs_dim, act_dim, num_k, hidden):
        super().__init__()
        self.num_k, self.act_dim = num_k, act_dim
        self.net = mlp(obs_dim, hidden, num_k + 2 * num_k * act_dim)

    def forward(self, obs):
        out = self.net(obs)
        K, D = self.num_k, self.act_dim
        logits, mean, log_std = out[:, :K], out[:, K:K + K * D], out[:, K + K * D:]
        return (F.log_softmax(logits, -1), mean.view(-1, K, D),
                log_std.view(-1, K, D).clamp(LOG_STD_MIN, LOG_STD_MAX))


class HybridSACAgent:
    """Adaptive k: hybrid SAC over (k, w), the PyTorch port of adsrl_pi0.agent.HybridPixelSACLearner (exp17), on
    SACAgent's settings (mean of num_qs Qs, no entropy in the backup, tau .005, the same learning rates, optional
    q_bounds TD-target clip).
      critic  Q(s, onehot(k), w); the buffer's action is [onehot(k), w].
      target  (k', w') ~ pi(. | s'), y = r + gamma m Q_targ(s', k', w').
      actor   sum_k pi(k) [a_w log pi(w_k | k) - Q(s, k, w_k)] + a_k sum_k pi(k) log pi(k)  (exact sum over k;
              adsrl_pi0's k_entropy_bias 'keep').
      temperatures  a_w with target entropy -dim(w) / 2, a_k with target rho log K.
    """

    def __init__(self, obs_dim, act_dim, num_k, *, seed, hidden=(256, 256), num_qs=10, magnitude=1.0,
                 discount=0.999, tau=0.005, actor_lr=1e-4, critic_lr=3e-4, temp_lr=3e-4, init_temperature=1.0,
                 rho=0.5, q_bounds=None, device="cuda"):
        torch.manual_seed(seed)
        self.device, self.magnitude, self.discount, self.tau = device, magnitude, discount, tau
        self.num_k, self.act_dim, self.q_bounds = num_k, act_dim, q_bounds
        self.actor = HybridActor(obs_dim, act_dim, num_k, hidden).to(device)
        self.critic = Critic(obs_dim, num_k + act_dim, hidden, num_qs).to(device)
        self.target_critic = copy.deepcopy(self.critic).requires_grad_(False)
        self.log_alpha = torch.tensor(float(np.log(init_temperature)), device=device, requires_grad=True)
        self.log_alpha_k = torch.tensor(float(np.log(init_temperature)), device=device, requires_grad=True)
        self.target_entropy = -act_dim / 2
        self.target_entropy_k = rho * float(np.log(num_k))
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)
        self.temp_opt = torch.optim.Adam([self.log_alpha, self.log_alpha_k], lr=temp_lr)
        self.eye = torch.eye(num_k, device=device)
        self.gen = torch.Generator(device=device).manual_seed(seed + 1)
        self.steps = 0

    def _squashed(self, mean, log_std, deterministic, gen):
        """w = b tanh(u), u ~ N(mean, std); log pi(w) summed over the last dim (SACAgent._sample's formula)."""
        if deterministic:
            return torch.tanh(mean) * self.magnitude, None
        std = log_std.exp()
        u = mean + std * torch.randn(mean.shape, device=mean.device, generator=gen or self.gen)
        a = torch.tanh(u)
        log_p = (-0.5 * ((u - mean) / std) ** 2 - log_std - 0.5 * np.log(2 * np.pi)).sum(-1)
        log_p = log_p - torch.log(self.magnitude * (1 - a.pow(2)) + 1e-6).sum(-1)
        return a * self.magnitude, log_p

    def _sample(self, obs, deterministic=False, gen=None):
        """One (k, w) per row: k index (B,), w (B, D)."""
        log_pk, mean, log_std = self.actor(obs)
        if deterministic:
            k = log_pk.argmax(-1)
        else:
            k = torch.multinomial(log_pk.exp(), 1, generator=gen or self.gen).squeeze(-1)
        rows = torch.arange(len(k), device=k.device)
        w, _ = self._squashed(mean[rows, k], log_std[rows, k], deterministic, gen)
        return k, w

    @torch.no_grad()
    def act(self, obs, deterministic=False, gen=None):
        k, w = self._sample(torch.as_tensor(obs, device=self.device), deterministic, gen)
        return k.cpu().numpy(), w.cpu().numpy()

    def update(self, b):
        obs, act, rew, mask, nobs = (torch.as_tensor(b[k], device=self.device)
                                     for k in ("obs", "act", "rew", "mask", "next_obs"))
        alpha, alpha_k = self.log_alpha.exp().detach(), self.log_alpha_k.exp().detach()
        with torch.no_grad():
            nk, nw = self._sample(nobs)
            target = rew + self.discount * mask * self.target_critic(nobs, torch.cat([self.eye[nk], nw], -1)).mean(0)
            if self.q_bounds is not None:
                target = target.clamp(*self.q_bounds)
        critic_loss = ((self.critic(obs, act) - target) ** 2).mean()
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()
        with torch.no_grad():
            for p, tp in zip(self.critic.parameters(), self.target_critic.parameters()):
                tp.mul_(1 - self.tau).add_(self.tau * p)
        log_pk, mean, log_std = self.actor(obs)
        B, K, D = mean.shape
        w, log_pw = self._squashed(mean, log_std, False, None)  # every head: (B, K, D), (B, K)
        kw = torch.cat([self.eye.expand(B, K, K), w], -1).reshape(B * K, K + D)
        q = self.critic(obs.repeat_interleave(K, 0), kw).mean(0).view(B, K)
        probs = log_pk.exp()
        actor_loss = (probs * (alpha * log_pw - q)).sum(-1).mean() + alpha_k * (probs * log_pk).sum(-1).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()
        entropy = -(probs * log_pw).sum(-1).mean().detach()
        k_entropy = -(probs * log_pk).sum(-1).mean().detach()
        temp_loss = (self.log_alpha.exp() * (entropy - self.target_entropy)
                     + self.log_alpha_k.exp() * (k_entropy - self.target_entropy_k))
        self.temp_opt.zero_grad()
        temp_loss.backward()
        self.temp_opt.step()
        self.steps += 1
        pk = probs.mean(0).detach().cpu().numpy()
        return dict(critic_loss=float(critic_loss), q=float((probs * q).sum(-1).mean()), entropy=float(entropy),
                    k_entropy=float(k_entropy), temperature=float(alpha), k_temperature=float(alpha_k),
                    **{f"pk{j}": float(v) for j, v in enumerate(pk)})

    def state_dict(self):
        return dict(actor=self.actor.state_dict(), critic=self.critic.state_dict(),
                    target_critic=self.target_critic.state_dict(), log_alpha=self.log_alpha.detach().cpu(),
                    log_alpha_k=self.log_alpha_k.detach().cpu(), actor_opt=self.actor_opt.state_dict(),
                    critic_opt=self.critic_opt.state_dict(), temp_opt=self.temp_opt.state_dict(),
                    gen=self.gen.get_state(), steps=self.steps)

    def load_state_dict(self, s):
        self.actor.load_state_dict(s["actor"])
        self.critic.load_state_dict(s["critic"])
        self.target_critic.load_state_dict(s["target_critic"])
        with torch.no_grad():
            self.log_alpha.copy_(s["log_alpha"])
            self.log_alpha_k.copy_(s["log_alpha_k"])
        self.actor_opt.load_state_dict(s["actor_opt"])
        self.critic_opt.load_state_dict(s["critic_opt"])
        self.temp_opt.load_state_dict(s["temp_opt"])
        self.gen.set_state(s["gen"])
        self.steps = s["steps"]


class ReplayBuffer:
    def __init__(self, capacity, obs_dim, act_dim, seed):
        self.obs = np.zeros((capacity, obs_dim), np.float16)
        self.next_obs = np.zeros((capacity, obs_dim), np.float16)
        self.act = np.zeros((capacity, act_dim), np.float32)
        self.rew = np.zeros(capacity, np.float32)
        self.mask = np.zeros(capacity, np.float32)
        self.n, self.capacity = 0, capacity
        self.rng = np.random.default_rng(seed)

    def insert(self, o, a, r, m, no):
        i = self.n % self.capacity
        self.obs[i], self.act[i], self.rew[i], self.mask[i], self.next_obs[i] = o, a, r, m, no
        self.n += 1

    def __len__(self):
        return min(self.n, self.capacity)

    def sample(self, batch):
        idx = self.rng.integers(0, len(self), batch)
        return dict(obs=self.obs[idx].astype(np.float32), act=self.act[idx], rew=self.rew[idx], mask=self.mask[idx],
                    next_obs=self.next_obs[idx].astype(np.float32))

    def state(self):
        m = len(self)
        return dict(obs=self.obs[:m], next_obs=self.next_obs[:m], act=self.act[:m], rew=self.rew[:m],
                    mask=self.mask[:m], n=self.n, rng=self.rng.bit_generator.state)

    def load(self, s):
        m = len(s["obs"])
        self.obs[:m], self.next_obs[:m], self.act[:m] = s["obs"], s["next_obs"], s["act"]
        self.rew[:m], self.mask[:m], self.n = s["rew"], s["mask"], s["n"]
        self.rng.bit_generator.state = s["rng"]
