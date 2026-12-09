"""Terminal specialization of adsrl.agent.DSRLFixedK / the vendored DSRL.train."""
import math
import torch
from torch import nn
from torch.nn import functional as F

BATCH = 256
LR = 3e-4


def hidden(dim):
    return nn.Sequential(nn.Linear(dim, 64), nn.LayerNorm(64), nn.Tanh(),
                         nn.Linear(64, 64), nn.LayerNorm(64), nn.Tanh())


class Actor(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.latent = hidden(dim)
        self.mean = nn.Linear(64, 2)
        self.log_std = nn.Linear(64, 2)

    def forward(self, obs, deterministic=False):
        h = self.latent(obs)
        mu = self.mean(h)
        if deterministic:
            return mu.tanh()
        log_std = self.log_std(h).clamp(-20, 2)
        eps = torch.randn_like(mu)
        w = (mu + log_std.exp() * eps).tanh()
        log_p = (-.5 * (eps.square() + math.log(2 * math.pi)) - log_std
                 - torch.log(1 - w.square() + 1e-6)).sum(-1)
        return w, log_p


class Twins(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.heads = nn.ModuleList([nn.Sequential(hidden(dim + 2), nn.Linear(64, 1))
                                    for _ in range(2)])

    def forward(self, obs, action):
        x = torch.cat((obs, action), -1)
        return torch.cat([net(x) for net in self.heads], -1)


class Learner:
    def __init__(self, device, dim=7):
        self.device = torch.device(device)
        self.actor = Actor(dim).to(device)
        self.qa = Twins(5).to(device)
        self.qw = Twins(dim).to(device)
        self.log_alpha = nn.Parameter(torch.zeros((), device=device))
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=LR)
        self.opt_qa = torch.optim.Adam(self.qa.parameters(), lr=LR)
        self.opt_qw = torch.optim.Adam(self.qw.parameters(), lr=LR)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=LR)
        self.updates = 0

    def update(self, task, features, replay_action, binary_reward, distill_features,
               distill_task, distill_prepared, decoder):
        w, log_p = self.actor(features)
        alpha = self.log_alpha.detach().exp()
        # Target entropy 0.0 as in the transport configuration.
        alpha_loss = -(self.log_alpha * log_p.detach()).mean()
        self.opt_alpha.zero_grad()
        alpha_loss.backward()
        self.opt_alpha.step()

        qa = self.qa(task, replay_action)
        # Both target values equal the observed binary reward: every chunk is terminal.
        qa_loss = (qa - binary_reward[:, None]).square().mean()
        self.opt_qa.zero_grad()
        qa_loss.backward()
        self.opt_qa.step()

        self.qw.requires_grad_(False)
        actor_loss = (alpha * log_p - self.qw(features, w).min(-1).values).mean()
        self.opt_a.zero_grad()
        actor_loss.backward()
        self.opt_a.step()
        self.qw.requires_grad_(True)

        with torch.no_grad():
            proposal = torch.randn_like(w)  # deliberately NOT clipped to the actor box
            decoded = decoder.decode(distill_prepared, proposal)
            target = self.qa(distill_task, decoded)
        prediction = self.qw(distill_features, proposal)
        # Half the sum of the two separate critic MSEs, not their pooled minimum target.
        qw_loss = F.mse_loss(prediction, target)
        self.opt_qw.zero_grad()
        qw_loss.backward()
        self.opt_qw.step()
        self.updates += 1
        return torch.stack((qa_loss.detach(), actor_loss.detach(), qw_loss.detach(), alpha,
                            proposal.abs().amax(-1).gt(1).float().mean()))

    def checkpoint(self):
        return {**{k: getattr(self, k).state_dict() for k in
                   ("actor", "qa", "qw", "opt_a", "opt_qa", "opt_qw", "opt_alpha")},
                "log_alpha": self.log_alpha.detach(), "updates": self.updates}

    def restore(self, state):
        for k in ("actor", "qa", "qw", "opt_a", "opt_qa", "opt_qw", "opt_alpha"):
            getattr(self, k).load_state_dict(state[k])
        self.log_alpha.data.copy_(state["log_alpha"])
        self.updates = state["updates"]
