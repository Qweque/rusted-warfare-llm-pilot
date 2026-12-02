"""PPO actor-critic for the macro RTS environment.

A single policy plays both sides (self-play).  Observations are canonicalised
by the environment, so sharing weights between sides is sound.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

GRID = 8
SCALARS = 24  # 2 global + 8 own building counts + 8 enemy + 4 army + 2 losses


class ActorCritic(nn.Module):
    def __init__(self, hidden: int = 128, n_scalars: int = SCALARS,
                 in_channels: int = 5, produce_classes: int = 0,
                 econ_classes: int = 9):
        super().__init__()
        # The real-game observation carries more than the simulator's 24
        # scalars / 5 planes (weapon reach, air, health, income).  Sizes are
        # explicit so training can build the matching net and loading a
        # checkpoint can recover them (``from_state_dict``).
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.Flatten(),
        )
        self.grid_fc = nn.Linear(32 * GRID * GRID, 128)
        self.scalar_fc = nn.Sequential(nn.Linear(n_scalars, 64), nn.ReLU())
        self.trunk = nn.Sequential(nn.Linear(192, hidden), nn.ReLU())
        # 0 none, 1 extractor, 2 factory, 3 turret, 4-6 upgrades,
        # 7 air factory, 8 mech factory, 9 repair bay.
        self.econ = nn.Linear(hidden, econ_classes)
        # 0 none, 1 tank, 2 artillery, 3 attack, 4 defend, 5 air + ground,
        # 6 scout.  Air is the hull the real AI uses to decide the match.
        self.army = nn.Linear(hidden, 7)
        # Real-game teacher data needs a third, independent decision: the
        # built-in AI keeps its factories busy while it attacks, so a single
        # head that folds production into the stance can never learn "produce
        # while pushing" - and a student with no army always labels itself
        # "nothing" (measured: the Impossible AI's stance labels are 86%
        # attack while its queues are continuously full).  The simulator has
        # no such head (0 classes) and keeps the three-output forward.
        self.produce = nn.Linear(hidden, produce_classes) if produce_classes else None
        self.value = nn.Linear(hidden, 1)

    @classmethod
    def from_state_dict(cls, state):
        """Build the architecture a checkpoint was trained with."""
        n_scalars = int(state["scalar_fc.0.weight"].shape[1])
        in_channels = int(state["conv.0.weight"].shape[1])
        hidden = int(state["trunk.0.weight"].shape[0])
        produce_classes = 0
        if "produce.weight" in state:
            produce_classes = int(state["produce.weight"].shape[0])
        econ_classes = int(state["econ.weight"].shape[0])
        return cls(hidden=hidden, n_scalars=n_scalars,
                   in_channels=in_channels, produce_classes=produce_classes,
                   econ_classes=econ_classes)

    def forward(self, scalars, grid):
        g = self.grid_fc(self.conv(grid))
        s = self.scalar_fc(scalars)
        h = self.trunk(torch.cat([g, s], dim=-1))
        if self.produce is None:
            return self.econ(h), self.army(h), self.value(h).squeeze(-1)
        return (self.econ(h), self.army(h), self.produce(h),
                self.value(h).squeeze(-1))


def to_tensors(obs, device):
    scalars = torch.as_tensor(obs["scalars"], dtype=torch.float32, device=device).unsqueeze(0)
    grid = torch.as_tensor(obs["grid"], dtype=torch.float32, device=device).unsqueeze(0)
    return scalars, grid


@torch.no_grad()
def act(net, obs, device):
    """Sample one macro action; the tuple grows by ``produce`` when present."""
    scalars, grid = to_tensors(obs, device)
    out = net(scalars, grid)
    logits_e, logits_a, value = out[0], out[1], out[-1]
    dist_e = Categorical(logits=logits_e)
    dist_a = Categorical(logits=logits_a)
    econ = dist_e.sample()
    army = dist_a.sample()
    logp = dist_e.log_prob(econ) + dist_a.log_prob(army)
    if len(out) == 4:
        dist_p = Categorical(logits=out[2])
        produce = dist_p.sample()
        logp = logp + dist_p.log_prob(produce)
        return ((int(econ.item()), int(army.item()), int(produce.item())),
                float(logp.item()), float(value.item()))
    return (int(econ.item()), int(army.item())), float(logp.item()), float(value.item())


@torch.no_grad()
def value_of(net, obs, device):
    scalars, grid = to_tensors(obs, device)
    value = net(scalars, grid)[-1]
    return float(value.item())


class Rollout:
    def __init__(self):
        self.scalars = []
        self.grid = []
        self.actions = []
        self.logp = []
        self.values = []
        self.rewards = []
        self.dones = []

    def add(self, obs, action, logp, value, reward, done):
        self.scalars.append(obs["scalars"])
        self.grid.append(obs["grid"])
        self.actions.append(action)
        self.logp.append(logp)
        self.values.append(value)
        self.rewards.append(reward)
        self.dones.append(done)

    def __len__(self):
        return len(self.rewards)

    def tensors(self, last_value, device, gamma=0.995, lam=0.95):
        rewards = torch.as_tensor(self.rewards, dtype=torch.float32)
        values = torch.as_tensor(self.values, dtype=torch.float32)
        dones = torch.as_tensor(self.dones, dtype=torch.float32)
        advantages = torch.zeros_like(rewards)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            next_value = last_value if t == len(rewards) - 1 else values[t + 1]
            nonterminal = 1.0 - dones[t].item()
            delta = rewards[t] + gamma * next_value * nonterminal - values[t]
            gae = delta + gamma * lam * nonterminal * gae
            advantages[t] = gae
        returns = advantages + values
        return {
            "scalars": torch.as_tensor(np.array(self.scalars), dtype=torch.float32, device=device),
            "grid": torch.as_tensor(np.array(self.grid), dtype=torch.float32, device=device),
            "actions": torch.as_tensor(self.actions, dtype=torch.long, device=device),
            "logp": torch.as_tensor(self.logp, dtype=torch.float32, device=device),
            "values": values.to(device),
            "advantages": advantages.to(device),
            "returns": returns.to(device),
        }


def _kl_to_reference(logits, ref_logits):
    logp = torch.log_softmax(logits, dim=-1)
    logq = torch.log_softmax(ref_logits, dim=-1)
    return (logp.exp() * (logp - logq)).sum(-1).mean()


def update(net, optimizer, batch, device, epochs=4, minibatch=256, clip=0.2,
           ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5,
           ref_net=None, kl_coef=0.0):
    n = batch["scalars"].shape[0]
    adv = batch["advantages"]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0,
             "kl": 0.0, "updates": 0}
    # Anchor to the starting policy so PPO fine-tuning cannot wander away
    # from the BC prior (observed: entropy 1.0 -> 2.7 within 50 iterations).
    ref_logits = None
    if ref_net is not None and kl_coef > 0.0:
        with torch.no_grad():
            ref_out = ref_net(batch["scalars"], batch["grid"])
        ref_logits = (ref_out[0], ref_out[1],
                      ref_out[2] if net.produce is not None else None)
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, minibatch):
            idx = perm[start:start + minibatch]
            out = net(batch["scalars"][idx], batch["grid"][idx])
            logits_e, logits_a = out[0], out[1]
            value = out[-1]
            dist_e = Categorical(logits=logits_e)
            dist_a = Categorical(logits=logits_a)
            actions = batch["actions"][idx]
            logp = dist_e.log_prob(actions[:, 0]) + dist_a.log_prob(actions[:, 1])
            entropy = dist_e.entropy().mean() + dist_a.entropy().mean()
            if net.produce is not None:
                dist_p = Categorical(logits=out[2])
                logp = logp + dist_p.log_prob(actions[:, 2])
                entropy = entropy + dist_p.entropy().mean()
            ratio = torch.exp(logp - batch["logp"][idx])
            a = adv[idx]
            pg1 = ratio * a
            pg2 = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * a
            policy_loss = -torch.min(pg1, pg2).mean()
            value_loss = 0.5 * ((value - batch["returns"][idx]) ** 2).mean()
            kl = torch.zeros((), device=device)
            if ref_logits is not None:
                kl = _kl_to_reference(logits_e, ref_logits[0][idx])
                kl = kl + _kl_to_reference(logits_a, ref_logits[1][idx])
                if net.produce is not None:
                    kl = kl + _kl_to_reference(out[2], ref_logits[2][idx])
            loss = (policy_loss + vf_coef * value_loss
                    - ent_coef * entropy + kl_coef * kl)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm)
            optimizer.step()
            stats["policy_loss"] += float(policy_loss.item())
            stats["value_loss"] += float(value_loss.item())
            stats["entropy"] += float(entropy.item())
            stats["kl"] += float(kl.item())
            stats["updates"] += 1
    for key in ("policy_loss", "value_loss", "entropy", "kl"):
        stats[key] /= max(1, stats["updates"])
    return stats
