"""Behaviour cloning from the reconstructed built-in-AI policy.

The game ships its own AI, so starting PPO from random weights wastes a lot of
samples.  This script rolls the ``BuiltinAIReference`` policy (see
``baselines.py`` for the fields it reconstructs) through the simulator, records
``(observation, action)`` pairs and fits the policy heads with cross-entropy.
The resulting checkpoint can be loaded with ``train.py --resume`` and then
fine-tuned with the real win/loss signal.

Usage:
    python -m rl.bc --episodes 200 --out rl/runs/bc
    python -m rl.train --resume rl/runs/bc/pretrained.pt --out rl/runs/ppo_bc
"""

from __future__ import annotations

import argparse
import os
import random

import numpy as np
import torch
import torch.nn.functional as F

from .baselines import (BuiltinAIReference, EcoPolicy, RandomPolicy, RushPolicy,
                        TurtlePolicy)
from .ppo import ActorCritic
from .sim import RtsEnv

SCRIPTS = {
    "random": lambda seed: RandomPolicy(seed),
    "rush": lambda seed: RushPolicy(),
    "eco": lambda seed: EcoPolicy(),
    "turtle": lambda seed: TurtlePolicy(),
}


def generate(episodes, seed, max_time, opponent_mix=(0.5, 0.125, 0.125, 0.125, 0.125)):
    """Roll the reference policy for both seats and against scripted opponents."""
    rng = random.Random(seed)
    env = RtsEnv(seed=seed, max_time=max_time)
    scalars, grids, econ, army = [], [], [], []
    names = [None] + list(SCRIPTS)
    for ep in range(episodes):
        env.reset()
        script_name = rng.choices(names, weights=opponent_mix)[0]
        teacher = BuiltinAIReference()
        script = SCRIPTS[script_name](seed + ep) if script_name else None
        def record(seat, action):
            scalars.append(obs[seat]["scalars"])
            grids.append(obs[seat]["grid"])
            econ.append(action[0])
            army.append(action[1])

        while not env.done:
            obs = env.observe()
            a0 = teacher.act(env, 0)
            record(0, a0)
            if script is None:
                a1 = teacher.act(env, 1)
                record(1, a1)
            else:
                a1 = script.act(env, 1)
            env.step((a0, a1))
    return {
        "scalars": np.array(scalars, dtype=np.float32),
        "grid": np.array(grids, dtype=np.float32),
        "econ": np.array(econ, dtype=np.int64),
        "army": np.array(army, dtype=np.int64),
    }


def train_bc(data, out, epochs=10, batch=256, lr=3e-4, device="cpu", seed=0):
    torch.manual_seed(seed)
    device = torch.device(device)
    net = ActorCritic().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    scalars = torch.as_tensor(data["scalars"], device=device)
    grids = torch.as_tensor(data["grid"], device=device)
    econ = torch.as_tensor(data["econ"], device=device)
    army = torch.as_tensor(data["army"], device=device)
    n = scalars.shape[0]
    # Inverse-frequency weights: upgrading a money building is rare in the
    # teacher's play, but it is the behaviour we specifically want to seed.
    w_e = torch.bincount(econ, minlength=7).float()
    w_e = (w_e.sum() / (w_e.numel() * w_e.clamp(min=1.0))).clamp(max=10.0).to(device)
    w_a = torch.bincount(army, minlength=5).float()
    w_a = (w_a.sum() / (w_a.numel() * w_a.clamp(min=1.0))).clamp(max=10.0).to(device)
    print("econ weights", [round(x, 2) for x in w_e.tolist()],
          "army weights", [round(x, 2) for x in w_a.tolist()], flush=True)
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(n, device=device)
        total = correct_e = correct_a = 0
        for start in range(0, n, batch):
            idx = perm[start:start + batch]
            logits_e, logits_a, _ = net(scalars[idx], grids[idx])
            loss = (F.cross_entropy(logits_e, econ[idx], weight=w_e)
                    + F.cross_entropy(logits_a, army[idx], weight=w_a))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            total += idx.numel()
            correct_e += int((logits_e.argmax(-1) == econ[idx]).sum())
            correct_a += int((logits_a.argmax(-1) == army[idx]).sum())
        print(f"epoch {epoch:2d}  loss {loss.item():.4f}  "
              f"econ acc {correct_e/total:.3f}  army acc {correct_a/total:.3f}",
              flush=True)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "pretrained.pt")
    torch.save({"model": net.state_dict(), "iter": 0}, path)
    print("saved", path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-time", type=float, default=600.0)
    ap.add_argument("--out", default="rl/runs/bc")
    args = ap.parse_args()

    data = generate(args.episodes, args.seed, args.max_time)
    print(f"samples: {len(data['econ'])}  "
          f"econ class counts {np.bincount(data['econ'], minlength=7)}  "
          f"army class counts {np.bincount(data['army'], minlength=5)}", flush=True)
    train_bc(data, args.out, epochs=args.epochs, seed=args.seed)


if __name__ == "__main__":
    main()
