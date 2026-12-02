"""Watch one game as a text timeline: what does the policy actually build?

Usage:
    python -m rl.inspect_game rl/runs/v7/latest.pt --opponent eco --every 30
"""

import argparse

import torch

from .baselines import BuiltinAIReference, EcoPolicy, RandomPolicy, RushPolicy, TurtlePolicy
from .ppo import ActorCritic, act
from .sim import RtsEnv
from .stats import BUILDING_KINDS

OPPONENTS = {
    "random": lambda seed: RandomPolicy(seed),
    "rush": lambda seed: RushPolicy(),
    "eco": lambda seed: EcoPolicy(),
    "turtle": lambda seed: TurtlePolicy(),
    "builtin": lambda seed: BuiltinAIReference(),
}


def counts(env, owner):
    u = {k: 0 for k in ("builder", "tank", "artillery")}
    b = {k: 0 for k in BUILDING_KINDS}
    for unit in env.units:
        if unit.alive and unit.owner == owner and unit.kind in u:
            u[unit.kind] += 1
    for building in env.buildings:
        if building.alive and building.owner == owner and building.kind in b:
            b[building.kind] += 1
    return u, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--opponent", default="eco", choices=sorted(OPPONENTS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--every", type=float, default=30.0)
    ap.add_argument("--max-time", type=float, default=600.0)
    ap.add_argument("--income", type=float, default=1.0)
    args = ap.parse_args()

    device = torch.device("cpu")
    net = ActorCritic()
    net.load_state_dict(torch.load(args.checkpoint, map_location=device)["model"])
    net.eval()

    env = RtsEnv(seed=args.seed, max_time=args.max_time)
    env.income_mult = [1.0, args.income]
    opponent = OPPONENTS[args.opponent](args.seed + 1)
    next_report = 0.0
    econ_names = ["-", "ext", "fac", "tur"]
    army_names = ["-", "tnk", "art", "atk", "def"]
    window = {}
    while not env.done:
        a0 = act(net, env.observe()[0], device)[0]
        a1 = opponent.act(env, 1)
        window[(econ_names[a0[0]], army_names[a0[1]])] = \
            window.get((econ_names[a0[0]], army_names[a0[1]]), 0) + 1
        env.step((a0, a1))
        if env.time >= next_report:
            next_report += args.every
            (u0, b0), (u1, b1) = counts(env, 0), counts(env, 1)
            top = sorted(window.items(), key=lambda kv: -kv[1])[:3]
            top_s = " ".join(f"{k[0]}/{k[1]}:{v}" for k, v in top)
            print(f"{env.time:5.0f}s  P0 cr{env.credits[0]:6.0f} u{u0} b{b0}  |  "
                  f"P1 cr{env.credits[1]:6.0f} u{u1} b{b1}  [{top_s}]")
            window = {}
    print(f"end {env.time:.0f}s winner={env.winner}")


if __name__ == "__main__":
    main()
