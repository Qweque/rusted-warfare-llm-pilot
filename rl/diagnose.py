"""Sanity-check the simulator's own game balance and outcome distribution.

Usage:
    python -m rl.diagnose [--games 12] [--max-time 600]

Answers three questions before blaming the learner:
  1. How often does a scripted-vs-scripted game end in elimination vs timeout?
  2. Can a scripted policy actually beat a random one, at 1x and at 2x income?
  3. What scores are therefore achievable, so eval numbers have a scale.
"""

import argparse
import collections
import sys

from .baselines import (BuiltinAIReference, EcoPolicy, RandomPolicy, RushPolicy,
                        SwarmAI, TurtlePolicy)
from .sim import RtsEnv

MAKERS = {
    "random": lambda seed: RandomPolicy(seed),
    "rush": lambda seed: RushPolicy(),
    "eco": lambda seed: EcoPolicy(),
    "turtle": lambda seed: TurtlePolicy(),
    "builtin": lambda seed: BuiltinAIReference(),
    "swarm": lambda seed: SwarmAI(),
}


def play(make0, make1, seed, max_time, inc0=1.0, inc1=1.0):
    env = RtsEnv(seed=seed, max_time=max_time)
    env.income_mult = [inc0, inc1]
    p0, p1 = make0(seed), make1(seed + 1)
    while not env.done:
        env.step((p0.act(env, 0), p1.act(env, 1)))
    reason = "timeout" if env.time >= max_time - 1e-6 else "elim"
    return env.winner, env.time, reason, env.snapshot()


def report(label, make0, make1, games, max_time, inc0=1.0, inc1=1.0):
    tally = collections.Counter()
    reasons = collections.Counter()
    times = []
    sample = None
    for g in range(games):
        winner, t, reason, snap = play(make0, make1, 100 + g, max_time, inc0, inc1)
        key = "win" if winner == 0 else ("draw" if winner is None else "loss")
        tally[key] += 1
        reasons[reason] += 1
        times.append(t)
        if sample is None:
            sample = snap
    decisive = tally["win"] + tally["loss"]
    score = tally["win"] / decisive if decisive else float("nan")
    print(f"{label:<28} W/D/L {tally['win']:2d}/{tally['draw']:2d}/{tally['loss']:2d}"
          f"  win% {score:.2f}  end {dict(reasons)}  avg {sum(times)/len(times):.0f}s")
    return score, sample


def evaluate_seats(ckpt, games, max_time, income):
    """Play the learned policy in BOTH seats against each script.

    A symmetric simulator must give the same score from either seat; a large
    gap means the environment still favours one player index.
    """
    import torch

    from .ppo import ActorCritic, act

    device = torch.device("cpu")
    net = ActorCritic()
    net.load_state_dict(torch.load(ckpt, map_location=device)["model"])
    net.eval()

    print(f"\n== checkpoint {ckpt} at {income}x, {games} games per cell ==")
    for name, factory in MAKERS.items():
        row = []
        for learner_seat in (0, 1):
            wins = draws = losses = 0
            for g in range(games):
                env = RtsEnv(seed=500 + g, max_time=max_time)
                env.income_mult = ([1.0, income] if learner_seat == 0
                                   else [income, 1.0])
                script = factory(700 + g)
                while not env.done:
                    obs = env.observe()
                    a_learner = act(net, obs[learner_seat], device)[0]
                    a_script = script.act(env, 1 - learner_seat)
                    pair = (a_learner, a_script) if learner_seat == 0 else (a_script, a_learner)
                    env.step(pair)
                if env.winner == learner_seat:
                    wins += 1
                elif env.winner is None:
                    draws += 1
                else:
                    losses += 1
            decisive = wins + losses
            score = wins / decisive if decisive else float("nan")
            row.append(f"seat{learner_seat} {wins}/{draws}/{losses} ({score:.2f})")
        print(f"  vs {name:<7} " + "   ".join(row))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=12)
    ap.add_argument("--max-time", type=float, default=600.0)
    ap.add_argument("--checkpoint", default=None,
                    help="evaluate this .pt in both seats instead of balance tables")
    ap.add_argument("--income", type=float, default=1.0)
    args = ap.parse_args()
    g, mt = args.games, args.max_time

    if args.checkpoint:
        evaluate_seats(args.checkpoint, g, mt, args.income)
        return

    print(f"== scripted mirror matches (both sides equal income 1.0x), {g} games ==")
    for name in ("random", "rush", "eco", "turtle"):
        report(f"{name} vs {name}", MAKERS[name], MAKERS[name], g, mt)

    print(f"\n== p0 at 1.0x vs p1 at 2.0x (the learner's handicap scenario) ==")
    for name in ("random", "rush", "eco", "turtle"):
        report(f"1.0x {name} vs 2.0x {name}", MAKERS[name], MAKERS[name], g, mt, 1.0, 2.0)

    print(f"\n== cross matches at equal income ==")
    for a, b in (("rush", "random"), ("eco", "random"), ("turtle", "rush"),
                 ("rush", "eco"), ("eco", "turtle")):
        report(f"{a} vs {b}", MAKERS[a], MAKERS[b], g, mt)

    print("\n== sample final snapshot for rush vs eco ==")
    _, sample = report("rush vs eco", MAKERS["rush"], MAKERS["eco"], 1, mt)
    for o in (0, 1):
        print(f"  p{o} units {sample['units'][o]} buildings {sample['buildings'][o]} "
              f"credits {sample['credits'][o]:.0f}")


if __name__ == "__main__":
    sys.exit(main())
