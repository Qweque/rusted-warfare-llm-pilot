"""Self-play PPO training for the macro RTS environment.

Usage (from the project root):

    python -m rl.train --iterations 300 --steps 2048 --out rl/runs/selfplay1

The policy plays both sides; progress is measured against scripted opponents
(random / rush / eco / turtle) every ``--eval-every`` iterations.
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import time

import torch

from .baselines import (BuiltinAIReference, EcoPolicy, RandomPolicy, RushPolicy,
                        SwarmAI, TurtlePolicy)
from .ppo import ActorCritic, Rollout, act, update, value_of
from .sim import RtsEnv


def load_policy(net, path, device="cpu"):
    """Load a checkpoint, widening a narrower economy head (BC 9 -> game 10)."""
    from .ai_dump import load_compatible
    return load_compatible(net, torch.load(path, map_location=device))


def collect(env, net, device, steps_target, rng, mix=(0.3, 0.1, 0.1, 0.15, 0.15, 0.2),
            enemy_income=1.0, builtin_factory=BuiltinAIReference):
    """Collect a rollout.

    Episodes are a mix of self-play (both sides driven by the same policy) and
    scripted opponents.  ``builtin_factory`` is the stand-in for the game's own
    AI (``BuiltinAIReference`` or the larger ``SwarmAI``); it is also the
    opponent used by evaluation, so training and eval profiles stay aligned.
    """
    opponents = [None,
                 lambda seed: RandomPolicy(seed),
                 lambda seed: RushPolicy(),
                 lambda seed: EcoPolicy(),
                 lambda seed: TurtlePolicy(),
                 lambda seed: builtin_factory()]
    rollout = Rollout()
    obs = env.observe()
    results = []
    # Sized from the net's own heads: the action space grew to 9 econ and
    # 7 army actions, and a hard-coded 7+5 list crashed as soon as the
    # sampled army action was 5 or 6.
    n_econ = int(net.econ.out_features)
    n_army = int(net.army.out_features)
    n_prod = int(net.produce.out_features) if net.produce is not None else 0
    action_counts = [0] * (n_econ + n_army + n_prod)

    def start_scripted():
        if rng.random() <= mix[0]:
            return None
        opponent = rng.choices(opponents[1:], weights=list(mix[1:]))[0](
            rng.randrange(10 ** 6))
        setup = getattr(opponent, "setup", None)
        if setup is not None:
            setup(env, 1)
        return opponent

    scripted = start_scripted()
    # Fairness: the learner always earns at the normal rate; a scripted
    # stand-in for the built-in AI keeps its difficulty income bonus.
    env.income_mult = [1.0, enemy_income if scripted is not None else 1.0]
    while len(rollout) < steps_target:
        action0, logp0, value0 = act(net, obs[0], device)
        if scripted is None:
            action1, logp1, value1 = act(net, obs[1], device)
        else:
            econ, army = scripted.act(env, 1)
            action1 = (int(econ), int(army), int(army)) if n_prod else (econ, army)
            logp1, value1 = 0.0, 0.0
        action_counts[action0[0]] += 1
        action_counts[n_econ + action0[1]] += 1
        if n_prod:
            action_counts[n_econ + n_army + action0[2]] += 1
        (next0, next1), (r0, r1), done, info = env.step((action0, action1))
        flag = 1.0 if done else 0.0
        rollout.add(obs[0], action0, logp0, value0, r0, flag)
        if scripted is None:
            rollout.add(obs[1], action1, logp1, value1, r1, flag)
        if done:
            results.append((info["winner"], info["time"]))
            obs = env.reset()
            scripted = start_scripted()
            env.income_mult = [1.0, enemy_income if scripted is not None else 1.0]
        else:
            obs = (next0, next1)
    last_value = value_of(net, obs[0], device)
    return rollout, last_value, results, action_counts


def evaluate(net, make_opponent, games, device, seed=1000, max_time=600.0,
             enemy_income=1.0, rich=True):
    env = RtsEnv(seed=seed, max_time=max_time, rich=rich)
    wins = draws = losses = 0
    for g in range(games):
        env.reset()
        env.income_mult = [1.0, enemy_income]
        opponent = make_opponent(seed + g)
        setup = getattr(opponent, "setup", None)
        if setup is not None:
            setup(env, 1)
        while not env.done:
            action0 = act(net, env.observe()[0], device)[0]
            action1 = opponent.act(env, 1)
            env.step((action0, action1))
        if env.winner == 0:
            wins += 1
        elif env.winner is None:
            draws += 1
        else:
            losses += 1
    return wins, draws, losses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--steps", type=int, default=2048)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--eval-games", type=int, default=20)
    parser.add_argument("--potential", type=float, default=0.0,
                        help="own-economy potential shaping weight; 0 = win/loss only "
                             "(the game gives nothing for kills, so none is modelled)")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--ent-coef", type=float, default=0.01,
                        help="entropy bonus; lower it if the policy flattens to uniform")
    parser.add_argument("--kl-coef", type=float, default=0.0,
                        help="KL penalty against the starting policy; keeps PPO "
                             "fine-tuning from wandering off the BC prior")
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-time", type=float, default=600.0)
    parser.add_argument("--mix", default="0.3,0.1,0.1,0.15,0.15,0.2",
                        help="self,random,rush,eco,turtle,builtin probability per episode")
    parser.add_argument("--enemy-income", type=float, default=1.0,
                        help="income multiplier for scripted opponents; 1.0 keeps the match fair "
                             "(in Rusted Warfare the lobby's income multiplier is a separate option "
                             "from AI difficulty, so an Impossible AI earns the same base income)")
    parser.add_argument("--enemy-profile", choices=("builtin", "swarm"), default="builtin",
                        help="scripted stand-in for the built-in AI: 'builtin' is the small "
                             "reconstruction, 'swarm' expands and masses like a measured "
                             "real Impossible AI")
    parser.add_argument("--curriculum", action="store_true", default=False,
                        help="ramp opponent income from 1.0 to --enemy-income over the first half of training")
    parser.add_argument("--no-curriculum", dest="curriculum", action="store_false")
    parser.add_argument("--out", default="rl/runs/selfplay")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--rich", dest="rich", action="store_true", default=True,
                        help="45-scalar / 7-plane observation matching the real "
                             "game, with the production head and econ 0-9")
    parser.add_argument("--no-rich", dest="rich", action="store_false")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device)
    if args.rich:
        net = ActorCritic(n_scalars=45, in_channels=7, econ_classes=10,
                          produce_classes=7).to(device)
    else:
        net = ActorCritic().to(device)
    if args.resume:
        old_econ, new_econ = load_policy(net, args.resume, device)
        if old_econ != new_econ:
            print(f"resumed {args.resume} (econ head {old_econ} -> {new_econ})",
                  flush=True)
    ref_net = None
    if args.kl_coef > 0.0:
        # Frozen copy of the starting policy (BC prior after --resume).
        ref_net = ActorCritic(n_scalars=45 if args.rich else 24,
                              in_channels=7 if args.rich else 5,
                              econ_classes=10 if args.rich else 9,
                              produce_classes=7 if args.rich else 0).to(device)
        ref_net.load_state_dict(net.state_dict())
        ref_net.eval()
        for p in ref_net.parameters():
            p.requires_grad_(False)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)

    mix = tuple(float(x) for x in args.mix.split(","))
    rng = random.Random(args.seed + 1)
    env = RtsEnv(seed=args.seed, max_time=args.max_time,
                 potential=args.potential, gamma=args.gamma, rich=args.rich)
    csv_path = os.path.join(args.out, "metrics.csv")
    write_header = not os.path.exists(csv_path)
    metrics_file = open(csv_path, "a", newline="", encoding="utf-8")
    writer = csv.writer(metrics_file)
    n_econ = int(net.econ.out_features)
    n_army = int(net.army.out_features)
    n_prod = int(net.produce.out_features) if net.produce is not None else 0
    action_header = ([f"econ{i}" for i in range(n_econ)]
                     + [f"army{i}" for i in range(n_army)]
                     + [f"produce{i}" for i in range(n_prod)])
    if write_header:
        writer.writerow(["iter", "episodes", "self_wins0", "self_wins1", "self_draws",
                         "mean_time", "policy_loss", "value_loss", "entropy",
                         "vs_random", "vs_rush", "vs_eco", "vs_turtle", "vs_builtin",
                         "draw_random", "draw_rush", "draw_eco", "draw_turtle", "draw_builtin",
                         *action_header,
                         "eval_s", "elapsed_s"])

    builtin_factory = SwarmAI if args.enemy_profile == "swarm" else BuiltinAIReference
    opponents = {
        "random": lambda seed: RandomPolicy(seed),
        "rush": lambda seed: RushPolicy(),
        "eco": lambda seed: EcoPolicy(),
        "turtle": lambda seed: TurtlePolicy(),
        "builtin": lambda seed: builtin_factory(),
    }

    total_start = time.time()
    for it in range(1, args.iterations + 1):
        # Curriculum: scripted opponents start at normal income and ramp up to
        # the full built-in-AI bonus, so the learner is not overwhelmed at once.
        if args.curriculum:
            ramp = min(1.0, it / max(1.0, args.iterations * 0.5))
            current_enemy_income = 1.0 + (args.enemy_income - 1.0) * ramp
        else:
            current_enemy_income = args.enemy_income

        rollout, last_value, results, action_counts = collect(
            env, net, device, args.steps, rng, mix,
            enemy_income=current_enemy_income, builtin_factory=builtin_factory)
        batch = rollout.tensors(last_value, device, gamma=args.gamma)
        stats = update(net, optimizer, batch, device, ent_coef=args.ent_coef,
                       ref_net=ref_net, kl_coef=args.kl_coef)

        w0 = sum(1 for win, _ in results if win == 0)
        w1 = sum(1 for win, _ in results if win == 1)
        draws = sum(1 for win, _ in results if win is None)
        mean_time = sum(t for _, t in results) / max(1, len(results))
        total_actions = max(1, sum(action_counts))
        econ_share = ",".join(f"{c / total_actions:.2f}" for c in action_counts[:n_econ])
        army_share = ",".join(f"{c / total_actions:.2f}"
                              for c in action_counts[n_econ:n_econ + n_army])

        eval_scores = {}
        eval_draws = {}
        eval_seconds = 0.0
        if it % args.eval_every == 0 or it == args.iterations:
            start = time.time()
            for name, factory in opponents.items():
                wins, draws_e, losses = evaluate(net, factory, args.eval_games, device,
                                                 max_time=args.max_time,
                                                 enemy_income=args.enemy_income,
                                                 rich=args.rich)
                # Draws are not evidence of skill: report the win rate of the
                # games that actually resolved, and keep the draw count beside it.
                decisive = wins + losses
                eval_scores[name] = wins / decisive if decisive else float("nan")
                eval_draws[name] = draws_e
            eval_seconds = time.time() - start
            torch.save({"model": net.state_dict(), "iter": it},
                       os.path.join(args.out, "latest.pt"))

        # A long run is often torn down with the session; checkpoint often so
        # the next start resumes from the last few iterations, not from zero.
        if it % 5 == 0:
            torch.save({"model": net.state_dict(), "iter": it},
                       os.path.join(args.out, "latest.pt"))

        writer.writerow([
            it, len(results), w0, w1, draws, round(mean_time, 1),
            round(stats["policy_loss"], 4), round(stats["value_loss"], 4),
            round(stats["entropy"], 4),
            *[round(eval_scores.get(k, float("nan")), 3) if eval_scores else ""
              for k in ("random", "rush", "eco", "turtle", "builtin")],
            *[eval_draws.get(k, "") for k in ("random", "rush", "eco", "turtle", "builtin")],
            *[round(c / total_actions, 3) for c in action_counts],
            round(eval_seconds, 1), round(time.time() - total_start, 1),
        ])
        metrics_file.flush()

        line = f"it {it:4d} eps {len(results):3d} self {w0}/{w1}/{draws} " \
               f"t {mean_time:5.0f}s ent {stats['entropy']:.3f} " \
               f"kl {stats['kl']:.4f} e[{econ_share}] a[{army_share}]"
        if eval_scores:
            line += " | " + " ".join(f"{k} {v:.2f}/d{eval_draws[k]}"
                                      for k, v in eval_scores.items())
            line += f" ({eval_seconds:.0f}s eval)"
        print(line, flush=True)

    torch.save({"model": net.state_dict(), "iter": args.iterations},
               os.path.join(args.out, "final.pt"))
    metrics_file.close()


if __name__ == "__main__":
    main()
