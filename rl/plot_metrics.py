"""Plot training curves from metrics.csv files.

Usage:
    python -m rl.plot_metrics rl/runs/v2 rl/runs/v3 --out rl/runs/curves.png
"""

import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append(row)
    return rows


def series(rows, key):
    xs, ys = [], []
    for row in rows:
        value = row.get(key, "")
        if value == "" or value is None:
            continue
        try:
            ys.append(float(value))
            xs.append(int(row["iter"]))
        except ValueError:
            continue
    return xs, ys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--out", default="rl/runs/curves.png")
    args = parser.parse_args()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = {"random": "#888888", "rush": "#d1495b", "eco": "#00798c",
              "turtle": "#edae49"}
    for run in args.runs:
        path = os.path.join(run, "metrics.csv")
        if not os.path.exists(path):
            print("missing", path)
            continue
        rows = load(path)
        label = os.path.basename(run.rstrip("/\\"))
        for key in ("random", "rush", "eco", "turtle"):
            xs, ys = series(rows, "vs_" + key)
            axes[0].plot(xs, ys, marker="o", markersize=3, linewidth=1.6,
                         color=colors[key], alpha=0.9,
                         label=f"{label} vs {key}")
        xs, ys = series(rows, "entropy")
        axes[1].plot(xs, ys, linewidth=1.6, label=f"{label} entropy")

    axes[0].set_title("Eval win score (win + 0.5*draw) vs scripted opponents")
    axes[0].set_xlabel("iteration")
    axes[0].set_ylabel("score")
    axes[0].set_ylim(0, 1.02)
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=7, loc="lower right")

    axes[1].set_title("Policy entropy")
    axes[1].set_xlabel("iteration")
    axes[1].set_ylabel("nats")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print("saved", args.out)


if __name__ == "__main__":
    main()
