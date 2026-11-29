"""Task 3: first-visit MC exploring starts and fixed-epsilon on-policy control."""
from __future__ import annotations
import argparse
from pathlib import Path
import random
import time
import numpy as np
from task1_value_iteration import (ROOT, GRID, UP_PROBS, GAMMA, LABELS, LOW, HIGH, build_model,
                   evaluate, exact_exits, policy_matrix, figure_style, save_figure,
                   write_csv, write_json)
from task2_policy_iteration import policy_iteration

SEEDS = (20261201, 20261202, 20261203)
EPSILONS = (0.0, 0.05, 0.30)
NAMES = ("ES greedy", "epsilon=0.05", "epsilon=0.30")
DEFAULT_CHECKPOINTS = (100, 1000, 10000, 50000, 200000)


class StockSampler:
    """Sample independent stock returns, never an enumerated transition kernel.

    Batching changes only speed. Each row contains ten independent Bernoulli
    trials with the ten distinct specified probabilities. Because the two
    baskets are equally weighted, the number of up stocks determines profit.
    """
    def __init__(self, seed):
        self.generator = np.random.Generator(np.random.PCG64(seed + 1_000_000))
        self.buffer, self.index = [], 0

    def next(self):
        if self.index == len(self.buffer):
            self.buffer = (self.generator.random((32768, 10)) < UP_PROBS).sum(axis=1).tolist()
            self.index = 0
        result = self.buffer[self.index]
        self.index += 1
        return result


def draw_action(s, greedy, epsilon, choices, rng):
    if epsilon and rng.random() < epsilon:
        return choices[s][rng.randrange(len(choices[s]))]
    return greedy[s]


def first_visit_update(states, actions, rewards, q, counts):
    """Increment each pair ONCE, with its chronologically first-visit return.

    A backward 'seen' set alone would accidentally implement last-visit MC.
    Record first indices in forward order before computing returns backward.
    """
    first = {}
    for t, pair in enumerate(zip(states, actions)):
        if pair not in first:
            first[pair] = t
    total = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        total = rewards[t] + GAMMA * total
        s, a = states[t], actions[t]
        if first[(s, a)] == t:
            counts[s][a] += 1
            q[s][a] += (total - q[s][a]) / counts[s][a]
    return {s for s, _ in first}


def train(model, name, epsilon, seed, checkpoints, benchmark):
    rng, stocks = random.Random(seed), StockSampler(seed)
    choices = [np.flatnonzero(row).tolist() for row in model.feasible]
    pairs = [(s, a) for s in range(len(GRID)) for a in choices[s]]
    q, counts = [[0.0, 0.0] for _ in GRID], [[0, 0] for _ in GRID]
    greedy = [0] * len(GRID)  # A; fixed tie rule A before B throughout MC.
    snapshots, total_steps, max_steps = [], 0, 0
    for episode in range(1, checkpoints[-1] + 1):
        if epsilon == 0:
            s, forced = pairs[rng.randrange(len(pairs))]  # Uniform feasible pair.
        else:
            s, forced = model.start, None
        states, actions, rewards = [], [], []
        while s >= 0:
            a = forced if forced is not None else draw_action(s, greedy, epsilon, choices, rng)
            forced = None
            up_count = stocks.next()
            states.append(s)
            actions.append(a)
            rewards.append(model.reward_by_count[s][a][up_count])
            s = model.next_by_count[s][a][up_count]
        visited = first_visit_update(states, actions, rewards, q, counts)
        # Improve only after the complete episode; unvisited states are unchanged.
        for s in visited:
            greedy[s] = max(choices[s], key=lambda a: (q[s][a], -a))
        total_steps += len(states)
        max_steps = max(max_steps, len(states))
        if episode in checkpoints:
            value, residual = evaluate(model, policy_matrix(model, greedy, epsilon))
            gap = benchmark - float(value[model.start])
            if gap < -1e-10:
                raise AssertionError("A learned policy exceeds the optimal benchmark")
            snapshots.append({"episodes": episode, "value_x0": float(value[model.start]),
                              "gap": gap, "greedy_x0": LABELS[greedy[model.start]],
                              "greedy": greedy.copy(), "evaluation_residual": residual})
            print(f"{name:13s} n={episode:6d}: gap={gap:.8f}, "
                  f"g(x0)={snapshots[-1]['greedy_x0']}", flush=True)
    return {"name": name, "epsilon": epsilon, "seed": seed,
            "stock_seed": seed + 1_000_000, "episodes": checkpoints[-1],
            "initial_greedy": [0] * len(GRID), "initial_q": 0,
            "start_distribution": "uniform over 17 feasible pairs" if epsilon == 0 else "fixed x0=10",
            "snapshots": snapshots, "greedy": greedy, "q": q, "counts": counts,
            "total_training_weeks": total_steps, "max_training_weeks": max_steps,
            "mean_training_weeks": total_steps / checkpoints[-1]}


def test_policy(model, greedy, epsilon, episodes, seed):
    rng, stocks = random.Random(seed), StockSampler(seed)
    choices = [np.flatnonzero(row).tolist() for row in model.feasible]
    lower, upper, lengths = 0, 0, []
    for _ in range(episodes):
        s, weeks = model.start, 0
        while s >= 0:  # No horizon cap: every episode reaches a terminal state.
            a = draw_action(s, greedy, epsilon, choices, rng)
            s = model.next_by_count[s][a][stocks.next()]
            weeks += 1
        lower += s == LOW
        upper += s == HIGH
        lengths.append(weeks)
    if lower + upper != episodes:
        raise AssertionError("Some episodes did not terminate")
    mean = float(np.mean(lengths))
    return {"episodes": episodes, "seed": seed, "stock_seed": seed + 1_000_000,
            "lower_count": lower, "upper_count": upper,
            "lower_fraction": lower / episodes, "upper_fraction": upper / episodes,
            "mean_weeks": mean, "max_weeks": max(lengths),
            "mean_weeks_se": float(np.std(lengths, ddof=1) / np.sqrt(episodes)),
            "lower_fraction_se": float(np.sqrt(lower / episodes * upper / episodes / episodes)),
            "exact": exact_exits(model, policy_matrix(model, greedy, epsilon))}


def epsilon_soft_optimum(model, epsilon):
    """Diagnostic only: solve the fixed-epsilon MDP, never used by training."""
    from task1_value_iteration import action_values
    greedy = np.zeros(len(GRID), dtype=int)
    for _ in range(100):
        value, _ = evaluate(model, policy_matrix(model, greedy, epsilon))
        improved = action_values(model, value).argmax(axis=1)
        if np.array_equal(improved, greedy):
            return {"value_x0": float(value[model.start]), "greedy": greedy.tolist()}
        greedy = improved
    raise RuntimeError("Fixed-epsilon diagnostic did not stabilize")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=int, nargs="+", default=list(DEFAULT_CHECKPOINTS))
    parser.add_argument("--test-episodes", type=int, default=20000)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    checkpoints = args.checkpoints
    if len(checkpoints) < 3 or checkpoints != sorted(set(checkpoints)) or checkpoints[0] <= 0:
        parser.error("Supply at least three distinct positive increasing checkpoints")
    if args.test_episodes < 2:
        parser.error("test-episodes must be at least two")
    start_time = time.perf_counter()
    model = build_model()
    optimum = policy_iteration(model)  # Recomputed, no prerequisite output files.
    # Pilot before training: two feasible baseline policies, complete episodes.
    pilot = []
    for policy, seed in (([0] * len(GRID), 20261190),
                         (np.where(model.feasible[:, 1], 1, 0).tolist(), 20261191)):
        pilot.append(test_policy(model, policy, 0.0, 1000, seed))
    runs = [train(model, name, eps, seed, checkpoints, optimum["value_x0"])
            for name, eps, seed in zip(NAMES, EPSILONS, SEEDS)]
    for run in runs:
        run["epsilon_soft_optimum"] = epsilon_soft_optimum(model, run["epsilon"])
    # Choose epsilon=.30 in advance for Table 2; both tests have equal N.
    tests = []
    for index, seed in ((0, 20261211), (2, 20261212)):
        run = runs[index]
        row = test_policy(model, run["greedy"], run["epsilon"], args.test_episodes, seed)
        row.update({"policy": run["name"], "epsilon": run["epsilon"]})
        tests.append(row)
    result = {"benchmark_value_x0": optimum["value_x0"], "checkpoints": checkpoints,
              "runs": runs, "table2": tests, "pilot": pilot,
              "elapsed_seconds": time.perf_counter() - start_time}
    write_json(args.output_dir / "results/task3.json", result)
    write_csv(args.output_dir / "results/mc_checkpoints.csv",
              ["policy", "epsilon", "seed", "episodes", "value_x0", "gap", "greedy_x0"],
              ((run["name"], run["epsilon"], run["seed"], snap["episodes"],
                snap["value_x0"], snap["gap"], snap["greedy_x0"])
               for run in runs for snap in run["snapshots"]))
    write_csv(args.output_dir / "results/table2.csv",
              ["policy", "N", "lower_fraction", "upper_fraction", "mean_weeks"],
              ((row["policy"], row["episodes"], row["lower_fraction"],
                row["upper_fraction"], row["mean_weeks"]) for row in tests))
    plt = figure_style()
    fig, ax = plt.subplots(figsize=(6.6, 2.0))
    for run, color, marker in zip(runs, ("#174778", "#c57613", "#38785b"), ("o", "s", "^")):
        ax.plot(checkpoints, [s["gap"] for s in run["snapshots"]],
                marker=marker, color=color, label=run["name"], ms=4, lw=1.4)
    ax.set(xscale="log", xlabel="Training episodes n (log scale)",
           ylabel=r"$v^*(x_0)-v_{\pi_n}(x_0)$")
    ax.axhline(0, lw=0.5, color="#777777")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout(pad=0.3)
    save_figure(fig, args.output_dir / "figures", "exploration_sensitivity")
    plt.close(fig)
    print(f"Task 3 completed in {result['elapsed_seconds']:.1f} seconds", flush=True)
    for row in tests:
        print(f"{row['policy']}: low={row['lower_fraction']:.5f}, "
              f"high={row['upper_fraction']:.5f}, mean weeks={row['mean_weeks']:.5f}")


if __name__ == "__main__":
    main()
