"""Task 1: shared finite-market model and synchronous value iteration.

The shared model is embedded here.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
import csv
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
L, H, X0 = 5, 16, 10
ALPHA, GAMMA = 0.1, 0.9
GRID = np.arange(L, H, dtype=float)
UP_PROBS = np.array([0.40 + 0.03 * i for i in range(10)])
PORTFOLIOS = np.array([[0.5] * 10, [1.0] * 10])
LABELS = ("A", "B")
LOW, HIGH = -1, -2


@dataclass
class Model:
    reward: np.ndarray
    transition: np.ndarray
    low: np.ndarray
    high: np.ndarray
    feasible: np.ndarray
    next_by_count: list
    reward_by_count: list

    @property
    def start(self):
        return X0 - L


def project(y: float) -> int:
    if y < L:
        return LOW
    if y >= H:
        return HIGH
    return int(np.searchsorted(GRID, y, side="right") - 1)


def build_model() -> Model:
    # Exact enumeration of all 2^10 independent stock-return vectors.
    bits = np.array(list(product((0, 1), repeat=10)))
    probs = np.prod(np.where(bits, UP_PROBS, 1.0 - UP_PROBS), axis=1)
    returns = np.where(bits, 0.5, -0.5)
    profit = returns @ PORTFOLIOS.T
    m, actions = len(GRID), len(PORTFOLIOS)
    reward = np.zeros((m, actions))
    transition = np.zeros((m, actions, m))
    low, high = np.zeros((m, actions)), np.zeros((m, actions))
    feasible = PORTFOLIOS.sum(axis=1)[None, :] <= GRID[:, None]
    for s, x in enumerate(GRID):
        for a in range(actions):
            y = x + profit[:, a]
            reward[s, a] = probs @ (-np.expm1(-ALPHA * y))
            for wealth, probability in zip(y, probs):
                nxt = project(float(wealth))
                if nxt == LOW:
                    low[s, a] += probability
                elif nxt == HIGH:
                    high[s, a] += probability
                else:
                    transition[s, a, nxt] += probability
    # All holdings and returns are binary-exact. No epsilon is added at boundaries.
    # Training samples 10 Bernoulli returns; their count is a sufficient statistic
    # ONLY because both portfolios hold the same dollar amount in each stock.
    next_by_count, reward_by_count = [], []
    for x in GRID:
        ns, rs = [], []
        for holding in (0.5, 1.0):
            wealth = [float(x + holding * (k - 5)) for k in range(11)]
            ns.append([project(y) for y in wealth])
            rs.append([float(-np.expm1(-ALPHA * y)) for y in wealth])
        next_by_count.append(ns)
        reward_by_count.append(rs)
    np.testing.assert_allclose(probs.sum(), 1, atol=1e-14)
    np.testing.assert_allclose(transition.sum(axis=2) + low + high, 1, atol=1e-14)
    return Model(reward, transition, low, high, feasible,
                 next_by_count, reward_by_count)


def action_values(model: Model, value: np.ndarray) -> np.ndarray:
    return np.where(model.feasible,
                    model.reward + GAMMA * (model.transition @ value), -np.inf)


def policy_matrix(model: Model, greedy, epsilon: float = 0.0) -> np.ndarray:
    greedy = np.asarray(greedy, dtype=int)
    if not np.all(model.feasible[np.arange(len(GRID)), greedy]):
        raise ValueError("Policy contains an infeasible action")
    weights = epsilon * model.feasible / model.feasible.sum(axis=1, keepdims=True)
    weights[np.arange(len(GRID)), greedy] += 1 - epsilon
    return weights


def evaluate(model: Model, weights: np.ndarray) -> tuple[np.ndarray, float]:
    p = np.einsum("sa,sat->st", weights, model.transition)
    r = np.sum(weights * model.reward, axis=1)
    v = np.linalg.solve(np.eye(len(GRID)) - GAMMA * p, r)
    residual = float(np.max(np.abs(v - r - GAMMA * p @ v)))
    if residual > 1e-12:
        raise ArithmeticError(f"Policy evaluation residual {residual} exceeds 1e-12")
    return v, residual


def exact_exits(model: Model, weights: np.ndarray) -> dict:
    p = np.einsum("sa,sat->st", weights, model.transition)
    system = np.eye(len(GRID)) - p
    low = np.linalg.solve(system, np.sum(weights * model.low, axis=1))
    high = np.linalg.solve(system, np.sum(weights * model.high, axis=1))
    time = np.linalg.solve(system, np.ones(len(GRID)))
    s = model.start
    return {"low": float(low[s]), "high": float(high[s]), "mean_weeks": float(time[s])}


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def figure_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42,
                         "savefig.bbox": "tight"})
    return plt


def save_figure(fig, directory: Path, stem: str):
    directory.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(directory / f"{stem}.{suffix}", dpi=180,
                    metadata={"Creator": "MH6832 reproducible experiment"})


import argparse


def value_iteration(model, tolerance=1e-10):
    if tolerance <= 0:
        raise ValueError("Tolerance must be positive")
    value = np.zeros(len(GRID))
    history = [float(value[model.start])]
    differences = [None]
    for sweep in range(1, 100_001):
        updated = action_values(model, value).max(axis=1)
        difference = float(np.max(np.abs(updated - value)))
        value = updated
        history.append(float(value[model.start]))
        differences.append(difference)
        if difference <= tolerance:
            break
    else:
        raise RuntimeError("Value iteration did not meet its stopping tolerance")
    q = action_values(model, value)
    greedy = np.argmax(q, axis=1)  # Lowest label wins an exact tie.
    residual = float(np.max(np.abs(q.max(axis=1) - value)))
    return {"tolerance": tolerance, "sweeps": sweep,
            "last_sweep_change": difference, "bellman_residual": residual,
            "value_error_bound": residual / (1 - GAMMA),
            "value_x0": float(value[model.start]), "value": value.tolist(),
            "greedy": greedy.tolist(), "portfolio_x0": LABELS[greedy[model.start]],
            "history": history, "sweep_changes": differences}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tolerance", type=float, default=1e-10)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    result = value_iteration(build_model(), args.tolerance)
    write_json(args.output_dir / "results/task1.json", result)
    write_csv(args.output_dir / "results/value_iteration.csv",
              ["sweep", "value_x0", "sup_change"],
              zip(range(result["sweeps"] + 1), result["history"], result["sweep_changes"]))
    plt = figure_style()
    fig, ax = plt.subplots(figsize=(6.6, 1.8))
    ax.plot(range(result["sweeps"] + 1), result["history"], color="#174778", lw=1.6)
    ax.set(xlabel="Sweep k", ylabel=r"$v_k(x_0)$", xlim=(0, result["sweeps"]))
    ax.grid(alpha=0.2)
    fig.tight_layout(pad=0.3)
    save_figure(fig, args.output_dir / "figures", "value_iteration")
    plt.close(fig)
    print(f"Task 1: {result['sweeps']} sweeps; v(x0)={result['value_x0']:.10f}; "
          f"portfolio={result['portfolio_x0']}; residual={result['bellman_residual']:.3e}")


if __name__ == "__main__":
    main()
