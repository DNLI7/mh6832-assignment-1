"""Task 2: exact linear-system policy evaluation and greedy improvement."""
import argparse
from pathlib import Path
import numpy as np
from task1_value_iteration import (ROOT, GRID, LABELS, action_values, build_model, evaluate,
                   figure_style, policy_matrix, save_figure, write_csv, write_json)
from task1_value_iteration import value_iteration

TIE_TOLERANCE = 1e-12


def policy_iteration(model):
    # Initially choose the larger basket wherever feasible, A elsewhere.
    policy = np.where(model.feasible[:, 1], 1, 0)
    policies, history, residuals = [], [], []
    for round_index in range(100):
        value, residual = evaluate(model, policy_matrix(model, policy))
        policies.append(policy.tolist())
        history.append(float(value[model.start]))
        residuals.append(residual)
        q = action_values(model, value)
        improved = policy.copy()
        for s in range(len(GRID)):
            best = int(np.argmax(q[s]))
            # Keep the current action whenever it is tied to numerical accuracy.
            if q[s, best] > q[s, policy[s]] + TIE_TOLERANCE:
                improved[s] = best
        if np.array_equal(policy, improved):
            break
        policy = improved
    else:
        raise RuntimeError("Policy iteration failed to stabilize")
    vi = value_iteration(model)
    max_error = float(np.max(np.abs(value - vi["value"])))
    different = np.flatnonzero(policy != np.asarray(vi["greedy"]))
    ties = [float(GRID[s]) for s in different
            if abs(q[s, policy[s]] - q[s, vi["greedy"][s]]) <= TIE_TOLERANCE]
    if max_error > 1e-9:
        raise AssertionError("VI/PI disagreement exceeds 1e-9")
    return {"rounds": round_index, "evaluations": len(history),
            "value_x0": float(value[model.start]), "value": value.tolist(),
            "policy": policy.tolist(), "history": history, "policies": policies,
            "evaluation_residuals": residuals, "tie_tolerance": TIE_TOLERANCE,
            "evaluation_residual_limit": 1e-12, "vi_sup_difference": max_error,
            "differing_wealth": GRID[different].tolist(), "tie_wealth": ties,
            "optimality_residual": float(np.max(np.abs(q.max(axis=1) - value)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    result = policy_iteration(build_model())
    write_json(args.output_dir / "results/task2.json", result)
    write_csv(args.output_dir / "results/policy_iteration.csv", ["round", "value_x0"],
              enumerate(result["history"]))
    write_csv(args.output_dir / "results/table1.csv",
              ["wealth", "initial", "first_improvement", "final"],
              ((int(x), LABELS[result["policies"][0][s]],
                LABELS[result["policies"][min(1, result["rounds"])][s]],
                LABELS[result["policy"][s]]) for s, x in enumerate(GRID)))
    plt = figure_style()
    fig, ax = plt.subplots(figsize=(6.6, 1.6))
    rounds = range(result["evaluations"])
    ax.plot(rounds, result["history"], "o-", color="#174778", ms=4)
    ax.set(xlabel="Policy round j (j = 0 is initial)", ylabel=r"$v_{\pi_j}(x_0)$",
           xticks=list(rounds))
    ax.grid(alpha=0.2)
    fig.tight_layout(pad=0.3)
    save_figure(fig, args.output_dir / "figures", "policy_iteration")
    plt.close(fig)
    print(f"Task 2: {result['rounds']} improvements; v*(x0)={result['value_x0']:.10f}; "
          f"VI sup difference={result['vi_sup_difference']:.3e}")


if __name__ == "__main__":
    main()
