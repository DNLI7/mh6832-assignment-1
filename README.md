# MH6832 Assignment 1: Portfolio optimization in a binomial market

**LI ERTENG · G2603157C**

This submission implements value iteration, policy iteration and first-visit
Monte Carlo control for the same finite portfolio MDP. The two-page PDF report
is submitted separately on NTULearn.

## Repository files

| File                        | Purpose                                                                                                                                            |
| --------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| `README.md`                 | Dependencies, setup, run commands and expected report results.                                                                                     |
| `task1_value_iteration.py`  | Shared market/model definitions and Task 1 value iteration; generates Figure 1.                                                                    |
| `task2_policy_iteration.py` | Task 2 policy evaluation/improvement; generates Figure 2 and Table 1. Imports the shared model and value iteration from Task 1.                    |
| `task3_monte_carlo.py`      | Both first-visit MC control methods: exploring starts and two fixed-epsilon on-policy runs; generates Figure 3 and Table 2. Imports Tasks 1 and 2. |

The shared model is included in `task1_value_iteration.py`. No additional Python
source, dependency-list file, input data, saved results or existing figures are
needed. Every task creates its output directories automatically.

## Dependencies and setup

Tested with **Python 3.13.2**, **NumPy 2.5.3** and **Matplotlib 3.11.2**.
Download/clone the repository, or put the four files in one folder, then open a
terminal in that folder.

For **Windows PowerShell**:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy==2.5.3 matplotlib==3.11.2
```

For **Linux/macOS**:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install numpy==2.5.3 matplotlib==3.11.2
```

The commands below use the Windows virtual environment. On Linux/macOS replace
`.\.venv\Scripts\python.exe` with `.venv/bin/python`.
All figures use a noninteractive plotting backend; no notebook, display server,
GPU, API key or LaTeX installation is needed to reproduce the task results.

## Task 1: value iteration (Figure 1)

```powershell
.\.venv\Scripts\python.exe task1_value_iteration.py --tolerance 1e-10
```

The algorithm starts at `v0=0`, performs synchronous sweeps over every grid state
and stops when the largest sweep change is at most `1e-10`. Terminal continuation
values are zero. Expected result: **174 sweeps**, `v(x0)=5.7269947181`, greedy
portfolio **B** at `x0=10`. The final Bellman residual is approximately `7.69e-11`.

Generated files:

- Figure 1: `figures/value_iteration.pdf` and `figures/value_iteration.png`.
- Sweep data: `results/value_iteration.csv`.
- Values, greedy actions and diagnostics: `results/task1.json`.

## Task 2: policy iteration (Figure 2 and Table 1)

```powershell
.\.venv\Scripts\python.exe task2_policy_iteration.py
```

Initially choose B wherever feasible and A elsewhere. Evaluate the policy by
solving `(I - gamma P_pi)v = r_pi`, requiring residual at most `1e-12`. Greedy
improvement keeps the current portfolio within tie tolerance `1e-12`.

Expected values at policy rounds 0, 1, 2 are **4.4391058733, 5.7082646335,
5.7269947186**. The final policy uses **B only at wealth 10 and A elsewhere**.
The maximum difference from Task 1 is approximately `6.18e-10`, below the stated
`1e-9` accuracy. There are no tie-related differences in final choices.

Generated files:

- Figure 2: `figures/policy_iteration.pdf` and `figures/policy_iteration.png`.
- Table 1: `results/table1.csv`; the report uses its rows for wealth 5, 10 and 15.
- Round data and diagnostics: `results/policy_iteration.csv` and `results/task2.json`.

## Task 3: first-visit Monte Carlo control (Figure 3 and Table 2)

```powershell
.\.venv\Scripts\python.exe task3_monte_carlo.py --checkpoints 100 1000 10000 50000 200000 --test-episodes 20000
```

This trains three independent runs of **200,000 complete episodes each**, starting
with their own `q0=0` and greedy action A everywhere. Exact ties favor A.
Each visited state-action pair is updated once per episode using the discounted
return from its first chronological visit; policy improvement follows the complete
episode and changes only visited states. No episode is truncated.

| Run                         | Training seed | Start distribution                              | Epsilon |
| --------------------------- | -------------:| ----------------------------------------------- | -------:|
| Exploring starts (ES)       | 20261201      | Uniform over all 17 feasible state-action pairs | 0       |
| On-policy, low exploration  | 20261202      | Wealth 10, exploration from the first action    | 0.05    |
| On-policy, high exploration | 20261203      | Wealth 10, exploration from the first action    | 0.30    |

Starts/actions use Python `random.Random(seed)`. Stock returns use a separate
NumPy `Generator(PCG64(seed + 1000000))`, sampling ten independent Bernoulli trials
per week. Training samples stock returns and does not use the exact transition
kernel for updates. The up-count is sufficient here because both baskets are
equally weighted across stocks.

Each frozen checkpoint policy is evaluated at `x0` by a linear solve under the
known law, against the converged Task 2 value. ES evaluation is greedy; the two
epsilon-greedy evaluations **retain their exploration probabilities**.

Expected Figure 3 data:

| Training episodes | ES gap     | Epsilon 0.05 gap | Epsilon 0.30 gap |
| -----------------:| ----------:| ----------------:| ----------------:|
| 100               | 0.01873009 | 0.64861546       | 0.17430909       |
| 1,000             | 0.01873009 | 0.04013253       | 0.25490502       |
| 10,000            | 0.01873009 | 0.04013253       | 0.17430909       |
| 50,000            | 0.01873009 | 0.04013253       | 0.17430909       |
| 200,000           | 0.00000000 | 0.04013253       | 0.17430909       |

At the first/last checkpoints the greedy portfolio at wealth 10 is A/B for ES,
A/A for epsilon 0.05 and A/A for epsilon 0.30. An exact post-training diagnostic
checks the fixed-epsilon optima; it never supplies training targets or actions.

Table 2 tests ES and the preselected epsilon 0.30 policy on **20,000 fresh episodes
each**, using seeds 20261211 and 20261212 with the same stock-seed offset:

| Final policy | Lower exit fraction | Upper exit fraction | Mean weeks |
| ------------ | -------------------:| -------------------:| ----------:|
| ES greedy    | 0.59740             | 0.40260             | 43.75520   |
| Epsilon 0.30 | 0.64425             | 0.35575             | 38.52315   |

Before training, 1,000 pilot episodes per baseline use seeds 20261190/20261191.
The all-A and B-when-feasible policies have pilot mean lengths 49.277/18.003 weeks
and maximum lengths 305/118. Full pilot, training and testing diagnostics are saved.
The full Task 3 command took about 14-19 seconds on the authoring machine;
runtime varies with hardware.

Generated files:

- Figure 3: `figures/exploration_sensitivity.pdf` and its PNG copy.
- Checkpoint data: `results/mc_checkpoints.csv`.
- Table 2: `results/table2.csv`.
- Policies, Q estimates, counts, seeds and diagnostics: `results/task3.json`.

## Common market and reproducibility

Use ten independent stocks with starting price 1, weekly returns +0.5/-0.5 and
distinct up probabilities `0.40, 0.43, ..., 0.67`. Set `L=5`, `x0=10`, `H=16`,
grid `{5,...,15}`, `alpha=0.1` and `gamma=0.9`. Portfolio A invests 0.5 in each
stock (budget 5); B invests 1 in each (budget 10). B doubles expected profit
(0.350 versus 0.175) and quadruples variance (2.413500 versus 0.603375).

Rewards use the raw next wealth `Y`: `1-exp(-alpha*Y)`, including the exit trade.
For continuation, floor Y to the largest grid point no greater than Y and discard
the fractional residual. Exit when `Y<5` or `Y>=16`; subsequent rewards are zero.
A is feasible everywhere. Two all-up B trades give `10 -> 15 -> 20`, reaching the
upper exit with positive probability. Four consecutive all-down weeks force exit
under every admissible policy.

Each task can be run directly without saved output from earlier tasks, provided
all three source files are present. Output files are regenerated on every run.
With the specified versions and seeds, the CSV results reproduce; floating-point
last digits can vary across platforms, so compare exact values at `1e-9` accuracy.
Elapsed runtime and PDF metadata need not match.

## Remark and references

**None** (no other student's code or work used). Codex assisted me with writing part of
the code, particularly the more technically complex components. I also requested
Codex's help with how to create the GitHub repository and upload the files, as I
had limited prior experience with GitHub and was unfamiliar with repository creation.



The model and required algorithms follow the supplied *MH6832 Assignment 1*
brief and report template. Background: Sutton, R. S. and Barto, A. G. (2018),
*Reinforcement Learning: An Introduction*, 2nd ed., §§4.1–4.4 and §§5.3–5.4,
[MIT Press](https://mitpress.mit.edu/9780262039246/reinforcement-learning/).
