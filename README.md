# Spectral-Gap RL: Learning Edge Weights That Speed Up Consensus

**PPO reached 87.3% of the SDP (FDLA) optimum and 1.31x the strongest analytic baseline (n = 20, 5 seeds).**

- 87.3%: seed-0 policy, $\lambda_2 = 0.576$ against the convex optimum $s^\star = 0.660$ on the same graph.
- 1.31x: mean $\lambda_2 = 0.795 \pm 0.146$ for PPO against $0.607 \pm 0.119$ for uniform weights (the strongest analytic baseline), across 5 independently trained seeds.

![Algebraic connectivity by weighting policy on the seed-0 graph, with the SDP bound](results/m2_er_tight/seed_0/lambda2_by_policy.png)

*$\lambda_2$ by weighting policy on the seed-0 Erdős–Rényi graph ($n = 20$, budget $B = 25$). The dashed line is the SDP optimum.*

Designed and led by Shrikrishna Rajule. Graduate course project, Spring 2026.

---

## The problem

In a linear consensus protocol, how fast a group of agents agrees is set by the algebraic connectivity $\lambda_2(L)$ of the weighted communication graph (the Fiedler value of its Laplacian). Raising $\lambda_2$ means faster agreement. Here, the edge set is fixed and the task is to choose edge weights that maximise $\lambda_2$ subject to:

- a per-edge bound $0 \le w_{ij} \le w_{\max}$, and
- a total communication budget $\sum w_{ij} \le B$.

## Approach

1. **Constrained MDP.** Edge re-weighting is posed as a sequential decision problem: the observation carries degree statistics, the lowest few eigenvalues of the current Laplacian (including $\lambda_2$), the current edge weights and the remaining budget; the action adjusts every edge weight, and a projection keeps the weights inside the bound and the budget. The reward is $\lambda_2$, with optional cost and over-budget penalties (off in the headline configuration).
2. **PPO with GAE** (TorchRL), warm-started from Metropolis weights.
3. **A provable upper bound.** On this setting, the problem is equivalent to the Boyd–Ghosh Fastest Distributed Linear Averaging (FDLA) semidefinite program, solved with CVXPY + SCS. The SDP optimum is used as a hard ceiling to score the learned policy, so the result is "how close to optimal", not only "better than a heuristic".
4. **Analytic baselines:** uniform, Metropolis and degree-proportional weights.

## Results

| Experiment | Setup | Result |
|---|---|---|
| Re-weighting vs. baselines | Erdős–Rényi, $n = 20$, $B = 25$, 5 seeds | PPO $\lambda_2 = 0.795 \pm 0.146$ vs. uniform $0.607 \pm 0.119$, Metropolis $0.167 \pm 0.033$ (1.31x uniform) |
| Re-weighting vs. SDP optimum | seed 0 | $s^\star = 0.660$; PPO $\lambda_2 = 0.576$, i.e. **87.3% of the optimum** |
| Edge failures | i.i.d. edge failures at $p \in \{0, 0.1, 0.2, 0.3\}$ | PPO beats uniform and Metropolis weighting at every failure rate |
| Geometric swarm | agents move in the plane; 10 evaluation seeds | PPO mean $\lambda_2 = 0.34$ vs. collision-aware centroid $0.30$ vs. random $0.27$ |
| Discrete rewiring | flat-MLP categorical head over edge toggles | PPO loses to random rewiring on **10/10** held-out seeds (negative result) |

Every number traces to a CSV or JSON file in `results/`:

| Claim | Source |
|---|---|
| PPO vs. baselines, 5 seeds | `results/m2_er_tight/eval_agg.csv` |
| 87.3% of the SDP optimum | `results/m2_er_tight/sdp.json`, `results/m2_er_tight/seed_0/eval.csv` |
| Edge failures | `results/m3b_clean/robustness.csv` (and `results/m3b_perturb/robustness.csv`) |
| Geometric swarm | `results/m3c_v3/eval.csv` |
| Discrete rewiring | `results/m3a_v3/eval.csv` |

### Extensions beyond the SDP setting

- **Stochastic edge failures.** The same policy class is evaluated with edges dropping out at random. A clean-trained policy and a policy trained with failures in the loop ($p = 0.15$) were both tested; both beat the analytic baselines, and training with failures did not improve on the clean-trained policy.
- **Geometric swarm.** Agents control planar velocity; edge weights follow a truncated Gaussian distance kernel, with a minimum separation constraint. The SDP no longer applies here.
- **Discrete rewiring (negative result).** Replacing continuous re-weighting with a categorical choice over node pairs fails: an action index has no consistent meaning across resampled graphs, so the flat MLP does not generalise across topologies. This motivates a permutation-equivariant (graph-network) actor as future work.

### Limitations, stated plainly

1. **Evaluation graphs.** Each M2 policy is trained on one fixed Erdős–Rényi support and evaluated on that support from five held-out consensus initial conditions (25 evaluation rows across 5 seeds). The "5 seeds" are therefore 5 distinct graphs; $\lambda_2$ is identical within a seed.
2. **Geometric swarm variance.** PPO's mean beats the collision-aware centroid, but it wins head-to-head on only 4 of 10 seeds.
3. **Edge-failure experiment uses a separate policy,** trained on a relaxed budget ($B = m \cdot w_{\max}$), not the headline checkpoint.
4. **Centralised observation.** The policy sees eigenvalues of the global Laplacian, which a decentralised deployment would not have.

## Scope

- **Simulation only** (NumPy/SciPy graph and consensus models).
- **One centralised PPO policy** that sets all edge weights. This is not multi-agent RL.
- Graphs of $n = 20$ nodes for the learning experiments; CPU training.

## Repository layout

```
spectral-gap-rl/
├── src/spectralrl/      # the library
│   ├── graphs/          # generators, Laplacian, Fiedler value
│   ├── consensus/       # discrete-time consensus dynamics + metrics
│   ├── baselines/       # uniform / Metropolis / degree-proportional / FDLA SDP
│   ├── envs/            # Gymnasium envs (re-weight, rewire, geometric)
│   ├── rl/              # PPO training loop, actor/critic, evaluation
│   ├── robustness/      # edge-failure perturbation wrapper
│   └── utils/           # logging + seeding helpers
├── scripts/             # entry points: train / evaluate / plot
├── configs/             # YAML configs, one per experiment variant
├── tests/               # pytest suite
├── results/             # evaluation CSVs, SDP JSONs, plots (PNG)
├── report/              # technical report (LaTeX source, bibliography, figure PDFs)
├── pyproject.toml · requirements.txt · environment.yml
└── LICENSE
```

Experiment folders: `m1` = graph families and convergence; `m2_er_tight` = headline re-weighting (tight budget, 5 seeds); `m2_er_ms` = relaxed budget, 5 seeds; `m3b_*` = edge failures; `m3c*` = geometric swarm; `m3a*` = discrete rewiring; `geom` = swarm demo. Version suffixes (`_v2`, `_v3`) are iterations; `v3` is the final one, and earlier ones are kept for the record. `results/m2` and `results/m3` are an early single-seed run on a ring graph and are not part of the reported results.

## Install

```bash
# conda
conda env create -f environment.yml
conda activate spectralrl
pip install -e .

# or pip / venv
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

CVXPY + SCS are needed only for the SDP bound (`scripts/m2_sdp_bound.py`).

## Tests

```bash
pytest -q
```

Covers graph generators and closed-form eigenvalues, consensus step size and convergence metrics, baseline weight formulas and budget, environment shapes / clipping / projection, and reward composition.

## Reproduce the results

Trained checkpoints are not included; training writes them to `runs/`. Configs default to CPU; a GPU is not required. Training takes about 20 minutes per re-weighting seed on a CPU.

```bash
# Graph families: topology -> lambda2 -> convergence time
python scripts/m1_baseline.py --out results/m1

# Headline: 5 PPO seeds, tight budget, SDP bound on seed 0, aggregate
python scripts/run_multiseed.py --script scripts/m2_train_reweight.py \
    --config configs/ppo_m2_er_tight.yaml --seeds 0 1 2 3 4 --out runs/m2_er_tight
python scripts/m2_sdp_bound.py --ckpt runs/m2_er_tight/seed_0/best.pt \
    --out results/m2_er_tight/sdp.json
python scripts/m2_eval_multiseed.py --runs-dir runs/m2_er_tight \
    --out results/m2_er_tight --sdp-json results/m2_er_tight/sdp.json

# Edge failures: clean-trained vs. failure-trained policy
python scripts/m2_train_reweight.py --config configs/ppo_m2_er.yaml         --out runs/m2_er_ms/seed_0
python scripts/m2_train_reweight.py --config configs/ppo_m2_er_perturb.yaml --out runs/m2_er_perturb
python scripts/m3_robustness.py --ckpt runs/m2_er_ms/seed_0/best.pt --out results/m3b_clean   --label clean
python scripts/m3_robustness.py --ckpt runs/m2_er_perturb/best.pt   --out results/m3b_perturb --label perturb

# Geometric swarm
python scripts/m3c_train_geometric.py --config configs/ppo_m3c_v3.yaml --out runs/m3c_v3
python scripts/m3c_eval_geometric.py  --ckpt runs/m3c_v3/best.pt      --out results/m3c_v3

# Discrete rewiring (negative result); --skip-greedy drops the slow greedy oracle
python scripts/m3_train_rewire.py  --config configs/ppo_m3a_v3.yaml --out runs/m3a_v3
python scripts/m3a_eval_rewire.py  --ckpt runs/m3a_v3/best.pt       --out results/m3a_v3
```

## Technical report

`report/FinalReport.tex` holds the full write-up (problem statement, the SDP equivalence and its proof, method, and all experiments). Build it with a standard TeX Live install (the `IEEEtran` class ships with TeX Live):

```bash
cd report
pdflatex FinalReport.tex && bibtex FinalReport && pdflatex FinalReport.tex && pdflatex FinalReport.tex
```

## Credits

- Algorithms: PPO (Schulman et al., 2017) and GAE (Schulman et al., 2016); FDLA (Xiao and Boyd, 2004); the convex SDP for $\lambda_2$ maximisation (Boyd, 2006; Ghosh and Boyd, 2006); algebraic connectivity (Fiedler, 1973). Full bibliography: `report/Reference.bib`.
- Libraries: [PyTorch](https://pytorch.org), [TorchRL](https://pytorch.org/rl), [Gymnasium](https://gymnasium.farama.org), [CVXPY](https://www.cvxpy.org) with [SCS](https://www.cvxgrp.org/scs/), NumPy, SciPy, NetworkX, Matplotlib.

## License

Apache License 2.0. See `LICENSE`. Copyright 2026 Shrikrishna Rajule.
