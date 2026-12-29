# Benchmarking guide

The repository has three deterministic synthetic studies with separate
questions and JSON schemas.  None is a public benchmark or evidence of
production superiority.

## 1. Checkpoint replay

```bash
python benchmark_dynamic.py
python benchmark_dynamic.py \
  --seeds 3,7 \
  --trajectories-per-seed 50 \
  --sweep-cases-per-seed 10 \
  --json dynamic-results.json \
  --svg progress-curve.svg
```

Each event starts from one sampled checkpoint. The simulator estimates the
remaining work for one recovery decision per policy. It does not run a live
agent or follow the new branch through later decisions. The evaluator in
`benchmark_dynamic_evaluator.py` uses its own scoring rules. The checkpoint
records four kinds of state.

- Completed DAG artifacts with producer, quality and portability
- One in-flight requirement with owner, completed fraction, partial quality
  and portability
- Elapsed cost and latency
- Active route and optional failure evidence

For a retained owner, the evaluator reuses all completed in-flight work.  For
a new owner, it reuses only the portable fraction and executes the remainder.
That concrete remaining work drives added cost and recovery latency.  Final
quality uses a weighted geometric mean plus a bottleneck term, and pair
compatibility is multiplicative.  No scalar-progress handoff equation is used.

The suite compares seven policies.

- Progress-aware SAGE
- Identical SAGE with in-flight progress masked to zero
- Continue when available
- Hand off when available
- Static greedy team formation
- Bounded static coalition and assignment enumeration with DAG-edge cost
- A hidden-state oracle that prefers feasible plans

The JSON format remains schema 1. Compare runs with the same `evaluator`
identifier. Version `checkpoint_artifact_v2` applies the following rules.

- Every policy excludes failed, unavailable and unauthorized agents. The
  evaluator rejects illegal teams before scoring. Failure of the incumbent
  forces a single-peer handoff. The `always_continue` and `static_greedy`
  baselines then use the same visible peer ranking as `always_handoff`. If
  only the incumbent is eligible, the latter continues. The default sample
  has 138 incumbent failures out of 1,000 events.
- All teams have at most three members. Collaboration includes the incumbent
  even when it only coordinates. Enumerated plans cover idle coordinators and
  charge every selected agent. The oracle maximizes realized utility among
  feasible plans, or among all legal plans if none are feasible. A plan that
  violates a resource limit can outscore a feasible plan on raw utility.
- All strategies receive the original limits minus sunk cost and elapsed
  time. An exhausted checkpoint raises an error. Estimates can still miss
  deadlines because each policy uses its own forecasting model.

The default full-pool results report the mean and population standard
deviation across five seed means with 200 checkpoints per seed.

| Strategy | Utility | Added cost / budget | Recovery latency / deadline | Wasted work | Switch rate | Deadline miss |
|---|---:|---:|---:|---:|---:|---:|
| Progress-aware SAGE | 0.296 ± 0.021 | 0.189 ± 0.006 | 0.425 ± 0.015 | 0.058 ± 0.004 | 57.8% | 23.4% |
| Progress-masked SAGE | 0.288 ± 0.019 | 0.200 ± 0.007 | 0.433 ± 0.019 | 0.102 ± 0.010 | 79.4% | 23.7% |
| Continue if available | 0.211 ± 0.020 | 0.140 ± 0.004 | 0.472 ± 0.021 | 0.017 ± 0.003 | 13.8% | 28.1% |
| Hand off if available | 0.290 ± 0.017 | 0.237 ± 0.007 | 0.508 ± 0.033 | 0.130 ± 0.010 | 100.0% | 30.5% |
| Static greedy team | 0.296 ± 0.017 | 0.234 ± 0.011 | 0.456 ± 0.018 | 0.080 ± 0.007 | 68.9% | 26.0% |
| Static coalition enumeration | 0.326 ± 0.017 | 0.270 ± 0.010 | 0.465 ± 0.022 | 0.115 ± 0.005 | 95.5% | 26.7% |
| Feasibility-first oracle | 0.385 ± 0.020 | 0.254 ± 0.010 | 0.411 ± 0.015 | 0.090 ± 0.006 | 94.1% | 19.6% |

### Agent pool sensitivity

Run `python benchmark_dynamic.py --json dynamic-results.json` to reproduce
this table. The full pool is under `trajectory_replay` and four subsets under
`pool_sensitivity`. Each pool sees the same checkpoints regenerated from the
same seeds. The core includes the generalist and reviewer so secure tasks have
a replacement even after an incumbent failure. Each additional specialist is
tested separately. The full pool combines all three.

For each seed, subtract the baseline's mean utility from progress-aware
SAGE's mean utility on the same events. The table reports the mean and
population standard deviation of these five paired differences. Positive
values favor progress-aware SAGE. These spreads describe seed variation and
do not establish statistical significance.

| Pool | Aware − masked | Aware − static coalition |
|---|---:|---:|
| Core | −0.0015 ± 0.0021 | +0.0039 ± 0.0058 |
| Core + coder | +0.0012 ± 0.0048 | −0.0035 ± 0.0040 |
| Core + researcher | −0.0010 ± 0.0016 | +0.0083 ± 0.0048 |
| Core + vision | +0.0044 ± 0.0041 | −0.0228 ± 0.0050 |
| Full | +0.0072 ± 0.0080 | −0.0305 ± 0.0054 |

The measured ranking changes with the pool. In the full registry, static
coalition enumeration leads on utility, while SAGE uses less additional
budget, wastes less work and misses fewer deadlines. This study uses
synthetic agent profiles and shared scenarios, so it cannot establish how a
new registry will behave.

### Controlled progress intervention

The intervention uses a near-substitutable incumbent and research specialist.
For every generated case it holds task, registry, difficulty, artifact
portability, budget, and deadline fixed and changes only the in-flight fraction.

| In-flight fraction | Aware − masked utility |
|---:|---:|
| 0.0 | +0.0000 |
| 0.1 | +0.0114 |
| 0.2 | +0.0307 |
| 0.3 | +0.0375 |
| 0.4 | +0.0418 |
| 0.5 | +0.0463 |
| 0.6 | +0.0511 |
| 0.7 | +0.0562 |
| 0.8 | +0.0618 |
| 0.9 | +0.0684 |

This curve tests a specific continuation/handoff boundary.  Large capability
gaps remain in the trajectory suite because they can justify switching even
late in execution.

## 2. Requirement-conditioned trust convergence

```bash
python benchmark_trust.py
python benchmark_trust.py --seeds 3,7 --observations 250 --json trust-results.json
```

The per-requirement and single-reputation models receive exactly the same
exogenous round-robin evidence.  There is no exploration bonus and no
policy-dependent data collection.  Reported Brier score evaluates the full
agent/requirement matrix; selection regret measures the latent success gap from
the best agent for each requirement.

After 500 observations per seed in the heterogeneous specialist scenario:

| Trust model | Last-window Brier | Last-window selection regret | Mean identification observation |
|---|---:|---:|---:|
| **Per-requirement** | **0.0125 ± 0.0018** | **0.0094 ± 0.0008** | **20.0** |
| Single reputation | 0.0355 ± 0.0008 | 0.0310 ± 0.0359 | 38.2 |

The homogeneous negative control gives both models zero selection regret.  The
per-requirement representation has higher Brier error there because it has more
parameters and no specialization to learn; this is a useful negative result,
not hidden from the report.

## 3. Independent-task regression and learning ablations

```bash
python benchmark.py
python benchmark.py --seeds 3,7 --tasks-per-seed 200
python benchmark.py --json benchmark-results.json
```

`benchmark_evaluator.py` is structurally different from the router:

- independently specified latent capabilities include ranking reversals;
- quality uses a weighted geometric mean plus bottleneck, not assigned-owner
  coverage;
- pair compatibility is multiplicative rather than an additive synergy reward;
- realized cost uses nonlinear assigned workload plus startup cost;
- realized latency and handoff quality use evaluator-specific equations.

Default results cover five seeds and 500 tasks per seed:

| Strategy | Quality | Common utility | Cost / budget | Deadline miss |
|---|---:|---:|---:|---:|
| Incumbent only | 0.332 ± 0.009 | 0.134 ± 0.008 | 0.245 ± 0.005 | 38.0% |
| Advertised-skill solo | 0.445 ± 0.009 | 0.242 ± 0.009 | 0.302 ± 0.004 | 31.1% |
| Hidden feasible solo oracle | 0.473 ± 0.007 | 0.316 ± 0.008 | 0.280 ± 0.004 | 21.8% |
| Random team | 0.301 ± 0.006 | 0.103 ± 0.008 | 0.334 ± 0.010 | 32.3% |
| Greedy team | 0.577 ± 0.007 | 0.387 ± 0.009 | 0.435 ± 0.011 | 23.8% |
| Static SAGE | 0.491 ± 0.005 | 0.334 ± 0.008 | 0.327 ± 0.009 | 23.6% |
| **Learned SAGE, no exploration** | **0.613 ± 0.005** | **0.433 ± 0.008** | 0.428 ± 0.011 | 21.7% |
| Learned SAGE, exploration | 0.606 ± 0.005 | 0.427 ± 0.007 | 0.422 ± 0.012 | 21.3% |
| Learned SAGE, random prior | 0.447 ± 0.052 | 0.308 ± 0.049 | **0.297 ± 0.034** | **15.2%** |

The informed no-exploration policy still starts strong, so its prior matters.
Exploration does not explain the aggregate gain, and random-prior learning does
not catch the informed policy within 500 tasks.  The JSON report contains the
exact first/last-window values.

## 4. Routing latency

```bash
python benchmark_scaling.py
python benchmark_scaling.py --compare-unfiltered
```

The default `candidate_limit=12` bounds local combinatorial search.  Results
exclude registry/network latency and are machine-dependent.  One Apple Silicon
development run measured top-12 medians of 78.4, 78.9, and 80.1 ms at 20, 40,
and 80 registered agents; an unfiltered single-repeat comparison measured
approximately 228, 460, and 924 ms.

## Requirements for publishable evaluation

A stronger study needs checkpointed real executions, public or auditable task
traces, heterogeneous endpoints, repeated stochastic runs, an independently
governed artifact evaluator, calibration curves, logged propensities, causal
off-policy evaluation, churn and adversarial bids, security tests, and
end-to-end cost accounting.
