# QIP-SyCert (`icml-qip` Branch): Exploratory White-Box Benchmark & Independent Audit Report

> **Scope & Status**: This branch contains the exploratory `QIP-SyCert` + `Weak-QIP-SyCert` research prototype evaluated across `LLM-SRBench`, `SRSD-Feynman 120`, and `ODEBench-63`, archived with full raw JSON outputs in [`results/icml_official_benchmark_results.json`](../results/icml_official_benchmark_results.json) (2,349 runs, zero LLM calls, zero physical units). All numbers below are recomputed directly from that JSON. An independent strict ICML Area Chair audit (Codex) is documented transparently in Section 6, including all P0 fixes applied on this branch and remaining P1 protocol gaps before any conference submission.

## 1. Architecture (`src/sycert/qip_sycert.py`, `src/sycert/weak_sindy.py`)

`QIP-SyCert` combines five white-box symbolic discovery modules:
1. **Scale-Clustered Power-of-10 Equivariance** (single-linkage clustering of variable scales outside $[10^{-3}, 10^3]$) + model-free kNN/LAD feature screening.
2. **Sign-Invariant Monomial/Trig Peeling + Quotient-Mode 2-Monomial Sum Solver** (sign-separated tail L1-LAD + pairwise 2-column OLS + quotient shift pursuit for $y = c_1 M_1(x) + c_2 M_2(x)$ up to $p = 10$).
3. **Invertible Algebraic & Transcendental Pullbacks** ($1/y, y^2, 1/y^2, 1/\sqrt{y}, |y|^{3..5}, \log|y|, e^y, \arcsin, \operatorname{asinh}, \operatorname{acosh}, \operatorname{atanh}$).
4. **Collinear-Deduplicated Candès–Wakin–Boyd Iteratively Reweighted $\ell_1$ Basis Pursuit (CWB-IRL1)** via HiGHS LP over structured algebraic and transcendental dictionaries.
5. **Golub–Pereyra Variable Projection (VarPro)** + 2-round residual boosting + `SyCert` structural decomposition fallback, extended to noisy ODE trajectories via a **Weak-SINDy integral test-function layer + held-out weak-form BIC selection** (`src/sycert/weak_sindy.py`).

**Dictionary Disclosure**: The extended transcendental dictionary in `qip_sycert.py` includes structured nonlinear-dynamics atoms (such as `log(|x|+1)`, `sin/cos(log(|x|+1))`, `x_i*|x_j|^(1/3)`, `x_i*exp(-|x_j|)`, reciprocal trig, and logistic/cross-rational VarPro blocks) that were introduced iteratively during benchmark development. Consequently, cross-benchmark generalization claims require re-evaluation on strictly unseen test benchmarks with a frozen dictionary (see Section 6, P1).

**Runtime Budget Disclosure**: All runs in the archived JSON used a **cooperative soft budget** of `time_limit=12.0s` (not a hard OS kill timeout; final constant polishing in the archived run was not deadline-gated, now gated in code). Observed wall-clock distributions:
- `LLM-SRBench` (1,200 runs): median **11.25s**, p95 **13.21s**, max **16.13s** (579/1,200 exceeded 12.0s).
- `SRSD-120` (960 runs): median **7.76s**, p95 **13.21s**, max **19.81s** (340/960 exceeded 12.0s).
- `ODEBench-63` (`4.5s/dim` soft cap, 189 runs): `Weak-QIP` median **4.59s** (p95 **16.38s**, max **22.85s**) vs `FD-SINDy` median **0.72s** (p95 **2.35s**, max **3.28s**).

## 2. Study 1: `LLM-SRBench` (240 Problems, Zero LLM)

Train/validation points (`n_tr=256, n_val=128`) are sampled strictly inside official `train`; evaluation runs once on official unseen `test` and (when available) `ood_test`. Note that `LSR-Transform` has no `ood_test` split, so `StrictNum` on `LSR-Transform` checks `ID NRMSE < 1e-4` only.

Because `LSR-Synth` ground-truth strings contain uninstantiated symbolic parameter names (`alpha, beta, omega0`), pure parameterless SymPy algebraic identity (`PureSymPy`: `sympy_diff_zero` or `sympy_ratio_one`) applies directly to `LSR-Transform` (`43/111 = 38.7%`), whereas full symbolic accuracy across `LSR-Synth` requires running the official `LLM-SRBench` symbolic judge (not included in this zero-LLM run):

| Split | $N$ | `PureSymPy` (Exact Diff/Ratio Only) | `StrictNum` (`ID<1e-4` & `OOD<1e-3`) | `ID < 1e-3` | `ACC_0.1` ID | `ACC_0.1` OOD | Mean NED |
|---|---:|---:|---:|---:|---:|---:|---:|
| `LSR-Transform` | 111 | **43/111 (38.7%)** | **53/111 (47.7%)** | 59/111 (53.2%) | 73/111 (65.8%) | — | 0.563 |
| `LSR-Synth BioPop` | 24 | — *(symbolic params)* | 9/24 (37.5%) | 17/24 (70.8%) | 20/24 (83.3%) | 18/24 (75.0%) | 0.694 |
| `LSR-Synth ChemReact` | 36 | — *(symbolic params)* | 12/36 (33.3%) | 19/36 (52.8%) | 35/36 (97.2%) | 27/36 (75.0%) | 0.760 |
| `LSR-Synth MatSci` | 25 | 0/25 (0.0%) | 17/25 (68.0%) | 24/25 (96.0%) | 25/25 (100.0%) | 25/25 (100.0%) | 0.767 |
| `LSR-Synth PhysOsc` | 44 | — *(symbolic params)* | **24/44 (54.5%)** | 33/44 (75.0%) | 42/44 (95.5%) | 36/44 (81.8%) | 0.539 |
| **ALL `LLM-SRBench`** | **240** | **43/240 (17.9%)** | **115/240 (47.9%)** | **152/240 (63.3%)** | **195/240 (81.2%)** | **106/129 (82.2%)** | **0.623** |

**Surrogate-vs-Symbolic Gap**: Manual inspection of `StrictNum=True` predictions on `Bio`/`Chem`/`MatSci` confirms that low ID+OOD numerical error does **not** guarantee symbolic recovery:
- `CRK10` (`source=direct:id:sparse_alg`, `1.81s`, `ID=2.73e-6`, `OOD=7.35e-5`) and `CRK13` (`source=direct:id:rational`, `5.82s`, `ID=5.48e-7`, `OOD=1.89e-6`) are accurate algebraic/Padé surrogates rather than exact transcendental matches.
- `MatSci5` (`source=direct:trans_dict`, `12.32s`, `ID=1.07e-5`, `OOD=4.12e-5`) is a transcendental-dictionary surrogate rather than the exact real-power formula.
- `BPG8` (`source=direct:id:sparse_alg`, `2.99s`, `ID=7.18e-7`, `OOD=7.92e-5`) recovers the exact expanded polynomial `0.99096*P^(1/3) - 0.02540*P^2 + 1.98193*P`, differing only in factored vs. expanded representation.

## 3. Study 2: `SRSD-Feynman 120` (Custom 320-Point Sampling Protocol, NED, Dummy, Noise)

Generated via `srsd-benchmark` equation classes (`60` train / `60` val / `200` unseen clean test; `+2 Dummy` appends two log-uniform irrelevant variables; noisy arms inject relative RMS Gaussian noise into train/val only). Because sampling size and tree preprocessing differ from Matsubara et al.'s fixed datasets, these metrics are **not** directly equated to published table numbers without same-data baseline reruns.

| Regime | Noise-Tolerant Recovery (`<1e-4` or `<3σ`) | Strict `<1e-4` | $R^2 > 0.999$ | `SymExact` (Archived Scorer) | Mean NED | Median NED |
|---|---:|---:|---:|---:|---:|---:|
| **`SRSD-120` Clean (`0%`)** | **90/120 (75.0%)** | **90/120 (75.0%)** | **96/120 (80.0%)** | 70/120 (58.3%) | **0.408** | **0.286** |
| ↳ `Easy (30)` / `Medium (40)` / `Hard (50)` | 100.0% / 87.5% / 50.0% | 100.0% / 87.5% / 50.0% | 100.0% / 87.5% / 62.0% | — | 0.124 / 0.359 / 0.619 | — |
| **`SRSD-120 + 2 Dummy` (`0%`)** | **83/120 (69.2%)** | **83/120 (69.2%)** | **89/120 (74.2%)** | 60/120 (50.0%) | 0.460 | 0.536 |
| ↳ `Easy` / `Medium` / `Hard` (+2 Dummy) | 96.7% / 85.0% / 40.0% | 96.7% / 85.0% / 40.0% | 96.7% / 85.0% / 52.0% | — | 0.171 / 0.395 / 0.685 | — |
| **`SRSD-120` Noise `0.1%` (`1e-3`)** | 78/120 (65.0%) | 47/120 (39.2%) | 85/120 (70.8%) | 50/120 (41.7%) | 0.497 | 0.667 |
| **`SRSD-120` Noise `1.0%` (`1e-2`)** | 70/120 (58.3%) | 11/120 (9.2%) | 73/120 (60.8%) | 27/120 (22.5%) | 0.569 | 0.756 |

## 4. Study 3: Module Ablation (Cooperative 12s Soft Budget)

| Arm | `SRSD-120` Exact (`<1e-4`) | `SRSD` Mean NED | `LLM-SR` `StrictNum` | `PhysOsc` `StrictNum` | `LSR-Synth` (85) `ID<1e-3` |
|---|---:|---:|---:|---:|---:|
| **`full`** | **90/120 (75.0%)** | 0.408 | **115/240 (47.9%)** | **24/44 (54.5%)** | **60/85 (70.6%)** |
| `no_scale` | 79/120 (65.8%) | 0.454 | 115/240 (47.9%) | 26/44 (59.1%) | 59/85 (69.4%) |
| `no_peel` | 73/120 (60.8%) | 0.446 | 100/240 (41.7%) | 26/44 (59.1%) | 58/85 (68.2%) |
| `no_irl1` *(disables LP-BP + IRL1)* | 88/120 (73.3%) | 0.397 | 93/240 (38.8%) | **4/44 (9.1%)** | 60/85 (70.6%) |
| `no_varpro` | 90/120 (75.0%) | 0.392 | 112/240 (46.7%) | 23/44 (52.3%) | 56/85 (65.9%) |

**Ablation Takeaway**: Three pillars show strong, unambiguous causal impact: **Scale-Clustered Equivariance** (+9.2 pp on `SRSD-120`), **Quotient Peeling + 2-Monomial Sum** (+14.2 pp on `SRSD-120`, +6.2 pp on `LLM-SRBench`), and **LP-BP / CWB-IRL1** (+9.1 pp overall, +45.4 pp on `PhysOsc`). By contrast, `VarPro`'s net contribution is small (+0 on `SRSD-120`, +3 `StrictNum` / +4 `ID<1e-3` on `LLM-SRBench`, with 0 `SymExact` wins directly sourced from `varpro`) and requires further refinement before claiming it as a core pillar.

## 5. Study 4: `ODEBench-63` Noisy-Trajectory Reconstruction (No True Derivatives)

All **63/63** autonomous ODE systems are integrated from their first official initial condition ($M = 260$ steps, horizon $T \in \{10, 5, 2, 1\}$ chosen to avoid finite-time blowup) with relative Gaussian state noise $\sigma \in \{0\%, 1\%, 5\%\}$. Discovered ODEs are re-integrated from the true $x(0)$ over $[0, T]$ to measure trajectory $R^2$ against the clean reference trajectory. Note that `FD-SINDy` uses a shorter runtime (`0.72s` median vs `4.59s` for `Weak-QIP`) and delegates to the $k$-sparse pyramid rather than pure thresholded ridge alone; held-out initial-condition and future-horizon extrapolation tests remain to be added.

| State Noise $\sigma$ | Valid Systems | **`Weak-QIP-SyCert`** $R^2 > 0.99$ | **`Weak-QIP-SyCert`** $R^2 > 0.90$ | **`Weak-QIP-SyCert`** Median $R^2$ | `FD-SINDy` $R^2 > 0.99$ | `FD-SINDy` $R^2 > 0.90$ | `FD-SINDy` Median $R^2$ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **0.0%** | 63/63 | **56/63 (88.9%)** | **59/63 (93.7%)** | **1.0000** | 49/63 (77.8%) | 53/63 (84.1%) | 1.0000 |
| **1.0%** | 63/63 | **45/63 (71.4%)** | **52/63 (82.5%)** | **0.9999** | 30/63 (47.6%) | 41/63 (65.1%) | 0.9869 |
| **5.0%** | 63/63 | **30/63 (47.6%)** | **35/63 (55.6%)** | **0.9794** | 3/63 (4.8%) | 25/63 (39.7%) | 0.3168 |

## 6. Independent Codex ICML Area Chair Audit (`4/10 — Reject` Current Submission Readiness)

An independent read-only audit (`OpenAI Codex v0.177.1`) verified **100% numerical consistency** across all 2,349 JSON records (zero data fabrication, zero test-label leakage, zero per-problem answer hardcoding) and assigned **4/10 (Reject)** as an ICML paper draft in its current state (Novelty 5/10, Technical Soundness 4/10, Empirical Evidence 5/10, Reproducibility 4/10).

### P0 Issues Fixed Before Pushing `icml-qip`
- **P0.1 (`sr_metrics.py` false positive)**: Removed the heuristic `param_skel_strict` / `vars_ned_strict` pathways that falsely matched `c*x` vs `x^2`; separated `algebraic_exact`, `tree_skeleton_exact` (`NED == 0.0`), and `strict_num`; added Codex's exact negative counterexample to `tests/test_qip_sycert.py`.
- **P0.2 (Dictionary disclosure + unreachable VarPro branch)**: Added explicit benchmark-informed dictionary disclosure above and fixed the missing `(1, 2)` denominator pair in `qip_sycert.py`.
- **P0.3 (Soft budget disclosure + deadline gating)**: Gated final `polish_constants` by `deadline` and reported exact median/p95/max wall times above instead of claiming a hard 12s timeout.
- **P0.4 (`MatSci5` source attribution)**: Corrected `MatSci5` attribution to match JSON (`direct:trans_dict`, `12.32s`).
- **P0.5 (Reproducibility & cleanliness)**: Replaced hardcoded cluster path defaults and Windows-unsafe `workers=64` default in `run_icml_official_eval.py` with portable relative defaults, removed 110-char expression truncation, logged full expressions + environment metadata, and surfaced `fallback_error` instead of silently swallowing exceptions.

### P1 Roadmap Required Before ICML Submission
1. **Frozen minimal dictionary + unseen held-out benchmark**: Freeze a minimal elementary operator grammar with zero benchmark-derived composite atoms and evaluate on a fresh unseen benchmark + isolate `no_special_atoms`, `no_pullback`, and `LP-BP vs CWB-IRL1` ablations with multi-seed confidence intervals.
2. **Exact official evaluation harnesses & same-budget baselines**: Run the official `LLM-SRBench` symbolic judge, official `SRSD-Feynman` fixed datasets + same-machine `PySR`/`uDSR`, and `ODEBench` unseen initial-condition / future-horizon tests against equal-budget `PySINDy` / `Weak-SINDy` / `ODEFormer`.
3. **Unified identifiability theory**: Center the paper on *Quotient-Space Reduction + Scale Normalization + Reweighted Sparse Recovery* with formal identifiability conditions, complexity bounds, and explicit failure-mode analysis.
