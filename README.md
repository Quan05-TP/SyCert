# SyCert

**Certifying Minimum Depth in Symbolic Regression with Typed Decomposition and Cross-Sample Loss Bounds**

`SyCert` is an exact branch-and-certify solver and proof-verification suite for dimensionally typed symbolic regression. It computes verifiable full-sample risk lower bounds and minimum-depth certificates across squared, $\ell_1$, quantile, Huber, relative, squared log-residual, and variance-floored BIC objectives. The extended `SyCert+` engine combines a canonical symmetry/inverse-pair quotient hypergraph, five exact cross-sample nonlinear semantic cut families, and a deterministic multi-hypothesis structural decomposition and semantic-backpropagation large neighborhood search oracle, alongside the verifiable policy interface (`SyCert-PD`) for learned or language-model guidance.

## Repository Layout

```text
SyCert/
├── src/sycert/              # Core solver, typed hypergraph, semantic cuts, decomposition oracle, replay checker
│   ├── typed_grammar.py     # Rational-unit preorder hypergraph H_{B,D} & canonical quotient (Thm. 1, Cor. 2)
│   ├── loss_bounds.py       # Prediction outer-envelopes, dual bounds, BIC, pair cuts (Theorem 3)
│   ├── semantic_cuts.py     # Joint-sample box/MUS, MVT pairs, interval-ray, pole-free quotient, FBBT (Theorem 4)
│   ├── structural_decomp.py # Multi-hypothesis structural decomposition & semantic-backpropagation LNS oracle
│   ├── aif_sycert.py        # AIF-SyCert: replacing AI Feynman's brute-force module with SyCert & LP-BP/LAD peeling
│   ├── certified_search.py  # Anytime branch-and-certify engine (Algorithm 1, Theorem 5)
│   ├── proof_replay.py      # Solver-independent exact rational/interval verifier
│   ├── scip_policy.py       # ProofActionValidator, verifiable search policies, SyCert-PD (Prop. 6)
│   ├── blind_benchmark.py   # Deterministic frozen zero-leakage benchmark generator (joc-blind-2.1)
│   ├── minlp_core.py        # Monolithic SCIP formulations (Imp-FI, Imp-FI-PU, Imp-FI-DF, Typed-Hull-SCIP)
│   ├── experiments.py       # Study 0-T, A, B, and C benchmark runners
│   ├── gross_outlier_study.py
│   ├── causal_ablation.py
│   ├── primal_dual_study.py
│   ├── sga_comparator.py
│   ├── transcendental_benchmark.py
│   ├── sym_eval.py
│   ├── lie_symmetry.py
│   ├── evo_minlp.py
│   └── evo_minlp_ext.py
├── scripts/
│   ├── verify_certificates.py          # Offline replay of all 120 archived certificates (no SCIP/GPU)
│   ├── build_paper_artifacts.py        # Regenerates all 11 LaTeX tables and 4 figures from results/
│   ├── run_feynman71_benchmark.py      # 6-arm + 4-regime Feynman-71 benchmark (AIF-SyCert vs MINLP/STreCH/AIF-BF)
│   ├── run_t13_n10k.py                 # Reproduces N=10,000 T13 minimum-depth=3 certification
│   ├── run_studyA_envelope_ablation.py # Study A Envelope-NoMaster isolation ablation (120 runs)
│   ├── run_studyA_sycert_v2.py         # Study A SyCert+ full-sample benchmark up to N=10,000 (120 runs)
│   ├── run_dir1_semantic_ablation.py   # Correlated-sign soundness audit & depth-2 semantic-cut ablation
│   ├── run_dir2_decomp_ablation.py     # Depth 4-6 clean & noisy structural decomposition ablation (280 runs)
│   ├── run_experiments.py              # CLI for Studies 0-T, A, B, C
│   ├── run_study0t.py                  # CLI for Study 0-T single-seed transcendental check
│   ├── run_studyB_outliers.py          # CLI for Study B+ 5% +/-5.0 gross-outlier stress test
│   ├── run_studyC2_causal.py           # CLI for Study C2 paired proof-triggered causal ablation
│   ├── run_studyC_progressive.py       # CLI for progressive SyCert-PD (d=2 -> 5)
│   └── run_sga_comparator.py           # CLI for unconstrained primal LLM comparator and SI unit audit
├── tests/                   # Automated pytest suite (Theorems 1-5, Corollary 2, Proposition 6, tamper checks)
├── certificates/            # 89 archived policy-replay proof bundles (.json.gz), frozen .npz data, and manifest
├── certificates_v2/         # 31 archived SyCert+ semantic-cut proof bundles (.json.gz) and matching .npz data
├── results/                 # Raw JSON experiment outputs powering every manuscript table and figure
└── paper/                   # LaTeX manuscript (sycert_joc.tex), BibTeX, generated tables & figures
```

## Installation

Python 3.10+ is required. Run all commands below from the repository root.

```bash
git clone https://github.com/Quan05-TP/SyCert.git
cd SyCert
pip install -e ".[dev]"
```

Optional extras for running full SCIP master solves, GBDT baselines, or local GGUF LLM policies:

```bash
pip install -e ".[scip]"    # PySCIPOpt / SCIP (Studies 0-T, A, B, C)
pip install -e ".[gbdt]"    # LightGBM + scikit-learn (GBDTProof baseline)
pip install -e ".[llm]"     # llama-cpp-python (local Qwen2.5-Coder-7B-Instruct-Q4_K_M)
```

## Quick Verification (No SCIP or GPU Required)

1. **Run the unit test suite** (verifies hypergraph bijection, `T08` LP witness exclusion, 400 randomized multi-loss bounds, tamper rejection, `joc-blind-2.1` determinism, AST expression filtering, and policy replay):

```bash
pytest -v
```

2. **Independently replay all 120 archived proof certificates** (89 policy-transcript bundles in `certificates/` plus 31 `SyCert+` semantic-cut bundles in `certificates_v2/`, including automated $N=10{,}000$ depth-3 certificates):

```bash
python scripts/verify_certificates.py
python scripts/verify_certificates.py --cert-dir certificates_v2 --allow-missing-policy --expected-count 0
```

3. **Reproduce the $N=10{,}000$ thermodynamic work (`T13`) minimum-depth $= 3$ certification**:

```bash
python scripts/run_t13_n10k.py
```

4. **Regenerate all manuscript LaTeX tables and figures from `results/`**:

```bash
python scripts/build_paper_artifacts.py
```

5. **Compile the LaTeX manuscript** (requires TeX Live with `xelatex` + `bibtex`, Times New Roman / TeX Gyre Termes Math, and TikZ):

```bash
(cd paper && xelatex sycert_joc.tex && bibtex sycert_joc && xelatex sycert_joc.tex && xelatex sycert_joc.tex)
```

## Minimal Python Usage

```python
import numpy as np
from sycert import CertifiedSymbolicSolver, verify_certificate

rng = np.random.default_rng(42)
X = rng.uniform(1.0, 4.0, size=(100, 3))
y = X[:, 0] * np.log(X[:, 1] / X[:, 2])  # E * log(V / W)

units = [[1, 2, -2, 0, 0], [0, 3, 0, 0, 0], [0, 3, 0, 0, 0]]
target = [1, 2, -2, 0, 0]
ops = ("+", "-", "*", "/", "sin", "cos", "exp", "log")

result = CertifiedSymbolicSolver().solve(
    X, y, ops, units, target,
    max_nodes=13,
    max_depth=3,
    loss_type="mse",
    risk_threshold=1e-8,
    time_limit=30.0,
    use_scip_master=False,
)

audit = verify_certificate(result["certificate"], X, y)
print("Certified minimum depth:", result["minimum_depth"])
print("Offline replay valid:", audit["valid"], "leaves:", audit["leaves"])
```

## Reproducing Full Computational Studies

### 1. Generate the Frozen Zero-Leakage Benchmark (`joc-blind-2.1`)

Generates all 432 `.npz` datasets (12 Dev + 24 Blind families across $N \in \{100, 1{,}000, 10{,}000\}$ and 4 noise regimes) with deterministic SHA-256 verification. Exact Linux binary64 arrays used in archived proof bundles and the original 432-dataset manifest (`certificates/frozen_blind_manifest.json`) are committed directly under `certificates/` to avoid cross-platform `libm` last-bit differences during proof replay.

```bash
python -m sycert.blind_benchmark data/frozen_blind
```

### 2. Study 0-T (Monolithic Transcendental Formulation Audit, SCIP)

```bash
python scripts/run_experiments.py --suite study0t_audit --workers 16 --output results/runs/study0t
```

### 3. Study A (Full-Sample Risk Certification and Master-Cut Isolation up to $N=10{,}000$)

```bash
python scripts/run_experiments.py --suite certified_depth --bank data/frozen_blind --workers 16 --output results/runs/studyA
python scripts/run_studyA_envelope_ablation.py --bank data/frozen_blind --workers 16 --output results/runs/studyA_env
python scripts/run_studyA_sycert_v2.py --bank data/frozen_blind --workers 8 --output results/runs/studyA_v2
```

### 3b. Semantic-Cut Isolation and Depth 4--6 Structural Decomposition Ablations

```bash
python scripts/run_dir1_semantic_ablation.py --workers 6 --output results/runs/dir1
python scripts/run_dir2_decomp_ablation.py --workers 8 --output results/runs/dir2
```

### 4. Study B & B+ (Multi-Loss Certification & 5% $\pm 5.0$ Gross Outliers)

```bash
python scripts/run_experiments.py --suite multiloss_robust --bank data/frozen_blind --workers 16 --output results/runs/studyB
python scripts/run_studyB_outliers.py --output results/runs/studyBp
```

### 5. Study C, C+, and C2 (Search Policies, Unconstrained Primal LLM Audit, and Proof-Triggered Causal Ablation)

Requires a local GGUF checkpoint (experiments used `Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf` served via `llama-cpp-python`). Replace `/path/to/Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf` with the local checkpoint path:

```bash
# Study C: Six-policy ablation
python scripts/run_experiments.py --suite llm_policy --bank data/frozen_blind --model /path/to/Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf --workers 1 --output results/runs/studyC

# Study C+: Unconstrained SameQwen-SymbolicSGA-Style baseline and SI admissibility audit
python scripts/run_sga_comparator.py --bank data/frozen_blind --model /path/to/Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf --output results/runs/studyC_sga

# Study C2: Paired proof-triggered causal ablation (TypedSynth-NoCert vs SyCert-PD)
python scripts/run_studyC2_causal.py --bank data/frozen_blind --model /path/to/Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf --output results/runs/studyC2

# Progressive SyCert-PD (d=2 -> 5)
python scripts/run_studyC_progressive.py --bank data/frozen_blind --model /path/to/Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf --sga-rows results/runs/studyC_sga/sga_rows.json --output results/runs/studyC_pd
```

## License

MIT License. See [LICENSE](LICENSE).
