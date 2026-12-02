"""
transcendental_benchmark.py — Study 0-T: Exact Transcendental MINLP Tightness Benchmark
Directly completing Kim, Leyffer & Balaprakash (2023, INFORMS JoC) p.30 open extensions:
  - Non-algebraic transcendental operators {sin, cos, exp, log} in SCIP 10.0
  - Comparing Imp-FI vs Imp-FI-PU (pairwise additive unit cuts) vs Imp-FI-DF (Full-Tree Transcendental Dimensional Flow + 0-1 Leaf-Unit Cuts)
Across 16 textbook Feynman transcendental physics laws with exact SI units (max_depth=2, 45s limit, 16 CPU workers).
"""
import json, os, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "study0t_transcendental"


def build_trans_benchmark(n=10, data_seed=2026):
    rng = np.random.default_rng(data_seed)
    # SI vector: [M, L, T, I, Theta]
    M, L, T, I, Th = [1,0,0,0,0], [0,1,0,0,0], [0,0,1,0,0], [0,0,0,1,0], [0,0,0,0,1]
    DIM0 = [0,0,0,0,0]
    FORCE = [1,1,-2,0,0]
    ENERGY = [1,2,-2,0,0]
    ENTROPY = [1,2,-2,0,-1]
    VOL = [0,3,0,0,0]
    FREQ = [0,0,-1,0,0]
    WAVENUM = [0,-1,0,0,0]
    INTENS = [1,0,-3,0,0]
    NUMDENS = [0,-3,0,0,0]
    MAGMOM = [0,2,0,1,0]
    BFIELD = [1,0,-2,-1,0]

    # 16 canonical physics transcendental equations (10 exact depth-2 + 6 depth 3-4 Feynman laws)
    eqs = [
        # --- Exact Depth-2 Transcendental Laws (must solve to optimal obj ~ 0!) ---
        ("T01_snell_I.26.2", 2, lambda X: np.sin(X[:,0]) / np.sin(X[:,1]),
         rng.uniform(0.3, 1.3, (n, 2)), [DIM0, DIM0], DIM0, ("+", "-", "*", "/", "sin", "cos")),
        ("T02_force_sin", 2, lambda X: X[:,0] * np.sin(X[:,1]),
         rng.uniform(0.5, 2.5, (n, 2)), [FORCE, DIM0], FORCE, ("+", "-", "*", "/", "sin", "cos", "exp", "log")),
        ("T03_force_cos", 2, lambda X: X[:,0] * np.cos(X[:,1]),
         rng.uniform(0.5, 2.5, (n, 2)), [FORCE, DIM0], FORCE, ("+", "-", "*", "/", "sin", "cos", "exp", "log")),
        ("T04_boltzmann_exp", 2, lambda X: X[:,0] * np.exp(X[:,1]),
         np.column_stack([rng.uniform(1.0, 3.0, n), rng.uniform(-1.0, 1.0, n)]),
         [NUMDENS, DIM0], NUMDENS, ("+", "-", "*", "/", "sin", "cos", "exp", "log")),
        ("T05_entropy_log", 2, lambda X: X[:,0] * np.log(X[:,1]),
         rng.uniform(1.2, 4.0, (n, 2)), [ENTROPY, DIM0], ENTROPY, ("+", "-", "*", "/", "sin", "cos", "exp", "log")),
        ("T06_harmonic_cos_wt", 2, lambda X: np.cos(X[:,0] * X[:,1]),
         rng.uniform(0.4, 2.0, (n, 2)), [FREQ, T], DIM0, ("+", "-", "*", "/", "sin", "cos", "exp", "log")),
        ("T07_harmonic_sin_wt", 2, lambda X: np.sin(X[:,0] * X[:,1]),
         rng.uniform(0.4, 2.0, (n, 2)), [FREQ, T], DIM0, ("+", "-", "*", "/", "sin", "cos", "exp", "log")),
        ("T08_log_vol_ratio", 2, lambda X: np.log(X[:,0] / X[:,1]),
         rng.uniform(1.0, 4.0, (n, 2)), [VOL, VOL], DIM0, ("+", "-", "*", "/", "sin", "cos", "exp", "log")),
        ("T09_exp_len_ratio", 2, lambda X: np.exp(X[:,0] / X[:,1]),
         np.column_stack([rng.uniform(-1.5, 1.0, n), rng.uniform(1.0, 3.0, n)]),
         [L, L], DIM0, ("+", "-", "*", "/", "sin", "cos", "exp", "log")),
        ("T10_sin_arc_ratio", 2, lambda X: np.sin(X[:,0] / X[:,1]),
         np.column_stack([rng.uniform(0.4, 1.5, n), rng.uniform(1.0, 3.0, n)]),
         [L, L], DIM0, ("+", "-", "*", "/", "sin", "cos", "exp", "log")),

        # --- Deeper (Depth 3-4) Textbook Feynman Transcendental Laws tested at max_depth=2 ---
        ("T11_Feyn_I.18.12_torque", 3, lambda X: X[:,0] * X[:,1] * np.sin(X[:,2]),
         rng.uniform(0.5, 2.5, (n, 3)), [L, FORCE, DIM0], ENERGY, ("+", "-", "*", "/", "sin", "cos", "exp", "log")),
        ("T12_Feyn_II.15.4_dipole", 3, lambda X: -X[:,0] * X[:,1] * np.cos(X[:,2]),
         rng.uniform(0.5, 2.5, (n, 3)), [MAGMOM, BFIELD, DIM0], ENERGY, ("+", "-", "*", "/", "sin", "cos", "exp", "log")),
        ("T13_Feyn_I.44.4_work", 3, lambda X: X[:,0] * np.log(X[:,1] / X[:,2]),
         rng.uniform(1.0, 4.0, (n, 3)), [ENERGY, VOL, VOL], ENERGY, ("+", "-", "*", "/", "sin", "cos", "exp", "log")),
        ("T14_Feyn_III.15.12_cos", 4, lambda X: 2.0 * X[:,0] * (1.0 - np.cos(X[:,1] * X[:,2])),
         rng.uniform(0.5, 2.0, (n, 3)), [ENERGY, WAVENUM, L], ENERGY, ("+", "-", "*", "/", "sin", "cos", "exp", "log")),
        ("T15_Feyn_III.17.37_beta", 3, lambda X: X[:,0] * (1.0 + X[:,1] * np.cos(X[:,2])),
         rng.uniform(0.5, 2.5, (n, 3)), [INTENS, DIM0, DIM0], INTENS, ("+", "-", "*", "/", "sin", "cos", "exp", "log")),
        ("T16_Feyn_I.6.20_gauss", 4, lambda X: np.exp(-0.5 * (X[:,0] / X[:,1])**2) / (np.sqrt(2*np.pi) * X[:,1]),
         np.column_stack([rng.uniform(-1.5, 1.5, n), rng.uniform(0.8, 2.5, n)]),
         [L, L], [0,-1,0,0,0], ("+", "-", "*", "/", "sqrt", "sq", "exp", "log")),
    ]
    return eqs


def _solve_one(task):
    if __package__:
        from .minlp_core import solve_single_minlp
    else:
        from minlp_core import solve_single_minlp
    name, true_d, X, y, vu, tu, ops, form = task
    res = solve_single_minlp(
        X, y, max_depth=2, operators=ops, formulation=form,
        var_units=vu, target_unit=tu, time_limit=45.0, seed=42,
    )
    return {
        "name": name, "true_depth": true_d, "formulation": form,
        "status": res["status"], "elapsed": round(float(res["elapsed"]), 3),
        "bnb_nodes": int(res["bnb_nodes"]),
        "best_obj": float(res["best_obj"]) if np.isfinite(res["best_obj"]) else None,
        "dual_bound": res["dual_bound"] if np.isfinite(res["dual_bound"]) else None,
        "root_dual_bound": res["root_dual_bound"], "n_lp_iters": res["n_lp_iters"],
        "expr": str(res["best_expr"])[:150] if res["best_expr"] is not None else None,
    }


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description="Study 0-T transcendental MINLP formulation benchmark.")
    p.add_argument("--output", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args(argv)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    eqs = build_trans_benchmark()
    tasks = []
    for name, td, fn, X, vu, tu, ops in eqs:
        y = fn(X)
        for form in ("Imp-FI", "Imp-FI-PU", "Imp-FI-DF"):
            tasks.append((name, td, X, y, vu, tu, ops, form))
    print(f"[Study 0-T] Running {len(tasks)} exact transcendental MINLP solves on 16 workers...", flush=True)
    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_solve_one, tk) for tk in tasks]
        for fut in as_completed(futs):
            rows.append(fut.result())
    out_p = out_dir / "study0t_results.jsonl"
    with open(out_p, "w") as fw:
        for r in sorted(rows, key=lambda x: (x["name"], x["formulation"])):
            fw.write(json.dumps(r) + "\n")
    print(f"=== [Study 0-T] DONE {len(rows)} solves in {time.perf_counter()-t0:.1f}s ===", flush=True)

    # Print summary immediately
    from scipy.stats import wilcoxon
    print(f"\n{'Formulation':12s} | {'All16 Term(Opt/Inf)':>20s} | {'AvgT':>6s} | {'MedT':>6s} | {'AvgNodes':>9s} | {'D2(10) Opt':>10s} | {'D2 AvgT':>7s} | {'D2 Nodes':>9s}")
    print("-" * 100)
    for f in ("Imp-FI", "Imp-FI-PU", "Imp-FI-DF"):
        s = [r for r in rows if r["formulation"] == f]
        n_opt = sum(r["status"] == "optimal" for r in s)
        n_inf = sum(r["status"] == "infeasible" for r in s)
        d2 = [r for r in s if r["true_depth"] == 2]
        d2_opt = sum(r["status"] == "optimal" for r in d2)
        print(f"{f:12s} | {100*(n_opt+n_inf)/len(s):5.1f}% ({n_opt:2d} / {n_inf:2d})   | {np.mean([r['elapsed'] for r in s]):5.2f}s | {np.median([r['elapsed'] for r in s]):5.2f}s | {np.mean([r['bnb_nodes'] for r in s]):9.1f} | {d2_opt:2d}/10      | {np.mean([r['elapsed'] for r in d2]):6.2f}s | {np.mean([r['bnb_nodes'] for r in d2]):9.1f}")
    # Per-equation table
    print("\n--- Per-Equation Breakdown (Study 0-T) ---")
    by_nf = {(r["name"], r["formulation"]): r for r in rows}
    for name, td, *_ in eqs:
        parts = []
        for f in ("Imp-FI", "Imp-FI-PU", "Imp-FI-DF"):
            r = by_nf[(name, f)]
            parts.append(f"{f}={r['status'][:3]}({r['elapsed']:.1f}s,{r['bnb_nodes']}n)")
        print(f"  d={td} {name:26s} | " + " | ".join(parts))


if __name__ == "__main__":
    main()
