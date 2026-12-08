"""Ablation Study: Multi-Hypothesis Structural Decomposition and Semantic-Backprop Subtree LNS.

Evaluates 4 arms (local_search, greedy, multihyp, full) under uniform operator sets & 12s budgets:
  Cohort 1: All 24 frozen joc-blind-2.1 families (clean, highlighting the 14 Depth 4-5 families).
  Cohort 2: 10 complex Depth 4-6 physical laws (uniform 10-operator grammar, SI dimensions).
  Cohort 3: Noise & outlier robustness on all 24 blind families (additive sigma=0.01 & outlier_5pct, Huber loss).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import time
from pathlib import Path

import numpy as np

from sycert import blind_benchmark as bench
from sycert import loss_bounds as lb
from sycert import proof_replay as proof
from sycert import structural_decomp as sd

REPO_ROOT = Path(__file__).resolve().parents[1]


def build_depth46_physics_suite(n: int = 100, seed: int = 2026):
    """Ten complex Depth 4-6 physical laws under a single uniform 10-operator grammar."""
    rng = np.random.default_rng(seed)
    DIM0 = (0, 0, 0, 0, 0)
    L = (0, 1, 0, 0, 0)
    ENERGY = (1, 2, -2, 0, 0)
    WAVENUM = (0, -1, 0, 0, 0)
    VEL = (0, 1, -1, 0, 0)
    UNIFORM_OPS = ("+", "-", "*", "/", "sqrt", "sq", "exp", "log", "sin", "cos")
    return [
        ("P01_Feyn_III.15.12_d4", 4,
         lambda X: 2.0 * X[:, 0] * (1.0 - np.cos(X[:, 1] * X[:, 2])),
         rng.uniform(0.5, 2.0, (n, 3)), (ENERGY, WAVENUM, L), ENERGY, UNIFORM_OPS, 13, 5),
        ("P02_Feyn_I.6.20_gauss_d5", 5,
         lambda X: np.exp(-0.5 * (X[:, 0] / X[:, 1]) ** 2) / (math.sqrt(2 * math.pi) * X[:, 1]),
         np.column_stack([rng.uniform(-1.5, 1.5, n), rng.uniform(0.8, 2.5, n)]),
         (L, L), (0, -1, 0, 0, 0), UNIFORM_OPS, 13, 5),
        ("P03_Lorentz_gamma_d4", 4,
         lambda X: 1.0 / np.sqrt(1.0 - (X[:, 0] / X[:, 1]) ** 2),
         np.column_stack([rng.uniform(0.2, 0.7, n), rng.uniform(1.0, 2.0, n)]),
         (VEL, VEL), DIM0, UNIFORM_OPS, 13, 5),
        ("P04_Relat_Norm_d4", 4,
         lambda X: np.sqrt((X[:, 0] / X[:, 1]) ** 2 + X[:, 2] ** 2),
         np.column_stack([rng.uniform(0.5, 2.0, n), rng.uniform(0.8, 2.0, n), rng.uniform(0.5, 2.0, n)]),
         (L, L, DIM0), DIM0, UNIFORM_OPS, 13, 5),
        ("P05_Damped_Wave_d4", 4,
         lambda X: np.exp(-0.6 * (X[:, 0] / X[:, 1])) * np.cos(1.4 * X[:, 2]),
         np.column_stack([rng.uniform(0.5, 2.0, n), rng.uniform(1.0, 2.5, n), rng.uniform(0.2, 1.2, n)]),
         (L, L, DIM0), DIM0, UNIFORM_OPS, 13, 5),
        ("P06_Maxwell_Boltz_d5", 5,
         lambda X: ((X[:, 0] / X[:, 1]) ** 2) * np.exp(-0.5 * (X[:, 0] / X[:, 1]) ** 2),
         np.column_stack([rng.uniform(0.5, 2.0, n), rng.uniform(1.0, 2.5, n)]),
         (VEL, VEL), DIM0, UNIFORM_OPS, 13, 5),
        ("P07_Interference_d5", 5,
         lambda X: (np.cos(0.8 * (X[:, 0] / X[:, 1])) ** 2) + 0.5 * X[:, 2],
         np.column_stack([rng.uniform(0.5, 2.0, n), rng.uniform(1.0, 2.5, n), rng.uniform(0.5, 2.0, n)]),
         (L, L, DIM0), DIM0, UNIFORM_OPS, 13, 5),
        ("P08_LogSumExp_FreeE_d5", 5,
         lambda X: np.log(np.exp(0.7 * (X[:, 0] / X[:, 1])) + np.exp(X[:, 2])),
         np.column_stack([rng.uniform(0.5, 2.0, n), rng.uniform(1.0, 2.5, n), rng.uniform(0.2, 1.5, n)]),
         (L, L, DIM0), DIM0, UNIFORM_OPS, 13, 5),
        ("P09_Composite_Pot_d5", 5,
         lambda X: np.sqrt((0.8 * (X[:, 0] / X[:, 1])) ** 2 + np.sin(X[:, 2])),
         np.column_stack([rng.uniform(0.6, 2.0, n), rng.uniform(1.0, 2.5, n), rng.uniform(0.3, 1.3, n)]),
         (L, L, DIM0), DIM0, UNIFORM_OPS, 13, 5),
        ("P10_Nested_ExpSqrt_d6", 6,
         lambda X: np.exp(np.sqrt((0.6 * (X[:, 0] / X[:, 1])) ** 2 + 0.4 * X[:, 2])),
         np.column_stack([rng.uniform(0.6, 2.0, n), rng.uniform(1.0, 2.5, n), rng.uniform(0.5, 2.0, n)]),
         (L, L, DIM0), DIM0, UNIFORM_OPS, 15, 6),
    ]


def _run_blind(args: tuple) -> dict:
    fid, arm, noise, loss_type, cap = args
    ds_tr = bench.dataset(fid, n=100, noise=noise, seed=42, stream="train")
    ds_te = bench.dataset(fid, n=100, noise="clean", seed=42, stream="grade")
    cat = bench._catalog("all")
    td = bench._depth(cat[fid][1])
    res = sd.solve_structural_decomp(
        ds_tr.X, ds_tr.y, bench.OPS, ds_tr.units, ds_tr.target,
        max_nodes=13, max_depth=5, const_dom=(-10.0, 10.0),
        loss_type=loss_type, time_limit=cap, arm=arm,
    )
    test_mse = math.inf
    sycert_upper = math.inf
    struct_ok = False
    if res["tree"] is not None:
        pred_te = sd.ast_eval_fast(res["tree"], ds_te.X, res["parameters"])
        if pred_te is not None:
            test_mse = float(np.mean((pred_te - ds_te.y) ** 2))
        struct_ok = bench.structure_recovered(fid, res["tree"])
        if noise == "clean":
            try:
                spec = lb.loss_spec(ds_tr.y, "mse")
                up = proof.upper_risk(res["tree"], tuple(lb.rational(v) for v in res["parameters"]), ds_tr.X, spec)
                sycert_upper = lb.upper_float(up)
            except Exception:
                pass
    return dict(
        cohort=f"blind_{noise}",
        family=fid,
        true_depth=td,
        arm=arm,
        test_mse=test_mse if math.isfinite(test_mse) else None,
        sycert_upper=sycert_upper if math.isfinite(sycert_upper) else None,
        exact_rec=bool(sycert_upper <= 1e-8 and test_mse <= 1e-8),
        struct_rec=bool(struct_ok),
        elapsed=res["elapsed"],
        win_rank=res["win_rank"],
        lns_moves=res["lns_moves"],
    )


def _run_phys(args: tuple) -> dict:
    name, td, X_tr, y_tr, X_te, y_te, vu, tu, ops, B, D, arm, cap = args
    res = sd.solve_structural_decomp(
        X_tr, y_tr, ops, vu, tu,
        max_nodes=B, max_depth=D, const_dom=(-10.0, 10.0),
        loss_type="mse", time_limit=cap, arm=arm,
    )
    test_mse = math.inf
    sycert_upper = math.inf
    if res["tree"] is not None:
        pred_te = sd.ast_eval_fast(res["tree"], X_te, res["parameters"])
        if pred_te is not None:
            test_mse = float(np.mean((pred_te - y_te) ** 2))
        try:
            spec = lb.loss_spec(y_tr, "mse")
            up = proof.upper_risk(res["tree"], tuple(lb.rational(v) for v in res["parameters"]), X_tr, spec)
            sycert_upper = lb.upper_float(up)
        except Exception:
            pass
    return dict(
        cohort="physics_d46",
        family=name,
        true_depth=td,
        arm=arm,
        test_mse=test_mse if math.isfinite(test_mse) else None,
        sycert_upper=sycert_upper if math.isfinite(sycert_upper) else None,
        exact_rec=bool(sycert_upper <= 1e-8 and test_mse <= 1e-8),
        struct_rec=False,
        elapsed=res["elapsed"],
        win_rank=res["win_rank"],
        lns_moves=res["lns_moves"],
    )


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=REPO_ROOT / "results" / "studyD2_decomp_ablation.json")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seconds", type=float, default=12.0)
    args = p.parse_args(argv)

    t0 = time.perf_counter()
    blind_ids = bench.family_ids("blind")
    arms_clean = ("local_search", "greedy", "multihyp", "full")
    arms_noisy = ("local_search", "greedy", "full")

    tasks_clean = [(fid, arm, "clean", "mse", args.seconds) for fid in blind_ids for arm in arms_clean]
    tasks_add = [(fid, arm, "additive", "huber", args.seconds) for fid in blind_ids for arm in arms_noisy]
    tasks_out = [(fid, arm, "outlier_5pct", "huber", args.seconds) for fid in blind_ids for arm in arms_noisy]

    suite_tr = build_depth46_physics_suite(n=100, seed=2026)
    suite_te = build_depth46_physics_suite(n=100, seed=9999)
    tasks_phys = [
        (tr[0], tr[1], tr[3], tr[2](tr[3]), te[3], tr[2](te[3]), tr[4], tr[5], tr[6], tr[7], tr[8], arm, args.seconds)
        for tr, te in zip(suite_tr, suite_te) for arm in arms_clean
    ]

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows_b = list(pool.map(_run_blind, tasks_clean + tasks_add + tasks_out))
        rows_p = list(pool.map(_run_phys, tasks_phys))
    rows = rows_b + rows_p

    summary = []
    for cohort, arms in (
        ("blind_clean", arms_clean),
        ("physics_d46", arms_clean),
        ("blind_additive", arms_noisy),
        ("blind_outlier_5pct", arms_noisy),
    ):
        print(f"\n=== {cohort.upper()} ({args.seconds:.0f}s cap) ===", flush=True)
        for arm in arms:
            sub = [r for r in rows if r["cohort"] == cohort and r["arm"] == arm]
            d45 = [r for r in sub if r["true_depth"] >= 4]
            mses = [r["test_mse"] if r["test_mse"] is not None else math.inf for r in sub]
            mses_45 = [r["test_mse"] if r["test_mse"] is not None else math.inf for r in d45]
            rec_all = sum(r["exact_rec"] for r in sub)
            rec_45 = sum(r["exact_rec"] for r in d45)
            st_all = sum(r["struct_rec"] for r in sub)
            entry = dict(
                cohort=cohort,
                arm=arm,
                runs=len(sub),
                exact_rec=rec_all,
                exact_rate=rec_all / len(sub),
                d45_runs=len(d45),
                d45_exact_rec=rec_45,
                d45_exact_rate=rec_45 / max(1, len(d45)),
                struct_rec=st_all,
                median_test_mse=float(np.median(mses)),
                median_test_mse_d45=float(np.median(mses_45)) if mses_45 else None,
                mean_elapsed=float(np.mean([r["elapsed"] for r in sub])),
            )
            summary.append(entry)
            print(
                f"  {arm:14s} | Exact={rec_all:2d}/{len(sub)} ({100*rec_all/len(sub):5.1f}%) | "
                f"D4-6={rec_45:2d}/{len(d45)} ({100*rec_45/max(1,len(d45)):5.1f}%) | "
                f"MedTestMSE={entry['median_test_mse']:.2e} | D4-6_MSE={entry['median_test_mse_d45']:.2e} | "
                f"t={entry['mean_elapsed']:.2f}s",
                flush=True,
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2),
        encoding="utf-8",
    )
    print(f"\nCompleted {len(rows)} structural-decomposition ablation runs in {time.perf_counter()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
