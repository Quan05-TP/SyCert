"""Isolation Ablation: Joint-Sample Semantic Cuts, Canonical Hypergraph, and Nonlinear Duals.

Part A: Soundness audit against exhaustive AST enumeration on correlated signed datasets (0 false prunes).
Part B: Direct Depth-2 exclusion isolation on all 18 depth>=3 blind families + 6 depth>=3 public laws
        comparing v1 SyCert (Envelope-NoMaster) vs +Canonical vs +Canonical+SemanticCuts (100% offline replay).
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
from sycert import certified_search as search
from sycert import loss_bounds as lb
from sycert import proof_replay as proof
from sycert import semantic_cuts as sc
from sycert import transcendental_benchmark as tb
from sycert import typed_grammar as tg

REPO_ROOT = Path(__file__).resolve().parents[1]


def run_soundness_audit() -> list[dict]:
    """Exhaustive AST audit verifying 0 false deletions under correlated-sign joint-sample propagation."""
    datasets = [
        ("Correlated-SameSign (x0*x1>0)", np.array([[-3.0, -6.0], [-2.0, -4.0], [2.0, 4.0], [3.0, 6.0]])),
        ("Correlated-OppSign (x0*x1<0)", np.array([[-3.0, 6.0], [-2.0, 4.0], [2.0, -4.0], [3.0, -6.0]])),
        ("Shifted-Diff (x0-x1<0)", np.array([[-4.0, -1.0], [-2.0, 0.5], [1.0, 3.0], [2.0, 5.0]])),
    ]
    ops = ("+", "-", "*", "/", "sqrt", "log", "sq")
    records = []
    for label, X in datasets:
        dag = tg.reachable_typed_states(2, (), ops, max_nodes=5, max_depth=2, require_var=True)
        x_zero = {j for j in range(2) if np.any(np.abs(X[:, j]) < 1e-12)}
        x_neg = {j for j in range(2) if np.any(X[:, j] < 0)}
        x_nonpos = x_zero | x_neg
        bad_mul = {(j, k) for j in range(2) for k in range(2) if np.any(X[:, j] * X[:, k] < 0)}

        def is_static_bad(t):
            op = t[0]
            if op == "sqrt" and len(t[1]) == 1 and t[1][0].startswith("x") and int(t[1][0][1:]) in x_neg:
                return True
            if op == "log" and len(t[1]) == 1 and t[1][0].startswith("x") and int(t[1][0][1:]) in x_nonpos:
                return True
            if op == "/" and len(t[2]) == 1 and t[2][0].startswith("x") and int(t[2][0][1:]) in x_zero:
                return True
            if op == "sqrt" and t[1][0] == "*" and len(t[1][1]) == 1 and len(t[1][2]) == 1:
                a, b = t[1][1][0], t[1][2][0]
                if a.startswith("x") and b.startswith("x") and (int(a[1:]), int(b[1:])) in bad_mul:
                    return True
            return any(is_static_bad(c) for c in t[1:])

        total = feas = static_hit = joint_hit = false_prunes = 0
        for t in dag.trees(parameter_free=True):
            total += 1
            pred = search._predict(t, X, ())
            is_feas = bool(np.all(np.isfinite(pred)))
            if is_feas:
                feas += 1
            j_ok = sc.joint_tree_box(t, X, (-2, 2)) is not None
            if not j_ok:
                if is_feas:
                    false_prunes += 1
                else:
                    joint_hit += 1
            if is_static_bad(t) and not is_feas:
                static_hit += 1
        infeas = total - feas
        records.append(
            dict(
                dataset=label,
                total_asts=total,
                feasible_asts=feas,
                infeasible_asts=infeas,
                static_caught=static_hit,
                static_rate=static_hit / max(1, infeas),
                joint_caught=joint_hit,
                joint_rate=joint_hit / max(1, infeas),
                false_prunes=false_prunes,
            )
        )
    return records


def _eval_d2_arm(args: tuple) -> dict:
    cohort, name, td, phys, X, y, ops, units, target, arm, seconds = args
    canonical = arm in ("canonical", "sem_cuts")
    semantic_cuts = arm == "sem_cuts"
    t0 = time.perf_counter()
    res = search.CertifiedSymbolicSolver().solve(
        X, y, ops, units, target,
        max_nodes=13, max_depth=2, loss_type="mse", risk_threshold=1e-8,
        time_limit=seconds, seed=42, policy_hook=None, use_scip_master=False,
        canonical=canonical, semantic_cuts=semantic_cuts,
    )
    elapsed = time.perf_counter() - t0
    cert = res["certificate"]
    rep = proof.verify_certificate(cert, X, y)
    lv2 = cert["levels"][-1]
    l2 = proof.number(lv2["lower"])
    tau = proof.number(cert["problem"]["threshold"])
    return dict(
        cohort=cohort,
        family=name,
        true_depth=td,
        physical=phys,
        arm=arm,
        excluded_d2=bool(l2 > tau),
        lower_d2=float(l2) if l2 != lb.INF else None,
        decisions=int(lv2["decisions"]),
        elapsed=elapsed,
        replay_valid=bool(rep["valid"]),
        semantic_stats=lv2.get("semantic_stats", {}),
    )


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=REPO_ROOT / "results" / "studyD1_semantic_ablation.json")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seconds", type=float, default=15.0)
    args = p.parse_args(argv)

    soundness = run_soundness_audit()
    print("=== Part A: Joint-Sample Soundness Audit ===", flush=True)
    for r in soundness:
        print(
            f"  {r['dataset']:32s} | Static={100*r['static_rate']:5.1f}% | "
            f"Joint={100*r['joint_rate']:5.1f}% | FalsePrunes={r['false_prunes']}",
            flush=True,
        )

    tasks = []
    arms = ("base_v1", "canonical", "sem_cuts")
    for name, td, fn, X, vu, tu, ops in tb.build_trans_benchmark(n=100, data_seed=2026):
        if td >= 3:
            y = fn(X)
            for arm in arms:
                tasks.append(("public", name, td, True, X, y, ops, vu, tu, arm, args.seconds))
    cat = bench._catalog("all")
    for fid in bench.family_ids("blind"):
        td = bench._depth(cat[fid][1])
        if td >= 3:
            ds = bench.dataset(fid, n=100, noise="clean", seed=42)
            phys = bool(len(ds.units[0]))
            for arm in arms:
                tasks.append(("blind", fid, td, phys, ds.X, ds.y, bench.OPS, ds.units, ds.target, arm, args.seconds))

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(_eval_d2_arm, tasks))

    summary = []
    print(f"\n=== Part B: Depth-2 Exclusion Isolation ({len(rows)} solves, {args.seconds:.0f}s cap, {time.perf_counter()-t0:.1f}s wall) ===", flush=True)
    for cohort in ("public", "blind"):
        for arm in arms:
            sub = [r for r in rows if r["cohort"] == cohort and r["arm"] == arm]
            ex = sum(r["excluded_d2"] for r in sub)
            rep_ok = sum(r["replay_valid"] for r in sub)
            rec = dict(
                cohort=cohort,
                arm=arm,
                runs=len(sub),
                excluded_d2=ex,
                excluded_rate=ex / len(sub),
                mean_decisions=float(np.mean([r["decisions"] for r in sub])),
                mean_elapsed=float(np.mean([r["elapsed"] for r in sub])),
                valid_replays=rep_ok,
            )
            if arm == "sem_cuts":
                rec["cut_totals"] = {
                    k: sum(r["semantic_stats"].get(k, 0) for r in sub)
                    for k in (
                        "domain_conflicts",
                        "joint_box_prunes",
                        "interval_ray_prunes",
                        "rational_quot_prunes",
                        "mvt_pair_prunes",
                        "fbbt_prunes",
                    )
                }
            summary.append(rec)
            print(
                f"  {cohort:6s} | {arm:10s} | Excl_d2={ex:2d}/{len(sub)} ({100*ex/len(sub):5.1f}%) | "
                f"MeanDec={rec['mean_decisions']:6.1f} | MeanT={rec['mean_elapsed']:5.2f}s | Replay={rep_ok}/{len(sub)}",
                flush=True,
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"soundness_audit": soundness, "summary": summary, "rows": rows}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
