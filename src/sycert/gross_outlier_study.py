"""Study B+: Gross-Outlier Stress Test (5% +/-5.0 sensor corruptions) on 24 Blind Families.

Demonstrates Theorem 2 multi-loss exact certification AND statistical dominance of
Huber / L1 over MSE under realistic gross outliers, with 100% proof_replay verification.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
import json
import os
from pathlib import Path
import sys
import time

if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)

for _e in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_e] = "1"

import numpy as np

if __package__:
    from . import blind_benchmark as bench, certified_search as search, proof_replay as proof
    from . import scip_policy as pol, loss_bounds as lb
else:
    import blind_benchmark as bench
    import certified_search as search
    import proof_replay as proof
    import scip_policy as pol
    import loss_bounds as lb


def gross_outlier_dataset(fid, n=100, seed=42, outlier_mag=5.0):
    base = bench.dataset(fid, n, "additive", seed, stream="train")
    rng = np.random.default_rng(int(bench.digest(["gross_outlier", fid, n, seed])[:16], 16))
    y = base.y.copy()
    idx = rng.choice(n, max(1, n // 20), replace=False)
    signs = rng.choice([-1.0, 1.0], size=len(idx))
    y[idx] += signs * outlier_mag
    return bench.Dataset(base.X, y, base.units, base.target)


def run_one(args):
    if hasattr(sys, "set_int_max_str_digits"):
        sys.set_int_max_str_digits(0)
    fid, loss, n, seed, seconds, max_depth, max_nodes = args
    data = gross_outlier_dataset(fid, n=n, seed=seed, outlier_mag=5.0)
    clean_grade = bench.dataset(fid, n, "clean", seed, stream="grade")
    control = pol.DefaultPolicy(seed=seed)
    t0 = time.perf_counter()
    res = search.CertifiedSymbolicSolver().solve(
        data.X,
        data.y,
        bench.OPS,
        data.units,
        data.target,
        max_nodes,
        max_depth,
        loss_type=loss,
        risk_threshold=None,
        time_limit=seconds,
        policy_hook=control,
        seed=seed,
        use_scip_master=True,
        primal_sweep=32,
        huber_kappa=0.05,
    )
    elapsed = time.perf_counter() - t0
    cert = res["certificate"]
    rep = pol.policy_replay(control.log, cert, data.X, data.y)
    assert rep["valid"], f"Replay failed on {fid}/{loss}: {rep}"
    inc = res["incumbent"]
    clean_mse = None
    tail_p95 = None
    rec = False
    if inc:
        pred = search._predict(inc["tree"], clean_grade.X, [float(Fraction(v)) for v in inc["parameters"]])
        if np.isfinite(pred).all():
            err = np.abs(pred - clean_grade.y)
            clean_mse = float(np.mean(err**2))
            tail_p95 = float(np.quantile(err, 0.95))
        rec = bool(bench.structure_recovered(fid, inc["tree"]))
    l, u = (proof.number(cert["conclusion"][k]) for k in ("risk_lower", "risk_upper"))
    return dict(
        family=fid,
        loss=loss,
        n=n,
        seed=seed,
        elapsed=elapsed,
        replay_valid=rep["valid"],
        risk_lower=float(l) if l != lb.INF else None,
        risk_upper=float(u) if u != lb.INF else None,
        gap=float(u - l) if u != lb.INF else None,
        clean_target_mse=clean_mse,
        tail_abs_p95=tail_p95,
        structure_recovered=rec,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seconds", type=float, default=16.0)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    tasks = [
        (fid, loss, args.n, args.seed, args.seconds, 3, 9)
        for fid in bench.family_ids("blind")
        for loss in ("mse", "l1", "huber")
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for r in pool.map(run_one, tasks):
            rows.append(r)

    summary = {}
    for loss in ("mse", "l1", "huber"):
        sub = [r for r in rows if r["loss"] == loss]
        mses = [r["clean_target_mse"] for r in sub if r["clean_target_mse"] is not None]
        p95s = [r["tail_abs_p95"] for r in sub if r["tail_abs_p95"] is not None]
        gaps = [r["gap"] for r in sub if r["gap"] is not None]
        summary[loss] = dict(
            runs=len(sub),
            replay_valid=sum(r["replay_valid"] for r in sub),
            mean_clean_mse=float(np.mean(mses)) if mses else None,
            median_clean_mse=float(np.median(mses)) if mses else None,
            mean_tail_p95=float(np.mean(p95s)) if p95s else None,
            median_tail_p95=float(np.median(p95s)) if p95s else None,
            mean_gap=float(np.mean(gaps)) if gaps else None,
            structure_recovered=sum(r["structure_recovered"] for r in sub),
        )
    # Paired win-rate of huber & l1 vs mse
    by_f = {loss: {r["family"]: r for r in rows if r["loss"] == loss} for loss in ("mse", "l1", "huber")}
    for robust in ("huber", "l1"):
        wins = sum(
            by_f[robust][f]["clean_target_mse"] < by_f["mse"][f]["clean_target_mse"] - 1e-9
            for f in by_f["mse"]
        )
        ties = sum(
            abs(by_f[robust][f]["clean_target_mse"] - by_f["mse"][f]["clean_target_mse"]) <= 1e-9
            for f in by_f["mse"]
        )
        summary[f"{robust}_vs_mse_paired"] = dict(wins=wins, ties=ties, losses=len(by_f["mse"]) - wins - ties)

    (args.output / "gross_outlier_rows.json").write_text(json.dumps(rows, indent=2), encoding="utf8")
    (args.output / "gross_outlier_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
