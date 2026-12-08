"""Study A v2: SyCert + Canonical Hypergraph + Semantic Cuts + Multi-Hypothesis Decomposition Oracle.

Runs all 16 public transcendental laws + 24 frozen blind families across N in {100, 1000, 10000}
(120 full-sample solves, identical 24s budget, B=13, D_max=5, tau=1e-8, seed=42), verifying 100%
of emitted certificates offline via solver-independent proof_replay.verify_certificate.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
import time
from pathlib import Path

import numpy as np

from sycert import blind_benchmark as bench
from sycert import certified_search as search
from sycert import experiments as exp
from sycert import loss_bounds as lb
from sycert import proof_replay as proof
from sycert.structural_decomp import StructuralDecompOracle

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_task_data(cohort: str, family: str, n: int, seed: int, bank: Path | None):
    t = dict(
        suite="certified_depth",
        cohort=cohort,
        family=family,
        n=n,
        noise="clean",
        loss="mse",
        seed=seed,
        method="SyCert-v2",
    )
    if cohort == "blind" and bank is not None and (bank / "manifest.json").is_file():
        data = bench.load_frozen(bank, family, n, "clean", seed)
        return data, bench.OPS
    return exp.observations(t)


def _run_one(args: tuple) -> dict:
    cohort, family, n, seed, seconds, bank_str, archive_dir_str = args
    bank = Path(bank_str) if bank_str else None
    data, ops = _load_task_data(cohort, family, n, seed, bank)
    oracle = StructuralDecompOracle(budget_seconds=min(4.5, seconds * 0.25), arm="full")
    t0 = time.perf_counter()
    res = search.CertifiedSymbolicSolver().solve(
        data.X,
        data.y,
        ops,
        data.units,
        data.target,
        max_nodes=13,
        max_depth=5,
        loss_type="mse",
        risk_threshold=1e-8,
        time_limit=seconds,
        seed=seed,
        primal_oracle=oracle,
        policy_hook=None,
        use_scip_master=False,
        hull_only=False,
        canonical=True,
        semantic_cuts=True,
    )
    elapsed = time.perf_counter() - t0
    cert = res["certificate"]
    rep = proof.verify_certificate(cert, data.X, data.y)
    tau = proof.number(cert["problem"]["threshold"])
    low = proof.number(cert["conclusion"]["risk_lower"])
    up = proof.number(cert["conclusion"]["risk_upper"])
    excl = sum(1 for lv in cert["levels"] if proof.number(lv["lower"]) > tau)

    # Archive newly certified N=10000 and blind depth>=3 certificates for independent offline replay
    if archive_dir_str and rep["valid"] and (
        (n == 10000 and res["minimum_depth"] is not None)
        or (cohort == "blind" and n == 100 and (res["minimum_depth"] is not None or excl >= 3))
    ):
        adir = Path(archive_dir_str)
        adir.mkdir(parents=True, exist_ok=True)
        bpath = adir / f"{cohort}_{family}_N{n}_v2_cert.json.gz"
        with gzip.open(bpath, "wt", encoding="utf-8") as fh:
            json.dump({"certificate": cert}, fh)

    per_depth = []
    cut_totals = {
        "domain_conflicts": 0,
        "joint_box_prunes": 0,
        "interval_ray_prunes": 0,
        "rational_quot_prunes": 0,
        "mvt_pair_prunes": 0,
        "fbbt_prunes": 0,
    }
    for lv in cert["levels"]:
        lv_l = proof.number(lv["lower"])
        lv_u = proof.number(lv["upper"])
        for k, v in lv.get("semantic_stats", {}).items():
            if k in cut_totals:
                cut_totals[k] += int(v)
        per_depth.append(
            dict(
                depth=int(lv["depth"]),
                lower=float(lv_l) if lv_l != lb.INF else None,
                upper=float(lv_u) if lv_u != lb.INF else None,
                excluded=bool(lv_l > tau),
                certified_upper=bool(lv_u <= tau),
                elapsed=float(lv.get("elapsed", 0.0)),
                decisions=int(lv.get("decisions", 0)),
            )
        )

    return dict(
        cohort=cohort,
        family=family,
        n=n,
        seed=seed,
        method="SyCert-v2",
        status="certified" if res["minimum_depth"] is not None else "open",
        minimum_depth=res["minimum_depth"],
        certified_excluded_depths=excl,
        verified_exact_upper=bool(up != lb.INF and up <= tau),
        best_primal_upper=float(up) if up != lb.INF else None,
        risk_lower=float(low) if low != lb.INF else None,
        gap=float(up - low) if up != lb.INF and low != lb.INF else None,
        elapsed=elapsed,
        replay_valid=bool(rep["valid"]),
        replay_leaves=int(rep.get("leaves", 0)),
        cut_totals=cut_totals,
        per_depth=per_depth,
    )


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", type=Path, default=None)
    p.add_argument("--output", type=Path, default=REPO_ROOT / "results")
    p.add_argument("--archive-dir", type=Path, default=REPO_ROOT / "certificates_v2")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seconds", type=float, default=24.0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    pub_fams = [
        t["family"]
        for t in exp.describe_tasks("certified_depth")
        if t["family"].startswith("T") and t["n"] == 100 and t["method"] == "Typed-Benders-Certified"
    ]
    blind_fams = list(bench.family_ids("blind"))
    tasks = []
    for cohort, fams in (("public", pub_fams), ("blind", blind_fams)):
        for n in (100, 1000, 10000):
            for fam in fams:
                tasks.append(
                    (cohort, fam, n, args.seed, args.seconds, str(args.bank) if args.bank else "", str(args.archive_dir))
                )

    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_run_one, tk) for tk in tasks]
        for fut in as_completed(futs):
            rows.append(fut.result())
    rows.sort(key=lambda r: (0 if r["cohort"] == "public" else 1, r["n"], r["family"]))

    table = []
    for cohort in ("public", "blind"):
        for n in (100, 1000, 10000):
            sub = [r for r in rows if r["cohort"] == cohort and r["n"] == n]
            cert_n = sum(1 for r in sub if r["status"] == "certified")
            exact_u = sum(1 for r in sub if r["verified_exact_upper"])
            u_vals = [r["best_primal_upper"] for r in sub if r["best_primal_upper"] is not None]
            g_vals = [r["gap"] for r in sub if r["gap"] is not None]
            table.append(
                dict(
                    cohort=cohort,
                    n=n,
                    method="SyCert-v2",
                    runs=len(sub),
                    status_counts={"certified": cert_n, "open": len(sub) - cert_n},
                    verified_exact_upper=exact_u,
                    certified_excluded_depths={"mean": float(np.mean([r["certified_excluded_depths"] for r in sub]))},
                    best_primal_upper={"observed": len(u_vals), "mean": float(np.mean(u_vals)) if u_vals else None},
                    gap={"observed": len(g_vals), "mean": float(np.mean(g_vals)) if g_vals else None},
                    elapsed={"mean": float(np.mean([r["elapsed"] for r in sub]))},
                    valid_replays=sum(1 for r in sub if r["replay_valid"]),
                )
            )

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "studyA_sycert_v2_rows.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (args.output / "studyA_sycert_v2_table.json").write_text(json.dumps(table, indent=2), encoding="utf-8")
    print(f"Finished {len(rows)}/120 SyCert-v2 Study A runs in {time.perf_counter() - t0:.1f}s.", flush=True)
    for r in table:
        c = r["status_counts"]["certified"]
        print(
            f"  {r['cohort']:6s} N={r['n']:5d} | cert={c:2d}/{r['runs']} ({100*c/r['runs']:5.1f}%) | "
            f"U<=tau={r['verified_exact_upper']:2d}/{r['runs']} | excl={r['certified_excluded_depths']['mean']:.2f} | "
            f"gap={r['gap']['mean']:.5f} | t={r['elapsed']['mean']:.2f}s | replay={r['valid_replays']}/{r['runs']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
