"""Study A isolation ablation: Envelope-NoMaster (keeps outer-envelope proofs, disables SCIP master cuts).

Runs all 16 public transcendental + 24 frozen blind families across N in {100, 1000, 10000}
under the exact Study A settings (B=13, D_max=5, tau=1e-8, 24s budget, DefaultPolicy),
recording both aggregate certification metrics and per-depth (L(B,d), U(B,d)) profiles.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
import json
import time
from pathlib import Path

import numpy as np

from sycert import blind_benchmark as bench
from sycert import certified_search as search
from sycert import experiments as exp
from sycert import loss_bounds as lb
from sycert import proof_replay as proof
from sycert import scip_policy as pol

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
        method="Envelope-NoMaster",
    )
    if cohort == "blind" and bank is not None and (bank / "manifest.json").is_file():
        data = bench.load_frozen(bank, family, n, "clean", seed)
        ops = bench.OPS
        return data, ops
    return exp.observations(t)


def _run_one(args: tuple) -> dict:
    cohort, family, n, seed, seconds, bank_str = args
    bank = Path(bank_str) if bank_str else None
    data, ops = _load_task_data(cohort, family, n, seed, bank)
    control = pol.DefaultPolicy()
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
        policy_hook=control,
        use_scip_master=False,
        hull_only=False,
    )
    elapsed = time.perf_counter() - t0
    cert = res["certificate"]
    rep = pol.policy_replay(control.log, cert, data.X, data.y)
    tau = proof.number(cert["problem"]["threshold"])
    low = proof.number(cert["conclusion"]["risk_lower"])
    up = proof.number(cert["conclusion"]["risk_upper"])
    excl = sum(1 for lv in cert["levels"] if proof.number(lv["lower"]) > tau)

    per_depth = []
    for lv in cert["levels"]:
        lv_l = proof.number(lv["lower"])
        lv_u = proof.number(lv["upper"])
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
        method="Envelope-NoMaster",
        status="certified" if res["minimum_depth"] is not None else "open",
        minimum_depth=res["minimum_depth"],
        certified_excluded_depths=excl,
        best_primal_upper=float(up) if up != lb.INF else None,
        risk_lower=float(low) if low != lb.INF else None,
        gap=float(up - low) if up != lb.INF and low != lb.INF else None,
        elapsed=elapsed,
        replay_valid=bool(rep["valid"]),
        per_depth=per_depth,
    )


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", type=Path, default=None, help="Optional frozen_blind directory.")
    p.add_argument("--output", type=Path, default=REPO_ROOT / "results")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seconds", type=float, default=24.0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    # Exact 16 public + 24 blind families from Study A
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
                tasks.append((cohort, fam, n, args.seed, args.seconds, str(args.bank) if args.bank else ""))

    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_run_one, tk) for tk in tasks]
        for fut in as_completed(futs):
            rows.append(fut.result())
    rows.sort(key=lambda r: (0 if r["cohort"] == "public" else 1, r["n"], r["family"]))

    # Aggregate table matching studyA_table.json schema
    table = []
    for cohort in ("public", "blind"):
        for n in (100, 1000, 10000):
            sub = [r for r in rows if r["cohort"] == cohort and r["n"] == n]
            cert_n = sum(1 for r in sub if r["status"] == "certified")
            u_vals = [r["best_primal_upper"] for r in sub if r["best_primal_upper"] is not None]
            g_vals = [r["gap"] for r in sub if r["gap"] is not None]
            table.append(
                dict(
                    cohort=cohort,
                    n=n,
                    method="Envelope-NoMaster",
                    runs=len(sub),
                    status_counts={"certified": cert_n, "open": len(sub) - cert_n},
                    certified_excluded_depths={"mean": float(np.mean([r["certified_excluded_depths"] for r in sub]))},
                    best_primal_upper={"observed": len(u_vals), "mean": float(np.mean(u_vals)) if u_vals else None},
                    gap={"observed": len(g_vals), "mean": float(np.mean(g_vals)) if g_vals else None},
                    elapsed={"mean": float(np.mean([r["elapsed"] for r in sub]))},
                    valid_replays=sum(1 for r in sub if r["replay_valid"]),
                )
            )

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "studyA_envelope_nomaster_rows.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (args.output / "studyA_envelope_nomaster_table.json").write_text(json.dumps(table, indent=2), encoding="utf-8")
    print(f"Finished {len(rows)}/120 Envelope-NoMaster runs in {time.perf_counter() - t0:.1f}s.")
    for r in table:
        c = r["status_counts"]["certified"]
        print(
            f"  {r['cohort']:6s} N={r['n']:5d} | cert={c:2d}/{r['runs']} ({100*c/r['runs']:5.1f}%) | "
            f"excl={r['certified_excluded_depths']['mean']:.2f} | finiteU={r['best_primal_upper']['observed']}/{r['runs']} | "
            f"gap={r['gap']['mean']:.4f} | t={r['elapsed']['mean']:.2f}s | replay={r['valid_replays']}/{r['runs']}"
        )


if __name__ == "__main__":
    main()
