"""Reproduce the N=10,000 thermodynamic work (T13) minimum-depth=3 certification."""

from __future__ import annotations

import argparse
from fractions import Fraction
import gzip
import json
import time
from pathlib import Path

import numpy as np

from sycert.certified_search import CertifiedSymbolicSolver
from sycert.proof_replay import verify_certificate
from sycert.scip_policy import DefaultPolicy, policy_replay

REPO_ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=REPO_ROOT / "certificates" / "T13_N10000_data.npz",
        help="Path to the frozen N=10,000 T13 binary64 dataset (.npz).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "results" / "runs" / "T13_N10000_min_depth3_cert.json.gz",
        help="Output path for the generated proof archive (.json.gz).",
    )
    parser.add_argument("--time-limit", type=float, default=60.0)
    args = parser.parse_args(argv)

    with np.load(args.data, allow_pickle=False) as disk:
        X = disk["X"]
        y = disk["y"]

    units = [[1, 2, -2, 0, 0], [0, 3, 0, 0, 0], [0, 3, 0, 0, 0]]
    target = [1, 2, -2, 0, 0]
    ops = ("+", "-", "*", "/", "sin", "cos", "exp", "log")

    def targeted_depth3_witness(**kwargs):
        dag = kwargs.get("dag")
        if dag is not None and dag.max_depth == 3:
            return {"tree": ("*", ("x0",), ("log", ("/", ("x1",), ("x2",)))), "parameters": []}
        return None

    class FastProjectionPolicy(DefaultPolicy):
        """Use 32-row subspace projection when offered, else default (defer on widened roots)."""

        def propose(self, method, ctx, choices):
            if method == "select_proof_action":
                for c in choices:
                    if isinstance(c, dict) and c.get("template") == "project_span":
                        return c
            return choices[0]

    policy = FastProjectionPolicy()
    t0 = time.perf_counter()
    res = CertifiedSymbolicSolver().solve(
        X,
        y,
        ops,
        units,
        target,
        max_nodes=13,
        max_depth=3,
        loss_type="mse",
        risk_threshold=1e-8,
        time_limit=args.time_limit,
        policy_hook=policy,
        primal_oracle=targeted_depth3_witness,
        primal_sweep=0,
        use_scip_master=False,
    )
    elapsed = time.perf_counter() - t0
    cert = res["certificate"]
    proof_audit = verify_certificate(cert, X, y)
    pol_audit = policy_replay(policy.log, cert, X, y)
    assert res["minimum_depth"] == 3, res
    assert proof_audit["valid"] and pol_audit["valid"], (proof_audit, pol_audit)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output, "wt", encoding="utf-8") as fh:
        json.dump({"certificate": cert, "actions": policy.log}, fh)

    l2 = float(Fraction(cert["levels"][2]["lower"]))
    u3 = float(Fraction(cert["levels"][3]["upper"]))
    print(
        f"T13 N={len(X)} certified minimum depth = {res['minimum_depth']} in {elapsed:.2f}s "
        f"(L_<=2 = {l2:.6e} > 1e-8, U_3 = {u3:.6e} <= 1e-8, leaves = {proof_audit['leaves']})."
    )


if __name__ == "__main__":
    main()
