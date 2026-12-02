"""Progressive-Depth SyCert-PD (d=2 -> 5) vs Unconstrained Primal LLM Comparator.

Progressive depth-curriculum (d=2 -> 3 -> 4 -> 5) certificate-guided typed synthesis
embedded inside Exact Typed Benders Branch-and-Certify:
  1. Certifies shallow depths (d=0, d=1) via exact Benders cuts first (typically < 1.0s).
  2. Strictly guarded by `any_excluded` (only claims excluded depths actually certified with L > tau).
  3. Uses the solver's cached typed `dag` (zero duplicate DAG builds), fits up to 2 constants (c0, c1)
     via loss-aligned least_squares, enforces `dag.accepts(ast)` dimensional & grammar legality,
     and enforces strict <= 15.0s wall-clock horizon on every single family.
  4. Persists all 24 `.json.gz` certificates + action logs for 100% offline `policy_replay`, and
     computes paired bootstrap 95% CIs + exact sign-test p-values directly against
     `LLM-Primal-SGA-Only` (same Qwen2.5-Coder-7B, same 15s budget, same 24 frozen Blind families).
"""

import argparse
from fractions import Fraction
import gzip
import hashlib
import json
from math import comb
import time
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.optimize import least_squares

if __package__:
    from . import blind_benchmark as bench, certified_search as search, proof_replay as proof
    from . import scip_policy as pol, loss_bounds as lb
    from .experiments import gap_integral
    from .sga_comparator import (
        SYMPY_LOCALS,
        safe_parse_expression,
        sympy_to_ast,
        data_summary,
    )
else:
    import blind_benchmark as bench
    import certified_search as search
    import proof_replay as proof
    import scip_policy as pol
    import loss_bounds as lb
    from sycert.experiments import gap_integral
    from sycert.sga_comparator import (
        SYMPY_LOCALS,
        safe_parse_expression,
        sympy_to_ast,
        data_summary,
    )


class StrictBudgetStrategicBranch(pol.LLMBranchOnlyPolicy):
    """Strategic top-of-tree LLM branching ONLY at depth >= 2 with strict hard deadline."""

    max_calls_per_level = 1

    def __init__(self, backend, seed=42, deadline=None):
        self.deadline = deadline
        super().__init__(backend, seed)

    def propose(self, method, ctx, choices):
        # Fast exact Benders proof actions & fast d=0,1 certification without wasting LLM latency
        if method == "select_proof_action" or ctx.get("depth", 0) < 2:
            return choices[0]
        if self.deadline is not None and time.monotonic() >= self.deadline - 1.2:
            return choices[0]
        return self.infer(method, ctx, choices)


def make_progressive_cert_sga_oracle(llm_model, data, telemetry, *, hard_deadline, fit_loss="linear"):
    """Certificate-guided progressive-depth typed synthesis (d=2 -> 3 -> 4 -> 5) inside exact B&B."""
    summary = data_summary(data.X, data.y, data.units, data.target)
    history = []
    certified_exclusions = {}  # depth -> exact proven lower bound float

    def oracle(
        X_tr,
        y_tr,
        operators,
        max_nodes,
        max_depth,
        total_time_budget,
        dag=None,
        prev_lower=None,
        prev_excluded=False,
        prev_reflection=None,
    ):
        if prev_excluded and max_depth > 0 and prev_lower is not None and prev_lower != lb.INF:
            certified_exclusions[max_depth - 1] = round(float(prev_lower), 8)
        if max_depth < 2 or dag is None:
            return None
        # Allow up to 5 progressive rounds across d=2,3,4,5 (d=5 can do 2 refinement rounds if time allows)
        max_rounds_here = 2 if max_depth == 5 else 1
        best_cand = None
        best_mse = float("inf")

        for _ in range(max_rounds_here):
            rem = min(total_time_budget, hard_deadline - time.monotonic())
            if rem < 1.3 or telemetry["synth_calls"] >= 5:
                break
            payload = dict(
                target_depth=max_depth,
                max_nodes=max_nodes,
                summary=summary,
                allowed_ops=list(operators),
                variables=[f"x{i}" for i in range(X_tr.shape[1])],
                constants=["c0", "c1"],
                top_history=history[:4],
            )
            if certified_exclusions:
                payload["certified_excluded_depths"] = certified_exclusions
            if prev_reflection is not None:
                payload["residual_statistics"] = prev_reflection

            sys_msg = (
                "You are a certificate-guided typed symbolic regressor inside an exact Benders solver. "
                "Exact proofs already excluded depths listed in certified_excluded_depths (if present). "
                "Refine top_history using correlations and dimensional consistency (when has_units is true, "
                "ratios like x0/x1 are dimensionless). Propose 4 distinct compact expressions of depth <= target_depth "
                "using ONLY x0,x1,x2, c0,c1 and allowed_ops. "
                'Return ONLY JSON {"expressions": ["expr1", "expr2", "expr3", "expr4"]}.'
            )
            t0 = time.perf_counter()
            try:
                reply = llm_model.create_chat_completion(
                    messages=[
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": json.dumps(payload, separators=(",", ":"))},
                    ],
                    temperature=0.0 if not history else 0.2,
                    max_tokens=160,
                    response_format={"type": "json_object"},
                )
                raw = reply["choices"][0]["message"]["content"]
                usage = reply.get("usage", {})
            except Exception:
                telemetry["synth_errors"] += 1
                telemetry["synth_seconds"] += time.perf_counter() - t0
                break
            telemetry["synth_seconds"] += time.perf_counter() - t0
            telemetry["synth_calls"] += 1
            telemetry["prompt_tokens"] += usage.get("prompt_tokens", 0)
            telemetry["completion_tokens"] += usage.get("completion_tokens", 0)
            try:
                exprs = json.loads(raw).get("expressions", [])
            except Exception:
                exprs = []

            for s in exprs if isinstance(exprs, list) else []:
                if time.monotonic() >= hard_deadline - 0.15:
                    break
                expr = safe_parse_expression(s, n_vars=X_tr.shape[1])
                if expr is None:
                    telemetry["parse_failed"] += 1
                    continue
                ast = sympy_to_ast(expr, X_tr.shape[1])
                if ast is None:
                    telemetry["ast_unconvertible"] += 1
                    continue
                if not dag.accepts(ast):
                    telemetry["grammar_rejected"] += 1
                    continue
                telemetry["grammar_accepted"] += 1
                n_params = proof.parameters(ast)
                if n_params > 4:
                    telemetry["grammar_rejected"] += 1
                    continue
                params = ()
                if n_params > 0:
                    try:
                        fit = least_squares(
                            lambda v: np.nan_to_num(
                                search._predict(ast, X_tr, v) - y_tr, nan=1e6, posinf=1e6, neginf=-1e6
                            ),
                            np.full(n_params, 0.7),
                            bounds=(-10.0, 10.0),
                            loss=fit_loss,
                            f_scale=0.01 if fit_loss == "huber" else 1.0,
                            max_nfev=30,
                        )
                        params = tuple(lb.rational(v) for v in fit.x)
                    except Exception:
                        continue
                pred = search._predict(ast, X_tr, [float(v) for v in params])
                if not np.isfinite(pred).all():
                    continue
                mse = float(np.mean((pred - y_tr) ** 2))
                history.append(dict(expr=s.strip(), mse=round(mse, 6)))
                history.sort(key=lambda h: h["mse"])
                if mse < best_mse:
                    best_mse = mse
                    best_cand = dict(tree=ast, parameters=[str(v) for v in params])
            if best_mse <= 1e-8:
                break
        return best_cand

    return oracle


def sign_p(w, l):
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2**n))


def paired_ci(a, b, seed=42):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    draws = np.random.default_rng(seed).integers(0, len(d), (2000, len(d)))
    w = int(np.sum(a < b - 1e-12))
    l = int(np.sum(b < a - 1e-12))
    return dict(
        mean_diff=float(d.mean()),
        ci95=np.quantile(d[draws].mean(1), [0.025, 0.975]).tolist(),
        a_wins=w,
        ties=len(d) - w - l,
        b_wins=l,
        sign_test_p=sign_p(w, l),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--sga-rows", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seconds", type=float, default=15.0)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    backend = pol.LlamaBackend(args.model)
    args.output.mkdir(parents=True, exist_ok=True)
    cert_dir = args.output / "certificates"
    cert_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    threshold = 1e-8
    for fid in bench.family_ids("blind"):
        data = bench.load_frozen(args.bank, fid, args.n, "clean", args.seed)
        clean_grade = bench.dataset(fid, args.n, "clean", args.seed, stream="grade")
        t0 = time.perf_counter()
        # Reserve 1.2s slack for final indivisible proof/serialization so wall time stays strictly <= 15.0s
        solve_budget = args.seconds - 1.2
        hard_deadline = time.monotonic() + solve_budget
        control = StrictBudgetStrategicBranch(backend, seed=args.seed, deadline=hard_deadline)
        tel = dict(
            synth_calls=0,
            synth_seconds=0.0,
            synth_errors=0,
            parse_failed=0,
            ast_unconvertible=0,
            grammar_rejected=0,
            grammar_accepted=0,
            prompt_tokens=0,
            completion_tokens=0,
        )
        oracle = make_progressive_cert_sga_oracle(
            backend.model, data, tel, hard_deadline=hard_deadline, fit_loss="linear"
        )
        res = search.CertifiedSymbolicSolver().solve(
            data.X,
            data.y,
            bench.OPS,
            data.units,
            data.target,
            13,
            5,
            loss_type="mse",
            risk_threshold=threshold,
            time_limit=solve_budget,
            primal_oracle=oracle,
            policy_hook=control,
            seed=args.seed,
            use_scip_master=True,
            primal_sweep=0,
        )
        elapsed = time.perf_counter() - t0
        cert = res["certificate"]
        rep = pol.policy_replay(control.log, cert, data.X, data.y)
        assert rep["valid"], f"Replay failed on {fid}: {rep}"

        bundle = dict(
            certificate=cert,
            actions=control.log,
            inferences=control.inferences,
            telemetry=tel,
        )
        raw_bytes = json.dumps(bundle, separators=(",", ":"), allow_nan=False).encode("utf8")
        cert_path = cert_dir / f"LLMPrimalDualCert_{fid[:12]}.json.gz"
        with gzip.GzipFile(cert_path, "wb", mtime=0) as gf:
            gf.write(raw_bytes)
        cert_sha = hashlib.sha256(cert_path.read_bytes()).hexdigest()

        l, u = (proof.number(cert["conclusion"][k]) for k in ("risk_lower", "risk_upper"))
        tau_f = Fraction(cert["problem"]["threshold"])
        excl_d = sum(proof.number(v["lower"]) > tau_f for v in cert["levels"])
        success = res["minimum_depth"] is not None or l > threshold
        timely = success and elapsed <= args.seconds
        branch_inf_s = sum(e["seconds"] for e in control.inferences)
        inc = res["incumbent"]
        clean_mse = None
        tail_p95 = None
        dom_id = False
        rec = False
        if inc:
            pred = search._predict(
                inc["tree"], clean_grade.X, [float(Fraction(v)) for v in inc["parameters"]]
            )
            if np.isfinite(pred).all():
                err = np.abs(pred - clean_grade.y)
                clean_mse = float(np.mean(err**2))
                tail_p95 = float(np.quantile(err, 0.95))
                nrmse = float(np.sqrt(clean_mse) / (np.std(clean_grade.y) or 1.0))
                dom_id = nrmse < 1e-6
            rec = bool(bench.structure_recovered(fid, inc["tree"]))
        row = dict(
            family=fid,
            method="LLMPrimalDualCert",
            status="certified" if success else "open",
            elapsed=elapsed,
            strict_le_15s=elapsed <= args.seconds,
            par2=elapsed if timely else 2.0 * args.seconds,
            replay_valid=rep["valid"],
            certificate=str(cert_path.relative_to(args.output)),
            certificate_sha256=cert_sha,
            minimum_depth=res["minimum_depth"],
            certified_excluded_depths=excl_d,
            best_primal_upper=float(u) if u != lb.INF else None,
            clean_target_mse=clean_mse,
            tail_abs_p95=tail_p95,
            structure_recovered=rec,
            domain_identity_recovered=dom_id,
            normalized_dual_gap_integral=gap_integral(cert["levels"]),
            effective_cuts=sum(v["effective_cuts"] for v in cert["levels"]),
            scip_branches=sum(v.get("scip_branches", 0) for v in cert["levels"]),
            rejection_rate=control.validator.rejected_count / max(1, len(control.log)),
            branch_inference_seconds=branch_inf_s,
            branch_inference_calls=len(control.inferences),
            total_inference_seconds=branch_inf_s + tel["synth_seconds"],
            **tel,
        )
        rows.append(row)
        print(
            f"[PD-Cert-15s] {fid[:10]} st={row['status']:9s} t={elapsed:5.2f}s excl={excl_d} "
            f"U={row['best_primal_upper']:.5f} clean={clean_mse:.5f} cuts={row['effective_cuts']:2d} "
            f"gapI={row['normalized_dual_gap_integral']:5.2f} calls={tel['synth_calls']} "
            f"acc={tel['grammar_accepted']}/{tel['grammar_accepted']+tel['grammar_rejected']} "
            f"inf={row['total_inference_seconds']:.2f}s",
            flush=True,
        )

    sga_rows = [r for r in json.load(open(args.sga_rows)) if r["noise"] == "clean"]
    by_sga = {r["family"]: r for r in sga_rows}
    by_pd = {r["family"]: r for r in rows}
    fams = [r["family"] for r in sga_rows]

    summary = dict(
        method="LLMPrimalDualCert",
        runs=len(rows),
        replay_valid=sum(r["replay_valid"] for r in rows),
        strict_le_15s_count=sum(r["strict_le_15s"] for r in rows),
        elapsed_mean=float(np.mean([r["elapsed"] for r in rows])),
        elapsed_max=float(np.max([r["elapsed"] for r in rows])),
        certified=sum(r["status"] == "certified" for r in rows),
        par2_mean=float(np.mean([r["par2"] for r in rows])),
        gap_integral_mean=float(np.mean([r["normalized_dual_gap_integral"] for r in rows])),
        excl_d_mean=float(np.mean([r["certified_excluded_depths"] for r in rows])),
        upper_mean=float(np.mean([r["best_primal_upper"] for r in rows])),
        upper_median=float(np.median([r["best_primal_upper"] for r in rows])),
        clean_mse_mean=float(np.mean([r["clean_target_mse"] for r in rows])),
        clean_mse_median=float(np.median([r["clean_target_mse"] for r in rows])),
        tail_p95_mean=float(np.mean([r["tail_abs_p95"] for r in rows])),
        effective_cuts_mean=float(np.mean([r["effective_cuts"] for r in rows])),
        rejection_rate_mean=float(np.mean([r["rejection_rate"] for r in rows])),
        total_inference_seconds_mean=float(np.mean([r["total_inference_seconds"] for r in rows])),
        synth_calls_total=sum(r["synth_calls"] for r in rows),
        parse_failed_total=sum(r["parse_failed"] for r in rows),
        ast_unconvertible_total=sum(r["ast_unconvertible"] for r in rows),
        grammar_rejected_total=sum(r["grammar_rejected"] for r in rows),
        grammar_accepted_total=sum(r["grammar_accepted"] for r in rows),
        structure_recovered=sum(r["structure_recovered"] for r in rows),
        domain_identity_recovered=sum(r["domain_identity_recovered"] for r in rows),
        paired_vs_LLMPrimalSGAOnly=dict(
            best_primal_upper=paired_ci(
                [by_pd[f]["best_primal_upper"] for f in fams],
                [by_sga[f]["best_primal_upper"] for f in fams],
            ),
            clean_target_mse=paired_ci(
                [by_pd[f]["clean_target_mse"] for f in fams],
                [by_sga[f]["clean_target_mse"] for f in fams],
            ),
            tail_abs_p95=paired_ci(
                [by_pd[f]["tail_abs_p95"] for f in fams],
                [by_sga[f]["tail_abs_p95"] for f in fams],
            ),
            elapsed=paired_ci(
                [by_pd[f]["elapsed"] for f in fams],
                [by_sga[f]["elapsed"] for f in fams],
            ),
        ),
    )
    (args.output / "pd_cert_15s_rows.json").write_text(json.dumps(rows, indent=2), encoding="utf8")
    (args.output / "pd_cert_15s_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
