"""Study C2 (Strict Equal-Time 15s Causal Ablation): TypedSynth-NoCert vs TypedSynth-CertTriggered.

Protocol:
1. Reuses the solver's cached typed DAG (zero duplicate DAG builds; strict <=15s wall-clock horizon).
2. Enforces the true mathematical guard `prev_excluded == True` (L_{d-1} > tau) before telling
   the LLM that depth < d is provably excluded, supplying the actual proven L_{d-1} and residual stats.
3. Paired 24-family causal comparison:
   - `TypedSynth-NoCert`: same cached DAG, same `dag.accepts()` filter, same 15s budget, NO certificate info.
   - `TypedSynth-CertTriggered`: same cached DAG, same `dag.accepts()` filter, same 15s budget,
     triggered strictly on `prev_excluded == True` with proven L_{d-1} + residual correlations.
4. Persists EVERY `.json.gz` certificate + action log for independent offline `policy_replay`,
   and separately logs parse_failed / ast_unconvertible / grammar_rejected / grammar_accepted
   plus fixed AST recovery and domain-identity recovery.
"""

import argparse
from fractions import Fraction
import gzip
import hashlib
import json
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
        domain_identity_recovered,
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
        domain_identity_recovered,
    )


class StrictBudgetLLMBranchController(pol.LLMBranchOnlyPolicy):
    """Strategic top-of-tree LLM branching (<=2 calls/level) with strict deadline guard."""

    max_calls_per_level = 2

    def __init__(self, backend, seed=42, deadline=None):
        self.deadline = deadline
        super().__init__(backend, seed)

    def propose(self, method, ctx, choices):
        if method == "select_proof_action":
            return choices[0]
        if self.deadline is not None and time.monotonic() >= self.deadline - 0.8:
            return choices[0]
        return self.infer(method, ctx, choices)


def make_causal_oracle(llm_model, data, telemetry, *, use_certificate_info, hard_deadline):
    summary = data_summary(data.X, data.y, data.units, data.target)
    history = []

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
        rem = min(total_time_budget, hard_deadline - time.monotonic())
        if max_depth < 1 or rem < 1.5 or dag is None:
            return None
        # Causal trigger guard:
        # - CertTriggered arm ONLY fires when prev_excluded (L_{d-1} > tau) is genuinely certified!
        # - NoCert arm fires on the identical depth levels (d >= 1) WITHOUT certificate bounds/reflections.
        if use_certificate_info and not prev_excluded:
            return None
        if telemetry["synth_calls"] >= 2:
            return None

        payload_dict = dict(
            target_depth=max_depth,
            max_nodes=max_nodes,
            summary=summary,
            allowed_ops=list(operators),
            variables=[f"x{i}" for i in range(X_tr.shape[1])],
            constants=["c0"],
            prior_best=history[:3],
        )
        if use_certificate_info:
            payload_dict["certified_excluded_depth"] = max_depth - 1
            payload_dict["certified_lower_bound"] = (
                round(float(prev_lower), 8) if prev_lower is not None and prev_lower != lb.INF else None
            )
            payload_dict["residual_statistics"] = prev_reflection
            sys_msg = (
                "An exact Benders proof certified that NO expression of depth <= certified_excluded_depth "
                "achieves the risk threshold (proven lower bound given). Using the exact residual correlations "
                "and dimensional structure, propose 4 compact expressions of depth target_depth using ONLY "
                "x0,x1,x2, optional c0, and allowed_ops. Return ONLY JSON {\"expressions\": [\"e1\",\"e2\",\"e3\",\"e4\"]}."
            )
        else:
            sys_msg = (
                "Propose 4 compact candidate symbolic expressions of depth <= target_depth using ONLY "
                "x0,x1,x2, optional c0, and allowed_ops. Respect dimensional consistency if has_units is true. "
                "Return ONLY JSON {\"expressions\": [\"e1\",\"e2\",\"e3\",\"e4\"]}."
            )

        t0 = time.perf_counter()
        try:
            reply = llm_model.create_chat_completion(
                messages=[
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": json.dumps(payload_dict, separators=(",", ":"))},
                ],
                temperature=0.0 if not history else 0.15,
                max_tokens=140,
                response_format={"type": "json_object"},
            )
            raw = reply["choices"][0]["message"]["content"]
            usage = reply.get("usage", {})
        except Exception:
            telemetry["synth_errors"] += 1
            telemetry["synth_seconds"] += time.perf_counter() - t0
            return None
        telemetry["synth_seconds"] += time.perf_counter() - t0
        telemetry["synth_calls"] += 1
        telemetry["prompt_tokens"] += usage.get("prompt_tokens", 0)
        telemetry["completion_tokens"] += usage.get("completion_tokens", 0)
        try:
            exprs = json.loads(raw).get("expressions", [])
        except Exception:
            exprs = []

        best_cand = None
        best_mse = float("inf")
        for s in exprs if isinstance(exprs, list) else []:
            if time.monotonic() >= hard_deadline - 0.2:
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
            params = ()
            if n_params > 0:
                try:
                    fit = least_squares(
                        lambda v: np.nan_to_num(
                            search._predict(ast, X_tr, v) - y_tr, nan=1e6, posinf=1e6, neginf=-1e6
                        ),
                        np.full(n_params, 0.7),
                        bounds=(-10.0, 10.0),
                        max_nfev=25,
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
        return best_cand

    return oracle


def paired_ci(a, b, seed=42):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    draws = np.random.default_rng(seed).integers(0, len(d), (2000, len(d)))
    return dict(
        mean_diff=float(d.mean()),
        ci95=np.quantile(d[draws].mean(1), [0.025, 0.975]).tolist(),
        a_wins=int(np.sum(a < b - 1e-12)),
        ties=int(np.sum(np.abs(a - b) <= 1e-12)),
        b_wins=int(np.sum(b < a - 1e-12)),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seconds", type=float, default=15.0)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    backend = pol.LlamaBackend(args.model)
    args.output.mkdir(parents=True, exist_ok=True)
    cert_dir = args.output / "certificates"
    cert_dir.mkdir(parents=True, exist_ok=True)

    arms = [
        ("TypedSynth-NoCert", False),
        ("TypedSynth-CertTriggered", True),
    ]
    rows = []
    threshold = 1e-8
    for arm_name, use_cert in arms:
        for fid in bench.family_ids("blind"):
            data = bench.load_frozen(args.bank, fid, args.n, "clean", args.seed)
            clean_grade = bench.dataset(fid, args.n, "clean", args.seed, stream="grade")
            t0 = time.perf_counter()
            hard_deadline = time.monotonic() + args.seconds - 0.35
            control = StrictBudgetLLMBranchController(backend, seed=args.seed, deadline=hard_deadline)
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
            oracle = make_causal_oracle(
                backend.model, data, tel, use_certificate_info=use_cert, hard_deadline=hard_deadline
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
                time_limit=args.seconds - 0.35,
                primal_oracle=oracle,
                policy_hook=control,
                seed=args.seed,
                use_scip_master=True,
                primal_sweep=0,
            )
            elapsed = time.perf_counter() - t0
            cert = res["certificate"]
            rep = pol.policy_replay(control.log, cert, data.X, data.y)
            assert rep["valid"], f"Replay failed on {arm_name}/{fid}: {rep}"

            # Persist compressed certificate + action transcript for independent offline replay
            bundle = dict(
                certificate=cert,
                actions=control.log,
                inferences=control.inferences,
                telemetry=tel,
            )
            raw_bytes = json.dumps(bundle, separators=(",", ":"), allow_nan=False).encode("utf8")
            cert_path = cert_dir / f"{arm_name}_{fid[:12]}.json.gz"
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
            dom_id = False
            rec = False
            if inc:
                pred = search._predict(
                    inc["tree"], clean_grade.X, [float(Fraction(v)) for v in inc["parameters"]]
                )
                if np.isfinite(pred).all():
                    clean_mse = float(np.mean((pred - clean_grade.y) ** 2))
                    nrmse = float(np.sqrt(clean_mse) / (np.std(clean_grade.y) or 1.0))
                    dom_id = nrmse < 1e-6
                rec = bool(bench.structure_recovered(fid, inc["tree"]))
            row = dict(
                family=fid,
                method=arm_name,
                status="certified" if success else "open",
                elapsed=elapsed,
                within_budget=elapsed <= args.seconds,
                par2=elapsed if timely else 2.0 * args.seconds,
                replay_valid=rep["valid"],
                certificate=str(cert_path.relative_to(args.output)),
                certificate_sha256=cert_sha,
                minimum_depth=res["minimum_depth"],
                certified_excluded_depths=excl_d,
                best_primal_upper=float(u) if u != lb.INF else None,
                clean_target_mse=clean_mse,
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
                f"[{arm_name:24s}] {fid[:10]} st={row['status']:9s} t={elapsed:5.2f}s excl={excl_d} "
                f"U={row['best_primal_upper']:.5f} clean={clean_mse:.5f} cuts={row['effective_cuts']:2d} "
                f"gapI={row['normalized_dual_gap_integral']:5.2f} acc={tel['grammar_accepted']} "
                f"rej_g={tel['grammar_rejected']} ast_x={tel['ast_unconvertible']} inf={row['total_inference_seconds']:.2f}s",
                flush=True,
            )

    summary = {}
    for arm_name, _ in arms:
        sub = [r for r in rows if r["method"] == arm_name]
        summary[arm_name] = dict(
            runs=len(sub),
            replay_valid=sum(r["replay_valid"] for r in sub),
            within_15s_count=sum(r["within_budget"] for r in sub),
            elapsed_mean=float(np.mean([r["elapsed"] for r in sub])),
            elapsed_max=float(np.max([r["elapsed"] for r in sub])),
            certified=sum(r["status"] == "certified" for r in sub),
            par2_mean=float(np.mean([r["par2"] for r in sub])),
            gap_integral_mean=float(np.mean([r["normalized_dual_gap_integral"] for r in sub])),
            excl_d_mean=float(np.mean([r["certified_excluded_depths"] for r in sub])),
            upper_mean=float(np.mean([r["best_primal_upper"] for r in sub])),
            upper_median=float(np.median([r["best_primal_upper"] for r in sub])),
            clean_mse_mean=float(np.mean([r["clean_target_mse"] for r in sub])),
            clean_mse_median=float(np.median([r["clean_target_mse"] for r in sub])),
            effective_cuts_mean=float(np.mean([r["effective_cuts"] for r in sub])),
            rejection_rate_mean=float(np.mean([r["rejection_rate"] for r in sub])),
            total_inference_seconds_mean=float(np.mean([r["total_inference_seconds"] for r in sub])),
            parse_failed_total=sum(r["parse_failed"] for r in sub),
            ast_unconvertible_total=sum(r["ast_unconvertible"] for r in sub),
            grammar_rejected_total=sum(r["grammar_rejected"] for r in sub),
            grammar_accepted_total=sum(r["grammar_accepted"] for r in sub),
            structure_recovered=sum(r["structure_recovered"] for r in sub),
            domain_identity_recovered=sum(r["domain_identity_recovered"] for r in sub),
        )
    by_arm = {arm: {r["family"]: r for r in rows if r["method"] == arm} for arm, _ in arms}
    fams = list(bench.family_ids("blind"))
    summary["paired_CertTriggered_vs_NoCert"] = {
        k: paired_ci(
            [by_arm["TypedSynth-CertTriggered"][f][k] for f in fams],
            [by_arm["TypedSynth-NoCert"][f][k] for f in fams],
        )
        for k in ("best_primal_upper", "clean_target_mse", "normalized_dual_gap_integral", "elapsed")
    }
    (args.output / "c2_causal_rows.json").write_text(json.dumps(rows, indent=2), encoding="utf8")
    (args.output / "c2_causal_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
