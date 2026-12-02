"""Run one frozen JoC study. See --help for server paths and solver budgets."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from functools import lru_cache
from fractions import Fraction
import gzip
import hashlib
import itertools
import io
import json
import math
import os
import subprocess
import sys
from pathlib import Path
import tempfile
import time

for _env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ[_env] = "1"

import numpy as np

if __package__:
    from . import blind_benchmark as bench, certified_search as search, proof_replay as proof
    from . import scip_policy as policy, typed_grammar as tg, loss_bounds as lb
    from .transcendental_benchmark import build_trans_benchmark
else:
    import blind_benchmark as bench
    import certified_search as search
    import proof_replay as proof
    import scip_policy as policy
    import typed_grammar as tg
    import loss_bounds as lb
    from sycert.transcendental_benchmark import build_trans_benchmark

ROOT = Path(__file__).resolve().parents[2]
SUITES = dict(
    study0t_audit=45, certified_depth=24, multiloss_robust=16, llm_policy=15, rescore_legacy=25
)
ARMS = (
    "DefaultPolicy",
    "HeuristicTypePolicy",
    "GBDTProofPolicy",
    "ShuffledPlaceboPolicy",
    "LLMBranchOnlyPolicy",
    "LLMJointProofController",
)
EXTENDED_LLM_ARMS = ("LLMPrimalSGAOnly", "LLMPrimalDualCert")
DEPTH_ARMS = ("Monolithic-DF", "Typed-Hull-Only", "Typed-Benders-Certified")
LOSSES = ("mse", "l1", "huber", "relative", "log", "bic")


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        name = Path(f.name)
        try:
            opener = (
                gzip.GzipFile(fileobj=f, mode="wb", mtime=0, filename="")
                if path.suffix == ".gz"
                else None
            )
            dest = io.TextIOWrapper(opener or f, encoding="utf8")
            try:
                json.dump(obj, dest, separators=(",", ":"), allow_nan=False)
            finally:
                dest.flush()
                dest.detach()
                if opener:
                    opener.close()
        except BaseException:
            f.close()
            name.unlink(missing_ok=True)
            raise
    name.replace(path)


def read(path):
    with (gzip.open if Path(path).suffix == ".gz" else open)(path, "rt", encoding="utf8") as f:
        return json.load(f)


def describe_tasks(suite, n=100, seed=42, *, include_sga=False):
    blind = bench.family_ids("blind")
    public = [row[0] for row in build_trans_benchmark()]
    if suite == "study0t_audit":
        grid = itertools.product(
            public,
            [10],
            ["clean"],
            ("Imp-FI", "Imp-FI-PU", "Imp-FI-DF", "Typed-Hull-SCIP"),
            ["mse"],
            range(seed, seed + 3),
        )
    elif suite == "certified_depth":
        grid = itertools.product(
            [*blind, *public], bench.SIZES, ["clean"], DEPTH_ARMS, ["mse"], [seed]
        )
    elif suite == "multiloss_robust":
        grid = itertools.product(blind, [n], bench.NOISE, [DEPTH_ARMS[-1]], LOSSES, [seed])
    elif suite == "llm_policy":
        arms = (*ARMS, *EXTENDED_LLM_ARMS) if include_sga else ARMS
        grid = itertools.product(blind, [n], ["clean"], arms, ["mse"], [seed])
    else:
        raise ValueError("Legacy tasks require source manifests")
    return [
        dict(suite=suite, family=f, n=n, noise=noise, method=m, loss=l, seed=s)
        for f, n, noise, m, l, s in grid
    ]


def observations(task, bank=None):
    f, n, seed = task["family"], task["n"], task["seed"]
    if f in bench.family_ids("blind"):
        if bank:
            return bench.load_frozen(bank, f, n, task["noise"], seed), bench.OPS
        return bench.dataset(f, n, task["noise"], seed), bench.OPS
    # Use the original Study 0-T input ranges and independent draws for larger N.
    for name, _, fn, X, units, target, ops in build_trans_benchmark(
        n=n, data_seed=2026 if n == 10 else seed
    ):
        if name == f:
            return bench.Dataset(X, fn(X), tuple(map(tuple, units)), tuple(target)), ops
    raise ValueError("Unknown family")


def scip_run(data, ops, method, depth, max_nodes, budget, seed):
    if __package__:
        from .minlp_core import solve_single_minlp
    else:
        from minlp_core import solve_single_minlp

    start = time.perf_counter()
    try:
        res = solve_single_minlp(
            data.X,
            data.y,
            operators=ops,
            formulation=method,
            var_units=data.units if data.target else None,
            target_unit=data.target or None,
            max_depth=depth,
            max_nodes=max_nodes,
            time_limit=budget,
            seed=seed,
            include_build_time=True,
        )
    except TimeoutError:
        return (
            dict(
                status="construction_timeout",
                root_dual_bound=None,
                dual_bound=None,
                bnb_nodes=0,
                n_lp_iters=0,
                elapsed=time.perf_counter() - start,
                exact_feasible=None,
            ),
            None,
        )
    out = {
        k: res[k]
        for k in (
            "status",
            "elapsed",
            "root_dual_bound",
            "dual_bound",
            "bnb_nodes",
            "n_lp_iters",
            "best_obj",
        )
    }
    for k in ("best_obj", "dual_bound"):
        if out[k] is not None and not math.isfinite(out[k]):
            out[k] = None
    out["exact_feasible"] = None
    if not res["best_y"]:
        return out, None
    mapping, values = res["best_y"], []

    def decode(i):
        op = mapping[i]
        if op == "cst":
            values.append(lb.rational(res["best_c"][i]))
        kids = (2 * i, 2 * i + 1) if op in tg.BINARY else (2 * i + 1,) if op in tg.UNARY else ()
        return (op, *(decode(j) for j in kids))

    tree = decode(1)

    # Check arities, variable presence, size, declared units and natural domain
    # directly on this AST; constructing a whole grammar would distort baseline timing.
    def unit(t):
        if t[0] == "cst":
            return tg.UnitType([0] * len(data.target))
        if len(t) == 1:
            return tg.UnitType(data.units[int(t[0][1:])])
        units = [unit(c) for c in t[1:]]
        return None if None in units else tg.result_unit(t[0], *units)

    risk = proof.upper_risk(tree, values, data.X, lb.loss_spec(data.y, "mse"), round_long_sums=True)
    out["exact_feasible"] = bool(
        unit(tree) == data.target
        and len(mapping) <= max_nodes
        and any(op.startswith("x") for op in mapping.values())
        and all(-10 <= v <= 10 for v in values)
        and risk != lb.INF
    )
    out["exact_upper_mse"] = str(risk)
    out["objective_discrepancy"] = (
        float(risk) - out["best_obj"] if risk != lb.INF and out["best_obj"] is not None else None
    )
    return out, (
        dict(tree=tree, parameters=list(map(str, values))) if out["exact_feasible"] else None
    )


@lru_cache(1)
def backend(kind, path):
    return policy.MockBackend() if kind == "mock" else policy.LlamaBackend(path)


@lru_cache(1)
def dev_model(path):
    import joblib

    return joblib.load(path)


def gap_integral(levels):
    total = 0.0
    for level in levels:
        trace = level["trace"]
        for (a, g), (b, _) in zip(trace, trace[1:] + [[level.get("elapsed", 0), 0]]):
            total += max(0, b - a) * g
    return total


def run_search(t, cfg, directory):
    data, ops = observations(t, cfg.get("bank"))
    method, suite = t["method"], t["suite"]
    budget = cfg["seconds"]
    if suite == "study0t_audit":
        out, _ = scip_run(data, ops, method, 2, 7, budget, t["seed"])
        return dict(t, **out, data_sha256=data.sha256)
    risk_mode = suite == "multiloss_robust"
    if t["loss"] == "log" and np.min(data.y) <= 0:
        return dict(
            t,
            status="undefined_log_target",
            nonpositive_rows=int(sum(data.y <= 0)),
            data_sha256=data.sha256,
        )
    if method == "LLMPrimalSGAOnly":
        if __package__:
            from .sga_comparator import run_family
        else:
            from sycert.sga_comparator import run_family

        llm_backend = backend(cfg["backend"], cfg["model"])
        row = run_family(
            llm_backend.model, t["family"], Path(cfg["bank"]), t["n"], t["noise"], t["seed"], budget
        )
        return dict(
            t,
            status="open",
            elapsed=row["elapsed"],
            minimum_depth=None,
            certified_excluded_depths=0,
            scip_branches=0,
            best_primal_upper=row["best_primal_upper"],
            clean_target_mse=row["clean_target_mse"],
            tail_abs_p95=row["tail_abs_p95"],
            structure_recovered=row["structure_recovered"],
            par2=2.0 * budget,
            normalized_dual_gap_integral=None,
            effective_cuts=0,
            rejection_rate=0.0,
            inference_seconds=row["inference_seconds"],
            inference_calls=row["inference_calls"],
            data_sha256=data.sha256,
        )
    if method == "LLMPrimalDualCert":
        if __package__:
            from .primal_dual_study import (
                StrictBudgetStrategicBranch,
                make_progressive_cert_sga_oracle,
            )
        else:
            from sycert.primal_dual_study import (
                StrictBudgetStrategicBranch,
                make_progressive_cert_sga_oracle,
            )

        llm_backend = backend(cfg["backend"], cfg["model"])
        solve_budget = max(1.0, budget - 1.2)
        hard_deadline = time.monotonic() + solve_budget
        control = StrictBudgetStrategicBranch(llm_backend, seed=t["seed"], deadline=hard_deadline)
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
        pd_oracle = make_progressive_cert_sga_oracle(
            llm_backend.model, data, tel, hard_deadline=hard_deadline, fit_loss="linear"
        )
    elif method.startswith("LLM"):
        control = getattr(policy, method)(backend(cfg["backend"], cfg["model"]))
        pd_oracle = None
        solve_budget = budget
    elif method == "GBDTProofPolicy":
        control = policy.GBDTProofPolicy(dev_model(str(directory / "gbdt.joblib")))
        pd_oracle = None
        solve_budget = budget
    else:
        control = getattr(policy, method if method in ARMS else "DefaultPolicy")(seed=t["seed"])
        pd_oracle = None
        solve_budget = budget
    monolithic = method == "Monolithic-DF"
    stats = []

    def oracle(max_depth, total_time_budget, **kwargs):
        row, candidate = scip_run(
            data, ops, "Imp-FI-DF", max_depth, cfg["max_nodes"], total_time_budget, t["seed"]
        )
        stats.append(dict(depth=max_depth, **row))
        return candidate

    start = time.perf_counter()
    result = search.CertifiedSymbolicSolver().solve(
        data.X,
        data.y,
        ops,
        data.units,
        data.target,
        cfg["max_nodes"],
        cfg["max_depth"],
        loss_type=t["loss"],
        risk_threshold=None if risk_mode else cfg["threshold"],
        time_limit=solve_budget,
        policy_hook=control,
        seed=t["seed"],
        use_scip_master=cfg["scip"] and not monolithic,
        primal_sweep=cfg["sweep"],
        decision_limit=0 if monolithic else cfg["steps"],
        hull_only=method == "Typed-Hull-Only",
        primal_oracle=oracle if monolithic else pd_oracle,
        huber_kappa=0.01,
        variance_floor=cfg["variance_floor"],
    )
    elapsed = time.perf_counter() - start
    cert = result["certificate"]
    actions = control.log
    cert_dir = directory / "certificates"
    cert_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cert_dir) as tmp:
        staged = Path(tmp) / "certificate.json.gz"
        atomic(
            staged,
            dict(certificate=cert, actions=actions, inferences=getattr(control, "inferences", [])),
        )
        checksum = file_hash(staged)
        file = cert_dir / (checksum + ".json.gz")
        staged.replace(file)
    archive = read(file)
    replay = policy.policy_replay(archive["actions"], archive["certificate"], data.X, data.y)
    if not replay["valid"]:
        raise ArithmeticError(f"Independent replay rejected {file}: {replay}")
    l, u = (proof.number(cert["conclusion"][k]) for k in ("risk_lower", "risk_upper"))
    tau_val = None if risk_mode else Fraction(cert["problem"]["threshold"])
    excluded_depths = (
        sum(proof.number(v["lower"]) > tau_val for v in cert["levels"]) if tau_val is not None else 0
    )
    success = (
        (u != lb.INF and u - l <= Fraction(cert["problem"]["absolute_gap"]))
        if risk_mode
        else (result["minimum_depth"] is not None or l > cfg["threshold"])
    )
    timely = success and elapsed <= budget
    inference = archive["inferences"]
    out = dict(
        t,
        status="certified" if success else "open",
        elapsed=elapsed,
        replay=replay,
        minimum_depth=result["minimum_depth"],
        certified_excluded_depths=excluded_depths,
        scip_branches=sum(v.get("scip_branches", 0) for v in cert["levels"]),
        best_primal_upper=float(u) if u != lb.INF else None,
        risk_lower=str(l),
        risk_upper=str(u),
        gap=float(u - l) if u != lb.INF else None,
        par2=elapsed if timely else 2 * budget,
        normalized_dual_gap_integral=gap_integral(cert["levels"]),
        effective_cuts=sum(v["effective_cuts"] for v in cert["levels"]),
        cuts_added=sum(v.get("cuts_added", 0) for v in cert["levels"]),
        initial_upper=cert["levels"][0].get("initial_upper", "inf"),
        data_sha256=data.sha256,
        certificate=str(file.relative_to(directory)),
        certificate_sha256=checksum,
        decisions=len(actions),
        invalid_action_count=control.validator.invalid_action_count,
        rejected_count=control.validator.rejected_count,
        rejection_rate=control.validator.rejected_count / max(1, len(actions)),
        inference_seconds=sum(e["seconds"] for e in inference),
        inference_calls=len(inference),
        inference_errors=sum(bool(e.get("error")) for e in inference),
        prompt_tokens=sum(e["prompt_tokens"] for e in inference),
        completion_tokens=sum(e["completion_tokens"] for e in inference),
        cache_hit_rate=sum(e["cache_hit"] for e in inference) / max(1, len(inference)),
        reflections=sum("reflection" in v for v in cert["levels"]),
        scip_statistics=stats,
    )
    if t["loss"] == "bic":
        floor = Fraction(cert["problem"]["variance_floor"])
        lo, hi = lb.interval_op("log", (floor, floor))
        out.update(
            bic_lower=str(l + len(data.y) * lo),
            bic_upper=str(u + len(data.y) * hi),
            variance_floor=str(floor),
            parameter_count="nominal free constant leaves",
        )
    if inference and out["inference_errors"] == len(inference):
        raise RuntimeError(f"All model calls failed; see inference telemetry in {file}")
    if risk_mode:
        inc = result["incumbent"]
        out.update(clean_target_mse=None, tail_abs_p95=None, structure_recovered=False)
        if inc:
            clean = bench.dataset(t["family"], t["n"], "clean", t["seed"], stream="grade")
            pred = search._predict(
                inc["tree"], clean.X, [float(Fraction(v)) for v in inc["parameters"]]
            )
            err = np.abs(pred - clean.y)
            if np.isfinite(err).all():
                out.update(
                    clean_target_mse=float(np.mean(err**2)),
                    tail_abs_p95=float(np.quantile(err, 0.95)),
                )
            out["structure_recovered"] = bench.structure_recovered(t["family"], inc["tree"])
    return out


def legacy_tasks(prepared, results):
    dirs = {"tier1b": "tier1_joc71", "tier2": "tier2_srsd120", "tier3a": "tier3_strogatz14"}
    tasks = []
    for tier, folder in dirs.items():
        entries = read(prepared / folder / "manifest.json")
        if tier == "tier3a" and len({e["name"] for e in entries}) != 14:
            raise ValueError("Expected 14 distinct Strogatz ODEs")
        sources = {}
        for e in entries:
            id_based = tier == "tier1b"
            problem = f"eq_{e['id']:03d}_{e['code']}" if id_based else e["name"]
            file = (f"eq_{e['id']:03d}" if id_based else problem) + ".npz"
            spec = dict(
                suite="rescore_legacy",
                family=problem,
                tier=tier,
                path=str(prepared / folder / file),
                expr_x=e["expr_x"],
                num_vars=e["num_vars"],
            )
            if not Path(spec["path"]).is_file():
                raise FileNotFoundError(spec["path"])
            sources[problem] = spec
        if tier == "tier3a":
            reference = {}
            for file in sorted(results.rglob("tier3a*results.jsonl")):
                with file.open(encoding="utf8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        r = json.loads(line)
                        if r.get("method") in ("routeA_canon_vp", "evo_minlp_df_v2") and not r.get(
                            "error"
                        ):
                            reference.setdefault((r["problem"], r["seed"]), {})[r["method"]] = (
                                r.get("expr")
                            )
            for problem, spec in sources.items():
                tasks.extend(
                    dict(
                        spec, method="route_a_v2", seed=s, baseline=reference.get((problem, s), {})
                    )
                    for s in range(42, 47)
                )
            continue
        files = sorted(results.rglob(f"{tier}*results.jsonl"))
        if not files:
            raise FileNotFoundError(f"No {tier} result shards in {results}")
        seen = {}
        for file in files:
            with file.open(encoding="utf8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row.get("study", tier) != tier:
                        continue
                    spec = sources[row["problem"]]
                    key = row["key"]
                    item = dict(
                        spec,
                        method=row["method"],
                        key=key,
                        seed=row["seed"],
                        expr=row.get("expr"),
                        source_error=row.get("error"),
                        noise=row.get("noise"),
                    )
                    if key in seen and not seen[key]["source_error"]:
                        if not row.get("error") and seen[key] != item:
                            raise ValueError(f"Conflicting source records for {key}")
                        continue
                    seen[key] = item
        tasks.extend(seen.values())
    return tasks


def run_legacy(t, cfg):
    if __package__:
        from .sym_eval import check_symbolic_equivalence, eval_sympy_safe, safe_sympify
    else:
        from sycert.sym_eval import check_symbolic_equivalence, eval_sympy_safe, safe_sympify

    out = {k: v for k, v in t.items() if k not in ("path", "expr_x", "expr", "baseline")}
    with np.load(t["path"], allow_pickle=False) as data:
        pred = t.get("expr")
        if t["tier"] == "tier3a":
            if __package__:
                from .evo_minlp_ext import run_evo_minlp_v2
            else:
                from sycert.evo_minlp_ext import run_evo_minlp_v2

            r = run_evo_minlp_v2(
                X_tr=data["X_tr"],
                y_tr=data["y_tr"],
                X_val=data["X_val"],
                y_val=data["y_val"],
                operators=("+", "-", "*", "/", "sin", "cos"),
                seed=t["seed"],
                total_time_budget=cfg["seconds"],
            )
            pred = r["best_expr_str"]
            val = eval_sympy_safe(
                safe_sympify(pred, t["num_vars"]), t["num_vars"], data["X_test_id"]
            )
            out.update(
                elapsed=r["elapsed"],
                expr=pred,
                degenerate=bool(
                    not np.isfinite(val).all()
                    or (np.ptp(val) == 0 and np.ptp(data["y_test_id"]) > 0)
                ),
            )
            out["baseline_exact"] = {
                m: check_symbolic_equivalence(expr, t["expr_x"], t["num_vars"], timeout_sec=2)[
                    "exact_identity"
                ]
                for m, expr in t["baseline"].items()
                if expr and len(expr) < 300
            }
        if t.get("source_error") or not pred or (t["tier"] != "tier3a" and len(pred) == 300):
            return dict(
                out,
                status="source_unscorable",
                exact_identity=None,
                struct_tol_1e2=None,
                ood_lt_1e4_pure=None,
            )
        if safe_sympify(pred, t["num_vars"], evaluate=False) is None:
            return dict(
                out,
                status="unparseable",
                exact_identity=None,
                struct_tol_1e2=None,
                ood_lt_1e4_pure=None,
            )
        score = check_symbolic_equivalence(
            pred, t["expr_x"], t["num_vars"], X_ood=data["X_test_ood"], timeout_sec=2
        )
        return dict(
            out,
            status="scored",
            **{
                k: score[k]
                for k in ("exact_identity", "struct_tol_1e2", "ood_lt_1e4_pure", "sympy_status")
            },
        )


def bootstrap(rows, seed=42):
    stats = (
        "par2",
        "normalized_dual_gap_integral",
        "certified_excluded_depths",
        "effective_cuts",
        "rejection_rate",
    )
    by_arm = {m: {r["family"]: r for r in rows if r["method"] == m} for m in ARMS}
    families = sorted(set.intersection(*(set(table) for table in by_arm.values())))
    if not families:
        return {"paired_families": 0}
    draws = np.random.default_rng(seed).integers(0, len(families), (2000, len(families)))
    out = {"paired_families": len(families), "replicates": len(draws)}
    for m, table in by_arm.items():
        out[m] = {}
        for stat in stats:
            if not all(stat in table[f] and stat in by_arm[ARMS[0]][f] for f in families):
                continue
            values = np.array([table[f][stat] for f in families])
            delta = values - np.array([by_arm[ARMS[0]][f][stat] for f in families])
            out[m][stat] = dict(
                mean=float(values.mean()),
                ci95=np.quantile(values[draws].mean(1), [0.025, 0.975]).tolist(),
                paired_delta_ci95=np.quantile(delta[draws].mean(1), [0.025, 0.975]).tolist(),
            )
    return out


def study_table(rows, suite):
    """Keep missing incumbents, open bounds and unscorable rows in denominators."""
    groups = {}
    for r in rows:
        key = (
            r["method"],
            r.get("n"),
            r.get("noise"),
            r.get("loss"),
            r.get("tier"),
            "public" if r["family"].startswith("T") else "blind" if "n" in r else "legacy",
        )
        groups.setdefault(key, []).append(r)
    table = []
    for key, group in sorted(groups.items(), key=lambda item: repr(item[0])):
        row = dict(zip(("method", "n", "noise", "loss", "tier", "cohort"), key))
        row["runs"] = len(group)
        metrics = {
            "study0t_audit": (
                "root_dual_bound",
                "dual_bound",
                "bnb_nodes",
                "n_lp_iters",
                "elapsed",
                "exact_feasible",
            ),
            "certified_depth": (
                "minimum_depth",
                "certified_excluded_depths",
                "best_primal_upper",
                "gap",
                "elapsed",
            ),
            "multiloss_robust": ("clean_target_mse", "tail_abs_p95", "structure_recovered", "gap"),
            "llm_policy": (
                "par2",
                "normalized_dual_gap_integral",
                "certified_excluded_depths",
                "best_primal_upper",
                "effective_cuts",
                "scip_branches",
                "rejection_rate",
                "inference_seconds",
            ),
            "rescore_legacy": ("exact_identity", "struct_tol_1e2", "ood_lt_1e4_pure", "degenerate"),
        }[suite]
        for metric in metrics:
            vals = [r[metric] for r in group if r.get(metric) is not None]
            row[metric] = dict(observed=len(vals), mean=float(np.mean(vals)) if vals else None)
        row["status_counts"] = {
            s: sum(r["status"] == s for r in group) for s in sorted({r["status"] for r in group})
        }
        row["valid_replays"] = sum(bool(r.get("replay", {}).get("valid")) for r in group)
        table.append(row)
    return table


def worker(t, cfg, directory):
    row = run_legacy(t, cfg) if t["suite"] == "rescore_legacy" else run_search(t, cfg, directory)
    atomic(directory / "rows" / (bench.digest(t) + ".json"), row)
    return row


def file_worker(task, cfg, directory):
    # Restricted Windows desktops can deny multiprocessing's named pipes.
    # Dispatch separate Python processes using ordinary files in that case.
    with tempfile.TemporaryDirectory() as temp:
        job = Path(temp) / "job.json"
        atomic(job, [task, cfg, str(directory)])
        subprocess.run([sys.executable, "-m", "sycert.experiments", "--worker-file", str(job)], check=True)
    return read(directory / "rows" / (bench.digest(task) + ".json"))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", required=True, choices=SUITES)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument(
        "--seconds",
        type=float,
        help="Per solve including inference; checked between proof primitives",
    )
    p.add_argument("--output", type=Path, default=ROOT / "results" / "runs")
    p.add_argument("--prepared", type=Path, default=ROOT / "data" / "prepared")
    p.add_argument("--bank", type=Path, help="Load and verify portable frozen training NPZs")
    p.add_argument("--legacy-results", type=Path, default=ROOT / "results")
    p.add_argument("--expected-legacy", type=int, default=3766)
    p.add_argument("--model", type=Path, help="Local Qwen2.5-Coder-7B-Instruct-Q4_K_M GGUF")
    p.add_argument("--backend", choices=("llama", "mock"), default="llama")
    p.add_argument("--python-only", action="store_true", help="Explicit pure-Python diagnostic run")
    p.add_argument("--max-depth", type=int, default=5)
    p.add_argument("--max-nodes", type=int, default=13)
    p.add_argument("--n", type=int, choices=bench.SIZES, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threshold", type=float, default=1e-8)
    p.add_argument("--variance-floor", type=float, default=1e-12)
    p.add_argument("--steps", type=int)
    p.add_argument("--limit", type=int, help="Explicit prefix for diagnostics")
    p.add_argument(
        "--include-sga",
        action="store_true",
        help="Include LLMPrimalSGAOnly (SymbolicSGA comparator) and LLMPrimalDualCert in llm_policy",
    )
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    suite = args.suite
    if args.workers < 1 or args.seconds is not None and args.seconds <= 0:
        raise ValueError("Require positive workers and seconds")
    if (
        suite == "llm_policy"
        and args.backend == "llama"
        and (not args.model or not args.model.is_file())
    ):
        raise ValueError("--model must point to the local GGUF")
    if suite in ("study0t_audit", "certified_depth") or (
        not args.python_only and suite != "rescore_legacy"
    ):
        if policy.SCIP_RESULT is None or args.python_only:
            raise RuntimeError(f"{suite} requires PySCIPOpt for the selected arms")
    tasks = (
        legacy_tasks(args.prepared, args.legacy_results)
        if suite == "rescore_legacy"
        else describe_tasks(suite, args.n, args.seed, include_sga=args.include_sga)
    )
    expected = len(tasks)
    if args.limit is not None:
        tasks = tasks[: args.limit]
    cfg = dict(
        seconds=args.seconds or SUITES[suite],
        backend=args.backend,
        model=str(args.model) if args.model else None,
        scip=not args.python_only,
        max_depth=args.max_depth,
        max_nodes=args.max_nodes,
        steps=args.steps,
        threshold=args.threshold,
        variance_floor=args.variance_floor,
        sweep=0 if suite == "llm_policy" else 32,
    )
    code = {
        p.name: file_hash(p)
        for p in Path(__file__).parent.glob("*.py")
        if not p.name.startswith("test_")
    }
    design = dict(
        config=cfg,
        suite=suite,
        seed=args.seed,
        code_sha256=code,
        task_sha256=bench.digest(tasks),
        generator=bench.VERSION,
        model_sha256=file_hash(args.model) if args.model else None,
    )
    if args.bank:
        cfg["bank"] = str(args.bank.resolve())
        design["bank_manifest_sha256"] = file_hash(args.bank / "manifest.json")
    from importlib.metadata import version, PackageNotFoundError

    design["versions"] = {}
    for pkg in (
        "numpy",
        "scipy",
        "mpmath",
        "scikit-learn",
        "lightgbm",
        "pyscipopt",
        "llama-cpp-python",
    ):
        try:
            design["versions"][pkg] = version(pkg)
        except PackageNotFoundError:
            design["versions"][pkg] = None
    if suite == "rescore_legacy":
        design["data_sha256"] = {p: file_hash(p) for p in sorted({t["path"] for t in tasks})}
    directory = args.output / suite / bench.digest(design)[:16]
    atomic(directory / "design.json", design)
    if suite == "llm_policy":
        import joblib

        model = directory / "gbdt.joblib"
        labels = directory / "dev-counterfactuals.json.gz"
        if not labels.exists():
            atomic(
                labels, policy.collect_dev_counterfactuals(n=args.n, seed=args.seed, bank=args.bank)
            )
        if not model.exists():
            part = model.with_suffix(".tmp")
            joblib.dump(policy.GBDTProofPolicy().fit(read(labels)).model, part)
            part.replace(model)
    rows, todo = [], []
    for t in tasks:
        path = directory / "rows" / (bench.digest(t) + ".json")
        if path.exists():
            row = read(path)
            if "certificate" not in row or (
                (directory / row["certificate"]).exists()
                and file_hash(directory / row["certificate"]) == row["certificate_sha256"]
            ):
                rows.append(row)
                continue
        todo.append(t)
    print(f"{suite}: {len(rows)} resumed, {len(todo)} scheduled -> {directory}", flush=True)
    errors = []
    with ExitStack() as stack:
        separate_gpu = suite == "llm_policy" and args.backend == "llama" and args.workers > 1
        dispatch = worker
        try:
            cpu = stack.enter_context(
                ProcessPoolExecutor(max_workers=args.workers - int(separate_gpu))
            )
            gpu = stack.enter_context(ProcessPoolExecutor(max_workers=1)) if separate_gpu else cpu
        except PermissionError:
            if os.name != "nt":
                raise
            dispatch = file_worker
            cpu = stack.enter_context(
                ThreadPoolExecutor(max_workers=args.workers - int(separate_gpu))
            )
            gpu = stack.enter_context(ThreadPoolExecutor(max_workers=1)) if separate_gpu else cpu
        futures = {
            (gpu if t["method"].startswith("LLM") else cpu).submit(dispatch, t, cfg, directory): t
            for t in todo
        }
        for fut in as_completed(futures):
            try:
                rows.append(fut.result())
            except Exception as exc:
                errors.append(dict(task=futures[fut], error=repr(exc)))
                print(errors[-1], flush=True)
    summary = dict(
        expected=expected,
        scheduled=len(tasks),
        completed=len(rows),
        errors=errors,
        certificates=sum("certificate" in r for r in rows),
        replay_valid=sum(r.get("replay", {}).get("valid", False) for r in rows),
    )
    atomic(directory / "table.json", study_table(rows, suite))
    if suite == "llm_policy":
        summary["family_bootstrap"] = bootstrap(rows, args.seed)
    if suite == "rescore_legacy":
        legacy = [r for r in rows if r["tier"] != "tier3a"]
        ode = [r for r in rows if r["tier"] == "tier3a"]
        summary.update(
            legacy_records=len(legacy),
            expected_legacy=args.expected_legacy,
            unscorable=sum(r["status"] != "scored" for r in legacy),
            strogatz_records=len(ode),
            strogatz_degenerate=sum(r.get("degenerate", False) for r in ode),
            strogatz_exact=sum(bool(r.get("exact_identity")) for r in ode),
        )
        for method in ("routeA_canon_vp", "evo_minlp_df_v2"):
            paired = [
                r for r in ode if method in r.get("baseline_exact", {}) and r["status"] == "scored"
            ]
            summary[method] = dict(
                paired=len(paired),
                baseline_exact=sum(r["baseline_exact"][method] for r in paired),
                repaired_exact=sum(r["exact_identity"] for r in paired),
            )
    atomic(directory / "summary.json", summary)
    print(
        json.dumps({k: v for k, v in summary.items() if k not in ("family_bootstrap", "errors")}),
        flush=True,
    )
    if errors or (
        suite == "rescore_legacy"
        and args.limit is None
        and (len(legacy) != args.expected_legacy or len(ode) != 70)
    ):
        raise SystemExit("Incomplete study; inspect summary.json and available source records")
    return directory


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker-file"]:
        task, cfg, directory = read(sys.argv[2])
        worker(task, cfg, Path(directory))
    else:
        main()
