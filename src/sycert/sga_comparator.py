"""SymbolicSGA-style Primal-Only LLM comparator (same Qwen2.5-7B, same 15s budget).

Contrasts pure LLM formula-proposal + quantitative residual feedback
(cf. SymbolicLM / SymbolicSGA, Yao et al. arXiv:2609.33594) against our
verifiable exact decomposition + LLM-controlled branch-and-certify engine
on the identical frozen anonymous Blind Test families (zero leakage).
"""

import argparse
import ast as py_ast
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.optimize import least_squares

if __package__:
    from . import blind_benchmark as bench, typed_grammar as tg
else:
    import blind_benchmark as bench
    import typed_grammar as tg

ALLOWED_FUNCS = {
    "sin": np.sin,
    "cos": np.cos,
    "exp": np.exp,
    "log": np.log,
    "sqrt": np.sqrt,
    "sq": np.square,
}
SYMPY_LOCALS = {
    "x0": sp.Symbol("x0"),
    "x1": sp.Symbol("x1"),
    "x2": sp.Symbol("x2"),
    "c0": sp.Symbol("c0"),
    "c1": sp.Symbol("c1"),
    "c2": sp.Symbol("c2"),
    "sin": sp.sin,
    "cos": sp.cos,
    "exp": sp.exp,
    "log": sp.log,
    "sqrt": sp.sqrt,
    "sq": lambda a: a**2,
}
_SAFE_BINOPS = (py_ast.Add, py_ast.Sub, py_ast.Mult, py_ast.Div, py_ast.Pow)
_SAFE_UNARYOPS = (py_ast.UAdd, py_ast.USub)


def safe_parse_expression(expr_str, n_vars=None):
    """Validate expression syntax via Python AST whitelist before invoking SymPy."""
    if not isinstance(expr_str, str):
        return None
    cleaned = expr_str.strip().replace("^", "**")
    if not cleaned or len(cleaned) > 160:
        return None
    if re.search(r"[^0-9a-zA-Z_+\-*/(). ,]", cleaned):
        return None
    try:
        tree = py_ast.parse(cleaned, mode="eval")
    except SyntaxError:
        return None

    allowed_vars = {f"x{i}" for i in range(n_vars if n_vars is not None else 3)}
    allowed_names = allowed_vars | {"c0", "c1", "c2"}

    def _valid(node):
        if isinstance(node, py_ast.Expression):
            return _valid(node.body)
        if isinstance(node, py_ast.Constant):
            return isinstance(node.value, (int, float)) and not isinstance(node.value, bool)
        if isinstance(node, py_ast.Name):
            return node.id in allowed_names
        if isinstance(node, py_ast.UnaryOp):
            return isinstance(node.op, _SAFE_UNARYOPS) and _valid(node.operand)
        if isinstance(node, py_ast.BinOp):
            return isinstance(node.op, _SAFE_BINOPS) and _valid(node.left) and _valid(node.right)
        if isinstance(node, py_ast.Call):
            return (
                isinstance(node.func, py_ast.Name)
                and node.func.id in ALLOWED_FUNCS
                and not node.keywords
                and len(node.args) == 1
                and _valid(node.args[0])
            )
        return False

    if not _valid(tree):
        return None
    try:
        return sp.sympify(cleaned, locals=SYMPY_LOCALS, evaluate=True)
    except Exception:
        return None


def sympy_to_ast(expr, n_vars):
    """Convert a SymPy expression into blind_benchmark canonical tuple AST if legal.

    Handles SymPy's canonical rewrites: a/b -> Mul(a, Pow(b, -1)), a - b -> Add(a, Mul(-1, b)),
    and negative numeric factors so all 24/24 ground-truth blind trees round-trip cleanly.
    """
    if isinstance(expr, sp.Symbol):
        name = str(expr)
        if name.startswith("x") and name[1:].isdigit() and int(name[1:]) < n_vars:
            return (name,)
        if name.startswith("c"):
            return ("cst",)
        return None
    if expr.is_Number:
        return ("cst",)
    if isinstance(expr, sp.Add):
        pos, neg = [], []
        for a in expr.args:
            if isinstance(a, sp.Mul) and any(f == -1 for f in a.args):
                rest = [f for f in a.args if f != -1]
                sub = rest[0] if len(rest) == 1 else sp.Mul(*rest, evaluate=False)
                ast = sympy_to_ast(sub, n_vars)
                if ast is None:
                    return None
                neg.append(ast)
            elif a.is_Number and a < 0:
                neg.append(("cst",))
            else:
                ast = sympy_to_ast(a, n_vars)
                if ast is None:
                    return None
                pos.append(ast)
        if not pos and neg:
            t = ("-", ("cst",), neg[0])
            for k in neg[1:]:
                t = ("-", t, k)
            return t
        t = pos[0]
        for k in pos[1:]:
            t = ("+", t, k)
        for k in neg:
            t = ("-", t, k)
        return t
    if isinstance(expr, sp.Mul):
        num, den = [], []
        for a in expr.args:
            if isinstance(a, sp.Pow) and a.args[1] == -1:
                ast = sympy_to_ast(a.args[0], n_vars)
                if ast is None:
                    return None
                den.append(ast)
            elif isinstance(a, sp.Pow) and a.args[1] == -2:
                ast = sympy_to_ast(a.args[0], n_vars)
                if ast is None:
                    return None
                den.append(("sq", ast))
            elif isinstance(a, sp.Pow) and a.args[1] == sp.Rational(-1, 2):
                ast = sympy_to_ast(a.args[0], n_vars)
                if ast is None:
                    return None
                den.append(("sqrt", ast))
            else:
                ast = sympy_to_ast(a, n_vars)
                if ast is None:
                    return None
                num.append(ast)
        if not num:
            t = ("cst",)
        else:
            t = num[0]
            for k in num[1:]:
                t = ("*", t, k)
        for d in den:
            t = ("/", t, d)
        return t
    if isinstance(expr, sp.Pow):
        base, exp = expr.args
        b = sympy_to_ast(base, n_vars)
        if b is None:
            return None
        if exp == 2:
            return ("sq", b)
        if exp == sp.Rational(1, 2):
            return ("sqrt", b)
        if exp == sp.Rational(1, 4):
            return ("sqrt", ("sqrt", b))
        if exp == -1:
            return ("/", ("cst",), b)
        return None
    if isinstance(expr, (sp.sin, sp.cos, sp.exp, sp.log)):
        a = sympy_to_ast(expr.args[0], n_vars)
        return None if a is None else (expr.func.__name__, a)
    return None


def ast_to_sympy_expr(tree, scale=0.7):
    """Convert canonical tuple AST to SymPy expression (for exact round-trip & domain identity checks)."""
    op = tree[0]
    if len(tree) == 1:
        return sp.Float(scale) if op == "cst" else SYMPY_LOCALS[op]
    kids = [ast_to_sympy_expr(c, scale) for c in tree[1:]]
    if op == "+":
        return kids[0] + kids[1]
    if op == "-":
        return kids[0] - kids[1]
    if op == "*":
        return kids[0] * kids[1]
    if op == "/":
        return kids[0] / kids[1]
    if op == "sq":
        return kids[0] ** 2
    if op == "sqrt":
        return sp.sqrt(kids[0])
    return getattr(sp, op)(kids[0])


def domain_identity_recovered(fid, expr_str, params, n_vars):
    """Check both canonical AST match and numerical domain identity (clean grade NRMSE < 1e-6)."""
    clean = bench.dataset(fid, 100, "clean", 42, stream="grade")
    cand = eval_candidate(expr_str, clean.X, clean.y, loss="linear")
    ast_ok = False
    try:
        expr = sp.sympify(expr_str.strip().replace("^", "**"), locals=SYMPY_LOCALS)
        ast = sympy_to_ast(expr, n_vars)
        ast_ok = bool(bench.structure_recovered(fid, ast))
    except Exception:
        ast_ok = False
    dom_ok = False
    if cand is not None:
        p_use = params if len(params) == len(cand["free"]) else cand["params"]
        pred = cand["predict"](clean.X, p_use)
        if np.isfinite(pred).all():
            nrmse = float(np.sqrt(np.mean((pred - clean.y) ** 2)) / (np.std(clean.y) or 1.0))
            dom_ok = nrmse < 1e-6
    return ast_ok, dom_ok


def eval_candidate(expr_str, X, y, loss="linear"):
    """Parse candidate expression with optional free constants c0,c1,c2 and fit on (X,y)."""
    expr = safe_parse_expression(expr_str, n_vars=X.shape[1])
    if expr is None:
        return None
    cleaned = expr_str.strip().replace("^", "**")
    free = sorted(
        [str(s) for s in expr.free_symbols if str(s).startswith("c") and str(s)[1:].isdigit()]
    )
    vars_used = [str(s) for s in expr.free_symbols if str(s).startswith("x")]
    if any(int(v[1:]) >= X.shape[1] for v in vars_used):
        return None
    if any(c not in SYMPY_LOCALS for c in free) or len(free) > 3:
        return None
    arg_syms = [SYMPY_LOCALS[f"x{i}"] for i in range(X.shape[1])] + [SYMPY_LOCALS[c] for c in free]
    try:
        fn = sp.lambdify(arg_syms, expr, modules=[ALLOWED_FUNCS, "numpy"])
    except Exception:
        return None

    def predict(X_in, params):
        cols = [X_in[:, i] for i in range(X_in.shape[1])] + list(params)
        with np.errstate(all="ignore"):
            try:
                out = np.asarray(fn(*cols), dtype=float)
            except Exception:
                return np.full(len(X_in), np.nan)
            if out.ndim == 0:
                out = np.full(len(X_in), float(out))
            return out

    params = []
    if free:
        try:
            fit = least_squares(
                lambda p: np.nan_to_num(predict(X, p) - y, nan=1e6, posinf=1e6, neginf=-1e6),
                np.ones(len(free)) * 0.7,
                bounds=(-10.0, 10.0),
                loss=loss,
                f_scale=0.01 if loss == "huber" else 1.0,
                max_nfev=30,
            )
            params = [float(v) for v in fit.x]
        except Exception:
            return None
    pred = predict(X, params)
    if not np.isfinite(pred).all():
        return None
    mse = float(np.mean((pred - y) ** 2))
    return dict(expr=expr, expr_str=cleaned, free=free, params=params, mse=mse, predict=predict)


def data_summary(X, y, units, target):
    corrs = {}
    yz = (y - y.mean()) / (y.std() or 1.0)
    for i in range(X.shape[1]):
        for name, arr in [
            (f"x{i}", X[:, i]),
            (f"sq(x{i})", X[:, i] ** 2),
            (f"sin(x{i})", np.sin(X[:, i])),
            (f"log(x{i})", np.log(np.maximum(X[:, i], 1e-6))),
        ]:
            corrs[name] = round(float(np.mean(yz * (arr - arr.mean()) / (arr.std() or 1.0))), 3)
    if X.shape[1] >= 2:
        r = X[:, 0] / X[:, 1]
        corrs["x0/x1"] = round(float(np.mean(yz * (r - r.mean()) / (r.std() or 1.0))), 3)
    return dict(
        n=len(y),
        n_vars=X.shape[1],
        y_min=round(float(np.min(y)), 4),
        y_max=round(float(np.max(y)), 4),
        y_mean=round(float(np.mean(y)), 4),
        y_std=round(float(np.std(y)), 4),
        has_units=bool(target),
        correlations=corrs,
        sample_rows=[
            [round(float(v), 3) for v in X[i]] + [round(float(y[i]), 4)]
            for i in np.linspace(0, len(y) - 1, 6, dtype=int)
        ],
    )


def run_family(llm, fid, bank, n, noise, seed, budget):
    data = bench.load_frozen(bank, fid, n, noise, seed)
    clean_grade = bench.dataset(fid, n, "clean", seed, stream="grade")
    fit_loss = "huber" if noise == "outlier_5pct" else "linear"
    summary = data_summary(data.X, data.y, data.units, data.target)
    t0 = time.perf_counter()
    best = None
    history = []
    inf_calls = 0
    inf_sec = 0.0
    valid_cands = 0
    invalid_cands = 0

    while time.perf_counter() - t0 < budget - 0.8 and inf_calls < 6:
        payload = json.dumps(
            dict(
                summary=summary,
                allowed_ops=["+", "-", "*", "/", "sin", "cos", "exp", "log", "sqrt", "sq"],
                variables=[f"x{i}" for i in range(data.X.shape[1])],
                constants=["c0", "c1"],
                top_history=history[:4],
            ),
            separators=(",", ":"),
        )
        ti = time.perf_counter()
        try:
            reply = llm.create_chat_completion(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a symbolic regressor (SymbolicSGA refinement). "
                            "Given anonymous data summary and prior residual feedback, propose 4 distinct compact mathematical expressions using ONLY x0,x1,x2, c0,c1 and +,-,*,/,sin,cos,exp,log,sqrt,sq. "
                            'Return ONLY JSON {"expressions": ["expr1", "expr2", "expr3", "expr4"]}.'
                        ),
                    },
                    {"role": "user", "content": payload},
                ],
                temperature=0.2 if inf_calls > 0 else 0.0,
                max_tokens=160,
                response_format={"type": "json_object"},
            )
            raw = reply["choices"][0]["message"]["content"]
        except Exception:
            raw = "{}"
        inf_sec += time.perf_counter() - ti
        inf_calls += 1
        try:
            exprs = json.loads(raw).get("expressions", [])
            if not isinstance(exprs, list):
                exprs = []
        except Exception:
            exprs = []
        for s in exprs:
            if time.perf_counter() - t0 >= budget:
                break
            if not isinstance(s, str):
                invalid_cands += 1
                continue
            cand = eval_candidate(s, data.X, data.y, loss=fit_loss)
            if cand is None:
                invalid_cands += 1
                continue
            valid_cands += 1
            history.append(dict(expr=cand["expr_str"], mse=round(cand["mse"], 6)))
            history.sort(key=lambda h: h["mse"])
            if best is None or cand["mse"] < best["mse"]:
                best = cand
        if best is not None and best["mse"] <= 1e-8 and noise == "clean":
            break

    elapsed = time.perf_counter() - t0
    clean_mse = None
    tail_p95 = None
    recovered = False
    if best is not None:
        pred_grade = best["predict"](clean_grade.X, best["params"])
        if np.isfinite(pred_grade).all():
            err = np.abs(pred_grade - clean_grade.y)
            clean_mse = float(np.mean(err**2))
            tail_p95 = float(np.quantile(err, 0.95))
        ast = sympy_to_ast(best["expr"], data.X.shape[1])
        recovered = bool(bench.structure_recovered(fid, ast))
    return dict(
        family=fid,
        n=n,
        noise=noise,
        seed=seed,
        method="LLMPrimalSGAOnly",
        elapsed=elapsed,
        inference_seconds=inf_sec,
        inference_calls=inf_calls,
        valid_candidates=valid_cands,
        invalid_candidates=invalid_cands,
        best_primal_upper=best["mse"] if best else None,
        best_expr=best["expr_str"] if best else None,
        clean_target_mse=clean_mse,
        tail_abs_p95=tail_p95,
        structure_recovered=recovered,
        certified_excluded_depths=0,
        minimum_depth_certified=False,
        par2=2.0 * budget,
    )


def audit_admissibility(rows, max_nodes=13, max_depth=5):
    """Audit best expressions against the declared typed grammar and SI dimensional rules."""
    clean_rows = [r for r in rows if r.get("noise") == "clean"]
    dag_admissible = 0
    phys_total = 0
    phys_violated = 0
    details = []
    for r in clean_rows:
        fid = r["family"]
        data = bench.dataset(fid, r.get("n", 100), "clean", r.get("seed", 42))
        has_units = bool(data.target) or any(bool(u) for u in data.units)
        if has_units:
            phys_total += 1
        expr_str = r.get("best_expr")
        expr = safe_parse_expression(expr_str, n_vars=data.X.shape[1]) if expr_str else None
        ast = sympy_to_ast(expr, data.X.shape[1]) if expr is not None else None
        dag = tg.reachable_typed_states(data.units, data.target, bench.OPS, max_nodes, max_depth)
        ok = bool(ast is not None and dag.accepts(ast))
        if ok:
            dag_admissible += 1
        elif has_units:
            phys_violated += 1
        details.append(dict(family=fid, physical_units=has_units, best_expr=expr_str, admissible=ok))
    return dict(
        total_families=len(clean_rows),
        dag_admissible=dag_admissible,
        physical_families_total=phys_total,
        physical_families_unit_violated=phys_violated,
        details=details,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seconds", type=float, default=15.0)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    from llama_cpp import Llama

    llm = Llama(
        model_path=str(args.model),
        n_gpu_layers=-1,
        seed=42,
        n_ctx=4096,
        n_threads=4,
        verbose=False,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for noise in ("clean", "outlier_5pct"):
        for fid in bench.family_ids("blind"):
            r = run_family(llm, fid, args.bank, args.n, noise, args.seed, args.seconds)
            rows.append(r)
            print(
                f"[SGA] {noise:12s} {fid[:10]} t={r['elapsed']:4.1f}s calls={r['inference_calls']} "
                f"train_mse={r['best_primal_upper']} clean_mse={r['clean_target_mse']} rec={r['structure_recovered']}",
                flush=True,
            )
    summary = {}
    for noise in ("clean", "outlier_5pct"):
        sub = [r for r in rows if r["noise"] == noise]
        mses = [r["clean_target_mse"] for r in sub if r["clean_target_mse"] is not None]
        p95s = [r["tail_abs_p95"] for r in sub if r["tail_abs_p95"] is not None]
        train_u = [r["best_primal_upper"] for r in sub if r["best_primal_upper"] is not None]
        summary[noise] = dict(
            runs=len(sub),
            valid_incumbent=len(mses),
            mean_train_upper=float(np.mean(train_u)) if train_u else None,
            median_train_upper=float(np.median(train_u)) if train_u else None,
            mean_clean_mse=float(np.mean(mses)) if mses else None,
            median_clean_mse=float(np.median(mses)) if mses else None,
            mean_tail_p95=float(np.mean(p95s)) if p95s else None,
            structure_recovered=sum(r["structure_recovered"] for r in sub),
            certified_excluded_depths=0.0,
            minimum_depth_certified=0,
            mean_elapsed=float(np.mean([r["elapsed"] for r in sub])),
            mean_inference_seconds=float(np.mean([r["inference_seconds"] for r in sub])),
        )
    admissibility = audit_admissibility(rows)
    (args.output / "sga_rows.json").write_text(json.dumps(rows, indent=2), encoding="utf8")
    (args.output / "sga_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    (args.output / "sga_admissibility_audit.json").write_text(
        json.dumps(admissibility, indent=2), encoding="utf8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
