"""
sym_eval.py — Strict JoC/SRBench-grade symbolic canonicalization, SymPy equivalence,
complexity, OOD metrics, and 2D Pareto hypervolume evaluation.
"""
import math
import re
import signal
import numpy as np
import sympy as sp


class _Timeout(Exception):
    pass


def _timeout_handler(signum, frame):
    raise _Timeout()


def safe_sympify(expr_str, num_vars, *, evaluate=True):
    """Parse expression string into SymPy expression with x0..x_{d-1}."""
    if not expr_str or not isinstance(expr_str, str):
        return None
    s = expr_str.strip().replace("^", "**")
    local_d = {f"x{i}": sp.Symbol(f"x{i}", real=True) for i in range(num_vars)}
    local_d.update({
        "pi": sp.pi, "E": sp.E, "e": sp.E,
        "sqrt": sp.sqrt, "exp": sp.exp, "log": sp.log,
        "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
        "asin": sp.asin, "acos": sp.acos, "atan": sp.atan,
        "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
        "abs": sp.Abs, "Abs": sp.Abs,
        "square": lambda u: u**2,
        "cube": lambda u: u**3,
        "inv": lambda u: 1 / u,
        "neg": lambda u: -u,
    })
    try:
        return sp.sympify(s, locals=local_d, evaluate=evaluate)
    except Exception:
        return None


def expr_complexity(expr):
    """Count total AST nodes (standard SRBench/PySR complexity proxy)."""
    if expr is None:
        return 999
    if expr.is_Atom:
        return 1
    return 1 + sum(expr_complexity(a) for a in expr.args)


def canonicalize_expr(expr, positive_vars=None):
    """
    Algebraic canonicalization implementing Kim et al. (2023) Table 1 + SymPy simplification:
    - Constant folding
    - Inverse unary cancellation (exp(log(x))->x, sqrt(x^2)->x if x>0)
    - Associativity & commutativity canonical normal form
    """
    if expr is None:
        return None
    try:
        # Snap near-integer constants cleanly without touching tiny physical constants (e.g., h=6.626e-34)
        def _clean_floats(e):
            if e.is_Float:
                val = float(e)
                if val == 0.0:
                    return sp.Integer(0)
                if abs(val) >= 0.5 and abs(val - round(val)) < 1e-7 and abs(val) < 1e6:
                    return sp.Integer(int(round(val)))
                return e
            if e.is_Atom:
                return e
            return e.func(*[_clean_floats(a) for a in e.args])

        e = _clean_floats(expr)
        if positive_vars:
            pos_subs = {sp.Symbol(f"x{i}", real=True): sp.Symbol(f"x{i}", positive=True) for i in positive_vars}
            back_subs = {v: k for k, v in pos_subs.items()}
            e = sp.powsimp(e.xreplace(pos_subs), force=False)
            e = sp.cancel(e)
            e = e.xreplace(back_subs)
        else:
            e = sp.cancel(e)
        return e
    except Exception:
        return expr


def eval_sympy_safe(expr, num_vars, X):
    """Safely evaluate a SymPy expression on numpy array X (shape N x d)."""
    if expr is None:
        return np.full(X.shape[0], np.nan)
    x_syms = [sp.Symbol(f"x{i}", real=True) for i in range(num_vars)]
    try:
        expr = sp.sympify(expr)
        if num_vars == 1 and len(expr.free_symbols) == 1:
            symbol = next(iter(expr.free_symbols))
            if symbol.name == "x":
                x_syms = [symbol]
        fn = sp.lambdify(x_syms, expr, modules=["numpy"])
        with np.errstate(all="ignore"):
            y = fn(*[X[:, i] for i in range(num_vars)])
        y = np.asarray(y)
        if np.iscomplexobj(y):
            if np.any(y.imag != 0):
                return np.full(X.shape[0], np.nan)
            y = y.real
        y = np.asarray(y, dtype=float)
        if y.ndim == 0:
            y = np.full(X.shape[0], float(y), dtype=float)
        if y.shape[0] != X.shape[0]:
            y = np.broadcast_to(y, (X.shape[0],)).astype(float)
        return y
    except Exception:
        return np.full(X.shape[0], np.nan)


def compute_regression_metrics(y_true, y_pred):
    """Compute RMSE, relative RMSE (NRMSE), R2, and max relative error safely."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if not np.all(np.isfinite(y_pred)) or np.any(np.abs(y_pred) > 1e150):
        return {"rmse": float("inf"), "nrmse": float("inf"), "r2": -float("inf"), "max_rel_err": float("inf")}
    diff = y_pred - y_true
    mse = float(np.mean(diff ** 2))
    rmse = math.sqrt(mse)
    y_std = float(np.std(y_true))
    var = float(np.var(y_true))
    nrmse = rmse / (y_std + 1e-300)
    r2 = 1.0 - mse / (var + 1e-300) if var > 1e-300 else (1.0 if mse < 1e-24 else -float("inf"))
    denom = np.maximum(np.abs(y_true), 1e-12 * (np.median(np.abs(y_true)) + 1e-30))
    max_rel = float(np.max(np.abs(diff) / denom))
    return {"rmse": rmse, "nrmse": nrmse, "r2": r2, "max_rel_err": max_rel}


def _domain_guards(expr):
    """Necessary real-domain conditions before algebraic cancellation."""
    guards = set()
    for node in sp.preorder_traversal(expr):
        if node.func == sp.log:
            guards.add(node.args[0] > 0)
        elif node.is_Pow:
            base, power = node.args
            if power.is_negative:
                guards.add(sp.Ne(base, 0))
            if power.is_integer is not True:
                if power.is_number and power.is_real:
                    guards.add(base >= 0 if power.is_positive else base > 0)
                else:
                    guards.add(node)  # Symbolic exponents have conditional real domains.
        elif node.func in (sp.asin, sp.acos):
            guards.add(sp.Abs(node.args[0]) <= 1)
        elif node.func == sp.tan:
            guards.add(sp.Ne(sp.cos(node.args[0]), 0))
        elif node.is_Function and node.func not in (sp.Abs, sp.sin, sp.cos, sp.exp,
                                                     sp.atan, sp.sinh, sp.cosh, sp.tanh):
            guards.add(node)  # Unknown functions require the same subexpression.
    return guards - {sp.true}


def _same_structure(a, b):
    """Match commutative children bijectively, including implicit unit coefficients."""
    from functools import lru_cache

    @lru_cache(None)
    def match(x, y):
        if x == y:
            return True
        if x.is_Number and y.is_Number:
            return bool(abs(x - y) <= abs(y) / 100)
        if x.is_Mul or y.is_Mul:
            cx, tx = x.as_coeff_Mul()
            cy, ty = y.as_coeff_Mul()
            if cx != 1 or cy != 1:
                return match(cx, cy) and match(tx, ty)
        if x.func != y.func or not x.args or len(x.args) != len(y.args):
            return False
        if x.is_Add or x.is_Mul:
            # Maximum bipartite matching avoids dependence on SymPy sort order.
            owners = {}
            def assign(i, seen):
                for j, arg in enumerate(y.args):
                    if j in seen or not match(x.args[i], arg):
                        continue
                    seen.add(j)
                    if j not in owners or assign(owners[j], seen):
                        owners[j] = i
                        return True
                return False
            return all(assign(i, set()) for i in range(len(x.args)))
        return all(match(i, j) for i, j in zip(x.args, y.args))
    return match(a, b)


def check_symbolic_equivalence(pred_expr, true_expr, num_vars, X_id=None, X_ood=None,
                               timeout_sec=5, *, positive_vars=()):
    """Prove identity on the reference expression's real domain.

    Only explicit assumptions restrict this domain. OOD is measured on every
    supplied row, independently of symbolic recovery and ID performance.
    """
    from threading import current_thread, main_thread

    raw = math.inf
    exact = structural = False
    status = "none"
    if isinstance(pred_expr, str):
        pred_expr = safe_sympify(pred_expr, num_vars, evaluate=False)
    if isinstance(true_expr, str):
        true_expr = safe_sympify(true_expr, num_vars, evaluate=False)
    if pred_expr is not None and true_expr is not None:
        if X_ood is not None and len(X_ood):
            X = np.asarray(X_ood)
            truth = eval_sympy_safe(true_expr, num_vars, X)
            prediction = eval_sympy_safe(pred_expr, num_vars, X)
            if np.isfinite(truth).all() and np.isfinite(prediction).all():
                raw = compute_regression_metrics(truth, prediction)["nrmse"]

        alarm = hasattr(signal, "SIGALRM") and current_thread() is main_thread() and timeout_sec > 0
        if alarm:
            old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
            signal.alarm(int(math.ceil(timeout_sec)))
        try:
            p, t = map(sp.sympify, (pred_expr, true_expr))
            substitutions = {sp.Symbol(f"x{i}", real=True): sp.Symbol(f"x{i}", positive=True)
                             for i in positive_vars}
            # Exact binary values prevent floating cancellation during simplify.
            def prepare(e):
                return e.xreplace({v: sp.Rational(v) for v in e.atoms(sp.Float)}).xreplace(substitutions)
            pg, tg = (_domain_guards(e.xreplace(substitutions)) for e in (p, t))
            p, t = prepare(p), prepare(t)
            domain_ok = sp.false not in tg and pg <= tg and not any(
                e.has(sp.nan, sp.zoo, sp.oo, -sp.oo, sp.I) for e in (p, t))
            structural = bool(_same_structure(p, t))
            exact = bool(domain_ok and (p == t or sp.simplify(p - t) == 0))
            status = "diff_zero" if exact else "not_proved"
        except _Timeout:
            status = "sympy_timeout"
        except (ValueError, TypeError, ArithmeticError, NotImplementedError) as exc:
            status = f"sympy_err_{type(exc).__name__}"
        finally:
            if alarm:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old_handler)

    ood = bool(raw < 1e-4)
    return {"exact_identity": exact, "struct_tol_1e2": structural,
            "ood_nrmse_raw": raw, "ood_lt_1e4_pure": ood,
            "exact_sympy": exact, "exact_ood_1e4": ood, "sympy_status": status}


def compute_pareto_hypervolume(points, max_complexity=30, max_nmse=1.0):
    """
    Compute 2D dominated hypervolume of Pareto frontier in (complexity, NMSE) space,
    relative to reference point (max_complexity, max_nmse), normalized to [0, 1].
    Higher is better (closer to complexity=0, NMSE=0).
    """
    valid = []
    for comp, nmse in points:
        if np.isfinite(comp) and np.isfinite(nmse) and comp <= max_complexity and nmse <= max_nmse:
            valid.append((float(comp), max(0.0, float(nmse))))
    if not valid:
        return 0.0
    # Sort by complexity ascending, keep non-dominated (strictly decreasing nmse)
    valid.sort(key=lambda t: (t[0], t[1]))
    front = []
    best_y = max_nmse
    for c, m in valid:
        if m < best_y:
            front.append((c, m))
            best_y = m
    if not front:
        return 0.0
    area = 0.0
    for i, (c, m) in enumerate(front):
        next_c = front[i + 1][0] if i + 1 < len(front) else float(max_complexity)
        area += (next_c - c) * (float(max_nmse) - m)
    return float(area / (float(max_complexity) * float(max_nmse)))
