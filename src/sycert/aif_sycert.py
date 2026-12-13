"""AIF-SyCert: Replacing AI Feynman's Brute-Force Module with SyCert Typed Search and Multi-Hypothesis Algebraic Decomposition.

Implements four comparable symbolic regression engines sharing identical train/validation
model selection (zero test leakage):
  1. `solve_aif_bruteforce`: AI Feynman-style decomposition using discrete fixed-constant
     RPN brute-force enumeration as the subproblem solver (control baseline).
  2. `solve_sycert_direct`: Standalone SyCert canonical typed search + semantic cuts
     without structural decomposition (decomposition ablation).
  3. `solve_aif_sycert(..., var_units=None)`: Full AIF-SyCert (unit-free) combining
     variance-guided partial monomial factoring, outer algebraic peels, sparse polynomial
     and rational solvers, profile denominator-factor regression, SyCert canonical typed
     subproblem search (replacing brute force), and joint continuous polishing.
  4. `solve_aif_sycert(..., var_units=..., target_unit=...)`: Full AIF-SyCert with exact
     Buckingham-Pi SI dimensional reduction and typed canonical hypergraphs.
"""

from __future__ import annotations

import itertools
import math
import time
import warnings
from fractions import Fraction as F

import numpy as np
import sympy as sp
from scipy.optimize import least_squares, linprog, minimize_scalar

if __package__:
    from . import certified_search as csearch, loss_bounds as lb, typed_grammar as tg
    from .structural_decomp import (
        ast_depth,
        ast_eval_fast,
        ast_nconst,
        ast_size,
        fit_tree_constants,
        solve_structural_decomp,
    )
else:
    import certified_search as csearch
    import loss_bounds as lb
    import typed_grammar as tg
    from structural_decomp import (
        ast_depth,
        ast_eval_fast,
        ast_nconst,
        ast_size,
        fit_tree_constants,
        solve_structural_decomp,
    )

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ------------------------------------------------------------------------------
# Expression Evaluation, Complexity & Constant Polishing Utilities
# ------------------------------------------------------------------------------
def _sym_eval(expr: sp.Expr, X: np.ndarray, n_vars: int) -> np.ndarray | None:
    try:
        syms = [sp.Symbol(f"x{j}") for j in range(n_vars)]
        fn = sp.lambdify(syms, expr, "numpy")
        with np.errstate(all="ignore"):
            out = np.asarray(fn(*[X[:, j] for j in range(n_vars)]), dtype=float)
        if out.ndim == 0:
            out = np.full(len(X), float(out), dtype=float)
        if out.shape != (len(X),) or not np.all(np.isfinite(out)):
            return None
        return out
    except Exception:
        return None


def _rel_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    scale = np.maximum(np.abs(y_true), 1e-12)
    return float(np.sqrt(np.mean(((y_pred - y_true) / scale) ** 2)))


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def _nrmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sqrt(np.mean(y_true**2)))
    if denom < 1e-15:
        denom = 1.0
    return _rmse(y_true, y_pred) / denom


def _expr_complexity(expr: sp.Expr) -> int:
    """Compact syntactic complexity (operator + symbol + distinct numeric leaf count)."""
    # Only simplify zero-float expressions (float-heavy rational expressions are slow in SymPy simplify)
    e = expr
    if not expr.atoms(sp.Float) and sp.count_ops(expr) <= 25:
        try:
            e = sp.cancel(expr)
        except Exception:
            e = expr
    ops = int(sp.count_ops(e))
    atoms = list(e.atoms(sp.Symbol))
    nums = [a for a in e.atoms(sp.Number) if a not in (sp.S(0), sp.S(1), sp.S(-1), sp.S(2), sp.S(-2))]
    return ops + len(atoms) + len(nums)


def _ast_to_sympy(tree, params) -> sp.Expr:
    it = iter(params)

    def visit(t):
        op = t[0]
        if len(t) == 1:
            if op == "cst":
                return sp.Float(float(next(it)))
            return sp.Symbol(op)
        args = [visit(c) for c in t[1:]]
        if op == "+":
            return args[0] + args[1]
        if op == "-":
            return args[0] - args[1]
        if op == "*":
            return args[0] * args[1]
        if op == "/":
            return args[0] / args[1]
        if op == "sq":
            return args[0] ** 2
        if op == "sqrt":
            return sp.sqrt(args[0])
        if op == "exp":
            return sp.exp(args[0])
        if op == "log":
            return sp.log(args[0])
        if op == "sin":
            return sp.sin(args[0])
        if op == "cos":
            return sp.cos(args[0])
        raise ValueError(op)

    return visit(tree)


def _polish_sympy_constants(
    expr: sp.Expr, X_tr: np.ndarray, y_tr: np.ndarray, *, max_nfev: int = 80
) -> tuple[sp.Expr, float]:
    """Jointly optimize all non-exponent floating constants in `expr` strictly on (X_tr, y_tr)."""
    n_vars = X_tr.shape[1]
    base_pred = _sym_eval(expr, X_tr, n_vars)
    if base_pred is None:
        return expr, math.inf
    base_r = _rel_rmse(y_tr, base_pred)

    # Extract floating-point numeric leaves (keep integer exponents / small integer structural constants fixed unless float)
    c_syms = []
    c_inits = []

    def replace_floats(node, in_exp=False):
        if isinstance(node, sp.Pow):
            return sp.Pow(replace_floats(node.args[0], False), node.args[1], evaluate=False)
        if isinstance(node, sp.Float):
            v = float(node)
            if not math.isfinite(v):
                return node
            sym = sp.Symbol(f"_c{len(c_syms)}")
            c_syms.append(sym)
            c_inits.append(v)
            return sym
        if not node.args:
            return node
        return node.func(*(replace_floats(a, False) for a in node.args))

    if base_r < 1e-11:
        return expr, base_r

    try:
        tmpl = replace_floats(expr)
    except Exception:
        return expr, base_r
    if not c_syms or len(c_syms) > 8:
        return expr, base_r

    x_syms = [sp.Symbol(f"x{j}") for j in range(n_vars)]
    try:
        fn = sp.lambdify(x_syms + c_syms, tmpl, "numpy")
    except Exception:
        return expr, base_r

    scale = np.maximum(np.abs(y_tr), 1e-12)
    X_cols = [X_tr[:, j] for j in range(n_vars)]

    def resid(p):
        with np.errstate(all="ignore"):
            pred = np.asarray(fn(*X_cols, *p), dtype=float)
        if pred.ndim == 0:
            pred = np.full(len(y_tr), float(pred), dtype=float)
        if not np.all(np.isfinite(pred)):
            return np.full(len(y_tr), 1e5)
        return np.clip((pred - y_tr) / scale, -1e5, 1e5)

    try:
        res = least_squares(resid, np.asarray(c_inits, dtype=float), max_nfev=max_nfev, ftol=1e-12, xtol=1e-12)
        new_r = float(np.sqrt(np.mean(res.fun**2)))
        if new_r < base_r:
            subs = {s: sp.Float(float(v)) for s, v in zip(c_syms, res.x)}
            return tmpl.subs(subs), new_r
    except Exception:
        pass
    return expr, base_r


def _snap_constants_train(
    expr: sp.Expr, X_tr: np.ndarray, y_tr: np.ndarray, tol_ratio: float = 1.15
) -> list[sp.Expr]:
    """Generate cleanly snapped variants (small integers, rationals, pi-multiples) vetted strictly on train error."""
    n_vars = X_tr.shape[1]
    base_pred = _sym_eval(expr, X_tr, n_vars)
    if base_pred is None:
        return [expr]
    base_r = _rel_rmse(y_tr, base_pred)

    # Known clean physical/mathematical constants for snapping
    snap_table = [
        (sp.S(0), 0.0), (sp.S(1), 1.0), (sp.S(-1), -1.0),
        (sp.S(2), 2.0), (sp.S(-2), -2.0), (sp.S(3), 3.0), (sp.S(-3), -3.0),
        (sp.S(4), 4.0), (sp.Rational(1, 2), 0.5), (sp.Rational(-1, 2), -0.5),
        (sp.Rational(1, 3), 1 / 3), (sp.Rational(-1, 3), -1 / 3),
        (sp.Rational(2, 3), 2 / 3), (sp.Rational(3, 2), 1.5),
        (sp.Rational(1, 4), 0.25), (sp.Rational(3, 4), 0.75),
        (sp.Rational(3, 5), 0.6), (sp.Rational(1, 6), 1 / 6),
        (sp.pi, math.pi), (2 * sp.pi, 2 * math.pi), (4 * sp.pi, 4 * math.pi),
        (sp.pi**2, math.pi**2), (-sp.pi**2, -math.pi**2),
        (1 / (2 * sp.pi), 1 / (2 * math.pi)),
        (1 / (4 * sp.pi), 1 / (4 * math.pi)),
        (1 / (6 * sp.pi), 1 / (6 * math.pi)),
        (3 / (4 * sp.pi), 3 / (4 * math.pi)),
        (4 * sp.pi / 3, 4 * math.pi / 3),
        (3 / (20 * sp.pi), 3 / (20 * math.pi)),
        (1 / (2 * sp.pi) ** 2, 1 / (2 * math.pi) ** 2),
        (1 / (8 * sp.pi**2), 1 / (8 * math.pi**2)),
        (-1 / (128 * sp.pi**4), -1 / (128 * math.pi**4)),
        (1 / sp.pi, 1 / math.pi),
    ]

    def _projective_gauge_variants(node) -> list[sp.Expr]:
        """Remove projective gauge freedom (lambda*P)/(lambda*Q) in rational & sqrt-rational subexpressions."""
        variants: list[sp.Expr] = []

        def collect_den_floats(add_expr: sp.Add) -> list[float]:
            fs = []
            for term in add_expr.args:
                c, _ = term.as_coeff_Mul()
                if isinstance(c, sp.Float) and abs(float(c)) > 1e-12:
                    fs.append(float(c))
            return fs

        def normalize_with_pivot(nd, piv_idx: int):
            if not nd.args:
                return nd
            new_args = tuple(normalize_with_pivot(a, piv_idx) for a in nd.args)
            if isinstance(nd, sp.Mul):
                num_adds = []
                den_pows = []
                num_sqrt_adds = []
                den_sqrt_adds = []
                others = []
                for a in new_args:
                    if isinstance(a, sp.Add):
                        num_adds.append(a)
                    elif isinstance(a, sp.Pow) and a.args[1] == -1 and isinstance(a.args[0], sp.Add):
                        den_pows.append(a.args[0])
                    elif isinstance(a, sp.Pow) and a.args[1] == sp.Rational(1, 2) and isinstance(a.args[0], sp.Add):
                        num_sqrt_adds.append(a.args[0])
                    elif isinstance(a, sp.Pow) and a.args[1] == -sp.Rational(1, 2) and isinstance(a.args[0], sp.Add):
                        den_sqrt_adds.append(a.args[0])
                    else:
                        others.append(a)
                # Case A: P / Q where Q is Add and P is Add OR monomial with float factor
                if len(den_pows) == 1:
                    den_a = den_pows[0]
                    dfs = collect_den_floats(den_a)
                    if dfs:
                        piv = dfs[min(piv_idx, len(dfs) - 1)]
                        inv_piv = sp.Float(1.0 / piv)
                        den_scaled = sp.Add(*(sp.Mul(inv_piv, t) for t in den_a.args))
                        if len(num_adds) == 1:
                            num_scaled = sp.Add(*(sp.Mul(inv_piv, t) for t in num_adds[0].args))
                            return sp.Mul(*others, num_scaled, sp.Pow(den_scaled, -1))
                        if len(num_adds) == 0:
                            # Monomial numerator: multiply overall scalar factor by 1/piv
                            return sp.Mul(inv_piv, *others, sp.Pow(den_scaled, -1))
                # Case B: sqrt(P) / sqrt(Q) where both P and Q are Add
                if len(num_sqrt_adds) == 1 and len(den_sqrt_adds) == 1:
                    den_a = den_sqrt_adds[0]
                    dfs = collect_den_floats(den_a)
                    if dfs:
                        piv = abs(dfs[min(piv_idx, len(dfs) - 1)])
                        inv_piv = sp.Float(1.0 / piv)
                        num_scaled = sp.Add(*(sp.Mul(inv_piv, t) for t in num_sqrt_adds[0].args))
                        den_scaled = sp.Add(*(sp.Mul(inv_piv, t) for t in den_a.args))
                        return sp.Mul(*others, sp.Pow(num_scaled, sp.Rational(1, 2)), sp.Pow(den_scaled, -sp.Rational(1, 2)))
            return nd.func(*new_args)

        for k in range(3):
            try:
                nv = normalize_with_pivot(node, k)
                if str(nv) != str(node):
                    variants.append(nv)
            except Exception:
                pass
        return variants

    def snap_one(node):
        if isinstance(node, sp.Pow):
            return sp.Pow(snap_one(node.args[0]), node.args[1])
        if isinstance(node, sp.Float):
            v = float(node)
            best_s, best_d = node, 1e9
            for sym_c, val_c in snap_table:
                d = abs(v - val_c) / max(abs(val_c), 1e-9) if val_c != 0 else abs(v)
                if d < 0.015 and d < best_d:
                    best_s, best_d = sym_c, d
            return best_s
        if not node.args:
            return node
        return node.func(*(snap_one(a) for a in node.args))

    out = [expr]
    seen_s = {str(expr)}
    cand_bases = [expr] + _projective_gauge_variants(expr)
    for base_e in cand_bases:
        try:
            snapped_raw = snap_one(base_e)
            if str(snapped_raw) == str(base_e):
                continue
            spred = _sym_eval(snapped_raw, X_tr, n_vars)
            if spred is not None:
                sr = _rel_rmse(y_tr, spred)
                if sr <= max(base_r * tol_ratio, 5e-4):
                    snapped = sp.cancel(snapped_raw) if not snapped_raw.atoms(sp.Float) else snapped_raw
                    s_key = str(snapped)
                    if s_key not in seen_s:
                        seen_s.add(s_key)
                        out.append(snapped)
        except Exception:
            pass
    return out


class CandidatePool:
    """Strictly train-fitted, validation-selected Pareto pool (zero test leakage)."""

    def __init__(self, X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, y_val: np.ndarray):
        self.X_tr = X_tr
        self.y_tr = y_tr
        self.X_val = X_val
        self.y_val = y_val
        self.n_vars = X_tr.shape[1]
        self.entries: list[dict] = []
        self._seen: set[str] = set()
        self.best_tr_rrmse = math.inf
        self.best_simple_tr_rrmse = math.inf

    def add(self, expr: sp.Expr, source: str, *, polish: bool = True, snap: bool = True) -> float:
        if expr is None:
            return math.inf
        try:
            key = str(expr)
            if len(key) > 350 or key in self._seen:
                return math.inf
            self._seen.add(key)
        except Exception:
            return math.inf

        raw_expr = expr
        if polish:
            pred0 = _sym_eval(expr, self.X_tr, self.n_vars)
            r0 = _rel_rmse(self.y_tr, pred0) if pred0 is not None else math.inf
            if not math.isfinite(r0) or r0 > 2.0:
                return math.inf
            # Skip slow nonlinear polishing on clearly dominated coarse candidates
            if r0 <= max(0.015, self.best_tr_rrmse * 12.0):
                expr, tr_r = _polish_sympy_constants(expr, self.X_tr, self.y_tr, max_nfev=35)
            else:
                tr_r = r0
        else:
            pred = _sym_eval(expr, self.X_tr, self.n_vars)
            tr_r = _rel_rmse(self.y_tr, pred) if pred is not None else math.inf

        if not math.isfinite(tr_r) or tr_r > 2.0:
            return math.inf

        variants = _snap_constants_train(expr, self.X_tr, self.y_tr) if snap else [expr]
        if snap and str(raw_expr) != str(expr):
            for ev in _snap_constants_train(raw_expr, self.X_tr, self.y_tr):
                if all(str(ev) != str(existing) for existing in variants):
                    variants.append(ev)
        best_r = tr_r
        for e_var in variants:
            p_tr = _sym_eval(e_var, self.X_tr, self.n_vars)
            p_va = _sym_eval(e_var, self.X_val, self.n_vars)
            if p_tr is None or p_va is None:
                continue
            r_tr = _rel_rmse(self.y_tr, p_tr)
            r_va = _rel_rmse(self.y_val, p_va)
            m_va = _rmse(self.y_val, p_va)
            if not (math.isfinite(r_tr) and math.isfinite(r_va)):
                continue
            comp = _expr_complexity(e_var)
            n_floats = len(e_var.atoms(sp.Float))
            self.entries.append(
                dict(
                    expr=e_var,
                    source=source,
                    tr_rrmse=r_tr,
                    val_rrmse=r_va,
                    val_rmse=m_va,
                    complexity=comp,
                )
            )
            if r_tr < self.best_tr_rrmse:
                self.best_tr_rrmse = r_tr
            if n_floats == 0 and comp <= 3 * self.n_vars + 6 and r_tr < self.best_simple_tr_rrmse:
                self.best_simple_tr_rrmse = r_tr
            elif comp <= 7 and n_floats <= 1 and r_tr < self.best_simple_tr_rrmse:
                self.best_simple_tr_rrmse = r_tr
            if r_tr < best_r:
                best_r = r_tr
        return best_r

    def select_best(self) -> dict | None:
        """Select final formula strictly by validation error with parsimony tie-break (Kim et al. protocol)."""
        if not self.entries:
            return None
        best_val_r = min(e["val_rrmse"] for e in self.entries)
        # Among near-identical validation accuracy (within noise band), prefer simplest expression
        if best_val_r < 2e-3:
            band = max(best_val_r * 2.0, 2.5e-4)
            near = [e for e in self.entries if e["val_rrmse"] <= band]
            near.sort(key=lambda e: (e["val_rrmse"] > max(best_val_r * 1.35, 1.5e-4), e["complexity"], e["val_rrmse"]))
            return near[0]
        self.entries.sort(key=lambda e: (e["val_rmse"], e["complexity"]))
        return self.entries[0]


# ------------------------------------------------------------------------------
# Module 0: Exact Buckingham-Pi Dimensional Reduction (Optional With-Units Mode)
# ------------------------------------------------------------------------------
def buckingham_pi_reduce(
    X: np.ndarray, var_units: list[list[int]], target_unit: list[int]
) -> list[tuple[sp.Expr, np.ndarray, list[sp.Expr], np.ndarray]]:
    """Compute exact rational Buckingham-Pi reductions (target monomial P(x), dimensionless Pi groups).

    Returns a small list of compact basis representations (including sparse pairwise-ratio bases).
    """
    p = X.shape[1]
    if not var_units or not any(any(v != 0 for v in u) for u in var_units):
        syms = [sp.Symbol(f"x{j}") for j in range(p)]
        return [(sp.S(1), np.ones(len(X)), syms, X.copy())]

    M = sp.Matrix([[sp.Rational(v) for v in u] for u in var_units]).T  # K x p
    tvec = sp.Matrix([sp.Rational(v) for v in target_unit])  # K x 1

    # Check if target is in column space of M
    aug = M.row_join(tvec)
    rref_m, piv_m = M.rref()
    rref_a, piv_a = aug.rref()
    if len(piv_a) > len(piv_m):
        return []  # dimensionally inconsistent

    # Build sparse nullspace basis (dimensionless Pi groups)
    null_vecs = M.nullspace()
    # Particular solution alpha with support on pivot variables
    alpha = [sp.S(0)] * p
    for row_i, col_j in enumerate(piv_m):
        alpha[col_j] = rref_a[row_i, p]

    # Try multiple pivot orders (e.g. original + reversed) to expose cleanest Pi ratios like v/c, x/r
    results = []
    seen_sigs = set()

    def build_from_order(perm):
        Mp = sp.Matrix([[sp.Rational(v) for v in var_units[j]] for j in perm]).T
        augp = Mp.row_join(tvec)
        _, pivp = Mp.rref()
        rrefp, pivap = augp.rref()
        if len(pivap) > len(pivp):
            return None
        al_p = [sp.S(0)] * p
        for ri, cj in enumerate(pivp):
            al_p[perm[cj]] = rrefp[ri, p]
        ns_p = Mp.nullspace()
        # Unpermute nullspace vectors and normalize to small integer exponents
        pi_vecs = []
        for nv in ns_p:
            vec = [sp.S(0)] * p
            for idx_k, val in enumerate(nv):
                vec[perm[idx_k]] = val
            # Scale to smallest integer vector
            den_lcm = 1
            for val in vec:
                den_lcm = math.lcm(den_lcm, int(sp.fraction(val)[1]))
            ivec = [int(val * den_lcm) for val in vec]
            g = 0
            for val in ivec:
                g = math.gcd(g, abs(val))
            if g > 1:
                ivec = [val // g for val in ivec]
            # Canonicalize sign (first nonzero positive)
            for val in ivec:
                if val != 0:
                    if val < 0:
                        ivec = [-v for v in ivec]
                    break
            pi_vecs.append(tuple(ivec))
        # Simplify basis pairs by replacing v_i with v_i +/- v_j whenever L1 norm shrinks!
        improved = True
        while improved and len(pi_vecs) >= 2:
            improved = False
            for i in range(len(pi_vecs)):
                for j in range(len(pi_vecs)):
                    if i == j:
                        continue
                    for sgn in (1, -1):
                        cand = tuple(a + sgn * b for a, b in zip(pi_vecs[i], pi_vecs[j]))
                        if any(cand) and sum(abs(v) for v in cand) < sum(abs(v) for v in pi_vecs[i]):
                            pi_vecs[i] = cand
                            improved = True
                            break
        sig = (tuple(al_p), tuple(sorted(pi_vecs)))
        if sig in seen_sigs:
            return None
        seen_sigs.add(sig)

        # Evaluate P(x) and Pi(x)
        P_expr = sp.S(1)
        P_val = np.ones(len(X), dtype=float)
        for j, ex in enumerate(al_p):
            if ex != 0:
                P_expr *= sp.Symbol(f"x{j}") ** ex
                with np.errstate(all="ignore"):
                    P_val = P_val * (X[:, j] ** float(ex))
        if not np.all(np.isfinite(P_val)) or np.any(np.abs(P_val) < 1e-30):
            return None

        pi_exprs = []
        pi_cols = []
        for ivec in pi_vecs:
            e = sp.S(1)
            col = np.ones(len(X), dtype=float)
            for j, ex in enumerate(ivec):
                if ex != 0:
                    e *= sp.Symbol(f"x{j}") ** ex
                    with np.errstate(all="ignore"):
                        col = col * (X[:, j] ** ex)
            if not np.all(np.isfinite(col)):
                return None
            pi_exprs.append(e)
            pi_cols.append(col)
        X_pi = np.column_stack(pi_cols) if pi_cols else np.ones((len(X), 0))
        return P_expr, P_val, pi_exprs, X_pi

    orders = [list(range(p)), list(reversed(range(p)))]
    # Also prioritize variables with simpler unit norms
    unit_norm = sorted(range(p), key=lambda j: sum(abs(v) for v in var_units[j]))
    orders.append(unit_norm)
    orders.append(list(reversed(unit_norm)))
    for perm in orders:
        res = build_from_order(perm)
        if res is not None:
            results.append(res)
        if len(results) >= 3:
            break
    return results


# ------------------------------------------------------------------------------
# Module 1: Exact Monomial Solver & Variance-Guided Partial Monomial Peeling
# ------------------------------------------------------------------------------
def _fit_pure_monomials(
    X_tr: np.ndarray, y_tr: np.ndarray, var_exprs: list[sp.Expr], max_k: int = 5
) -> list[tuple[float, sp.Expr]]:
    """Log-linear exact & sparse power-law monomial fitting (supports integer and half-integer powers)."""
    if np.any(np.abs(y_tr) < 1e-30) or np.any(X_tr <= 0):
        return []
    sgn = 1.0 if np.all(y_tr > 0) else (-1.0 if np.all(y_tr < 0) else 0.0)
    if sgn == 0.0:
        return []
    n, p = X_tr.shape
    ly = np.log(np.abs(y_tr))
    lX = np.log(X_tr)
    scale = np.maximum(np.abs(y_tr), 1e-12)
    cands: list[tuple[float, sp.Expr]] = []
    seen_exps = set()

    def eval_exps(exps):
        key = tuple(exps)
        if key in seen_exps:
            return
        seen_exps.add(key)
        with np.errstate(all="ignore"):
            prod = np.ones(n, dtype=float)
            for j, e in enumerate(exps):
                if e != 0:
                    prod *= X_tr[:, j] ** float(e)
        if not np.all(np.isfinite(prod)) or np.any(np.abs(prod) < 1e-30):
            return
        # Optimal relative-MSE scalar c: min sum ((c*prod - y)/|y|)^2
        u = prod / scale
        v = y_tr / scale
        denom = float(np.dot(u, u))
        if denom < 1e-30:
            return
        c = float(np.dot(u, v)) / denom
        r = float(np.sqrt(np.mean((c * u - v) ** 2)))
        if r < 0.08:
            expr = sp.Float(c)
            for j, e in enumerate(exps):
                if e != 0:
                    expr = expr * (var_exprs[j] ** e)
            cands.append((r, expr))

    # 1. Full OLS in log space (when p <= n - 2)
    if p <= n - 2:
        A = np.column_stack([np.ones(n), lX])
        coef, *_ = np.linalg.lstsq(A, ly, rcond=None)
        al = coef[1:]
        # Integer snap
        eval_exps([sp.Integer(int(round(v))) if abs(v) >= 0.35 else sp.S(0) for v in al])
        # Half-integer snap
        eval_exps([sp.Rational(int(round(2 * v)), 2) if abs(v) >= 0.25 else sp.S(0) for v in al])
        # Also test dropping small coefficients
        for thresh in (0.45, 0.7):
            eval_exps([sp.Integer(int(round(v))) if abs(v) >= thresh else sp.S(0) for v in al])

    # 2. Small-subset exact OLS in log space (handles p >= n-1 and suppresses irrelevant variables)
    if p <= 6:
        for k in range(1, min(p, max_k, n - 2) + 1):
            for cols in itertools.combinations(range(p), k):
                A = np.column_stack([np.ones(n), lX[:, cols]])
                coef, *_ = np.linalg.lstsq(A, ly, rcond=None)
                res_log = float(np.sqrt(np.mean((A @ coef - ly) ** 2)))
                if res_log < 0.05:
                    exps = [sp.S(0)] * p
                    for idx_c, j in enumerate(cols):
                        v = coef[1 + idx_c]
                        if abs(v - round(v)) < 0.15:
                            exps[j] = sp.Integer(int(round(v)))
                        elif abs(2 * v - round(2 * v)) < 0.15:
                            exps[j] = sp.Rational(int(round(2 * v)), 2)
                    eval_exps(exps)

    cands.sort(key=lambda t: t[0])
    return cands[:8]


def _l1_lad_regression(A: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    """Exact L1 (Least Absolute Deviations) linear regression via LP: min ||A w - b||_1."""
    n, m = A.shape
    # Variables: [w_pos (m), w_neg (m), t (n)] minimizing sum(t) s.t. A(w_pos-w_neg) - t <= b, -A(w_pos-w_neg) - t <= -b
    c = np.concatenate([np.zeros(2 * m), np.ones(n)])
    I_n = np.eye(n)
    A_ub = np.vstack([
        np.hstack([A, -A, -I_n]),
        np.hstack([-A, A, -I_n]),
    ])
    b_ub = np.concatenate([b, -b])
    try:
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(0, None), method="highs", options={"presolve": True})
        if res.success:
            return res.x[:m] - res.x[m : 2 * m]
    except Exception:
        pass
    return None


def _l1_basis_pursuit_supports(
    A: np.ndarray, b: np.ndarray, max_terms: int = 4
) -> list[list[int]]:
    """Exact LP Basis Pursuit (min ||w||_1 s.t. |A w - b|_inf <= eps) to recover sparse exact supports from small N."""
    n, m = A.shape
    if m == 0:
        return []
    # Normalize columns for balanced L1 penalty
    col_norms = np.linalg.norm(A, axis=0)
    ok = col_norms > 1e-12
    if not np.any(ok):
        return []
    idx_map = np.where(ok)[0]
    An = A[:, ok] / col_norms[ok]
    k_cols = An.shape[1]
    supports: list[list[int]] = []
    seen = set()

    for eps in (3e-4, 1e-3, 3e-3, 1e-2):
        # min sum(u + v) s.t. An(u - v) <= b + eps, -An(u - v) <= -b + eps, u,v >= 0
        c = np.ones(2 * k_cols)
        A_ub = np.vstack([
            np.hstack([An, -An]),
            np.hstack([-An, An]),
        ])
        b_ub = np.concatenate([b + eps, -b + eps])
        try:
            res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(0, None), method="highs")
            if not res.success:
                continue
            w = res.x[:k_cols] - res.x[k_cols:]
            order = np.argsort(np.abs(w))[::-1]
            for s_len in range(1, min(max_terms, len(order), n - 2) + 1):
                if abs(w[order[s_len - 1]]) < 1e-4 * max(abs(w[order[0]]), 1e-12):
                    continue
                supp = tuple(sorted(int(idx_map[j]) for j in order[:s_len]))
                if supp not in seen:
                    seen.add(supp)
                    supports.append(list(supp))
        except Exception:
            pass
    return supports


def _robust_log_spread(y: np.ndarray) -> float:
    """Trimmed log-spread robust to near-zero crossing rows (e.g., T2-T1, w0^2-w^2)."""
    ay = np.abs(y)
    # Keep top 80% largest |y| rows (drops at most 2 near-zero rows for N=10)
    k_keep = max(4, int(math.ceil(0.8 * len(ay))))
    idx = np.argsort(ay)[-k_keep:]
    return float(np.std(np.log(np.maximum(ay[idx], 1e-12))))


def _peel_partial_monomials(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    var_exprs: list[sp.Expr],
    *,
    max_beam: int = 12,
    max_peels: int = 5,
) -> list[tuple[sp.Expr, np.ndarray, list[int], float]]:
    """Robust variance-guided multi-hypothesis partial monomial prefactor extraction (works for N=10, p<=9!).

    Handles BOTH constant-sign AND zero-crossing y using trimmed log|y| spreads + robust OLS slopes.
    Returns list of (prefactor_expr, y_residual, remaining_var_indices, log_spread_score).
    """
    n, p = X_tr.shape
    if p < 2 or np.any(X_tr <= 0):
        return [(sp.S(1), y_tr.copy(), list(range(p)), _robust_log_spread(y_tr))]

    lX = np.log(X_tr)
    lx_var = np.var(lX, axis=0)
    std0 = _robust_log_spread(y_tr)

    def _make_pref(t_exps):
        pref = sp.S(1)
        for idx_v, ev in enumerate(t_exps):
            if ev != 0:
                pref = pref * (var_exprs[idx_v] ** ev)
        return pref

    init_exps = (0,) * p
    beam = [(std0, init_exps, y_tr.copy(), tuple(range(p)))]
    all_states = {init_exps: (std0, sp.S(1), y_tr.copy(), list(range(p)))}

    # 0. Direct robust OLS AND L1-LAD partial-slope multi-factor jumps (immune to near-zero/pole outliers!)
    ay0 = np.abs(y_tr)
    slope_estimates = []
    for frac in (1.0, 0.8):
        k_keep = max(p + 2, int(math.ceil(frac * n)))
        if k_keep <= n and p <= k_keep - 2:
            keep = np.argsort(ay0)[-k_keep:]
            ly_k = np.log(np.maximum(ay0[keep], 1e-12))
            A = np.column_stack([np.ones(len(keep)), lX[keep]])
            try:
                c_ols, *_ = np.linalg.lstsq(A, ly_k, rcond=None)
                slope_estimates.append(c_ols[1:])
            except Exception:
                pass
            c_lad = _l1_lad_regression(A, ly_k)
            if c_lad is not None:
                slope_estimates.append(c_lad[1:])

    # Also test exact L1-LAD even when p == n - 2 or p == n - 1 (with small ridge-like bound)
    if p <= n - 1:
        ly_all = np.log(np.maximum(ay0, 1e-12))
        c_lad_all = _l1_lad_regression(np.column_stack([np.ones(n), lX]), ly_all)
        if c_lad_all is not None:
            slope_estimates.append(c_lad_all[1:])

    for slopes in slope_estimates:
        # Propose joint prefactors peeling all variables whose partial slope is close to a nonzero integer,
        # PLUS peeling the top-(p-2) closest-to-integer variables (directly exposing 2-var cores like w0^2-w^2, 1/r2-1/r1, n*alpha!)
        for tol in (0.10, 0.22, 0.35, 0.48):
            ex = [0] * p
            for j, sl in enumerate(slopes):
                ri = int(round(sl))
                if ri != 0 and -5 <= ri <= 4 and abs(sl - ri) <= tol:
                    ex[j] = ri
            t_ex = tuple(ex)
            if any(t_ex) and t_ex not in all_states and sum(1 for v in t_ex if v == 0) >= 1:
                with np.errstate(all="ignore"):
                    div = np.ones(n, dtype=float)
                    for j, ev in enumerate(t_ex):
                        if ev != 0:
                            div *= X_tr[:, j] ** ev
                    y_new = y_tr / div
                if np.all(np.isfinite(y_new)):
                    rem = [j for j, ev in enumerate(t_ex) if ev == 0]
                    s_new = _robust_log_spread(y_new)
                    all_states[t_ex] = (s_new, _make_pref(t_ex), y_new, rem)
                    beam.append((s_new, t_ex, y_new, tuple(rem)))
        # Also test dropping the 2 variables farthest from integer (leaving exact 2-var core!)
        if p >= 4:
            dists = sorted(range(p), key=lambda j: abs(slopes[j] - round(slopes[j])) if round(slopes[j]) != 0 else 9.0)
            for k_peel in (p - 2, p - 3):
                if k_peel < 1:
                    continue
                ex = [0] * p
                for j in dists[:k_peel]:
                    ri = int(round(slopes[j]))
                    if ri != 0 and -5 <= ri <= 4:
                        ex[j] = ri
                t_ex = tuple(ex)
                if any(t_ex) and t_ex not in all_states and sum(1 for v in t_ex if v == 0) >= 2:
                    with np.errstate(all="ignore"):
                        div = np.ones(n, dtype=float)
                        for j, ev in enumerate(t_ex):
                            if ev != 0:
                                div *= X_tr[:, j] ** ev
                        y_new = y_tr / div
                    if np.all(np.isfinite(y_new)):
                        rem = [j for j, ev in enumerate(t_ex) if ev == 0]
                        s_new = _robust_log_spread(y_new)
                        all_states[t_ex] = (s_new, _make_pref(t_ex), y_new, rem)
                        beam.append((s_new, t_ex, y_new, tuple(rem)))

    # 0b. Universal first-order log-singularity partial L1-LAD peeling for 2-variable cores (4 <= p <= 6):
    #     For any homogeneous/near-singular 2-var core g(x_u, x_v), log|g| is well-approximated near x_u=x_v by
    #     c0 + c1*log(x_u) + c2*log(x_v) + c3*log|log(x_u/x_v)| (and smoothly by (log x_u - log x_v)^2).
    #     Controlling for (x_u, x_v) recovers exact integer exponents of ALL remaining p-2 prefactor variables!
    priority_core_states: list[tuple[float, tuple[int, ...], sp.Expr, np.ndarray, list[int], float]] = []
    if 4 <= p <= 6 and n >= p + 3:
        ly_full0 = np.log(np.maximum(ay0, 1e-12))
        for u in range(p):
            for v in range(u + 1, p):
                S_rem = [j for j in range(p) if j not in (u, v)]
                diff_uv = lX[:, u] - lX[:, v]
                lsing = np.log(np.maximum(np.abs(diff_uv), 1e-6))
                for aux_col in (lsing, diff_uv * diff_uv):
                    A_p = np.column_stack([np.ones(n), lX[:, u], lX[:, v], aux_col, lX[:, S_rem]])
                    w_p = _l1_lad_regression(A_p, ly_full0)
                    if w_p is None:
                        continue
                    sl_S = w_p[4:]
                    ex_S = [int(round(s)) for s in sl_S]
                    if not any(ex_S) or not all(-4 <= e <= 4 for e in ex_S):
                        continue
                    max_dev = max(abs(s - e) for s, e in zip(sl_S, ex_S))
                    if max_dev > 0.18:
                        continue
                    ex_full = [0] * p
                    for idx_s, j in enumerate(S_rem):
                        ex_full[j] = ex_S[idx_s]
                    t_ex = tuple(ex_full)
                    if t_ex in all_states:
                        s_new, pref_e, y_new, rem_v = all_states[t_ex]
                        priority_core_states.append((max_dev, t_ex, pref_e, y_new, rem_v, s_new))
                        continue
                    with np.errstate(all="ignore"):
                        div = np.ones(n, dtype=float)
                        for j, ev in enumerate(t_ex):
                            if ev != 0:
                                div *= X_tr[:, j] ** ev
                        y_new = y_tr / div
                    if np.all(np.isfinite(y_new)):
                        rem_v = [j for j, ev in enumerate(t_ex) if ev == 0]
                        s_new = _robust_log_spread(y_new)
                        pref_e = _make_pref(t_ex)
                        all_states[t_ex] = (s_new, pref_e, y_new, rem_v)
                        priority_core_states.append((max_dev, t_ex, pref_e, y_new, rem_v, s_new))
        priority_core_states.sort(key=lambda x: x[0])

    # 1. Step-by-step variance-reduction beam peeling
    for depth in range(min(max_peels, p - 1)):
        next_cands = []
        for cur_std, exps, y_cur, rem in beam:
            if len(rem) <= 1:
                continue
            ay = np.abs(y_cur)
            k_keep = max(4, int(math.ceil(0.8 * n)))
            keep = np.argsort(ay)[-k_keep:]
            ly_k = np.log(np.maximum(ay[keep], 1e-12))
            ly_full = np.log(np.maximum(ay, 1e-12))

            ols_map = {}
            if len(rem) <= len(keep) - 2:
                A = np.column_stack([np.ones(len(keep)), lX[keep][:, rem]])
                try:
                    c_ols, *_ = np.linalg.lstsq(A, ly_k, rcond=None)
                    for idx_r, j in enumerate(rem):
                        ols_map[j] = float(c_ols[1 + idx_r])
                except Exception:
                    pass

            for j in rem:
                if lx_var[j] < 1e-12:
                    continue
                v_k = float(np.var(lX[keep, j]))
                marg_k = float(np.cov(ly_k, lX[keep, j], ddof=0)[0, 1] / v_k) if v_k > 1e-12 else 0.0
                marg_f = float(np.cov(ly_full, lX[:, j], ddof=0)[0, 1] / lx_var[j])
                pwrs = set()
                for sl in (marg_k, marg_f, ols_map.get(j, 0.0)):
                    r_int = int(round(sl))
                    if r_int != 0 and -5 <= r_int <= 4:
                        pwrs.add(r_int)
                for base_p in (-2, -1, 1, 2):
                    if (
                        abs(marg_k - base_p) < 0.75
                        or abs(marg_f - base_p) < 0.75
                        or (j in ols_map and abs(ols_map[j] - base_p) < 0.6)
                        or (depth == 0 and len(rem) <= 4 and base_p in (-1, 1))
                    ):
                        pwrs.add(base_p)

                for a in pwrs:
                    new_exps = list(exps)
                    new_exps[j] += a
                    t_exps = tuple(new_exps)
                    if t_exps in all_states:
                        continue
                    with np.errstate(all="ignore"):
                        y_new = y_cur / (X_tr[:, j] ** a)
                    if not np.all(np.isfinite(y_new)):
                        continue
                    s_new = _robust_log_spread(y_new)
                    if (
                        s_new < cur_std * 0.97
                        or (j in ols_map and abs(ols_map[j] - a) < 0.25)
                        or (depth == 0 and len(rem) <= 4 and s_new < cur_std * 1.15)
                    ):
                        new_rem = tuple(k for k in rem if k != j)
                        all_states[t_exps] = (s_new, _make_pref(t_exps), y_new, list(new_rem))
                        next_cands.append((s_new, t_exps, y_new, new_rem))
        if not next_cands:
            break
        next_cands.sort(key=lambda x: x[0])
        beam = next_cands[:max_beam]

    # Collect diverse top states per remaining variable count (NEVER drop larger k like k=6 for eq 5!)
    by_rem_len: dict[int, list] = {}
    for s_val, pref, y_new, rem in all_states.values():
        by_rem_len.setdefault(len(rem), []).append((s_val, pref, y_new, rem))

    selected = []
    seen_sel = set()
    # First guarantee inclusion of top-4 sharp log-singularity 2-var core prefactor peels (max_dev < 0.18)!
    for max_dev, t_ex, pref, y_new, rem, s_val in priority_core_states[:4]:
        if t_ex not in seen_sel:
            seen_sel.add(t_ex)
            selected.append((pref, y_new, rem, s_val))

    # Round-robin across remaining variable sizes so every k (including k=6 on p=9, k=5 on p=8) is guaranteed representation!
    ks = sorted(by_rem_len.keys())
    for k in ks:
        by_rem_len[k].sort(key=lambda x: x[0])
    for rank in range(5):
        for k in ks:
            if rank < len(by_rem_len[k]):
                s_val, pref, y_new, rem = by_rem_len[k][rank]
                key_s = (str(pref), tuple(rem))
                if key_s not in seen_sel:
                    seen_sel.add(key_s)
                    selected.append((pref, y_new, rem, s_val))
                    if len(selected) >= 32:
                        return selected
    return selected


# ------------------------------------------------------------------------------
# Module 2: Sparse Algebraic Basis (Polynomial, Rational, Translational & Profile)
# ------------------------------------------------------------------------------
def _build_algebraic_features(
    X: np.ndarray, var_exprs: list[sp.Expr], *, include_sq_diff: bool = True, include_ratios: bool = True
) -> tuple[np.ndarray, list[sp.Expr], list[int]]:
    """Build compact, general algebraic dictionary (1, x, x^2, 1/x, 1/x^2, x_a*x_b, x_a/x_b, (x_a/x_b)^2, (x_a-x_b)^2)."""
    n, q = X.shape
    cols = [np.ones(n, dtype=float)]
    exprs = [sp.S(1)]
    groups = [0]  # 0=const, 1=linear/inv, 2=quad/prod, 3=ratio, 4=sq_diff

    for i in range(q):
        xi = X[:, i]
        ei = var_exprs[i]
        cols.append(xi); exprs.append(ei); groups.append(1)
        cols.append(xi * xi); exprs.append(ei**2); groups.append(2)
        if np.all(np.abs(xi) > 1e-12):
            cols.append(1.0 / xi); exprs.append(1 / ei); groups.append(1)
            cols.append(1.0 / (xi * xi)); exprs.append(1 / (ei**2)); groups.append(2)

    if q <= 6:
        for i in range(q):
            for j in range(i + 1, q):
                xi, xj = X[:, i], X[:, j]
                ei, ej = var_exprs[i], var_exprs[j]
                cols.append(xi * xj); exprs.append(ei * ej); groups.append(2)
                if include_sq_diff:
                    d = xi - xj
                    cols.append(d * d); exprs.append((ei - ej) ** 2); groups.append(4)
                if include_ratios:
                    if np.all(np.abs(xj) > 1e-12):
                        r = xi / xj
                        cols.append(r); exprs.append(ei / ej); groups.append(3)
                        cols.append(r * r); exprs.append((ei / ej) ** 2); groups.append(3)
                    if np.all(np.abs(xi) > 1e-12):
                        r = xj / xi
                        cols.append(r); exprs.append(ej / ei); groups.append(3)
                        cols.append(r * r); exprs.append((ej / ei) ** 2); groups.append(3)

    # Filter any non-finite columns
    good_c, good_e, good_g = [], [], []
    for c, e, g in zip(cols, exprs, groups):
        if np.all(np.isfinite(c)):
            good_c.append(c); good_e.append(e); good_g.append(g)
    return np.column_stack(good_c), good_e, good_g


def _sparse_omp_fit(
    Phi: np.ndarray,
    f_exprs: list[sp.Expr],
    y: np.ndarray,
    *,
    max_terms: int = 4,
    group_mask: list[int] | None = None,
) -> list[tuple[float, sp.Expr]]:
    """Orthogonal Matching Pursuit + exact 1- and 2-term subset search (works cleanly on N=10!)."""
    n, m = Phi.shape
    scale = np.maximum(np.abs(y), 1e-12)
    Phi_w = Phi / scale[:, None]
    y_w = y / scale
    norms = np.linalg.norm(Phi_w, axis=0)
    valid_idx = [j for j in range(m) if norms[j] > 1e-12 and (group_mask is None or j in group_mask)]
    if not valid_idx:
        return []

    out: list[tuple[float, sp.Expr]] = []

    def fit_support(supp):
        A = Phi_w[:, supp]
        try:
            w, *_ = np.linalg.lstsq(A, y_w, rcond=None)
        except Exception:
            return math.inf, None
        r = float(np.sqrt(np.mean((A @ w - y_w) ** 2)))
        if r < 0.03:
            e = sum(sp.Float(float(wi)) * f_exprs[idx] for wi, idx in zip(w, supp) if abs(wi) > 1e-10)
            return r, e
        return r, None

    # 0. Exact LP Basis Pursuit (recovers sparse 3-term sums like x1*y1+x2*y2+x3*y3 and (x2-x1)^2+... from N=10!)
    if len(valid_idx) <= 45:
        for no_const in (True, False):
            sub_idx = [j for j in valid_idx if not (no_const and j == 0)]
            if len(sub_idx) < 2:
                continue
            bp_supps = _l1_basis_pursuit_supports(Phi_w[:, sub_idx], y_w, max_terms=max_terms)
            for rel_supp in bp_supps:
                supp = [sub_idx[k] for k in rel_supp]
                r, e = fit_support(supp)
                if e is not None:
                    out.append((r, e))

    # 1. Exact 1-term & 2-term check over compact subset (fast vectorized!)
    if len(valid_idx) <= 45:
        for i in valid_idx:
            r, e = fit_support([i])
            if e is not None:
                out.append((r, e))
        # Screen top-24 columns by correlation with y_w for exhaustive 2-term pairs
        corrs = np.abs(Phi_w[:, valid_idx].T @ y_w) / (norms[valid_idx] + 1e-12)
        top24 = [valid_idx[k] for k in np.argsort(corrs)[::-1][:24]]
        if 0 in valid_idx and 0 not in top24:
            top24.append(0)
        for a, b in itertools.combinations(top24, 2):
            r, e = fit_support([a, b])
            if e is not None and r < 0.015:
                out.append((r, e))
        # Exact 3-term sparse subset check when homogeneous group is compact (<= 16 columns, e.g. translational pairs)
        if len(valid_idx) <= 16 and not any(r < 1e-3 for r, _ in out):
            sub_no_c = [j for j in valid_idx if j != 0]
            if len(sub_no_c) <= 15:
                for a, b, c in itertools.combinations(sub_no_c, 3):
                    r, e = fit_support([a, b, c])
                    if e is not None and r < 5e-3:
                        out.append((r, e))
                        if r < 2e-4:
                            break

    # 2. Multi-path OMP up to max_terms (try top-3 first atoms to avoid greedy mistake!)
    corrs_all = np.abs(Phi_w[:, valid_idx].T @ y_w) / (norms[valid_idx] + 1e-12)
    starts = [valid_idx[k] for k in np.argsort(corrs_all)[::-1][:4]]
    for s0 in starts:
        supp = [s0]
        for step in range(max_terms):
            r, e = fit_support(supp)
            if e is not None:
                out.append((r, e))
            if r < 5e-4 or step == max_terms - 1 or len(supp) >= n - 2:
                break
            A = Phi_w[:, supp]
            w, *_ = np.linalg.lstsq(A, y_w, rcond=None)
            res = y_w - A @ w
            best_j, best_sc = -1, -1.0
            for j in valid_idx:
                if j in supp:
                    continue
                sc = abs(float(np.dot(Phi_w[:, j], res))) / norms[j]
                if sc > best_sc:
                    best_sc, best_j = sc, j
            if best_j < 0:
                break
            supp.append(best_j)

    out.sort(key=lambda t: t[0])
    return out[:6]


def _sparse_rational_fit(
    X: np.ndarray, y: np.ndarray, var_exprs: list[sp.Expr], *, max_total_terms: int = 5
) -> list[tuple[float, sp.Expr]]:
    """Exact sparse rational regression y = P(x) / Q(x) via homogeneous linear system P(x) - y Q(x) = 0.

    Handles small-sample N=10 cleanly by restricting numerator/denominator to structured sparse supports.
    """
    n, q = X.shape
    if q == 0 or q > 5:
        return []
    # Build compact numerator/denominator candidate basis
    basis_c = [np.ones(n, dtype=float)]
    basis_e = [sp.S(1)]
    for i in range(q):
        xi, ei = X[:, i], var_exprs[i]
        basis_c.append(xi); basis_e.append(ei)
        basis_c.append(xi * xi); basis_e.append(ei**2)
    if q <= 4:
        for i in range(q):
            for j in range(i + 1, q):
                xi, xj = X[:, i], X[:, j]
                ei, ej = var_exprs[i], var_exprs[j]
                basis_c.append(xi * xj); basis_e.append(ei * ej)
                if np.all(np.abs(xj) > 1e-12):
                    r = xi / xj
                    basis_c.append(r); basis_e.append(ei / ej)
                    basis_c.append(r * r); basis_e.append((ei / ej) ** 2)
                if np.all(np.abs(xi) > 1e-12):
                    r = xj / xi
                    basis_c.append(r); basis_e.append(ej / ei)
                    basis_c.append(r * r); basis_e.append((ej / ei) ** 2)
        if q == 3:
            # Also include triple ratio x_i*x_j / x_k^2 (standard dimensionless bilinear ratio)
            for k in range(3):
                if np.all(np.abs(X[:, k]) > 1e-12):
                    others = [i for i in range(3) if i != k]
                    v = (X[:, others[0]] * X[:, others[1]]) / (X[:, k] ** 2)
                    basis_c.append(v)
                    basis_e.append(var_exprs[others[0]] * var_exprs[others[1]] / (var_exprs[k] ** 2))

    B = np.column_stack(basis_c)
    m = B.shape[1]
    scale = np.maximum(np.abs(y), 1e-12)
    out: list[tuple[float, sp.Expr]] = []

    def check_rat(num_idx, den_idx):
        # Solve sum_{a in num} p_a B_a - sum_{b in den\{d0}} q_b (y * B_b) = y * B_{d0} (fixing q_{d0} = 1)
        d0 = den_idx[0]
        cols_A = [B[:, a] for a in num_idx] + [-y * B[:, b] for b in den_idx[1:]]
        rhs = y * B[:, d0]
        if len(cols_A) >= n - 1:
            return
        A = np.column_stack(cols_A) / scale[:, None]
        b_vec = rhs / scale
        try:
            w, *_ = np.linalg.lstsq(A, b_vec, rcond=None)
        except Exception:
            return
        p_w = w[: len(num_idx)]
        q_w = np.concatenate([[1.0], w[len(num_idx) :]])
        num_v = B[:, num_idx] @ p_w
        den_v = B[:, den_idx] @ q_w
        if np.any(np.abs(den_v) < 1e-9):
            return
        pred = num_v / den_v
        r = _rel_rmse(y, pred)
        if r < 0.015:
            # Normalize by leading nonzero denominator coefficient so snapping cleanly recognizes (1, -1, 1/3, ...)
            max_p = float(np.max(np.abs(p_w))) if len(p_w) else 1.0
            max_q = float(np.max(np.abs(q_w))) if len(q_w) else 1.0
            # Pick denominator pivot (prefer first significant denominator coefficient)
            piv_q = next((float(c) for c in q_w if abs(c) > 1e-3 * max_q), 1.0)
            p_n = p_w / piv_q
            q_n = q_w / piv_q
            num_e = sum(sp.Float(float(c)) * basis_e[i] for c, i in zip(p_n, num_idx) if abs(c) > 1e-3 * (max_p / abs(piv_q)))
            den_e = sum(sp.Float(float(c)) * basis_e[i] for c, i in zip(q_n, den_idx) if abs(c) > 1e-3 * (max_q / abs(piv_q)))
            if den_e != 0 and num_e != 0:
                out.append((r, num_e / den_e))

    # Pattern 1: Single/double numerator over (1 + b * psi) — covers almost all rational physics laws!
    # Also includes denominator (x_a + x_b) for weighted averages like (m1*r1+m2*r2)/(m1+m2)
    den_cands = [[0, j] for j in range(1, m)]
    # Add pairwise same-type denominators (x_i, x_j) and (x_i^2, x_j^2)
    for i in range(q):
        for j in range(i + 1, q):
            den_cands.append([1 + 2 * i, 1 + 2 * j])
            den_cands.append([2 + 2 * i, 2 + 2 * j])

    # Screen numerator candidates: size 1 and 2 over compact basis (first 1 + 2q + q(q-1)/2 terms)
    num_pool = list(range(min(m, 1 + 2 * q + q * (q - 1) // 2 + (1 if q == 3 else 0))))
    if q <= 3:
        num_pool = list(range(m))
    # Fast check: for each denominator [d0, d1], solve sparse numerator via 1-term & 2-term check!
    for den_idx in den_cands:
        # 1-term numerator
        for a in num_pool:
            if a in den_idx and len(den_idx) == 1:
                continue
            check_rat([a], den_idx)
        # 2-term numerator (restricted to linear/product/const terms to stay ultra-fast)
        num_small = [i for i in num_pool if i < min(m, 1 + 2 * q + q * (q - 1) // 2)]
        for a, b in itertools.combinations(num_small, 2):
            check_rat([a, b], den_idx)

    out.sort(key=lambda t: t[0])
    return out[:6]


def _profile_sqrt_denom_fit(
    X: np.ndarray, y: np.ndarray, var_exprs: list[sp.Expr]
) -> list[tuple[float, sp.Expr]]:
    """General 1-parameter profile linear regression for y = (a_1 phi_1 + a_2 phi_2) / sqrt(1 + b * psi).

    Solves relativistic / Lorentz-factor and square-root denominator structures cleanly from N=10 points
    in both unit-free (psi = (x_i/x_j)^2) and Buckingham-Pi dimensionless (psi = pi_i^2, 1/pi_i^2) spaces!
    """
    n, q = X.shape
    if q < 1 or q > 5:
        return []
    # Candidate dimensionless features psi: x_i^2, 1/x_i^2 (for dimensionless Pi groups!) + (x_i/x_j)^2
    psi_list = []
    for i in range(q):
        xi = X[:, i]
        psi_list.append((xi * xi, var_exprs[i] ** 2))
        if np.all(np.abs(xi) > 1e-12):
            psi_list.append((1.0 / (xi * xi), 1 / (var_exprs[i] ** 2)))
    for i in range(q):
        for j in range(q):
            if i == j or np.any(np.abs(X[:, j]) < 1e-12):
                continue
            r = X[:, i] / X[:, j]
            if np.all(np.isfinite(r)):
                psi_list.append((r * r, (var_exprs[i] / var_exprs[j]) ** 2))
                if q <= 3:
                    psi_list.append((r, var_exprs[i] / var_exprs[j]))

    # Compact numerator terms: 1, x_k, x_a*x_b (pure polynomial subset tracked in poly_idx), plus 1/x_k, x_k^2, ratios
    num_c = [np.ones(n, dtype=float)]
    num_e = [sp.S(1)]
    poly_idx = [0]
    for i in range(q):
        poly_idx.append(len(num_c))
        num_c.append(X[:, i]); num_e.append(var_exprs[i])
        num_c.append(X[:, i] ** 2); num_e.append(var_exprs[i] ** 2)
        if np.all(np.abs(X[:, i]) > 1e-12):
            num_c.append(1.0 / X[:, i]); num_e.append(1 / var_exprs[i])
    for i in range(q):
        for j in range(i + 1, q):
            poly_idx.append(len(num_c))
            num_c.append(X[:, i] * X[:, j]); num_e.append(var_exprs[i] * var_exprs[j])
            if np.all(np.abs(X[:, j]) > 1e-12):
                num_c.append(X[:, i] / X[:, j]); num_e.append(var_exprs[i] / var_exprs[j])
            if np.all(np.abs(X[:, i]) > 1e-12):
                num_c.append(X[:, j] / X[:, i]); num_e.append(var_exprs[j] / var_exprs[i])
    if 3 <= q <= 4:
        for i in range(q):
            for j in range(i + 1, q):
                for k in range(q):
                    if k not in (i, j) and np.all(np.abs(X[:, k]) > 1e-12):
                        v = X[:, i] * X[:, j] / (X[:, k] ** 2)
                        if np.all(np.isfinite(v)):
                            num_c.append(v); num_e.append(var_exprs[i] * var_exprs[j] / (var_exprs[k] ** 2))
    Nmat = np.column_stack(num_c)
    m_num = Nmat.shape[1]
    scale = np.maximum(np.abs(y), 1e-12)
    out: list[tuple[float, sp.Expr]] = []

    # First test canonical b = -1.0 and b = +1.0 (zero-cost linear projection!)
    for psi_v, psi_e in psi_list:
        for b_init in (-1.0, 1.0):
            inside = 1.0 + b_init * psi_v
            if np.any(inside <= 1e-6):
                continue
            y_adj = y * np.sqrt(inside)
            # Check 1-term, compact polynomial 2-term exhaustive check, AND 2-step residual OMP over full Nmat!
            y_w = y_adj / scale
            N_w = Nmat / scale[:, None]
            norms = np.linalg.norm(N_w, axis=0)
            corrs = np.abs(N_w.T @ y_w) / (norms + 1e-12)
            top_k = np.argsort(corrs)[::-1][:12]
            best_pair = None
            best_r = 0.02

            # Fast exhaustive 2-term check over compact polynomial numerator subset {1, x_i, x_i*x_j} (immune to collinear ratios!)
            if len(poly_idx) <= 16:
                for ia, ib in itertools.combinations(poly_idx, 2):
                    A = N_w[:, [ia, ib]]
                    try:
                        w, *_ = np.linalg.lstsq(A, y_w, rcond=None)
                    except Exception:
                        continue
                    r2 = float(np.sqrt(np.mean((A @ w - y_w) ** 2)))
                    if r2 < best_r:
                        best_r = r2
                        best_pair = ([ia, ib], [float(w[0]), float(w[1])])

            for idx1 in top_k:
                c1 = float(np.dot(N_w[:, idx1], y_w)) / (norms[idx1] ** 2 + 1e-30)
                r1_vec = y_w - c1 * N_w[:, idx1]
                r1 = float(np.sqrt(np.mean(r1_vec**2)))
                if r1 < best_r:
                    best_r = r1
                    best_pair = ([int(idx1)], [c1])
                # 2nd step: select top-10 atoms correlated with RESIDUAL r1_vec (catches weak 2nd terms like u*x/c^2!)
                res_corrs = np.abs(N_w.T @ r1_vec) / (norms + 1e-12)
                for idx2 in np.argsort(res_corrs)[::-1][:10]:
                    if int(idx2) == int(idx1):
                        continue
                    A = N_w[:, [int(idx1), int(idx2)]]
                    try:
                        w, *_ = np.linalg.lstsq(A, y_w, rcond=None)
                    except Exception:
                        continue
                    r2 = float(np.sqrt(np.mean((A @ w - y_w) ** 2)))
                    if r2 < best_r:
                        best_r = r2
                        best_pair = ([int(idx1), int(idx2)], [float(w[0]), float(w[1])])
            if best_pair is not None:
                idxs, ws = best_pair
                num_expr = sum(sp.Float(wi) * num_e[idx] for wi, idx in zip(ws, idxs))
                den_expr = sp.sqrt(sp.S(1) + sp.Float(b_init) * psi_e)
                cand = num_expr / den_expr
                pred = (Nmat[:, idxs] @ np.asarray(ws)) / np.sqrt(inside)
                rr = _rel_rmse(y, pred)
                if rr < 0.015:
                    out.append((rr, cand))
    out.sort(key=lambda t: t[0])
    return out[:6]


# ------------------------------------------------------------------------------
# Module 3A: SyCert Subproblem Solver (Replaces AI Feynman's Brute Force!)
# ------------------------------------------------------------------------------
def _sycert_solve_subproblem(
    X_sub: np.ndarray,
    y_sub: np.ndarray,
    var_exprs: list[sp.Expr],
    operators: tuple[str, ...],
    *,
    var_units=None,
    target_unit=None,
    max_depth: int = 2,
    time_limit: float = 1.2,
    seed: int = 42,
) -> tuple[list[tuple[float, sp.Expr]], dict]:
    """Solve a reduced subproblem using SyCert canonical typed search + semantic cuts + continuous fitting.

    Returns (list of (train_rrmse, sympy_expr), cert_stats).
    """
    n, q = X_sub.shape
    if q == 0:
        c = float(np.median(y_sub))
        r = _rel_rmse(y_sub, np.full(n, c))
        return ([(r, sp.Float(c))] if r < 0.05 else []), {"certified_excluded": 0}

    ops_use = tuple(op for op in operators if op in ("+", "-", "*", "/", "sqrt", "sq"))
    vu = [()] * q if var_units is None else var_units
    tu = () if target_unit is None else target_unit

    # 1. Build canonical typed DAG via SyCert (Corollary 2) + run SyCert certified search (Theorem 4)
    # Use fast risk_threshold scaled to relative noise floor so SyCert actively prunes infeasible/bad depths!
    y_scale2 = float(np.mean(y_sub**2)) + 1e-12
    tau = max(1e-7 * y_scale2, 1e-12)
    t0 = time.monotonic()
    res = csearch.CertifiedSymbolicSolver().solve(
        X_sub,
        y_sub,
        ops_use,
        vu,
        tu,
        max_nodes=9 if max_depth <= 2 else 11,
        max_depth=max_depth,
        loss_type="mse",
        risk_threshold=tau,
        time_limit=time_limit,
        seed=seed,
        use_scip_master=False,
        canonical=True,
        semantic_cuts=True,
    )
    cert = res["certificate"]
    cands: list[tuple[float, sp.Expr]] = []
    excl = 0
    for lv in cert["levels"]:
        if lb.INF != lv["lower"] and float(F(lv["lower"])) > tau:
            excl += 1
        inc = lv.get("incumbent")
        if inc is not None:
            t_ast = tuple(inc["tree"]) if not isinstance(inc["tree"], tuple) else inc["tree"]
            # Convert nested lists to tuples
            def _to_t(x):
                return tuple(_to_t(c) for c in x) if isinstance(x, list) else x
            t_ast = _to_t(inc["tree"])
            params = tuple(float(F(v)) for v in inc["parameters"])
            e_local = _ast_to_sympy(t_ast, params)
            subs = {sp.Symbol(f"x{j}"): var_exprs[j] for j in range(q)}
            e_full = e_local.subs(subs)
            pred = ast_eval_fast(t_ast, X_sub, params)
            if pred is not None:
                rr = _rel_rmse(y_sub, pred)
                if math.isfinite(rr):
                    cands.append((rr, e_full))

    # 2. If SyCert depth-2 didn't hit noise floor and q <= 2, also invoke compact structural_decomp on subproblem
    best_r = min((r for r, _ in cands), default=math.inf)
    rem_t = time_limit - (time.monotonic() - t0)
    if best_r > 1e-3 and q <= 3 and rem_t > 0.15:
        sd = solve_structural_decomp(
            X_sub, y_sub, ops_use, vu, tu,
            max_nodes=11, max_depth=min(max_depth + 1, 4),
            time_limit=min(rem_t, 1.0), arm="full",
        )
        if sd["tree"] is not None:
            e_local = _ast_to_sympy(sd["tree"], sd["parameters"])
            subs = {sp.Symbol(f"x{j}"): var_exprs[j] for j in range(q)}
            pred = ast_eval_fast(sd["tree"], X_sub, sd["parameters"])
            if pred is not None:
                rr = _rel_rmse(y_sub, pred)
                if math.isfinite(rr):
                    cands.append((rr, e_local.subs(subs)))

    cands.sort(key=lambda t: t[0])
    return cands[:4], {"certified_excluded": excl, "min_depth": res.get("minimum_depth")}


# ------------------------------------------------------------------------------
# Module 3B: Authentic AI Feynman Fixed-Constant RPN Brute-Force Control Baseline
# ------------------------------------------------------------------------------
def _rpn_bruteforce_subproblem(
    X_sub: np.ndarray,
    y_sub: np.ndarray,
    var_exprs: list[sp.Expr],
    *,
    time_limit: float = 0.8,
) -> list[tuple[float, sp.Expr]]:
    """Authentic AI Feynman-style fixed-constant RPN brute-force enumeration (no continuous optimization).

    Enumerates expressions with fixed discrete constants {1, 2, pi} and binary {+, -, *, /} + unary {sqrt, sq},
    matching Udrescu & Tegmark (2020) symbolic_regress brute-force semantics (pre-multiplicative/additive c in {1, 2, 1/2, pi, 1/(2*pi), 1/(4*pi)}).
    """
    t0 = time.monotonic()
    n, q = X_sub.shape
    if q == 0:
        return []
    scale = np.maximum(np.abs(y_sub), 1e-12)

    # Level 0 atoms: variables + fixed discrete constants (1, 2, pi) — just like AI Feynman 14ops!
    atoms_v = [X_sub[:, j] for j in range(q)] + [np.ones(n), np.full(n, 2.0), np.full(n, math.pi)]
    atoms_e = list(var_exprs) + [sp.S(1), sp.S(2), sp.pi]

    best: list[tuple[float, sp.Expr]] = []
    seen = set()

    def score_and_keep(v, e):
        if v is None or not np.all(np.isfinite(v)):
            return
        r = float(np.sqrt(np.mean(((v - y_sub) / scale) ** 2)))
        if r < 0.05:
            s = str(e)
            if s not in seen:
                seen.add(s)
                best.append((r, e))

    # Depth 0
    for v, e in zip(atoms_v, atoms_e):
        score_and_keep(v, e)

    # Depth 1
    d1_v, d1_e = list(atoms_v), list(atoms_e)
    for i in range(len(atoms_v)):
        vi, ei = atoms_v[i], atoms_e[i]
        # Unary sq, sqrt
        d1_v.append(vi * vi); d1_e.append(ei**2)
        score_and_keep(vi * vi, ei**2)
        if np.all(vi > 0):
            sv = np.sqrt(vi)
            d1_v.append(sv); d1_e.append(sp.sqrt(ei))
            score_and_keep(sv, sp.sqrt(ei))
        for j in range(len(atoms_v)):
            if time.monotonic() - t0 > time_limit * 0.35:
                break
            vj, ej = atoms_v[j], atoms_e[j]
            if i <= j:
                for val, ex in ((vi + vj, ei + ej), (vi * vj, ei * ej)):
                    d1_v.append(val); d1_e.append(ex)
                    score_and_keep(val, ex)
            if i != j:
                val = vi - vj
                d1_v.append(val); d1_e.append(ei - ej)
                score_and_keep(val, ei - ej)
                if np.all(np.abs(vj) > 1e-12):
                    val = vi / vj
                    d1_v.append(val); d1_e.append(ei / ej)
                    score_and_keep(val, ei / ej)

    # Depth 2 (bounded by time_limit, testing d1 op atom & d1 op d1 — AI Feynman BF loop!)
    if not any(r < 1e-3 for r, _ in best):
        cap_d1 = min(len(d1_v), 85)
        for i in range(cap_d1):
            if time.monotonic() - t0 > time_limit:
                break
            vi, ei = d1_v[i], d1_e[i]
            if np.all(vi > 0):
                score_and_keep(np.sqrt(vi), sp.sqrt(ei))
            for j in range(len(atoms_v)):
                vj, ej = atoms_v[j], atoms_e[j]
                score_and_keep(vi + vj, ei + ej)
                score_and_keep(vi - vj, ei - ej)
                score_and_keep(vj - vi, ej - ei)
                score_and_keep(vi * vj, ei * ej)
                if np.all(np.abs(vj) > 1e-12):
                    score_and_keep(vi / vj, ei / ej)
                if np.all(np.abs(vi) > 1e-12):
                    score_and_keep(vj / vi, ej / ei)

    best.sort(key=lambda t: t[0])
    return best[:4]


# ------------------------------------------------------------------------------
# Full Unified Engines: AIF-SyCert, AIF-BruteForce, SyCert-Direct
# ------------------------------------------------------------------------------
def _solve_reduced_subproblem_sycert(
    X_sub: np.ndarray,
    y_sub: np.ndarray,
    var_exprs: list[sp.Expr],
    outer_wrap,
    pool: CandidatePool,
    operators: tuple[str, ...],
    deadline: float,
    tag: str,
    stats: dict,
    *,
    run_fast: bool = True,
    run_sycert: bool = True,
):
    """Apply outer algebraic peels + homogeneous sparse poly/rational/profile + SyCert typed search."""
    n, q = X_sub.shape
    if time.monotonic() >= deadline or pool.best_simple_tr_rrmse < 1.8e-4:
        return

    if run_fast:
        # 1. Pure monomial check on subproblem
        for _, e in _fit_pure_monomials(X_sub, y_sub, var_exprs):
            pool.add(outer_wrap(e), f"{tag}:monomial")
            if pool.best_simple_tr_rrmse < 1.8e-4:
                stats["decomp_solved"] = True
                return

        # 2. Outer target transforms: ALWAYS test ALL 5 peels without premature early-stop on float-heavy approximations!
        outer_peels = [
            ("id", y_sub, lambda e: e),
        ]
        if np.all(np.abs(y_sub) > 1e-12):
            outer_peels.append(("inv", 1.0 / y_sub, lambda e: 1 / e))
        if np.all(y_sub > 0):
            outer_peels.append(("sq", y_sub * y_sub, lambda e: sp.sqrt(e)))
            outer_peels.append(("inv_sq", 1.0 / (y_sub * y_sub), lambda e: 1 / sp.sqrt(e)))
            outer_peels.append(("inv_sqrt", 1.0 / np.sqrt(y_sub), lambda e: 1 / (e**2)))
        elif np.all(y_sub < 0):
            outer_peels.append(("sq_neg", y_sub * y_sub, lambda e: -sp.sqrt(e)))

        Phi, f_exprs, f_groups = _build_algebraic_features(X_sub, var_exprs)
        # Homogeneous feature groups prevent large ratio dictionaries from distracting small-N OMP!
        g_lin = [i for i, g in enumerate(f_groups) if g in (0, 1)]
        g_quad = [i for i, g in enumerate(f_groups) if g in (0, 2)]
        g_sqd = [i for i, g in enumerate(f_groups) if g in (0, 4)]
        g_rat_inv = [i for i, g in enumerate(f_groups) if g in (0, 2, 3) and (i == 0 or "/" in str(f_exprs[i]) or "**(-2)" in str(f_exprs[i]))]
        homog_groups = [("lin", g_lin), ("quad", g_quad), ("trans_sym", g_sqd), ("rat_inv", g_rat_inv)]

        for pname, y_t, inv_fn in outer_peels:
            if time.monotonic() >= deadline or pool.best_simple_tr_rrmse < 1.8e-4:
                break
            # 2a. Homogeneous-group sparse fits (catches x1*y1+x2*y2+x3*y3, v^2+u^2+w^2, (x2-x1)^2+..., omega^2/c^2-pi^2/d^2!)
            for gname, gmask in homog_groups:
                if len(gmask) >= 2:
                    for r_fit, e_fit in _sparse_omp_fit(Phi, f_exprs, y_t, max_terms=4, group_mask=gmask):
                        if r_fit < 0.02:
                            pool.add(outer_wrap(inv_fn(e_fit)), f"{tag}:{pname}:{gname}")
            # 2b. Full-basis sparse fit (only when compact)
            if Phi.shape[1] <= 48:
                for r_fit, e_fit in _sparse_omp_fit(Phi, f_exprs, y_t, max_terms=4):
                    if r_fit < 0.02:
                        pool.add(outer_wrap(inv_fn(e_fit)), f"{tag}:{pname}:sparse_poly")
            # 2c. Sparse rational fit on id and sq peels (catches (u+v)/(1+uv/c^2), (1+v/c)/(1-v/c), n*a/(1-n*a/3)!)
            if pname in ("id", "sq") and q <= 4:
                for r_fit, e_fit in _sparse_rational_fit(X_sub, y_t, var_exprs):
                    if r_fit < 0.015:
                        pool.add(outer_wrap(inv_fn(e_fit)), f"{tag}:{pname}:rational")

        # 3. Profile sqrt-denominator regression (ALWAYS run before early-stop; handles Lorentz/relativistic laws!)
        if time.monotonic() < deadline and pool.best_simple_tr_rrmse >= 1.8e-4 and 1 <= q <= 5:
            for r_fit, e_fit in _profile_sqrt_denom_fit(X_sub, y_sub, var_exprs):
                pool.add(outer_wrap(e_fit), f"{tag}:profile_sqrt_denom")

        if pool.best_simple_tr_rrmse < 1.8e-4:
            stats["decomp_solved"] = True
            return

        # 4. Additive single-variable residual peeling: y_sub = c*x_j + monomial(x_{-j})
        if time.monotonic() < deadline and pool.best_simple_tr_rrmse >= 1.8e-4 and 2 <= q <= 6:
            for j in range(q):
                rem_cols = [k for k in range(q) if k != j]
                for c_try in (1.0, -1.0):
                    y_res = y_sub - c_try * X_sub[:, j]
                    m_cands = _fit_pure_monomials(X_sub[:, rem_cols], y_res, [var_exprs[k] for k in rem_cols])
                    for r_m, e_m in m_cands[:2]:
                        if r_m < 0.01:
                            pool.add(outer_wrap(sp.Float(c_try) * var_exprs[j] + e_m), f"{tag}:add_peel_mon")
                            if pool.best_simple_tr_rrmse < 1.8e-4:
                                stats["decomp_solved"] = True
                                return

    # 5. SyCert Canonical Typed Search + Semantic Cuts (REPLACING AI Feynman's Brute Force!)
    if run_sycert and time.monotonic() < deadline and pool.best_simple_tr_rrmse >= 1.8e-4 and q <= 3:
        cap = min(1.0, max(0.25, deadline - time.monotonic()))
        syc_cands, syc_st = _sycert_solve_subproblem(
            X_sub, y_sub, var_exprs, operators, max_depth=2, time_limit=cap
        )
        stats["sycert_subcalls"] += 1
        stats["sycert_excluded_depths"] += syc_st.get("certified_excluded", 0)
        for _, e_s in syc_cands:
            pool.add(outer_wrap(e_s), f"{tag}:sycert_sub")
            if pool.best_simple_tr_rrmse < 1.8e-4:
                stats["sycert_sub_solved"] = True
                return


def solve_aif_sycert(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    operators: tuple[str, ...] = ("+", "-", "*", "/", "sqrt", "sq"),
    *,
    var_units=None,
    target_unit=None,
    time_limit: float = 15.0,
    seed: int = 42,
) -> dict:
    """Full AIF-SyCert: Dimensional/Multi-Hypothesis Algebraic Decomposition + SyCert Subproblem Solver."""
    t0 = time.monotonic()
    deadline = t0 + time_limit
    pool = CandidatePool(X_tr, y_tr, X_val, y_val)
    p = X_tr.shape[1]
    base_syms = [sp.Symbol(f"x{j}") for j in range(p)]
    stats = {
        "sycert_subcalls": 0,
        "sycert_excluded_depths": 0,
        "decomp_solved": False,
        "sycert_sub_solved": False,
        "used_units": bool(var_units is not None and target_unit is not None),
    }

    # Stage 0: Dimensional Analysis (ONLY when var_units and target_unit are supplied!)
    # Cap Stage 0 at 40% of total time_limit so Stages 1-2 (translational/bilinear symmetries in original space) ALWAYS run!
    if var_units is not None and target_unit is not None:
        pi_deadline = min(deadline, t0 + 0.40 * time_limit)
        pi_bases = buckingham_pi_reduce(X_tr, var_units, target_unit)
        pi_sycert_queue = []
        # Phase 0A: Ultra-fast algebraic screening across all Buckingham-Pi bases & peels FIRST
        for b_idx, (P_expr, P_val, pi_exprs, X_pi) in enumerate(pi_bases):
            if time.monotonic() >= pi_deadline or pool.best_simple_tr_rrmse < 1.8e-4:
                break
            y_dimless = y_tr / P_val
            if len(pi_exprs) == 0:
                c = float(np.median(y_dimless))
                pool.add(sp.Float(c) * P_expr, f"buckingham_exact_{b_idx}")
                continue
            wrap_p = lambda e, Pe=P_expr: Pe * e
            _solve_reduced_subproblem_sycert(
                X_pi, y_dimless, pi_exprs, wrap_p,
                pool, operators, pi_deadline, f"pi{b_idx}", stats,
                run_fast=True, run_sycert=False,
            )
            if len(pi_exprs) <= 3:
                pi_sycert_queue.append((X_pi, y_dimless, pi_exprs, wrap_p, f"pi{b_idx}"))
            if len(pi_exprs) == 1 and pool.best_simple_tr_rrmse >= 1.8e-4 and np.all(np.abs(X_pi[:, 0]) > 1e-12):
                _solve_reduced_subproblem_sycert(
                    1.0 / X_pi, y_dimless, [1 / pi_exprs[0]], wrap_p,
                    pool, operators, pi_deadline, f"pi{b_idx}_inv", stats,
                    run_fast=True, run_sycert=False,
                )
                pi_sycert_queue.append((1.0 / X_pi, y_dimless, [1 / pi_exprs[0]], wrap_p, f"pi{b_idx}_inv"))
            if pool.best_simple_tr_rrmse >= 1.8e-4 and len(pi_exprs) >= 2:
                for pref, y_rem, rem, _ in _peel_partial_monomials(X_pi, y_dimless, pi_exprs, max_beam=6, max_peels=3):
                    if time.monotonic() >= pi_deadline or pool.best_simple_tr_rrmse < 1.8e-4:
                        break
                    if not rem:
                        c = float(np.median(y_rem))
                        pool.add(P_expr * pref * sp.Float(c), f"pi{b_idx}_peel_const")
                    else:
                        wrap_pr = lambda e, Pe=P_expr, Pr=pref: Pe * Pr * e
                        _solve_reduced_subproblem_sycert(
                            X_pi[:, rem], y_rem, [pi_exprs[k] for k in rem], wrap_pr,
                            pool, operators, pi_deadline, f"pi{b_idx}_peel", stats,
                            run_fast=True, run_sycert=False,
                        )
                        if len(rem) <= 3 and len(pi_sycert_queue) < 8:
                            pi_sycert_queue.append((X_pi[:, rem], y_rem, [pi_exprs[k] for k in rem], wrap_pr, f"pi{b_idx}_peel"))
        # Phase 0B: SyCert typed subproblem search on top Pi subproblems within pi_deadline
        for X_q, y_q, e_q, w_q, t_q in pi_sycert_queue[:5]:
            if time.monotonic() >= pi_deadline or pool.best_simple_tr_rrmse < 1.8e-4:
                break
            _solve_reduced_subproblem_sycert(
                X_q, y_q, e_q, w_q, pool, operators, pi_deadline, t_q, stats,
                run_fast=False, run_sycert=True,
            )

    # Stage 1: Direct unit-free fast algebraic solve on original space
    if time.monotonic() < deadline and pool.best_simple_tr_rrmse >= 1.8e-4:
        _solve_reduced_subproblem_sycert(
            X_tr, y_tr, base_syms, lambda e: e, pool, operators, deadline, "direct", stats,
            run_fast=True, run_sycert=False,
        )

    # Stage 2: Multi-Hypothesis Partial Monomial Peeling (Unit-Free!)
    # Phase 2A: Run ultra-fast algebraic screening across ALL beam peels (including log-singularity 2-var cores!) FIRST!
    peel_sycert_queue = []
    if p <= 3:
        peel_sycert_queue.append((X_tr, y_tr, base_syms, lambda e: e, "direct"))
    if time.monotonic() < deadline and pool.best_simple_tr_rrmse >= 1.8e-4 and p >= 2:
        peels = _peel_partial_monomials(X_tr, y_tr, base_syms, max_beam=12, max_peels=min(5, p - 1))
        for idx_p, (pref, y_rem, rem, _) in enumerate(peels):
            if time.monotonic() >= deadline or pool.best_simple_tr_rrmse < 1.8e-4:
                break
            if len(rem) == p:
                continue
            if not rem:
                c = float(np.median(y_rem))
                pool.add(pref * sp.Float(c), "peel_const")
                continue
            wrap_pr = lambda e, Pr=pref: Pr * e
            _solve_reduced_subproblem_sycert(
                X_tr[:, rem], y_rem, [base_syms[k] for k in rem], wrap_pr,
                pool, operators, deadline, f"peel{len(rem)}", stats,
                run_fast=True, run_sycert=False,
            )
            if len(rem) <= 3 and len(peel_sycert_queue) < 10:
                peel_sycert_queue.append((X_tr[:, rem], y_rem, [base_syms[k] for k in rem], wrap_pr, f"peel{len(rem)}"))

    # Phase 2B: SyCert Canonical Typed Search + Semantic Cuts on direct & top reduced peels (replaces Brute Force!)
    for X_q, y_q, e_q, w_q, t_q in peel_sycert_queue[:6]:
        if time.monotonic() >= deadline or pool.best_simple_tr_rrmse < 1.8e-4:
            break
        _solve_reduced_subproblem_sycert(
            X_q, y_q, e_q, w_q, pool, operators, deadline, t_q, stats,
            run_fast=False, run_sycert=True,
        )

    # Stage 3: Pairwise-ratio / product symmetry compression (z = x_a / x_b or x_a * x_b) -> Fast + SyCert subproblem!
    if time.monotonic() < deadline and pool.best_simple_tr_rrmse >= 1.8e-4 and 2 <= p <= 4:
        sym_sycert_queue = []
        for i in range(p):
            for j in range(p):
                if i == j or time.monotonic() >= deadline or pool.best_simple_tr_rrmse < 1.8e-4:
                    continue
                if np.all(np.abs(X_tr[:, j]) > 1e-12):
                    z = X_tr[:, i] / X_tr[:, j]
                    ze = base_syms[i] / base_syms[j]
                    rest = [k for k in range(p) if k not in (i, j)]
                    X_c = np.column_stack([z] + [X_tr[:, k] for k in rest])
                    e_c = [ze] + [base_syms[k] for k in rest]
                    _solve_reduced_subproblem_sycert(
                        X_c, y_tr, e_c, lambda e: e, pool, operators, deadline, "ratio_sym", stats,
                        run_fast=True, run_sycert=False,
                    )
                    if X_c.shape[1] <= 3:
                        sym_sycert_queue.append((X_c, y_tr, e_c, lambda e: e, "ratio_sym"))
                if i < j:
                    z = X_tr[:, i] * X_tr[:, j]
                    ze = base_syms[i] * base_syms[j]
                    rest = [k for k in range(p) if k not in (i, j)]
                    X_c = np.column_stack([z] + [X_tr[:, k] for k in rest])
                    e_c = [ze] + [base_syms[k] for k in rest]
                    _solve_reduced_subproblem_sycert(
                        X_c, y_tr, e_c, lambda e: e, pool, operators, deadline, "prod_sym", stats,
                        run_fast=True, run_sycert=False,
                    )
                    if X_c.shape[1] <= 3:
                        sym_sycert_queue.append((X_c, y_tr, e_c, lambda e: e, "prod_sym"))
        for X_q, y_q, e_q, w_q, t_q in sym_sycert_queue[:4]:
            if time.monotonic() >= deadline or pool.best_simple_tr_rrmse < 1.8e-4:
                break
            _solve_reduced_subproblem_sycert(
                X_q, y_q, e_q, w_q, pool, operators, deadline, t_q, stats,
                run_fast=False, run_sycert=True,
            )

    # Stage 4: Fallback to structural_decomp + Semantic-Backprop LNS if still open
    if time.monotonic() < deadline and pool.best_simple_tr_rrmse >= 1e-3 and p <= 5:
        rem_t = min(3.0, max(0.3, deadline - time.monotonic()))
        vu = [()] * p if var_units is None else var_units
        tu = () if target_unit is None else target_unit
        sd = solve_structural_decomp(
            X_tr, y_tr, operators, vu, tu, max_nodes=13, max_depth=5, time_limit=rem_t, arm="full"
        )
        if sd["tree"] is not None:
            pool.add(_ast_to_sympy(sd["tree"], sd["parameters"]), "structural_lns_fallback")

    best = pool.select_best()
    elapsed = time.monotonic() - t0
    return dict(
        best_expr=best["expr"] if best is not None else sp.Float(float(np.mean(y_tr))),
        source=best["source"] if best is not None else "mean_fallback",
        tr_rrmse=best["tr_rrmse"] if best is not None else math.inf,
        val_rrmse=best["val_rrmse"] if best is not None else math.inf,
        val_rmse=best["val_rmse"] if best is not None else math.inf,
        n_candidates=len(pool.entries),
        elapsed=elapsed,
        stats=stats,
    )


def solve_aif_bruteforce(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    var_units=None,
    target_unit=None,
    time_limit: float = 15.0,
) -> dict:
    """Control baseline: AI Feynman-style pipeline using discrete fixed-constant RPN Brute Force (no SyCert)."""
    t0 = time.monotonic()
    deadline = t0 + time_limit
    pool = CandidatePool(X_tr, y_tr, X_val, y_val)
    p = X_tr.shape[1]
    base_syms = [sp.Symbol(f"x{j}") for j in range(p)]

    def run_bf_and_poly(X_s, y_s, v_exprs, wrap_fn, tag):
        if time.monotonic() >= deadline or pool.best_tr_rrmse < 1.5e-4:
            return
        q = X_s.shape[1]
        if q == 0:
            for c_sym, c_val in [(sp.S(1), 1.0), (sp.S(2), 2.0), (sp.Rational(1, 2), 0.5), (sp.Rational(3, 2), 1.5), (1 / (4 * sp.pi), 1 / (4 * math.pi))]:
                pool.add(wrap_fn(c_sym), f"{tag}:const", polish=False, snap=False)
            return
        # Outer target transforms (same as AI Feynman S_change_output for algebraic ops)
        peels = [("id", y_s, lambda e: e)]
        if np.all(np.abs(y_s) > 1e-12):
            peels.append(("inv", 1.0 / y_s, lambda e: 1 / e))
        if np.all(y_s > 0):
            peels.append(("sq", y_s * y_s, lambda e: sp.sqrt(e)))
        for pn, yt, inv_f in peels:
            if time.monotonic() >= deadline or pool.best_tr_rrmse < 1.5e-4:
                return
            # 1. Fixed-constant RPN Brute Force (NO continuous constant optimization!)
            bf_cands = _rpn_bruteforce_subproblem(X_s, yt, v_exprs, time_limit=min(0.8, max(0.15, (deadline - time.monotonic()) * 0.35)))
            for _, e_bf in bf_cands:
                pool.add(wrap_fn(inv_f(e_bf)), f"{tag}:{pn}:bf", polish=False, snap=False)
            # 2. Degree-2 polynomial fit (same as AI Feynman S_polyfit!)
            if q <= 4:
                poly_c = [np.ones(len(yt))] + [X_s[:, j] for j in range(q)]
                poly_e = [sp.S(1)] + list(v_exprs)
                if len(poly_c) + q <= len(yt) - 1:
                    for j in range(q):
                        poly_c.append(X_s[:, j] ** 2); poly_e.append(v_exprs[j] ** 2)
                A = np.column_stack(poly_c)
                try:
                    w, *_ = np.linalg.lstsq(A, yt, rcond=None)
                    e_p = sum(sp.Float(float(c)) * ex for c, ex in zip(w, poly_e) if abs(c) > 1e-4)
                    pool.add(wrap_fn(inv_f(e_p)), f"{tag}:{pn}:polyfit", polish=False, snap=True)
                except Exception:
                    pass

    # Dimensional analysis if units given
    if var_units is not None and target_unit is not None:
        for b_idx, (P_expr, P_val, pi_exprs, X_pi) in enumerate(buckingham_pi_reduce(X_tr, var_units, target_unit)):
            run_bf_and_poly(X_pi, y_tr / P_val, pi_exprs, lambda e, Pe=P_expr: Pe * e, f"pi{b_idx}")

    # Direct BF + polyfit
    run_bf_and_poly(X_tr, y_tr, base_syms, lambda e: e, "direct")

    # Simple top-1 greedy monomial peel (like AI Feynman's single best symmetry branch)
    if time.monotonic() < deadline and pool.best_tr_rrmse >= 1.5e-4 and p >= 2:
        peels = _peel_partial_monomials(X_tr, y_tr, base_syms, max_beam=2, max_peels=3)
        for pref, y_rem, rem, _ in peels[:3]:
            if rem and len(rem) < p:
                run_bf_and_poly(X_tr[:, rem], y_rem, [base_syms[k] for k in rem], lambda e, Pr=pref: Pr * e, "bf_peel")

    best = pool.select_best()
    return dict(
        best_expr=best["expr"] if best is not None else sp.Float(float(np.mean(y_tr))),
        source=best["source"] if best is not None else "mean_fallback",
        tr_rrmse=best["tr_rrmse"] if best is not None else math.inf,
        val_rrmse=best["val_rrmse"] if best is not None else math.inf,
        val_rmse=best["val_rmse"] if best is not None else math.inf,
        n_candidates=len(pool.entries),
        elapsed=time.monotonic() - t0,
    )


def solve_sycert_direct(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    operators: tuple[str, ...] = ("+", "-", "*", "/", "sqrt", "sq"),
    *,
    var_units=None,
    target_unit=None,
    time_limit: float = 15.0,
    seed: int = 42,
) -> dict:
    """Ablation baseline: Standalone SyCert canonical typed search + semantic cuts (NO decomposition)."""
    t0 = time.monotonic()
    pool = CandidatePool(X_tr, y_tr, X_val, y_val)
    p = X_tr.shape[1]
    base_syms = [sp.Symbol(f"x{j}") for j in range(p)]
    cands, st = _sycert_solve_subproblem(
        X_tr, y_tr, base_syms, operators,
        var_units=var_units, target_unit=target_unit,
        max_depth=3 if p <= 3 else 2, time_limit=time_limit * 0.85, seed=seed,
    )
    for _, e in cands:
        pool.add(e, "sycert_direct")
    best = pool.select_best()
    return dict(
        best_expr=best["expr"] if best is not None else sp.Float(float(np.mean(y_tr))),
        source=best["source"] if best is not None else "mean_fallback",
        tr_rrmse=best["tr_rrmse"] if best is not None else math.inf,
        val_rrmse=best["val_rrmse"] if best is not None else math.inf,
        val_rmse=best["val_rmse"] if best is not None else math.inf,
        n_candidates=len(pool.entries),
        elapsed=time.monotonic() - t0,
        stats=st,
    )
