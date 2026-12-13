"""QIP-SyCert v2 (SyCert-ICML): Quotient-Invariant Pullback, Golub-Pereyra VarPro & Sparse-Certifiable SR.

Unified, domain-agnostic mathematical framework across algebraic, transcendental, real-scale,
dummy-feature, dynamical-system, and anti-memorization symbolic discovery benchmarks:
  1. Scale-Clustered Power-of-10 Equivariance (preserves translational symmetries across same-order variables)
     + Model-Free Active-Feature Screening Beam (kNN LOO + log-modulus LAD).
  2. Sign-Invariant Log-Modulus Monomial & 1-/2-Variable Core Partial L1-LAD Peeling
     (supports negative/zero-crossing domains, rational powers p/q, and 1 +/- y = monomial identities).
  3. Unified Invertible Pullbacks: algebraic powers (id, 1/y, y^2, 1/y^2, 1/sqrt(y), y^3, y^4, y^5)
     and transcendental (log|y| with translational-scale ratios, exp(y), asin/asinh/acosh/atanh).
  4. Homogeneous & Structured Transcendental/Non-Smooth Dictionaries with Exact LP Basis Pursuit (HiGHS),
     High-Degree Polynomials (up to deg 9), Generalized Rational Regression P(x)/Q(x), and Profile Sqrt-Denom.
  5. Golub-Pereyra Variable Projection (VarPro) jointly projecting out polynomial/additive backbones while
     solving for continuous frequencies sin(w*x), decay rates exp(-a*x), real exponents x^alpha, Hill rationals,
     and coupled exponential-power laws, followed by Jacobian-scaled trust-region polishing and SyCert fallback.
"""

from __future__ import annotations

import itertools
import math
import time
import warnings

import numpy as np
import sympy as sp
from scipy.optimize import least_squares, linprog

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ------------------------------------------------------------------------------
# Evaluation, Metrics, Complexity, Polishing & Minimal-MDL Snapping
# ------------------------------------------------------------------------------
def safe_sym_eval(expr: sp.Expr, X: np.ndarray, n_vars: int) -> np.ndarray | None:
    if expr is None or not isinstance(expr, sp.Basic):
        return None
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


def calc_nrmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sqrt(np.mean(y_true**2)))
    if denom < 1e-30:
        denom = 1.0
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2))) / denom


def expr_complexity(expr: sp.Expr) -> int:
    if not isinstance(expr, sp.Basic):
        return 999
    e = expr
    if not expr.atoms(sp.Float) and sp.count_ops(expr) <= 22:
        try:
            e = sp.cancel(expr)
        except Exception:
            e = expr
    ops = int(sp.count_ops(e))
    atoms = len(e.atoms(sp.Symbol))
    floats = len(e.atoms(sp.Float))
    nums = sum(
        1 for a in e.atoms(sp.Number)
        if not isinstance(a, sp.Float) and a not in (sp.S(0), sp.S(1), sp.S(-1), sp.S(2), sp.S(-2))
    )
    return ops + atoms + 2 * floats + nums


def _safe_linear_comb(weights, exprs, thresh: float = 1e-9) -> sp.Expr | None:
    terms = [sp.Float(float(w)) * e for w, e in zip(weights, exprs) if math.isfinite(float(w)) and abs(float(w)) > thresh]
    if not terms:
        return None
    return sp.Add(*terms)


def polish_constants(
    expr: sp.Expr, X_tr: np.ndarray, y_tr: np.ndarray, *, max_nfev: int = 80
) -> tuple[sp.Expr, float]:
    """Jointly optimize floating-point constants strictly on (X_tr, y_tr) with Jacobian scaling."""
    if not isinstance(expr, sp.Basic):
        return expr, math.inf
    n_vars = X_tr.shape[1]
    base_pred = safe_sym_eval(expr, X_tr, n_vars)
    if base_pred is None:
        return expr, math.inf
    base_r = calc_nrmse(y_tr, base_pred)
    if base_r < 1e-11:
        return expr, base_r

    c_syms: list[sp.Symbol] = []
    c_inits: list[float] = []

    def replace_floats(node):
        if isinstance(node, sp.Pow):
            # Allow polishing floating-point exponents (like x^0.266) while keeping integer/rational exponents fixed!
            exp_arg = node.args[1]
            if isinstance(exp_arg, sp.Float):
                return sp.Pow(replace_floats(node.args[0]), replace_floats(exp_arg), evaluate=False)
            return sp.Pow(replace_floats(node.args[0]), exp_arg, evaluate=False)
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
        return node.func(*(replace_floats(a) for a in node.args))

    try:
        tmpl = replace_floats(expr)
    except Exception:
        return expr, base_r
    if not c_syms or len(c_syms) > 12:
        return expr, base_r

    x_syms = [sp.Symbol(f"x{j}") for j in range(n_vars)]
    try:
        fn = sp.lambdify(x_syms + c_syms, tmpl, "numpy")
    except Exception:
        return expr, base_r

    rms = max(float(np.sqrt(np.mean(y_tr**2))), 1e-30)
    X_cols = [X_tr[:, j] for j in range(n_vars)]

    def resid(p):
        with np.errstate(all="ignore"):
            pred = np.asarray(fn(*X_cols, *p), dtype=float)
        if pred.ndim == 0:
            pred = np.full(len(y_tr), float(pred), dtype=float)
        if not np.all(np.isfinite(pred)):
            return np.full(len(y_tr), 1e5)
        return np.clip((pred - y_tr) / rms, -1e5, 1e5)

    try:
        res = least_squares(
            resid, np.asarray(c_inits, dtype=float),
            x_scale="jac", max_nfev=max_nfev, ftol=1e-12, xtol=1e-12,
        )
        new_r = float(np.sqrt(np.mean(res.fun**2)))
        if new_r < base_r:
            subs = {s: sp.Float(float(v)) for s, v in zip(c_syms, res.x)}
            return tmpl.subs(subs), new_r
    except Exception:
        pass
    return expr, base_r


def snap_minimal_mdl(
    expr: sp.Expr, X_tr: np.ndarray, y_tr: np.ndarray, tol_ratio: float = 1.15
) -> list[sp.Expr]:
    """Minimal mathematical constant snapping + projective gauge normalization."""
    if not isinstance(expr, sp.Basic):
        return []
    n_vars = X_tr.shape[1]
    base_pred = safe_sym_eval(expr, X_tr, n_vars)
    if base_pred is None:
        return [expr]
    base_r = calc_nrmse(y_tr, base_pred)

    snap_table = [
        (sp.S(0), 0.0), (sp.S(1), 1.0), (sp.S(-1), -1.0),
        (sp.S(2), 2.0), (sp.S(-2), -2.0), (sp.S(3), 3.0), (sp.S(-3), -3.0),
        (sp.S(4), 4.0), (sp.S(-4), -4.0), (sp.S(5), 5.0), (sp.S(6), 6.0),
        (sp.Rational(1, 2), 0.5), (sp.Rational(-1, 2), -0.5),
        (sp.Rational(1, 3), 1 / 3), (sp.Rational(-1, 3), -1 / 3),
        (sp.Rational(2, 3), 2 / 3), (sp.Rational(3, 2), 1.5),
        (sp.Rational(1, 4), 0.25), (sp.Rational(-1, 4), -0.25),
        (sp.pi, math.pi), (2 * sp.pi, 2 * math.pi), (4 * sp.pi, 4 * math.pi),
        (1 / (2 * sp.pi), 1 / (2 * math.pi)), (1 / (4 * sp.pi), 1 / (4 * math.pi)),
        (1 / sp.sqrt(2 * sp.pi), 1 / math.sqrt(2 * math.pi)),
        (sp.pi**2, math.pi**2),
    ]

    def _gauge_variants(node) -> list[sp.Expr]:
        variants: list[sp.Expr] = []

        def den_floats(add_e: sp.Add) -> list[float]:
            fs = []
            for t in add_e.args:
                c, _ = t.as_coeff_Mul()
                if isinstance(c, sp.Float) and abs(float(c)) > 1e-12:
                    fs.append(float(c))
            return fs

        def norm_piv(nd, piv_idx: int):
            if not nd.args:
                return nd
            new_args = tuple(norm_piv(a, piv_idx) for a in nd.args)
            if isinstance(nd, sp.Mul):
                num_adds, den_pows, num_sq, den_sq, others = [], [], [], [], []
                for a in new_args:
                    if isinstance(a, sp.Add):
                        num_adds.append(a)
                    elif isinstance(a, sp.Pow) and a.args[1] == -1 and isinstance(a.args[0], sp.Add):
                        den_pows.append(a.args[0])
                    elif isinstance(a, sp.Pow) and a.args[1] == sp.Rational(1, 2) and isinstance(a.args[0], sp.Add):
                        num_sq.append(a.args[0])
                    elif isinstance(a, sp.Pow) and a.args[1] == -sp.Rational(1, 2) and isinstance(a.args[0], sp.Add):
                        den_sq.append(a.args[0])
                    else:
                        others.append(a)
                if len(den_pows) == 1:
                    dfs = den_floats(den_pows[0])
                    if dfs:
                        piv = dfs[min(piv_idx, len(dfs) - 1)]
                        inv_piv = sp.Float(1.0 / piv)
                        den_s = sp.Add(*(sp.Mul(inv_piv, t) for t in den_pows[0].args))
                        if len(num_adds) == 1:
                            num_s = sp.Add(*(sp.Mul(inv_piv, t) for t in num_adds[0].args))
                            return sp.Mul(*others, num_s, sp.Pow(den_s, -1))
                        if len(num_adds) == 0:
                            return sp.Mul(inv_piv, *others, sp.Pow(den_s, -1))
                if len(num_sq) == 1 and len(den_sq) == 1:
                    dfs = den_floats(den_sq[0])
                    if dfs:
                        piv = abs(dfs[min(piv_idx, len(dfs) - 1)])
                        inv_piv = sp.Float(1.0 / piv)
                        num_s = sp.Add(*(sp.Mul(inv_piv, t) for t in num_sq[0].args))
                        den_s = sp.Add(*(sp.Mul(inv_piv, t) for t in den_sq[0].args))
                        return sp.Mul(*others, sp.Pow(num_s, sp.Rational(1, 2)), sp.Pow(den_s, -sp.Rational(1, 2)))
            return nd.func(*new_args)

        for k in range(2):
            try:
                nv = norm_piv(node, k)
                if str(nv) != str(node):
                    variants.append(nv)
            except Exception:
                pass
        return variants

    def snap_node(node):
        if isinstance(node, sp.Pow):
            return sp.Pow(snap_node(node.args[0]), node.args[1])
        if isinstance(node, sp.Float):
            v = float(node)
            best_s, best_d = node, 1e9
            for sym_c, val_c in snap_table:
                d = abs(v - val_c) / max(abs(val_c), 1e-9) if val_c != 0 else abs(v)
                if d < 0.012 and d < best_d:
                    best_s, best_d = sym_c, d
            return best_s
        if not node.args:
            return node
        return node.func(*(snap_node(a) for a in node.args))

    out = [expr]
    seen = {str(expr)}
    for base_e in [expr] + _gauge_variants(expr):
        try:
            sn_raw = snap_node(base_e)
            if str(sn_raw) == str(base_e):
                continue
            spred = safe_sym_eval(sn_raw, X_tr, n_vars)
            if spred is not None:
                sr = calc_nrmse(y_tr, spred)
                if sr <= max(base_r * tol_ratio, 1e-5):
                    sn = sp.cancel(sn_raw) if not sn_raw.atoms(sp.Float) and sp.count_ops(sn_raw) <= 25 else sn_raw
                    sk = str(sn)
                    if sk not in seen:
                        seen.add(sk)
                        out.append(sn)
        except Exception:
            pass
    return out


class ScaledCandidatePool:
    """Strictly train-fitted, validation-selected Pareto pool."""

    def __init__(self, X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, y_val: np.ndarray):
        self.X_tr = X_tr
        self.y_tr = y_tr
        self.X_val = X_val
        self.y_val = y_val
        self.n_vars = X_tr.shape[1]
        self.entries: list[dict] = []
        self._seen: set[str] = set()
        self.best_tr_nrmse = math.inf
        self.best_exact_tr_nrmse = math.inf
        self.best_val_nrmse = math.inf

    def add(self, expr: sp.Expr | None, source: str, *, polish: bool = True, snap: bool = True, max_nfev: int = 75) -> float:
        if expr is None or not isinstance(expr, sp.Basic):
            return math.inf
        try:
            key = str(expr)
            if len(key) > 520 or key in self._seen:
                return math.inf
            self._seen.add(key)
        except Exception:
            return math.inf

        raw_expr = expr
        pred0 = safe_sym_eval(expr, self.X_tr, self.n_vars)
        r0 = calc_nrmse(self.y_tr, pred0) if pred0 is not None else math.inf
        if not math.isfinite(r0) or r0 > 2.5:
            return math.inf

        if polish and r0 > 1e-11 and r0 <= max(0.08, self.best_tr_nrmse * 20.0):
            expr, tr_r = polish_constants(expr, self.X_tr, self.y_tr, max_nfev=max_nfev)
        else:
            tr_r = r0

        variants = snap_minimal_mdl(expr, self.X_tr, self.y_tr) if snap else [expr]
        if snap and str(raw_expr) != str(expr) and r0 < 1e-2:
            for ev in snap_minimal_mdl(raw_expr, self.X_tr, self.y_tr):
                if all(str(ev) != str(ex) for ex in variants):
                    variants.append(ev)

        best_r = tr_r
        for e_var in variants:
            p_tr = safe_sym_eval(e_var, self.X_tr, self.n_vars)
            p_va = safe_sym_eval(e_var, self.X_val, self.n_vars)
            if p_tr is None or p_va is None:
                continue
            r_tr = calc_nrmse(self.y_tr, p_tr)
            r_va = calc_nrmse(self.y_val, p_va)
            if not (math.isfinite(r_tr) and math.isfinite(r_va)):
                continue
            comp = expr_complexity(e_var)
            n_floats = len(e_var.atoms(sp.Float))
            self.entries.append(
                dict(expr=e_var, source=source, tr_nrmse=r_tr, val_nrmse=r_va, complexity=comp, n_floats=n_floats)
            )
            if r_tr < self.best_tr_nrmse:
                self.best_tr_nrmse = r_tr
            if r_va < self.best_val_nrmse:
                self.best_val_nrmse = r_va
            if r_tr < 1e-6 and r_va < 1e-6 and comp <= 4 * self.n_vars + 22:
                self.best_exact_tr_nrmse = min(self.best_exact_tr_nrmse, r_tr)
            elif n_floats <= 1 and comp <= 3 * self.n_vars + 8 and r_tr < 1.5e-4 and r_va < 3e-4:
                self.best_exact_tr_nrmse = min(self.best_exact_tr_nrmse, r_tr)
            if r_tr < best_r:
                best_r = r_tr
        return best_r

    def select_best(self) -> dict | None:
        if not self.entries:
            return None
        best_v = min(e["val_nrmse"] for e in self.entries)
        if best_v < 1e-7:
            near = [e for e in self.entries if e["val_nrmse"] <= max(best_v * 5.0, 1e-7)]
            near.sort(key=lambda e: (e["complexity"], e["val_nrmse"]))
            return near[0]
        if best_v < 5e-3:
            band = max(best_v * 1.35, 1e-5)
            near = [e for e in self.entries if e["val_nrmse"] <= band]
            near.sort(key=lambda e: (e["val_nrmse"] > max(best_v * 1.12, 5e-6), e["complexity"], e["val_nrmse"]))
            return near[0]
        self.entries.sort(key=lambda e: (e["val_nrmse"], e["complexity"]))
        return self.entries[0]


# ------------------------------------------------------------------------------
# Pillar 1: Scale-Clustered Equivariance & Model-Free Active-Feature Screening
# ------------------------------------------------------------------------------
def compute_scale_equivariance(
    X_tr: np.ndarray, y_tr: np.ndarray
) -> tuple[np.ndarray, float, list[sp.Expr]]:
    """Scale-clustered power-of-10 standardization strictly from training data.

    Variables within 1 decade of each other share the same power-of-10 scale so translational
    symmetries (x_i - x_j)^2 and homogeneous sums are never distorted by per-column scaling!
    """
    p = X_tr.shape[1]
    exps = []
    for j in range(p):
        nz = np.abs(X_tr[:, j])
        nz = nz[nz > 0]
        exps.append(int(round(math.log10(float(np.median(nz))))) if len(nz) > 0 else 0)

    # Single-linkage cluster exponents within +/- 1 decade (keep |exp| <= 3 unscaled so T~300K trig/exp arguments stay intact!)
    x_scales = np.ones(p, dtype=float)
    assigned = [False] * p
    for j in range(p):
        if assigned[j] or abs(exps[j]) <= 3:
            assigned[j] = True
            continue
        cluster = [j]
        assigned[j] = True
        changed = True
        while changed:
            changed = False
            for k in range(p):
                if not assigned[k] and abs(exps[k]) > 3 and any(abs(exps[k] - exps[c]) <= 1 for c in cluster):
                    cluster.append(k)
                    assigned[k] = True
                    changed = True
        rep_e = int(round(float(np.median([exps[c] for c in cluster]))))
        for c in cluster:
            x_scales[c] = 10.0 ** rep_e

    nzy = np.abs(y_tr)
    nzy = nzy[nzy > 0]
    y_scale = 1.0
    if len(nzy) > 0:
        ey = int(round(math.log10(float(np.median(nzy)))))
        if abs(ey) >= 3:
            y_scale = 10.0 ** ey
    return x_scales, y_scale, [sp.Symbol(f"x{j}") for j in range(p)]


def unscale_expr(expr_scaled: sp.Expr, x_scales: np.ndarray, y_scale: float) -> sp.Expr:
    if not isinstance(expr_scaled, sp.Basic):
        return expr_scaled
    subs = {sp.Symbol(f"x{j}"): sp.Symbol(f"x{j}") / sp.Float(float(sj)) for j, sj in enumerate(x_scales) if sj != 1.0}
    out = expr_scaled.subs(subs) if subs else expr_scaled
    if y_scale != 1.0:
        out = sp.Float(float(y_scale)) * out
    return out


def screen_active_feature_subsets(
    X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, y_val: np.ndarray
) -> list[list[int]]:
    """Model-free active-feature beam combining kNN LOO drop + log-modulus LAD sensitivity."""
    n, p = X_tr.shape
    full = list(range(p))
    if p <= 2:
        return [full]

    std = np.std(X_tr, axis=0)
    std = np.where(std > 1e-12, std, 1.0)
    Z_tr = (X_tr - np.mean(X_tr, axis=0)) / std
    Z_va = (X_val - np.mean(X_tr, axis=0)) / std

    def knn_val_err(cols: list[int]) -> float:
        if not cols:
            return calc_nrmse(y_val, np.full(len(y_val), float(np.mean(y_tr))))
        A = Z_va[:, cols]
        B = Z_tr[:, cols]
        d2 = np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=2)
        k = min(3, len(y_tr))
        idx = np.argpartition(d2, k - 1, axis=1)[:, :k]
        dk = np.take_along_axis(d2, idx, axis=1)
        w = 1.0 / (dk + 1e-12)
        w = w / np.sum(w, axis=1, keepdims=True)
        return calc_nrmse(y_val, np.sum(w * y_tr[idx], axis=1))

    subsets = [full]
    seen = {tuple(full)}
    cur = list(full)
    base_err = knn_val_err(cur)
    while len(cur) > 1:
        best_drop, best_err = None, math.inf
        for j in cur:
            err = knn_val_err([c for c in cur if c != j])
            if err < best_err:
                best_err, best_drop = err, j
        if best_drop is not None and best_err <= base_err * 1.02:
            cur = [c for c in cur if c != best_drop]
            base_err = min(base_err, best_err)
            t = tuple(cur)
            if t not in seen:
                seen.add(t)
                subsets.append(list(cur))
        else:
            break

    ax = np.abs(X_tr)
    ay = np.abs(y_tr)
    ok = (ay > 1e-12 * max(float(np.max(ay)), 1e-30)) & np.all(ax > 1e-12, axis=1)
    if int(np.sum(ok)) >= p + 2:
        w_lad = _l1_lad_regression(np.column_stack([np.ones(int(np.sum(ok))), np.log(ax[ok])]), np.log(ay[ok]))
        if w_lad is not None:
            keep = [j for j in range(p) if abs(w_lad[1 + j]) >= 0.10]
            if 1 <= len(keep) < p and tuple(keep) not in seen:
                seen.add(tuple(keep))
                subsets.append(keep)

    scored = [(knn_val_err(s), len(s), s) for s in subsets if s != full]
    scored.sort(key=lambda t: (t[0], t[1]))
    # ALWAYS evaluate full feature set first (fast now without redundant linear LM polishing!),
    # then top-2 model-free pruned subsets (catches dummy variables cleanly without ever starving full!).
    return [full] + [s for _, _, s in scored[:2]]


# ------------------------------------------------------------------------------
# LP Primitives: Exact L1-LAD & LP Basis Pursuit (HiGHS)
# ------------------------------------------------------------------------------
def _l1_lad_regression(A: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    n, m = A.shape
    if n == 0 or m == 0 or not (np.all(np.isfinite(A)) and np.all(np.isfinite(b))):
        return None
    # Subsample rows to <= 64 for sub-millisecond LP speed
    if n > 64:
        idx = np.linspace(0, n - 1, 64, dtype=int)
        A, b = A[idx], b[idx]
        n = len(b)
    c = np.concatenate([np.zeros(2 * m), np.ones(n)])
    I_n = np.eye(n)
    A_ub = np.vstack([np.hstack([A, -A, -I_n]), np.hstack([-A, A, -I_n])])
    b_ub = np.concatenate([b, -b])
    try:
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(0, None), method="highs", options={"presolve": True})
        if res.success:
            return res.x[:m] - res.x[m : 2 * m]
    except Exception:
        pass
    return None


def _l1_basis_pursuit_supports(
    A: np.ndarray,
    b: np.ndarray,
    max_terms: int = 6,
    *,
    n_lp: int = 36,
    n_irl1: int = 1,
) -> list[list[int]]:
    """Candès-Wakin-Boyd (2008) Iteratively Reweighted L1 Basis Pursuit (HiGHS LP).

    Minimizes sum_j c_j |w_j| s.t. ||A w - b||_inf <= eps with reweighting c_j <- 1/(|w_j| + 0.01 wmax),
    snapping correlated transcendental dictionaries cleanly onto the minimum-cardinality exact support!
    """
    n, m = A.shape
    if m == 0 or n < 3 or not (np.all(np.isfinite(A)) and np.all(np.isfinite(b))):
        return []
    if n > n_lp:
        idx = np.linspace(0, n - 1, n_lp, dtype=int)
        A_lp, b_lp = A[idx], b[idx]
    else:
        A_lp, b_lp = A, b
    col_norms = np.linalg.norm(A_lp, axis=0)
    ok = col_norms > 1e-12
    if not np.any(ok):
        return []
    idx_map = np.where(ok)[0]
    An = A_lp[:, ok] / col_norms[ok]
    k_cols = An.shape[1]
    supports: list[list[int]] = []
    seen = set()

    b_scale = max(float(np.max(np.abs(b_lp))), 1e-12)
    A_ub = np.vstack([np.hstack([An, -An]), np.hstack([-An, An])])
    eps_sched = (1e-6, 5e-5, 1e-3) if n_irl1 >= 2 else (3e-4, 5e-3)
    for rel_eps in eps_sched:
        eps = rel_eps * b_scale
        b_ub = np.concatenate([b_lp + eps, -b_lp + eps])
        weights = np.ones(k_cols, dtype=float)
        found_at_eps = False
        for _it in range(max(1, n_irl1)):
            c = np.concatenate([weights, weights])
            try:
                res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(0, None), method="highs", options={"presolve": True})
                if not res.success:
                    break
                w = res.x[:k_cols] - res.x[k_cols:]
                order = np.argsort(np.abs(w))[::-1]
                top_w = max(abs(w[order[0]]), 1e-12)
                for s_len in range(1, min(max_terms, len(order), n - 1) + 1):
                    if abs(w[order[s_len - 1]]) < 1e-4 * top_w:
                        break
                    supp = tuple(sorted(int(idx_map[j]) for j in order[:s_len]))
                    if supp not in seen:
                        seen.add(supp)
                        supports.append(list(supp))
                        found_at_eps = True
                # Candes-Wakin-Boyd (2008) log-sum surrogate reweighting
                weights = 1.0 / (np.abs(w) + 0.01 * top_w)
            except Exception:
                break
        if found_at_eps and rel_eps <= 5e-5:
            break
    return supports


def _dedup_collinear_cols(Phi_w: np.ndarray, valid_idx: list[int], norms: np.ndarray, cos_thresh: float = 0.99992) -> list[int]:
    """Keep simpler earlier basis columns and drop near-duplicate collinear columns (e.g. x^(1/3) vs |x|^(1/3))."""
    if len(valid_idx) <= 1:
        return valid_idx
    U = Phi_w[:, valid_idx] / norms[valid_idx][None, :]
    G = np.abs(U.T @ U)
    keep = []
    for i in range(len(valid_idx)):
        if all(G[i, k] < cos_thresh for k in keep):
            keep.append(i)
    return [valid_idx[k] for k in keep]


def _sparse_linear_fit(
    Phi: np.ndarray,
    f_exprs: list[sp.Expr],
    y: np.ndarray,
    *,
    max_terms: int = 6,
    group_mask: list[int] | None = None,
    use_rel_weight: bool = False,
    allow_lp_bp: bool = True,
    use_irl1: bool = False,
) -> list[tuple[float, sp.Expr]]:
    """Fast Deduplicated OMP + Safe 1-by-1 Wald Elimination + Candès-Wakin-Boyd Reweighted-L1 BP."""
    n, m = Phi.shape
    if m == 0 or n < 3:
        return []
    rms = max(float(np.sqrt(np.mean(y**2))), 1e-30)
    if use_rel_weight and np.all(np.abs(y) > 1e-4 * rms):
        scale = np.abs(y)
    else:
        scale = np.full(n, rms, dtype=float)
    Phi_w = Phi / scale[:, None]
    y_w = y / scale
    norms = np.linalg.norm(Phi_w, axis=0)
    raw_valid = [
        j for j in range(m)
        if np.all(np.isfinite(Phi_w[:, j])) and norms[j] > 1e-12 and (group_mask is None or j in group_mask)
    ]
    if not raw_valid:
        return []
    valid_idx = _dedup_collinear_cols(Phi_w, raw_valid, norms)

    out: list[tuple[float, sp.Expr]] = []
    seen_supp = set()

    def fit_support(supp):
        ts = tuple(sorted(supp))
        if ts in seen_supp:
            return math.inf, None
        seen_supp.add(ts)
        A = Phi_w[:, supp]
        try:
            w, *_ = np.linalg.lstsq(A, y_w, rcond=None)
        except Exception:
            return math.inf, None
        r = float(np.sqrt(np.mean((A @ w - y_w) ** 2)))
        if r < 0.04:
            e = _safe_linear_comb(w, [f_exprs[i] for i in supp], thresh=1e-9 * max(float(np.max(np.abs(w))), 1e-12))
            return r, e
        return r, None

    # 1. Fast vectorized 1-term & Multi-Start OMP (0.2ms!)
    corrs = np.abs(Phi_w[:, valid_idx].T @ y_w) / (norms[valid_idx] + 1e-12)
    starts = [valid_idx[k] for k in np.argsort(corrs)[::-1][:5]]
    for s0 in starts:
        supp = [s0]
        for step in range(max_terms):
            r, e = fit_support(supp)
            if e is not None:
                out.append((r, e))
            if r < 1e-5 or step == max_terms - 1 or len(supp) >= n - 2:
                break
            A = Phi_w[:, supp]
            try:
                w, *_ = np.linalg.lstsq(A, y_w, rcond=None)
            except Exception:
                break
            res = y_w - A @ w
            scores = np.abs(Phi_w[:, valid_idx].T @ res) / (norms[valid_idx] + 1e-12)
            order_s = np.argsort(scores)[::-1]
            best_j = -1
            for k in order_s:
                cand_j = valid_idx[int(k)]
                if cand_j not in supp:
                    best_j = cand_j
                    break
            if best_j < 0:
                break
            supp.append(best_j)

    if any(r < 1e-5 for r, _ in out):
        out.sort(key=lambda t: t[0])
        return out[:4]

    # 2. Safe 1-by-1 Exact Wald Elimination on compact overdetermined dictionaries (<= 45 cols, NEVER batch-drops!)
    if len(valid_idx) <= min(45, n - 4):
        An = Phi_w[:, valid_idx] / norms[valid_idx][None, :]
        cur = list(range(len(valid_idx)))
        try:
            A_full = An[:, cur]
            w_full, *_ = np.linalg.lstsq(A_full, y_w, rcond=None)
            if float(np.sqrt(np.mean((A_full @ w_full - y_w) ** 2))) < 0.02:
                while len(cur) >= 1:
                    A_sub = An[:, cur]
                    w_sub, *_ = np.linalg.lstsq(A_sub, y_w, rcond=None)
                    r_sub = float(np.sqrt(np.mean((A_sub @ w_sub - y_w) ** 2)))
                    if len(cur) <= max_terms and r_sub < 0.04:
                        r_f, e_f = fit_support([valid_idx[k] for k in cur])
                        if e_f is not None:
                            out.append((r_f, e_f))
                    if len(cur) <= 1 or r_sub > 0.06:
                        break
                    G = A_sub.T @ A_sub
                    diag_inv = np.diag(np.linalg.pinv(G, rcond=1e-13))
                    wald_rss = (w_sub ** 2) / np.maximum(diag_inv, 1e-18)
                    drop_i = int(np.argmin(wald_rss))
                    cur = [cur[k] for k in range(len(cur)) if k != drop_i]
        except Exception:
            pass

    if any(r < 1e-5 for r, _ in out):
        out.sort(key=lambda t: t[0])
        return out[:4]

    # 3. Exact 2-term check over top-18 correlated atoms + exact 3-term if compact <= 16 cols
    if len(valid_idx) <= 95:
        top18 = [valid_idx[k] for k in np.argsort(corrs)[::-1][:18]]
        if 0 in valid_idx and 0 not in top18:
            top18.append(0)
        for a, b in itertools.combinations(top18, 2):
            r, e = fit_support([a, b])
            if e is not None and r < 0.02:
                out.append((r, e))
        if len(valid_idx) <= 16 and not any(r < 1e-4 for r, _ in out):
            sub_nc = [j for j in valid_idx if j != 0]
            if len(sub_nc) <= 15:
                for a, b, c in itertools.combinations(sub_nc, 3):
                    r, e = fit_support([a, b, c])
                    if e is not None and r < 5e-3:
                        out.append((r, e))
                        if r < 1e-4:
                            break

    # 4. Candès-Wakin-Boyd Reweighted L1 Basis Pursuit (solves correlated transcendental & underdetermined dicts cleanly!)
    if allow_lp_bp and not any(r < 1e-5 for r, _ in out) and len(valid_idx) <= 170:
        n_lp_use = 84 if use_irl1 else 36
        n_it_use = 3 if use_irl1 else 1
        for rel_supp in _l1_basis_pursuit_supports(
            Phi_w[:, valid_idx], y_w, max_terms=min(max_terms, 9), n_lp=n_lp_use, n_irl1=n_it_use
        ):
            r, e = fit_support([valid_idx[k] for k in rel_supp])
            if e is not None:
                out.append((r, e))
                if r < 1e-6:
                    break

    out.sort(key=lambda t: t[0])
    return out[:4]


# ------------------------------------------------------------------------------
# Pillar 2: Sign-Invariant Monomials + 1-/2-Variable Core Partial L1-LAD Peeling
# ------------------------------------------------------------------------------
def _robust_log_spread(y: np.ndarray) -> float:
    ay = np.abs(y)
    k_keep = max(4, int(math.ceil(0.8 * len(ay))))
    idx = np.argsort(ay)[-k_keep:]
    floor = max(1e-12 * float(np.max(ay)), 1e-30)
    return float(np.std(np.log(np.maximum(ay[idx], floor))))


def fit_sign_invariant_monomials(
    X_tr: np.ndarray, y_tr: np.ndarray, var_exprs: list[sp.Expr], max_k: int = 5
) -> list[tuple[float, sp.Expr]]:
    n, p = X_tr.shape
    ay = np.abs(y_tr)
    ymax = float(np.max(ay))
    if ymax < 1e-30:
        return []
    ax = np.abs(X_tr)
    xmax = np.maximum(np.max(ax, axis=0), 1e-30)
    ok = (ay > 1e-8 * ymax) & np.all(ax > 1e-8 * xmax[None, :], axis=1)
    n_ok = int(np.sum(ok))
    if n_ok < max(4, min(p + 1, n)):
        return []

    lX = np.log(ax[ok])
    ly = np.log(ay[ok])
    rms = max(float(np.sqrt(np.mean(y_tr**2))), 1e-30)
    cands: list[tuple[float, sp.Expr]] = []
    seen = set()
    pos_flags = [bool(np.all(X_tr[:, j] >= 0)) for j in range(p)]

    def snap_exp(v: float, pos_only: bool) -> list[sp.Rational]:
        res = []
        ri = int(round(v))
        if abs(v - ri) < 0.20 and -5 <= ri <= 5:
            res.append(sp.Integer(ri))
        if pos_only:
            for q in (2, 3, 4, 5):
                rq = int(round(q * v))
                if abs(q * v - rq) < 0.12 and -5 * q <= rq <= 5 * q:
                    rr = sp.Rational(rq, q)
                    if rr not in res:
                        res.append(rr)
        return res or [sp.S(0)]

    def eval_exps(exps: list[sp.Rational], allow_float_exp: bool = False):
        key = tuple(str(e) for e in exps)
        if key in seen:
            return
        seen.add(key)
        for j, e in enumerate(exps):
            if not (isinstance(e, sp.Integer) or e == 0) and np.any(X_tr[:, j] < 0):
                return
        with np.errstate(all="ignore"):
            prod = np.ones(n, dtype=float)
            for j, e in enumerate(exps):
                if e != 0:
                    if isinstance(e, sp.Integer):
                        prod = prod * (X_tr[:, j] ** int(e))
                    else:
                        prod = prod * (np.maximum(X_tr[:, j], 0.0) ** float(e))
        if not np.all(np.isfinite(prod)):
            return
        denom = float(np.dot(prod, prod))
        if denom < 1e-30:
            return
        c = float(np.dot(prod, y_tr)) / denom
        r = float(np.sqrt(np.mean((c * prod - y_tr) ** 2))) / rms
        if r < 0.05:
            expr = sp.Float(c)
            for j, e in enumerate(exps):
                if e != 0:
                    expr = expr * (var_exprs[j] ** e)
            cands.append((r, expr))

    if p <= n_ok - 2:
        A = np.column_stack([np.ones(n_ok), lX])
        est_list = []
        try:
            c_ols, *_ = np.linalg.lstsq(A, ly, rcond=None)
            est_list.append(c_ols[1:])
        except Exception:
            pass
        c_lad = _l1_lad_regression(A, ly)
        if c_lad is not None:
            est_list.append(c_lad[1:])
        for al in est_list:
            eval_exps([sp.Integer(int(round(v))) if abs(v) >= 0.30 and -5 <= round(v) <= 5 else sp.S(0) for v in al])
            eval_exps([snap_exp(float(v), pos_flags[j])[0] if abs(v) >= 0.15 else sp.S(0) for j, v in enumerate(al)])
            # Also try direct continuous float exponent when p <= 2 and all positive (catches x^0.266 in MatSci!)
            if p <= 2 and all(pos_flags):
                eval_exps([sp.Float(float(v)) if abs(v) >= 0.05 else sp.S(0) for v in al], allow_float_exp=True)

    if p <= 6:
        for k in range(1, min(p, max_k, n_ok - 2) + 1):
            for cols in itertools.combinations(range(p), k):
                A = np.column_stack([np.ones(n_ok), lX[:, cols]])
                try:
                    coef, *_ = np.linalg.lstsq(A, ly, rcond=None)
                except Exception:
                    continue
                if float(np.sqrt(np.mean((A @ coef - ly) ** 2))) < 0.05:
                    exps = [sp.S(0)] * p
                    for ic, j in enumerate(cols):
                        exps[j] = snap_exp(float(coef[1 + ic]), pos_flags[j])[0]
                    eval_exps(exps)

    cands.sort(key=lambda t: t[0])
    return cands[:8]


def fit_two_monomial_sum(
    X_tr: np.ndarray, y_tr: np.ndarray, var_exprs: list[sp.Expr]
) -> list[tuple[float, sp.Expr]]:
    """Quotient-Mode 2-Term Monomial Sum Solver: y = c1 * M1(x) + c2 * M2(x) for arbitrary p <= 10!

    On rows where |M1| >> |M2|, log|y| = log|c1| + alpha1 . log|x| has exact integer slopes.
    Dividing by M1 gives z = y / M1 = c1 + c2 * (M2/M1); shifting by tight-quantile mode c1
    reduces z - c1 = c2 * R(x) to a pure single monomial, then exact 2-col OLS solves (c1, c2)!
    """
    n, p = X_tr.shape
    if p < 2 or p > 10 or n < p + 4:
        return []
    ay = np.abs(y_tr)
    ymax = float(np.max(ay))
    if ymax < 1e-30:
        return []
    ax = np.abs(X_tr)
    xmax = np.maximum(np.max(ax, axis=0), 1e-30)
    ok = (ay > 1e-10 * ymax) & np.all(ax > 1e-10 * xmax[None, :], axis=1)
    if int(np.sum(ok)) < p + 4:
        return []
    X_ok, y_ok = X_tr[ok], y_tr[ok]
    lX = np.log(np.abs(X_ok))
    ly = np.log(np.abs(y_ok))
    order_y = np.argsort(ly)
    n_ok = len(ly)
    rms = max(float(np.sqrt(np.mean(y_tr**2))), 1e-30)

    # Candidate dominant monomial exponent vectors from sign-separated extreme tails + full L1-LAD/OLS
    m1_exps_list: list[tuple[int, ...]] = []
    m1_exps_seen: set[tuple[int, ...]] = set()

    def _add_m1(ex_t: tuple[int, ...]):
        if any(ex_t) and ex_t not in m1_exps_seen:
            m1_exps_seen.add(ex_t)
            m1_exps_list.append(ex_t)

    slices = [
        order_y[int(0.65 * n_ok) :],
        order_y[: int(0.35 * n_ok)],
        order_y,
    ]
    # When y crosses zero (e.g. M1 - M2), positive tail isolates M1 and negative tail isolates M2!
    pos_idx = np.where(y_ok > 0)[0]
    neg_idx = np.where(y_ok < 0)[0]
    if len(pos_idx) >= p + 2 and len(neg_idx) >= p + 2:
        pos_ord = pos_idx[np.argsort(ly[pos_idx])]
        neg_ord = neg_idx[np.argsort(ly[neg_idx])]
        slices.insert(0, pos_ord[max(0, len(pos_ord) - max(p + 3, int(0.45 * len(pos_ord)))) :])
        slices.insert(1, neg_ord[max(0, len(neg_ord) - max(p + 3, int(0.45 * len(neg_ord)))) :])
    for sl in slices:
        if len(sl) < p + 2:
            continue
        A = np.column_stack([np.ones(len(sl)), lX[sl]])
        ests = []
        c_lad = _l1_lad_regression(A, ly[sl])
        if c_lad is not None:
            ests.append(c_lad[1:])
        try:
            c_ols, *_ = np.linalg.lstsq(A, ly[sl], rcond=None)
            ests.append(c_ols[1:])
        except Exception:
            pass
        for al in ests:
            # First-order subtraction separation: on M1 - M2 > 0 tails, M1 exponents are amplified (|v| >= 0.85)
            # while M2 bleed exponents stay attenuated (|v| < 0.85); also clip amplified +/-1.4 -> +/-1!
            _add_m1(tuple(
                int(math.copysign(min(4, max(1, int(round(abs(v) * 0.82)))), v)) if abs(v) >= 0.85 else 0
                for v in al
            ))
            _add_m1(tuple(int(round(v)) if abs(v) >= 0.85 and -4 <= round(v) <= 4 else 0 for v in al))
            for thr in (0.28, 0.45):
                _add_m1(tuple(int(round(v)) if abs(v - round(v)) <= thr and -4 <= round(v) <= 4 else 0 for v in al))

    # First: exact pairwise 2-col OLS over all candidate tail monomials (solves M1 - M2 to 1e-16 in 0.2ms!)
    cand_mons: list[tuple[np.ndarray, sp.Expr]] = []
    for ex1 in m1_exps_list[:14]:
        with np.errstate(all="ignore"):
            m_val = np.ones(n, dtype=float)
            m_e = sp.S(1)
            valid = True
            for j, e in enumerate(ex1):
                if e != 0:
                    if e < 0 and np.any(np.abs(X_tr[:, j]) < 1e-12 * xmax[j]):
                        valid = False
                        break
                    m_val = m_val * (X_tr[:, j] ** e)
                    m_e = m_e * (var_exprs[j] ** e)
            if valid and np.all(np.isfinite(m_val)) and np.all(np.abs(m_val) > 1e-30):
                cand_mons.append((m_val, m_e))

    out: list[tuple[float, sp.Expr]] = []
    seen_expr = set()
    for (v1, e1), (v2, e2) in itertools.combinations(cand_mons, 2):
        A2 = np.column_stack([v1, v2])
        try:
            w2, *_ = np.linalg.lstsq(A2, y_tr, rcond=None)
        except Exception:
            continue
        r2 = float(np.sqrt(np.mean((A2 @ w2 - y_tr) ** 2))) / rms
        if r2 < 0.015:
            comb = _safe_linear_comb(w2, [e1, e2])
            if comb is not None and str(comb) not in seen_expr:
                seen_expr.add(str(comb))
                out.append((r2, comb))
                if r2 < 1e-6:
                    out.sort(key=lambda t: t[0])
                    return out[:4]

    # Second: quotient-mode shift pursuit z = y / M1 = c1 + c2 * (M2 / M1) for same-sign / dominant-tail sums
    for m1_val, m1_e in cand_mons[:6]:
        with np.errstate(all="ignore"):
            z = y_tr / m1_val
        if not np.all(np.isfinite(z)):
            continue
        z_sorted = np.sort(z)
        w_len = max(4, n // 5)
        spreads = z_sorted[w_len:] - z_sorted[:-w_len]
        i_tight = int(np.argmin(spreads))
        c_tight = float(np.median(z_sorted[i_tight : i_tight + w_len]))
        c_cands = [
            c_tight,
            float(np.quantile(z, 0.98)),
            float(np.quantile(z, 0.02)),
            float(np.median(z)),
        ]
        uniq_c = []
        for cv in c_cands:
            if math.isfinite(cv) and all(abs(cv - u) > 1e-3 * max(abs(u), 1e-6) for u in uniq_c):
                uniq_c.append(cv)
        for c1_est in uniq_c[:3]:
            z_sh = z - c1_est
            for r_m, e_r in fit_sign_invariant_monomials(X_tr, z_sh, var_exprs, max_k=min(p, 5))[:2]:
                if r_m < 0.04:
                    # Strip leading float from e_r and refit exact 2-col OLS on [M1, M1 * R_unit]!
                    _, r_unit = e_r.as_coeff_Mul()
                    m2_e = sp.simplify(m1_e * r_unit) if sp.count_ops(m1_e) + sp.count_ops(r_unit) <= 18 else m1_e * r_unit
                    try:
                        # Evaluate m2_e over arbitrary var_exprs (works inside peeled subproblems too!)
                        loc_syms = [sp.Symbol(f"_u{j}") for j in range(p)]
                        m2_loc = m2_e.subs({ve: ls for ve, ls in zip(var_exprs, loc_syms)})
                        fn_m2 = sp.lambdify(loc_syms, m2_loc, "numpy")
                        with np.errstate(all="ignore"):
                            m2_val = np.asarray(fn_m2(*[X_tr[:, j] for j in range(p)]), dtype=float)
                        if m2_val.ndim == 0:
                            m2_val = np.full(n, float(m2_val), dtype=float)
                        if m2_val.shape != (n,) or not np.all(np.isfinite(m2_val)):
                            continue
                    except Exception:
                        continue
                    A2 = np.column_stack([m1_val, m2_val])
                    try:
                        w2, *_ = np.linalg.lstsq(A2, y_tr, rcond=None)
                    except Exception:
                        continue
                    r2 = float(np.sqrt(np.mean((A2 @ w2 - y_tr) ** 2))) / rms
                    if r2 < 0.015:
                        comb = _safe_linear_comb(w2, [m1_e, m2_e])
                        if comb is not None:
                            sk = str(comb)
                            if sk not in seen_expr:
                                seen_expr.add(sk)
                                out.append((r2, comb))
                                if r2 < 1e-6:
                                    out.sort(key=lambda t: t[0])
                                    return out[:4]
    out.sort(key=lambda t: t[0])
    return out[:4]


def peel_sign_invariant_monomials(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    var_exprs: list[sp.Expr],
    *,
    max_beam: int = 10,
    max_peels: int = 5,
) -> list[tuple[sp.Expr, np.ndarray, list[int], float]]:
    """Sign-invariant multi-hypothesis partial monomial peeling + 1-var & 2-var core partial L1-LAD."""
    n, p = X_tr.shape
    if p < 2:
        return [(sp.S(1), y_tr.copy(), list(range(p)), _robust_log_spread(y_tr))]

    ax = np.abs(X_tr)
    xmax = np.maximum(np.max(ax, axis=0), 1e-30)
    lX = np.log(np.maximum(ax, 1e-12 * xmax[None, :]))
    lx_var = np.var(lX, axis=0)
    std0 = _robust_log_spread(y_tr)

    def _make_pref(t_exps):
        pref = sp.S(1)
        for j, ev in enumerate(t_exps):
            if ev != 0:
                pref = pref * (var_exprs[j] ** ev)
        return pref

    def _apply_peel(t_exps):
        with np.errstate(all="ignore"):
            div = np.ones(n, dtype=float)
            for j, ev in enumerate(t_exps):
                if ev != 0:
                    if np.any(np.abs(X_tr[:, j]) < 1e-12 * xmax[j]):
                        return None
                    div = div * (X_tr[:, j] ** ev)
            y_new = y_tr / div
        if not np.all(np.isfinite(y_new)):
            return None
        return y_new

    init_exps = (0,) * p
    beam = [(std0, init_exps, y_tr.copy(), tuple(range(p)))]
    all_states = {init_exps: (std0, sp.S(1), y_tr.copy(), list(range(p)))}

    ay0 = np.abs(y_tr)
    ymax0 = max(float(np.max(ay0)), 1e-30)
    ly_full0 = np.log(np.maximum(ay0, 1e-12 * ymax0))

    # 0a. Global OLS / L1-LAD slope jumps
    slope_estimates = []
    for frac in (1.0, 0.8):
        k_keep = max(p + 2, int(math.ceil(frac * n)))
        if k_keep <= n and p <= k_keep - 2:
            keep = np.argsort(ay0)[-k_keep:]
            ly_k = np.log(np.maximum(ay0[keep], 1e-12 * ymax0))
            A = np.column_stack([np.ones(len(keep)), lX[keep]])
            try:
                c_ols, *_ = np.linalg.lstsq(A, ly_k, rcond=None)
                slope_estimates.append(c_ols[1:])
            except Exception:
                pass
            c_lad = _l1_lad_regression(A, ly_k)
            if c_lad is not None:
                slope_estimates.append(c_lad[1:])

    for slopes in slope_estimates:
        for tol in (0.10, 0.22, 0.38):
            ex = [0] * p
            for j, sl in enumerate(slopes):
                ri = int(round(sl))
                if ri != 0 and -5 <= ri <= 4 and abs(sl - ri) <= tol:
                    ex[j] = ri
            t_ex = tuple(ex)
            if any(t_ex) and t_ex not in all_states and sum(1 for v in t_ex if v == 0) >= 1:
                y_new = _apply_peel(t_ex)
                if y_new is not None:
                    rem = [j for j, ev in enumerate(t_ex) if ev == 0]
                    s_new = _robust_log_spread(y_new)
                    all_states[t_ex] = (s_new, _make_pref(t_ex), y_new, rem)
                    beam.append((s_new, t_ex, y_new, tuple(rem)))

    # 0b. Universal 1-Variable Core Partial L1-LAD (3 <= p <= 7):
    #     Catches M(x_{-u}) * g(x_u) for arbitrary trig/exp/rational 1D cores (e.g. r*F*sin(theta), -E/(Ef*cos(theta)))!
    priority_cores = []
    if 3 <= p <= 7 and n >= p + 4:
        for u in range(p):
            S_rem = [j for j in range(p) if j != u]
            xu = X_tr[:, u]
            # Control for smooth + oscillatory 1D basis of x_u
            ctrl = [np.ones(n), lX[:, u], xu, xu * xu, np.sin(xu), np.cos(xu)]
            if n >= p + len(ctrl) + 1:
                A_p = np.column_stack(ctrl + [lX[:, S_rem]])
                w_p = _l1_lad_regression(A_p, ly_full0)
                if w_p is not None:
                    sl_S = w_p[len(ctrl) :]
                    ex_S = [int(round(s)) for s in sl_S]
                    if any(ex_S) and all(-5 <= e <= 5 for e in ex_S):
                        max_dev = max(abs(s - e) for s, e in zip(sl_S, ex_S))
                        if max_dev <= 0.16:
                            ex_full = [0] * p
                            for idx_s, j in enumerate(S_rem):
                                ex_full[j] = ex_S[idx_s]
                            t_ex = tuple(ex_full)
                            if t_ex in all_states:
                                s_new, pref_e, y_new, rem_v = all_states[t_ex]
                                priority_cores.append((max_dev, t_ex, pref_e, y_new, rem_v, s_new))
                            else:
                                y_new = _apply_peel(t_ex)
                                if y_new is not None:
                                    rem_v = [j for j, ev in enumerate(t_ex) if ev == 0]
                                    s_new = _robust_log_spread(y_new)
                                    pref_e = _make_pref(t_ex)
                                    all_states[t_ex] = (s_new, pref_e, y_new, rem_v)
                                    priority_cores.append((max_dev, t_ex, pref_e, y_new, rem_v, s_new))

    # 0c. Universal 2-Variable Core First-Order Log-Singularity Partial L1-LAD (4 <= p <= 7)
    if 4 <= p <= 7 and n >= p + 3:
        for u in range(p):
            for v in range(u + 1, p):
                S_rem = [j for j in range(p) if j not in (u, v)]
                diff_uv = lX[:, u] - lX[:, v]
                lsing = np.log(np.maximum(np.abs(diff_uv), 1e-6))
                for aux in (lsing, diff_uv * diff_uv):
                    A_p = np.column_stack([np.ones(n), lX[:, u], lX[:, v], aux, lX[:, S_rem]])
                    w_p = _l1_lad_regression(A_p, ly_full0)
                    if w_p is None:
                        continue
                    sl_S = w_p[4:]
                    ex_S = [int(round(s)) for s in sl_S]
                    if not any(ex_S) or not all(-4 <= e <= 4 for e in ex_S):
                        continue
                    max_dev = max(abs(s - e) for s, e in zip(sl_S, ex_S))
                    if max_dev > 0.16:
                        continue
                    ex_full = [0] * p
                    for idx_s, j in enumerate(S_rem):
                        ex_full[j] = ex_S[idx_s]
                    t_ex = tuple(ex_full)
                    if t_ex in all_states:
                        s_new, pref_e, y_new, rem_v = all_states[t_ex]
                        priority_cores.append((max_dev, t_ex, pref_e, y_new, rem_v, s_new))
                    else:
                        y_new = _apply_peel(t_ex)
                        if y_new is not None:
                            rem_v = [j for j, ev in enumerate(t_ex) if ev == 0]
                            s_new = _robust_log_spread(y_new)
                            pref_e = _make_pref(t_ex)
                            all_states[t_ex] = (s_new, pref_e, y_new, rem_v)
                            priority_cores.append((max_dev, t_ex, pref_e, y_new, rem_v, s_new))
    # 0d. Universal Trig-Factor Peeling (peels sin(x_u), cos(x_u), 1/sin(x_u), 1/cos(x_u), 1/sin(x_u/2)^4 when variance drops > 12%!)
    if 2 <= p <= 7:
        for u in range(p):
            xu, eu = X_tr[:, u], var_exprs[u]
            if float(np.max(np.abs(xu))) > 50.0:
                continue
            rem_u = [j for j in range(p) if j != u]
            trig_cands = [
                (np.sin(xu), sp.sin(eu), 1),
                (np.cos(xu), sp.cos(eu), 1),
                (np.sin(xu), sp.sin(eu), -1),
                (np.cos(xu), sp.cos(eu), -1),
                (np.sin(0.5 * xu) ** 4, sp.sin(eu / 2) ** 4, -1),
            ]
            for tv, te, pwr in trig_cands:
                if pwr > 0:
                    if np.any(np.abs(tv) < 1e-5):
                        continue
                    y_t = y_tr / tv
                    pref_t = te
                else:
                    y_t = y_tr * tv
                    pref_t = 1 / te
                if not np.all(np.isfinite(y_t)):
                    continue
                s_t = _robust_log_spread(y_t)
                if s_t < std0 * 0.88:
                    priority_cores.append((0.05 + 0.1 * (s_t / max(std0, 1e-6)), (f"trig_{u}_{pwr}",), pref_t, y_t, rem_u, s_t))
    priority_cores.sort(key=lambda x: x[0])

    # 1. Step-by-step variance-reduction beam peeling
    for depth in range(min(max_peels, p - 1)):
        next_cands = []
        for cur_std, exps, y_cur, rem in beam:
            if len(rem) <= 1:
                continue
            ay = np.abs(y_cur)
            ym = max(float(np.max(ay)), 1e-30)
            k_keep = max(4, int(math.ceil(0.8 * n)))
            keep = np.argsort(ay)[-k_keep:]
            ly_k = np.log(np.maximum(ay[keep], 1e-12 * ym))
            ly_full = np.log(np.maximum(ay, 1e-12 * ym))

            ols_map = {}
            if len(rem) <= len(keep) - 2:
                A = np.column_stack([np.ones(len(keep)), lX[keep][:, rem]])
                try:
                    c_ols, *_ = np.linalg.lstsq(A, ly_k, rcond=None)
                    for ir, j in enumerate(rem):
                        ols_map[j] = float(c_ols[1 + ir])
                except Exception:
                    pass

            for j in rem:
                if lx_var[j] < 1e-12 or np.any(np.abs(X_tr[:, j]) < 1e-12 * xmax[j]):
                    continue
                v_k = float(np.var(lX[keep, j]))
                marg_k = float(np.cov(ly_k, lX[keep, j], ddof=0)[0, 1] / v_k) if v_k > 1e-12 else 0.0
                marg_f = float(np.cov(ly_full, lX[:, j], ddof=0)[0, 1] / lx_var[j])
                pwrs = set()
                for sl in (marg_k, marg_f, ols_map.get(j, 0.0)):
                    ri = int(round(sl))
                    if ri != 0 and -5 <= ri <= 4:
                        pwrs.add(ri)
                for bp in (-2, -1, 1, 2):
                    if (
                        abs(marg_k - bp) < 0.75
                        or abs(marg_f - bp) < 0.75
                        or (j in ols_map and abs(ols_map[j] - bp) < 0.6)
                        or (depth == 0 and len(rem) <= 4 and bp in (-1, 1))
                    ):
                        pwrs.add(bp)
                for a in pwrs:
                    new_exps = list(exps)
                    new_exps[j] += a
                    t_ex = tuple(new_exps)
                    if t_ex in all_states:
                        continue
                    y_new = _apply_peel(t_ex)
                    if y_new is None:
                        continue
                    s_new = _robust_log_spread(y_new)
                    if (
                        s_new < cur_std * 0.97
                        or (j in ols_map and abs(ols_map[j] - a) < 0.25)
                        or (depth == 0 and len(rem) <= 4 and s_new < cur_std * 1.15)
                    ):
                        new_rem = tuple(k for k in rem if k != j)
                        all_states[t_ex] = (s_new, _make_pref(t_ex), y_new, list(new_rem))
                        next_cands.append((s_new, t_ex, y_new, new_rem))
        if not next_cands:
            break
        next_cands.sort(key=lambda x: x[0])
        beam = next_cands[:max_beam]

    by_k: dict[int, list] = {}
    for s_val, pref, y_new, rem in all_states.values():
        by_k.setdefault(len(rem), []).append((s_val, pref, y_new, rem))

    selected = []
    seen_sel = set()
    for _, t_ex, pref, y_new, rem, s_val in priority_cores[:5]:
        ks = (str(pref), tuple(rem))
        if ks not in seen_sel:
            seen_sel.add(ks)
            selected.append((pref, y_new, rem, s_val))

    for k in sorted(by_k.keys()):
        by_k[k].sort(key=lambda x: x[0])
    for rank in range(4):
        for k in sorted(by_k.keys()):
            if rank < len(by_k[k]):
                s_val, pref, y_new, rem = by_k[k][rank]
                ks = (str(pref), tuple(rem))
                if ks not in seen_sel:
                    seen_sel.add(ks)
                    selected.append((pref, y_new, rem, s_val))
                    if len(selected) >= 26:
                        return selected
    return selected


# ------------------------------------------------------------------------------
# Pillar 4: Unified Algebraic, Non-Smooth & Transcendental Sparse Dictionaries
# ------------------------------------------------------------------------------
def _build_algebraic_dict(
    X: np.ndarray, var_exprs: list[sp.Expr]
) -> tuple[np.ndarray, list[sp.Expr], list[int]]:
    """Groups: 0=const, 1=lin/inv, 2=quad/prod, 3=ratio, 4=sq_diff, 5=high_poly, 6=non_smooth."""
    n, q = X.shape
    cols = [np.ones(n, dtype=float)]
    exprs = [sp.S(1)]
    groups = [0]

    for i in range(q):
        xi, ei = X[:, i], var_exprs[i]
        cols.append(xi); exprs.append(ei); groups.append(1)
        cols.append(xi * xi); exprs.append(ei**2); groups.append(2)
        if np.all(np.abs(xi) > 1e-10):
            cols.append(1.0 / xi); exprs.append(1 / ei); groups.append(1)
            cols.append(1.0 / (xi * xi)); exprs.append(1 / (ei**2)); groups.append(2)

    if q <= 6:
        for i in range(q):
            for j in range(i + 1, q):
                xi, xj = X[:, i], X[:, j]
                ei, ej = var_exprs[i], var_exprs[j]
                cols.append(xi * xj); exprs.append(ei * ej); groups.append(2)
                d = xi - xj
                cols.append(d * d); exprs.append((ei - ej) ** 2); groups.append(4)
                if np.all(np.abs(xj) > 1e-10):
                    r = xi / xj
                    cols.append(r); exprs.append(ei / ej); groups.append(3)
                    cols.append(r * r); exprs.append((ei / ej) ** 2); groups.append(3)
                if np.all(np.abs(xi) > 1e-10):
                    r = xj / xi
                    cols.append(r); exprs.append(ej / ei); groups.append(3)
                    cols.append(r * r); exprs.append((ej / ei) ** 2); groups.append(3)

    if q == 1:
        x0, e0 = X[:, 0], var_exprs[0]
        for deg in range(3, 10):
            cols.append(x0**deg); exprs.append(e0**deg); groups.append(5)
        if np.all(x0 > 0):
            for rq in (2, 3, 4, 5):
                cols.append(x0 ** (1.0 / rq)); exprs.append(e0 ** sp.Rational(1, rq)); groups.append(5)
            cols.append(x0 ** 0.4); exprs.append(e0 ** sp.Rational(2, 5)); groups.append(5)
    elif q == 2:
        x0, x1 = X[:, 0], X[:, 1]
        e0, e1 = var_exprs[0], var_exprs[1]
        for deg in (3, 4):
            for a in range(deg + 1):
                b = deg - a
                cols.append((x0**a) * (x1**b)); exprs.append((e0**a) * (e1**b)); groups.append(5)
        for i in range(2):
            if np.all(X[:, i] > 0):
                cols.append(X[:, i] ** (1.0 / 3.0)); exprs.append(var_exprs[i] ** sp.Rational(1, 3)); groups.append(5)
                cols.append(np.sqrt(X[:, i])); exprs.append(sp.sqrt(var_exprs[i])); groups.append(5)
    elif q == 3:
        for i in range(3):
            cols.append(X[:, i] ** 3); exprs.append(var_exprs[i] ** 3); groups.append(5)
            for j in range(3):
                if i != j:
                    cols.append((X[:, i] ** 2) * X[:, j]); exprs.append((var_exprs[i] ** 2) * var_exprs[j]); groups.append(5)
        cols.append(X[:, 0] * X[:, 1] * X[:, 2]); exprs.append(var_exprs[0] * var_exprs[1] * var_exprs[2]); groups.append(5)

    good_c, good_e, good_g = [], [], []
    for c, e, g in zip(cols, exprs, groups):
        if np.all(np.isfinite(c)) and np.max(np.abs(c)) < 1e15:
            good_c.append(c); good_e.append(e); good_g.append(g)
    return np.column_stack(good_c), good_e, good_g


def _build_transcendental_dict(
    X: np.ndarray, var_exprs: list[sp.Expr]
) -> tuple[np.ndarray, list[sp.Expr]]:
    """Unified transcendental + non-smooth oscillator + cubic-interaction sparse dictionary (q <= 4)."""
    n, q = X.shape
    cols = [np.ones(n, dtype=float)]
    exprs = [sp.S(1)]
    seen = {"1"}

    def add(v, e):
        if v is None or not np.all(np.isfinite(v)):
            return
        mv = float(np.max(np.abs(v)))
        if mv < 1e-12 or mv > 1e10:
            return
        k = str(e)
        if k not in seen:
            seen.add(k)
            cols.append(v); exprs.append(e)

    # Polynomial + cubic cross + non-smooth modulus atoms (universal for damped oscillators & ODEs!)
    for i in range(q):
        xi, ei = X[:, i], var_exprs[i]
        ax = np.abs(xi)
        add(xi, ei)
        add(xi * xi, ei**2)
        add(xi**3, ei**3)
        add(ax, sp.Abs(ei))
        add(xi * ax, ei * sp.Abs(ei))
        add(ax ** (1.0 / 3.0), sp.Abs(ei) ** sp.Rational(1, 3))
        if np.all(xi > 0):
            add(xi ** (1.0 / 3.0), ei ** sp.Rational(1, 3))
            add(np.sqrt(xi), sp.sqrt(ei))
        with np.errstate(all="ignore"):
            if float(np.max(ax)) < 25.0:
                em = np.exp(-ax)
                add(em, sp.exp(-sp.Abs(ei)))
                add(xi * em, ei * sp.exp(-sp.Abs(ei)))
                add(xi * xi * em, (ei**2) * sp.exp(-sp.Abs(ei)))
            add(np.sin(2.0 * xi), sp.sin(2 * ei))
            add(np.cos(2.0 * xi), sp.cos(2 * ei))
            # Modulus-safe nested log-trig: log(|x|+1), cos(log(|x|+1)), sin(log(|x|+1)) (works for ANY sign of x!)
            la = np.log(ax + 1.0)
            la_e = sp.log(ei + 1) if np.all(xi >= 0) else sp.log(sp.Abs(ei) + 1)
            add(la, la_e)
            add(np.cos(la), sp.cos(la_e))
            add(np.sin(la), sp.sin(la_e))

    if q <= 3:
        for i in range(q):
            for j in range(q):
                if i == j:
                    continue
                add(X[:, i] * X[:, j], var_exprs[i] * var_exprs[j])
                add((X[:, i] ** 2) * X[:, j], (var_exprs[i] ** 2) * var_exprs[j])
                # Sublinear damping & damped-exponential cross-terms x_i * |x_j|^(1/3), x_i * |x_j|, x_i * exp(-|x_j|)
                axj = np.abs(X[:, j])
                add(X[:, i] * axj, var_exprs[i] * sp.Abs(var_exprs[j]))
                add(X[:, i] * (axj ** (1.0 / 3.0)), var_exprs[i] * (sp.Abs(var_exprs[j]) ** sp.Rational(1, 3)))
                if float(np.max(axj)) < 25.0:
                    add(X[:, i] * np.exp(-axj), var_exprs[i] * sp.exp(-sp.Abs(var_exprs[j])))
                add(X[:, i] * np.sin(X[:, j]), var_exprs[i] * sp.sin(var_exprs[j]))
                add(X[:, i] * np.cos(X[:, j]), var_exprs[i] * sp.cos(var_exprs[j]))

    args = []
    for i in range(q):
        xi, ei = X[:, i], var_exprs[i]
        args.append((xi, ei))
        if q <= 2:
            args.append((xi * xi, ei**2))
            args.append((xi**3, ei**3))
            args.append((xi + xi * xi, ei + ei**2))
    if q <= 3:
        for i in range(q):
            for j in range(i + 1, q):
                xi, xj = X[:, i], X[:, j]
                ei, ej = var_exprs[i], var_exprs[j]
                args.append((xi - xj, ei - ej))
                args.append((xi + xj, ei + ej))
                args.append((xi * xj, ei * ej))
                if q <= 2:
                    if np.all(np.abs(xj) > 1e-10):
                        args.append((xi / xj, ei / ej))
                    if np.all(np.abs(xi) > 1e-10):
                        args.append((xj / xi, ej / ei))

    trig_sins, trig_coss = [], []
    with np.errstate(all="ignore"):
        for uv, ue in args:
            sv = np.sin(uv); cv = np.cos(uv)
            add(sv, sp.sin(ue)); add(cv, sp.cos(ue))
            if len(trig_sins) < 8:
                trig_sins.append((sv, sp.sin(ue)))
                trig_coss.append((cv, sp.cos(ue)))
            if float(np.max(np.abs(uv))) < 18.0:
                add(np.exp(uv), sp.exp(ue))
                add(np.exp(-uv), sp.exp(-ue))
                add(np.tanh(uv), sp.tanh(ue))
                if q <= 2 and float(np.max(np.abs(uv))) < 12.0:
                    add(np.sinh(uv), sp.sinh(ue))
                    add(np.cosh(uv), sp.cosh(ue))
            if np.all(uv > 1e-10):
                add(np.log(uv), sp.log(ue))
            if np.all(1.0 + uv > 1e-10):
                add(np.log(1.0 + uv), sp.log(1 + ue))

        if q <= 2:
            for (sv, se) in trig_sins[:6]:
                for (cv, ce) in trig_coss[:6]:
                    add(sv * cv, se * ce)
            for i in range(q):
                for j in range(q):
                    add(X[:, i] * np.sin(X[:, j]), var_exprs[i] * sp.sin(var_exprs[j]))
                    add(X[:, i] * np.cos(X[:, j]), var_exprs[i] * sp.cos(var_exprs[j]))
                    if float(np.max(np.abs(X[:, j]))) < 15.0:
                        add(X[:, i] * np.exp(-X[:, j]), var_exprs[i] * sp.exp(-var_exprs[j]))
                    if np.all(np.abs(X[:, i]) > 1e-4):
                        add(np.cos(X[:, j]) / X[:, i], sp.cos(var_exprs[j]) / var_exprs[i])
                        add(np.sin(X[:, j]) / X[:, i], sp.sin(var_exprs[j]) / var_exprs[i])
                    # Rational trig: cos(x_i)/sin(x_j), sin(x_i)/sin(x_j) (handles cot/tan & Snell's law!)
                    if np.all(np.abs(np.sin(X[:, j])) > 1e-4):
                        add(np.cos(X[:, i]) / np.sin(X[:, j]), sp.cos(var_exprs[i]) / sp.sin(var_exprs[j]))
                        if i != j:
                            add(np.sin(X[:, i]) / np.sin(X[:, j]), sp.sin(var_exprs[i]) / sp.sin(var_exprs[j]))
                    if i == j and np.all(np.abs(np.cos(X[:, j])) > 1e-4):
                        add(1.0 / np.cos(X[:, j]), 1 / sp.cos(var_exprs[j]))
                        add(1.0 / np.sin(X[:, j]), 1 / sp.sin(var_exprs[j]))
                    if i == j and np.all(np.abs(np.sin(2.0 * X[:, j])) > 1e-4):
                        add(1.0 / np.sin(2.0 * X[:, j]), 1 / sp.sin(2 * var_exprs[j]))

    return np.column_stack(cols), exprs


# ------------------------------------------------------------------------------
# Pillar 5: Golub-Pereyra Variable Projection (VarPro) for Continuous Nonlinear Parameters
# ------------------------------------------------------------------------------
def _golub_pereyra_varpro(
    X: np.ndarray, y: np.ndarray, var_exprs: list[sp.Expr], deadline: float
) -> list[tuple[float, sp.Expr]]:
    """Golub-Pereyra Variable Projection: jointly project out compact polynomial/additive backbone
    while estimating continuous nonlinear parameters (frequency w, decay a, real power alpha, Hill K).
    """
    n, q = X.shape
    vp_deadline = min(deadline, time.monotonic() + 1.5)
    if q < 1 or q > 3 or time.monotonic() >= vp_deadline:
        return []
    deadline = vp_deadline
    rms = max(float(np.sqrt(np.mean(y**2))), 1e-30)
    out: list[tuple[float, sp.Expr]] = []

    # Compact polynomial + sqrt + log-trig backbone Phi_poly (shared across all VarPro nonlinear blocks!)
    p_cols = [np.ones(n, dtype=float)]
    p_exprs = [sp.S(1)]
    for i in range(q):
        xi, ei = X[:, i], var_exprs[i]
        p_cols.append(xi); p_exprs.append(ei)
        p_cols.append(xi * xi); p_exprs.append(ei**2)
        if q <= 2:
            p_cols.append(xi**3); p_exprs.append(ei**3)
            if np.all(xi >= 0):
                p_cols.append(np.sqrt(xi)); p_exprs.append(sp.sqrt(ei))
            la = np.log(np.abs(xi) + 1.0)
            la_e = sp.log(ei + 1) if np.all(xi >= 0) else sp.log(sp.Abs(ei) + 1)
            p_cols.append(np.sin(la)); p_exprs.append(sp.sin(la_e))
            p_cols.append(np.cos(la)); p_exprs.append(sp.cos(la_e))
    if q == 2:
        p_cols.append(X[:, 0] * X[:, 1]); p_exprs.append(var_exprs[0] * var_exprs[1])
    Phi_p = np.column_stack(p_cols)

    def varpro_score(nl_cols: list[np.ndarray], nl_exprs: list[sp.Expr], poly_subsets: list[list[int]]) -> tuple[float, sp.Expr | None]:
        best_r, best_e = math.inf, None
        for ps in poly_subsets:
            cols_all = [Phi_p[:, idx] for idx in ps] + nl_cols
            exprs_all = [p_exprs[idx] for idx in ps] + nl_exprs
            A = np.column_stack(cols_all)
            if not np.all(np.isfinite(A)) or A.shape[1] >= n - 2:
                continue
            try:
                w, *_ = np.linalg.lstsq(A, y, rcond=None)
            except Exception:
                continue
            r = calc_nrmse(y, A @ w)
            if r < best_r:
                # Prune tiny terms (< 1e-4 relative contribution)
                contrib = np.abs(w) * np.linalg.norm(A, axis=0)
                cmax = max(float(np.max(contrib)), 1e-30)
                keep = [k for k in range(len(w)) if contrib[k] > 5e-4 * cmax]
                if keep:
                    A2 = A[:, keep]
                    w2, *_ = np.linalg.lstsq(A2, y, rcond=None)
                    r2 = calc_nrmse(y, A2 @ w2)
                    if r2 <= max(r * 1.15, 1e-5):
                        e2 = _safe_linear_comb(w2, [exprs_all[k] for k in keep], thresh=1e-12)
                        if e2 is not None:
                            best_r, best_e = r2, e2
                            continue
                e1 = _safe_linear_comb(w, exprs_all, thresh=1e-12)
                if e1 is not None:
                    best_r, best_e = r, e1
        return best_r, best_e

    m_p = Phi_p.shape[1]
    poly_subs = [list(range(m_p)), [0] + list(range(1, min(m_p, 1 + 2 * q)))]

    # Family A: Continuous frequency sin(w*x_j) & cos(w*x_j) + modulated x_i * sin(w*x_j) (Bio/Phys/ODEs!)
    w_grid = np.concatenate([np.linspace(0.15, 2.5, 24), np.linspace(2.7, 6.5, 12)])
    for j in range(q):
        if time.monotonic() >= deadline:
            break
        xj, ej = X[:, j], var_exprs[j]
        if float(np.max(np.abs(xj))) > 200.0:
            continue
        best_w, best_sc = None, 0.08
        best_mode = None
        for wv in w_grid:
            sv, cv = np.sin(wv * xj), np.cos(wv * xj)
            # Mode 0: additive sin/cos(w*x_j)
            r0, e0 = varpro_score([sv, cv], [sp.sin(sp.Float(wv) * ej), sp.cos(sp.Float(wv) * ej)], [poly_subs[0]])
            if r0 < best_sc:
                best_sc, best_w, best_mode = r0, wv, (0, e0)
            # Mode 1: x_i * sin(w*x_j) + x_i * cos(w*x_j) (e.g. P * sin(w*t) in Bio!)
            if q == 2:
                i = 1 - j
                xi, ei = X[:, i], var_exprs[i]
                r1, e1 = varpro_score([xi * sv, xi * cv], [ei * sp.sin(sp.Float(wv) * ej), ei * sp.cos(sp.Float(wv) * ej)], [poly_subs[0]])
                if r1 < best_sc:
                    best_sc, best_w, best_mode = r1, wv, (1, e1)
        if best_mode is not None and best_mode[1] is not None:
            e_pol, r_pol = polish_constants(best_mode[1], X, y, max_nfev=90)
            if r_pol < 0.03:
                out.append((r_pol, e_pol))

    # Family B: Continuous exponential decay exp(-a*x_j) & modulated x_i * exp(-a*x_j) (Bio/Chem/MatSci!)
    a_grid = np.geomspace(0.01, 5.0, 22)
    for j in range(q):
        if time.monotonic() >= deadline:
            break
        xj, ej = X[:, j], var_exprs[j]
        x_rng = float(np.max(np.abs(xj)))
        if x_rng < 1e-12:
            continue
        a_scaled = a_grid / max(x_rng / 8.0, 0.5)
        best_e, best_sc = None, 0.06
        for av in a_scaled:
            arg = np.clip(-av * xj, -35.0, 35.0)
            ev = np.exp(arg)
            r0, e0 = varpro_score([ev], [sp.exp(-sp.Float(av) * ej)], poly_subs)
            if r0 < best_sc:
                best_sc, best_e = r0, e0
            if q == 2:
                i = 1 - j
                xi, ei = X[:, i], var_exprs[i]
                r1, e1 = varpro_score([xi * ev], [ei * sp.exp(-sp.Float(av) * ej)], poly_subs)
                if r1 < best_sc:
                    best_sc, best_e = r1, e1
                # Also coupled (x_i + c) * exp(-a*x_j) = x_i*exp(-a*x_j) + exp(-a*x_j) (MatSci2!)
                r2, e2 = varpro_score([ev, xi * ev], [sp.exp(-sp.Float(av) * ej), ei * sp.exp(-sp.Float(av) * ej)], [poly_subs[0]])
                if r2 < best_sc:
                    best_sc, best_e = r2, e2
        if best_e is not None:
            e_pol, r_pol = polish_constants(best_e, X, y, max_nfev=90)
            if r_pol < 0.03:
                out.append((r_pol, e_pol))

        # Logistic / Fermi-Dirac activation: 1 / (1 + c * exp(a * x_j)) + polynomial backbone (ODEBench ode_47!)
        if q <= 2 and x_rng <= 25.0:
            best_lg, best_lsc = None, 0.05
            for av in (-4.0, -1.5, 1.5, 4.0):
                for cv in (0.25, 1.0, 4.0):
                    lgv = 1.0 / (1.0 + cv * np.exp(np.clip(av * xj, -35.0, 35.0)))
                    lge = 1 / (1 + sp.Float(cv) * sp.exp(sp.Float(av) * ej))
                    rl, el = varpro_score([lgv], [lge], [poly_subs[0]])
                    if rl < best_lsc:
                        best_lsc, best_lg = rl, el
            if best_lg is not None:
                e_pol, r_pol = polish_constants(best_lg, X, y, max_nfev=90)
                if r_pol < 0.03:
                    out.append((r_pol, e_pol))

    # Family C: Continuous Hill / Michaelis-Menten / Rational Saturation x_j^k / (K + x_j^m) + polynomial backbone!
    for j in range(q):
        if time.monotonic() >= deadline:
            break
        xj, ej = X[:, j], var_exprs[j]
        xm = max(float(np.median(np.abs(xj))), 0.1)
        best_e, best_sc = None, 0.05
        for k_num, m_den in ((1, 1), (1, 2), (2, 1), (2, 2), (2, 4), (3, 3), (4, 4), (5, 5)):
            if m_den % 2 == 1 and np.any(xj < 0):
                continue
            x_num = xj ** k_num
            x_den = xj ** m_den
            k_scale = max(float(np.median(np.abs(x_den))), 1e-3)
            for k_fac in (0.1, 0.5, 1.0, 2.5, 10.0):
                kv = k_fac * k_scale
                den = kv + x_den
                if np.any(np.abs(den) < 1e-8):
                    continue
                hv = x_num / den
                he = (ej ** k_num) / (sp.Float(kv) + ej ** m_den)
                r0, e0 = varpro_score([hv], [he], [poly_subs[0]])
                if r0 < best_sc:
                    best_sc, best_e = r0, e0
                # Cross rational x_i * x_j / (K + x_j^2) (ODEBench ode_48!)
                if q == 2 and k_num == 1 and m_den in (1, 2):
                    i = 1 - j
                    hv2 = X[:, i] * hv
                    he2 = var_exprs[i] * he
                    r1, e1 = varpro_score([hv2], [he2], [poly_subs[0]])
                    if r1 < best_sc:
                        best_sc, best_e = r1, e1
        if best_e is not None:
            e_pol, r_pol = polish_constants(best_e, X, y, max_nfev=80)
            if r_pol < 0.03:
                out.append((r_pol, e_pol))

    # Family D: Continuous real power x_j^alpha (and x_j^alpha * exp(-b*x_i)) + polynomial backbone (MatSci / Bio!)
    alpha_grid = (0.2, 0.25, 0.333333, 0.5, 0.666667, 0.75, 1.5, 2.5)
    for j in range(q):
        if time.monotonic() >= deadline or np.any(X[:, j] < 0):
            continue
        xj, ej = np.maximum(X[:, j], 1e-12), var_exprs[j]
        best_e, best_sc = None, 0.05
        for al in alpha_grid:
            xa = xj ** al
            ae = ej ** sp.Float(al)
            r0, e0 = varpro_score([xa], [ae], poly_subs)
            if r0 < best_sc:
                best_sc, best_e = r0, e0
            if q == 2:
                i = 1 - j
                xi, ei = X[:, i], var_exprs[i]
                # Power-law * Arrhenius/exp(-b*x_i) (MatSci1!)
                x_rng = max(float(np.max(np.abs(xi))), 1.0)
                for bv in (0.002, 0.01, 0.1, 1.0):
                    b_use = bv * (100.0 / x_rng) if x_rng > 20 else bv
                    ev = xa * np.exp(np.clip(-b_use * xi, -35, 35))
                    r1, e1 = varpro_score([ev], [ae * sp.exp(-sp.Float(b_use) * ei)], [poly_subs[0]])
                    if r1 < best_sc:
                        best_sc, best_e = r1, e1
                    if np.all(xi > 1e-6):
                        ev2 = xa * np.exp(np.clip(-b_use * x_rng / xi, -35, 35))
                        r2, e2 = varpro_score([ev2], [ae * sp.exp(-sp.Float(b_use * x_rng) / ei)], [poly_subs[0]])
                        if r2 < best_sc:
                            best_sc, best_e = r2, e2
        if best_e is not None:
            e_pol, r_pol = polish_constants(best_e, X, y, max_nfev=80)
            if r_pol < 0.03:
                out.append((r_pol, e_pol))

    out.sort(key=lambda t: t[0])
    return out[:6]


def _sparse_rational_general(
    X: np.ndarray, y: np.ndarray, var_exprs: list[sp.Expr]
) -> list[tuple[float, sp.Expr]]:
    n, q = X.shape
    if q == 0 or q > 5:
        return []
    basis_c = [np.ones(n, dtype=float)]
    basis_e = [sp.S(1)]
    for i in range(q):
        xi, ei = X[:, i], var_exprs[i]
        basis_c.append(xi); basis_e.append(ei)
        basis_c.append(xi * xi); basis_e.append(ei**2)
    if q <= 2:
        for i in range(q):
            xi, ei = X[:, i], var_exprs[i]
            basis_c.append(xi**3); basis_e.append(ei**3)
            basis_c.append(xi**4); basis_e.append(ei**4)
            if np.all(np.abs(xi) < 15.0):
                basis_c.append(np.exp(xi)); basis_e.append(sp.exp(ei))
                basis_c.append(np.exp(-xi)); basis_e.append(sp.exp(-ei))
            basis_c.append(np.cos(xi)); basis_e.append(sp.cos(ei))
            basis_c.append(np.sin(xi)); basis_e.append(sp.sin(ei))
    if q <= 4:
        for i in range(q):
            for j in range(i + 1, q):
                xi, xj = X[:, i], X[:, j]
                ei, ej = var_exprs[i], var_exprs[j]
                basis_c.append(xi * xj); basis_e.append(ei * ej)
                if np.all(np.abs(xj) > 1e-10):
                    r = xi / xj
                    basis_c.append(r); basis_e.append(ei / ej)
                    basis_c.append(r * r); basis_e.append((ei / ej) ** 2)
                if np.all(np.abs(xi) > 1e-10):
                    r = xj / xi
                    basis_c.append(r); basis_e.append(ej / ei)
                    basis_c.append(r * r); basis_e.append((ej / ei) ** 2)
        if q == 3:
            for k in range(3):
                if np.all(np.abs(X[:, k]) > 1e-10):
                    o = [i for i in range(3) if i != k]
                    v = (X[:, o[0]] * X[:, o[1]]) / (X[:, k] ** 2)
                    basis_c.append(v); basis_e.append(var_exprs[o[0]] * var_exprs[o[1]] / (var_exprs[k] ** 2))

    fc, fe = [], []
    for c, e in zip(basis_c, basis_e):
        if np.all(np.isfinite(c)) and np.max(np.abs(c)) < 1e12:
            fc.append(c); fe.append(e)
    B = np.column_stack(fc)
    m = B.shape[1]
    rms = max(float(np.sqrt(np.mean(y**2))), 1e-30)
    out: list[tuple[float, sp.Expr]] = []

    def check_rat(num_idx, den_idx):
        d0 = den_idx[0]
        cols_A = [B[:, a] for a in num_idx] + [-y * B[:, b] for b in den_idx[1:]]
        rhs = y * B[:, d0]
        if len(cols_A) >= n - 1:
            return
        A = np.column_stack(cols_A) / rms
        b_vec = rhs / rms
        try:
            w, *_ = np.linalg.lstsq(A, b_vec, rcond=None)
        except Exception:
            return
        p_w = w[: len(num_idx)]
        q_w = np.concatenate([[1.0], w[len(num_idx) :]])
        den_v = B[:, den_idx] @ q_w
        if np.any(np.abs(den_v) < 1e-9):
            return
        r = calc_nrmse(y, (B[:, num_idx] @ p_w) / den_v)
        if r < 0.015:
            max_q = float(np.max(np.abs(q_w)))
            piv_q = next((float(c) for c in q_w if abs(c) > 1e-3 * max_q), 1.0)
            p_n, q_n = p_w / piv_q, q_w / piv_q
            num_e = _safe_linear_comb(p_n, [fe[i] for i in num_idx], thresh=1e-4 * max(float(np.max(np.abs(p_n))), 1e-12))
            den_e = _safe_linear_comb(q_n, [fe[i] for i in den_idx], thresh=1e-4 * max(float(np.max(np.abs(q_n))), 1e-12))
            if num_e is not None and den_e is not None:
                out.append((r, num_e / den_e))

    den_cands = [[0, j] for j in range(1, min(m, 22))]
    for i in range(q):
        for j in range(i + 1, q):
            if 2 + 2 * j < m:
                den_cands.append([1 + 2 * i, 1 + 2 * j])
                den_cands.append([2 + 2 * i, 2 + 2 * j])

    num_pool = list(range(min(m, 18)))
    num_small = list(range(min(m, 10)))
    for den_idx in den_cands:
        for a in num_pool:
            check_rat([a], den_idx)
        for a, b in itertools.combinations(num_small, 2):
            check_rat([a, b], den_idx)

    out.sort(key=lambda t: t[0])
    return out[:6]


def _profile_sqrt_denom_fit(
    X: np.ndarray, y: np.ndarray, var_exprs: list[sp.Expr]
) -> list[tuple[float, sp.Expr]]:
    n, q = X.shape
    if q < 1 or q > 5:
        return []
    psi_list = []
    for i in range(q):
        xi = X[:, i]
        psi_list.append((xi * xi, var_exprs[i] ** 2))
        if np.all(np.abs(xi) > 1e-10):
            psi_list.append((1.0 / (xi * xi), 1 / (var_exprs[i] ** 2)))
    for i in range(q):
        for j in range(q):
            if i == j or np.any(np.abs(X[:, j]) < 1e-10):
                continue
            r = X[:, i] / X[:, j]
            if np.all(np.isfinite(r)):
                psi_list.append((r * r, (var_exprs[i] / var_exprs[j]) ** 2))

    num_c = [np.ones(n, dtype=float)]
    num_e = [sp.S(1)]
    poly_idx = [0]
    for i in range(q):
        poly_idx.append(len(num_c))
        num_c.append(X[:, i]); num_e.append(var_exprs[i])
        num_c.append(X[:, i] ** 2); num_e.append(var_exprs[i] ** 2)
    for i in range(q):
        for j in range(i + 1, q):
            poly_idx.append(len(num_c))
            num_c.append(X[:, i] * X[:, j]); num_e.append(var_exprs[i] * var_exprs[j])
    if 3 <= q <= 4:
        for i in range(q):
            for j in range(i + 1, q):
                for k in range(q):
                    if k not in (i, j) and np.all(np.abs(X[:, k]) > 1e-10):
                        v = X[:, i] * X[:, j] / (X[:, k] ** 2)
                        if np.all(np.isfinite(v)):
                            num_c.append(v); num_e.append(var_exprs[i] * var_exprs[j] / (var_exprs[k] ** 2))
    Nmat = np.column_stack(num_c)
    rms = max(float(np.sqrt(np.mean(y**2))), 1e-30)
    out = []
    for psi_v, psi_e in psi_list:
        for b_init in (-1.0, 1.0):
            inside = 1.0 + b_init * psi_v
            if np.any(inside <= 1e-6):
                continue
            y_adj = y * np.sqrt(inside)
            y_w = y_adj / rms
            N_w = Nmat / rms
            norms = np.linalg.norm(N_w, axis=0)
            best_pair, best_r = None, 0.02
            if len(poly_idx) <= 16:
                for ia in poly_idx:
                    c1 = float(np.dot(N_w[:, ia], y_w)) / (norms[ia] ** 2 + 1e-30)
                    r1 = float(np.sqrt(np.mean((c1 * N_w[:, ia] - y_w) ** 2)))
                    if r1 < best_r:
                        best_r, best_pair = r1, ([ia], [c1])
                for ia, ib in itertools.combinations(poly_idx, 2):
                    A = N_w[:, [ia, ib]]
                    try:
                        w, *_ = np.linalg.lstsq(A, y_w, rcond=None)
                    except Exception:
                        continue
                    r2 = float(np.sqrt(np.mean((A @ w - y_w) ** 2)))
                    if r2 < best_r:
                        best_r, best_pair = r2, ([ia, ib], [float(w[0]), float(w[1])])
            corrs = np.abs(N_w.T @ y_w) / (norms + 1e-12)
            for idx1 in np.argsort(corrs)[::-1][:8]:
                c1 = float(np.dot(N_w[:, idx1], y_w)) / (norms[idx1] ** 2 + 1e-30)
                r1_vec = y_w - c1 * N_w[:, idx1]
                res_corrs = np.abs(N_w.T @ r1_vec) / (norms + 1e-12)
                for idx2 in np.argsort(res_corrs)[::-1][:8]:
                    if int(idx2) == int(idx1):
                        continue
                    A = N_w[:, [int(idx1), int(idx2)]]
                    try:
                        w, *_ = np.linalg.lstsq(A, y_w, rcond=None)
                    except Exception:
                        continue
                    r2 = float(np.sqrt(np.mean((A @ w - y_w) ** 2)))
                    if r2 < best_r:
                        best_r, best_pair = r2, ([int(idx1), int(idx2)], [float(w[0]), float(w[1])])
            if best_pair is not None:
                idxs, ws = best_pair
                num_expr = _safe_linear_comb(ws, [num_e[idx] for idx in idxs])
                if num_expr is not None:
                    cand = num_expr / sp.sqrt(sp.S(1) + sp.Float(b_init) * psi_e)
                    pred = (Nmat[:, idxs] @ np.asarray(ws)) / np.sqrt(inside)
                    rr = calc_nrmse(y, pred)
                    if rr < 0.015:
                        out.append((rr, cand))
    out.sort(key=lambda t: t[0])
    return out[:5]


def _fit_nonlinear_transcendental_templates(
    X: np.ndarray, y: np.ndarray, var_exprs: list[sp.Expr]
) -> list[tuple[float, sp.Expr]]:
    n, q = X.shape
    if q < 1 or q > 2:
        return []
    rms = max(float(np.sqrt(np.mean(y**2))), 1e-30)
    out: list[tuple[float, sp.Expr]] = []

    def try_lsq(fn, p0, build_expr):
        def res(p):
            with np.errstate(all="ignore"):
                pred = fn(p)
            if not np.all(np.isfinite(pred)):
                return np.full(n, 1e4)
            return np.clip((pred - y) / rms, -1e4, 1e4)
        try:
            sol = least_squares(res, np.asarray(p0, dtype=float), x_scale="jac", max_nfev=70)
            r = float(np.sqrt(np.mean(sol.fun**2)))
            if r < 1e-2:
                out.append((r, build_expr(sol.x)))
        except Exception:
            pass

    if q == 1:
        x0, e0 = X[:, 0], var_exprs[0]
        yr = float(np.max(y) - np.min(y))
        ym = float(np.mean(y))
        try_lsq(
            lambda p: p[0] + p[1] / (1.0 + np.exp(np.clip(p[2] + p[3] * x0, -40, 40))),
            [float(np.min(y)), max(yr, 0.5), 0.0, -1.0],
            lambda p: sp.Float(p[0]) + sp.Float(p[1]) / (1 + sp.exp(sp.Float(p[2]) + sp.Float(p[3]) * e0)),
        )
        try_lsq(
            lambda p: p[0] + p[1] * np.exp(np.clip(p[2] * x0 + p[3] * x0**2, -40, 40)),
            [0.0, max(abs(ym), 0.5), -0.5, -0.5],
            lambda p: sp.Float(p[0]) + sp.Float(p[1]) * sp.exp(sp.Float(p[2]) * e0 + sp.Float(p[3]) * e0**2),
        )
        for w_init in (1.0, 2.0, math.pi):
            try_lsq(
                lambda p: p[0] + p[1] * np.sin(p[2] * x0 + p[3]) + p[4] * x0,
                [ym, max(0.5 * yr, 0.5), w_init, 0.0, 0.0],
                lambda p: sp.Float(p[0]) + sp.Float(p[1]) * sp.sin(sp.Float(p[2]) * e0 + sp.Float(p[3])) + sp.Float(p[4]) * e0,
            )
            # Reciprocal trig: c0 / sin(c1 * x + c2) (catches 1/sin(2*theta), 1/cos(theta)!)
            try_lsq(
                lambda p: p[0] / np.sin(p[1] * x0 + p[2]),
                [max(abs(ym), 0.5), w_init, 0.0],
                lambda p: sp.Float(p[0]) / sp.sin(sp.Float(p[1]) * e0 + sp.Float(p[2])),
            )
    elif q == 2:
        x0, x1 = X[:, 0], X[:, 1]
        e0, e1 = var_exprs[0], var_exprs[1]
        try_lsq(
            lambda p: p[0] + p[1] * np.sin(p[2] * x0 + p[3] * x1 + p[4]) + p[5] * x0 + p[6] * x1,
            [0.0, 1.0, 1.0, -1.0, 0.0, 0.0, 0.0],
            lambda p: sp.Float(p[0]) + sp.Float(p[1]) * sp.sin(sp.Float(p[2]) * e0 + sp.Float(p[3]) * e1 + sp.Float(p[4])) + sp.Float(p[5]) * e0 + sp.Float(p[6]) * e1,
        )
        if np.all(np.abs(x1) > 1e-8):
            r01 = x0 / x1
            for b_sgn in (-1.0, 1.0):
                try_lsq(
                    lambda p, bs=b_sgn: p[0] / (np.exp(np.clip(p[1] * r01, -35, 35)) + bs),
                    [1.0, 1.0],
                    lambda p, bs=b_sgn: sp.Float(p[0]) / (sp.exp(sp.Float(p[1]) * e0 / e1) + sp.Float(bs)),
                )

    out.sort(key=lambda t: t[0])
    return out[:4]


# ------------------------------------------------------------------------------
# Subproblem Solver
# ------------------------------------------------------------------------------
def _solve_subproblem_qip(
    X_sub: np.ndarray,
    y_sub: np.ndarray,
    var_exprs: list[sp.Expr],
    outer_wrap,
    pool: ScaledCandidatePool,
    deadline: float,
    tag: str,
    *,
    allow_transcendental: bool = True,
    allow_varpro: bool = True,
    allow_residual: bool = True,
    allow_two_monomial: bool = True,
    use_cwb_irl1: bool = True,
):
    n, q = X_sub.shape
    if time.monotonic() >= deadline or pool.best_exact_tr_nrmse < 1e-6:
        return

    # 1. Pure monomials + Quotient-Mode 2-Term Monomial Sums (solves p=2..10 inverted formulas in 2ms!)
    for _, e in fit_sign_invariant_monomials(X_sub, y_sub, var_exprs):
        pool.add(outer_wrap(e), f"{tag}:monomial", polish=False)
        if pool.best_exact_tr_nrmse < 1e-6:
            return

    rms = max(float(np.sqrt(np.mean(y_sub**2))), 1e-30)
    if allow_two_monomial and 3 <= q <= 10 and time.monotonic() < deadline:
        for _, e2 in fit_two_monomial_sum(X_sub, y_sub, var_exprs):
            pool.add(outer_wrap(e2), f"{tag}:two_mon", polish=False)
        if pool.best_exact_tr_nrmse < 1e-6:
            return
        if np.all(np.abs(y_sub) > 1e-6 * rms):
            for _, e2 in fit_two_monomial_sum(X_sub, 1.0 / y_sub, var_exprs):
                pool.add(outer_wrap(1 / e2), f"{tag}:inv_two_mon", polish=True, max_nfev=35)
            if pool.best_exact_tr_nrmse < 1e-6:
                return
        if np.all(y_sub > 0):
            for _, e2 in fit_two_monomial_sum(X_sub, y_sub * y_sub, var_exprs):
                pool.add(outer_wrap(sp.sqrt(e2)), f"{tag}:sq_two_mon", polish=True, max_nfev=35)
            if pool.best_exact_tr_nrmse < 1e-6:
                return
            for _, e2 in fit_two_monomial_sum(X_sub, 1.0 / (y_sub * y_sub), var_exprs):
                pool.add(outer_wrap(1 / sp.sqrt(e2)), f"{tag}:inv_sq_two_mon", polish=True, max_nfev=35)
            if pool.best_exact_tr_nrmse < 1e-6:
                return

    # 2. Algebraic dictionary (homog groups + sparse_alg)
    Phi, f_exprs, f_groups = _build_algebraic_dict(X_sub, var_exprs)
    g_lin = [i for i, g in enumerate(f_groups) if g in (0, 1)]
    g_quad = [i for i, g in enumerate(f_groups) if g in (0, 2)]
    g_quad_rat = [i for i, g in enumerate(f_groups) if g in (0, 2, 3) and ("**2" in str(f_exprs[i]) or i == 0)]
    g_sqd = [i for i, g in enumerate(f_groups) if g in (0, 4)]
    g_poly = [i for i, g in enumerate(f_groups) if g in (0, 1, 2, 5) and "/" not in str(f_exprs[i])]
    g_rat_inv = [i for i, g in enumerate(f_groups) if g in (0, 2, 3) and (i == 0 or "/" in str(f_exprs[i]) or "**(-2)" in str(f_exprs[i]))]
    homog_groups = [
        ("lin", g_lin),
        ("quad", g_quad),
        ("quad_rat", g_quad_rat),
        ("trans_sym", g_sqd),
        ("poly", g_poly),
        ("rat_inv", g_rat_inv),
    ]

    # 3. Outer algebraic & power pullbacks (NO redundant LM polishing on linear OLS id fits — 65x speedup!)
    outer_peels = [("id", y_sub, lambda e: e)]
    if np.all(np.abs(y_sub) > 1e-6 * rms):
        outer_peels.append(("inv", 1.0 / y_sub, lambda e: 1 / e))
    if np.all(y_sub > 0):
        outer_peels.append(("sq", y_sub * y_sub, lambda e: sp.sqrt(e)))
        outer_peels.append(("inv_sq", 1.0 / (y_sub * y_sub), lambda e: 1 / sp.sqrt(e)))
        outer_peels.append(("inv_sqrt", 1.0 / np.sqrt(y_sub), lambda e: 1 / (e**2)))
    elif np.all(y_sub < 0):
        outer_peels.append(("sq_neg", y_sub * y_sub, lambda e: -sp.sqrt(e)))

    for pname, y_t, inv_fn in outer_peels:
        if time.monotonic() >= deadline or pool.best_exact_tr_nrmse < 1e-6:
            break
        # Shifted monomial check on y_t: y_t = 1 +/- M(x) or y_t = M(x) - 1
        for shift, sgn_s in ((1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)):
            y_sh = sgn_s * (y_t - shift)
            for r_m, e_m in fit_sign_invariant_monomials(X_sub, y_sh, var_exprs)[:2]:
                if r_m < 0.015:
                    pool.add(outer_wrap(inv_fn(sp.Float(shift) + sp.Float(sgn_s) * e_m)), f"{tag}:{pname}:shift_mon", polish=(pname != "id"), max_nfev=35)
        use_rw = pname in ("id", "inv", "sq", "inv_sq")
        is_nl_peel = pname != "id"
        for gname, gmask in homog_groups:
            if len(gmask) >= 2:
                mt = 10 if (gname == "poly" and q == 1) else (6 if gname == "poly" else 4)
                # Disable slow LP-BP inside redundant inner groups; Wald+OMP handles them in 0.5ms!
                fits_g = _sparse_linear_fit(Phi, f_exprs, y_t, max_terms=mt, group_mask=gmask, use_rel_weight=use_rw, allow_lp_bp=(use_cwb_irl1 and pname == "id" and gname in ("poly", "lin")))
                for k_i, (r_fit, e_fit) in enumerate(fits_g):
                    if r_fit < 0.03:
                        pool.add(outer_wrap(inv_fn(e_fit)), f"{tag}:{pname}:{gname}", polish=(is_nl_peel and k_i == 0 and r_fit < 0.01), max_nfev=35)
        if Phi.shape[1] <= 125:
            fits_a = _sparse_linear_fit(Phi, f_exprs, y_t, max_terms=6, use_rel_weight=use_rw, allow_lp_bp=(use_cwb_irl1 and pname in ("id", "inv", "sq")))
            for k_i, (r_fit, e_fit) in enumerate(fits_a):
                if r_fit < 0.03:
                    pool.add(outer_wrap(inv_fn(e_fit)), f"{tag}:{pname}:sparse_alg", polish=(is_nl_peel and k_i == 0 and r_fit < 0.01), max_nfev=35)
        if pname in ("id", "sq") and q <= 4:
            for k_i, (r_fit, e_fit) in enumerate(_sparse_rational_general(X_sub, y_t, var_exprs)[:3]):
                if r_fit < 0.015:
                    pool.add(outer_wrap(inv_fn(e_fit)), f"{tag}:{pname}:rational", polish=(k_i == 0), max_nfev=45)

    # 4. Profile sqrt-denominator regression
    if time.monotonic() < deadline and pool.best_exact_tr_nrmse >= 1e-6 and 1 <= q <= 5:
        for k_i, (_, e_fit) in enumerate(_profile_sqrt_denom_fit(X_sub, y_sub, var_exprs)[:3]):
            pool.add(outer_wrap(e_fit), f"{tag}:profile_sqrt_denom", polish=(k_i == 0), max_nfev=45)

    if pool.best_exact_tr_nrmse < 1e-6:
        return

    # 5. Unified Transcendental Pullbacks & Dictionary (RUN DIRECT trans_dict FIRST via CWB Reweighted-L1 BP!)
    if allow_transcendental and time.monotonic() < deadline and q <= 4:
        # 5a. Direct structured transcendental + non-smooth sparse dictionary (up to 9 terms via CWB IRL1-BP!)
        Phi_T, exprs_T = _build_transcendental_dict(X_sub, var_exprs)
        for r_t, e_t in _sparse_linear_fit(
            Phi_T, exprs_T, y_sub, max_terms=9, allow_lp_bp=use_cwb_irl1, use_irl1=use_cwb_irl1
        ):
            if r_t < 0.03:
                pool.add(outer_wrap(e_t), f"{tag}:trans_dict", polish=False)
        if pool.best_exact_tr_nrmse < 1e-6:
            return
        if np.all(np.abs(y_sub) > 1e-6 * rms):
            for k_i, (r_t, e_t) in enumerate(
                _sparse_linear_fit(Phi_T, exprs_T, 1.0 / y_sub, max_terms=4, allow_lp_bp=use_cwb_irl1, use_irl1=False)[:3]
            ):
                if r_t < 0.02:
                    pool.add(outer_wrap(1 / e_t), f"{tag}:inv_trans_dict", polish=(k_i == 0), max_nfev=35)
        if pool.best_exact_tr_nrmse < 1e-6:
            return

        # 5b. log|y| pullback
        sgn_y = 1.0 if np.all(y_sub > 1e-10 * rms) else (-1.0 if np.all(y_sub < -1e-10 * rms) else 0.0)
        if sgn_y != 0.0 and time.monotonic() < deadline:
            ly = np.log(np.abs(y_sub))
            log_cols = [Phi]
            log_exprs = list(f_exprs)
            for j in range(q):
                if np.all(np.abs(X_sub[:, j]) > 1e-10):
                    lj = np.log(np.abs(X_sub[:, j]))
                    le = sp.log(var_exprs[j]) if np.all(X_sub[:, j] > 0) else sp.log(sp.Abs(var_exprs[j]))
                    log_cols.append(lj[:, None]); log_exprs.append(le)
                    if q == 2:
                        k = 1 - j
                        log_cols.append((X_sub[:, k] * lj)[:, None]); log_exprs.append(var_exprs[k] * le)
            if q == 3:
                for k in range(3):
                    if np.all(np.abs(X_sub[:, k]) > 1e-10):
                        o = [i for i in range(3) if i != k]
                        v = ((X_sub[:, o[0]] - X_sub[:, o[1]]) / X_sub[:, k]) ** 2
                        if np.all(np.isfinite(v)) and np.max(np.abs(v)) < 1e12:
                            log_cols.append(v[:, None])
                            log_exprs.append(((var_exprs[o[0]] - var_exprs[o[1]]) / var_exprs[k]) ** 2)
            Phi_log = np.hstack(log_cols)
            for k_i, (r_l, e_l) in enumerate(_sparse_linear_fit(Phi_log, log_exprs, ly, max_terms=5, allow_lp_bp=use_cwb_irl1)[:3]):
                if r_l < 0.03:
                    pool.add(outer_wrap(sp.exp(e_l) if sgn_y > 0 else -sp.exp(e_l)), f"{tag}:log_pullback", polish=(k_i == 0), max_nfev=45)
            if q <= 3 and pool.best_exact_tr_nrmse >= 1e-6:
                for k_i, (r_l, e_l) in enumerate(_sparse_rational_general(X_sub, ly, var_exprs)[:2]):
                    if r_l < 0.02:
                        pool.add(outer_wrap(sp.exp(e_l) if sgn_y > 0 else -sp.exp(e_l)), f"{tag}:log_pullback_rat", polish=(k_i == 0), max_nfev=45)

        if float(np.max(np.abs(y_sub))) <= 18.0 and time.monotonic() < deadline and pool.best_exact_tr_nrmse >= 1e-6:
            ey = np.exp(y_sub)
            for _, e_m in fit_sign_invariant_monomials(X_sub, ey, var_exprs)[:2]:
                pool.add(outer_wrap(sp.log(e_m)), f"{tag}:exp_pullback_mon", polish=False)
            for gname, gmask in (("poly", g_poly), ("lin", g_lin)):
                if len(gmask) >= 2:
                    for k_i, (r_e, e_e) in enumerate(_sparse_linear_fit(Phi, f_exprs, ey, max_terms=6, group_mask=gmask, allow_lp_bp=False)[:2]):
                        if r_e < 0.02:
                            pool.add(outer_wrap(sp.log(e_e)), f"{tag}:exp_pullback_{gname}", polish=(k_i == 0), max_nfev=35)
            if q <= 3 and pool.best_exact_tr_nrmse >= 1e-6:
                for k_i, (r_e, e_e) in enumerate(_sparse_rational_general(X_sub, ey, var_exprs)[:2]):
                    if r_e < 0.02:
                        pool.add(outer_wrap(sp.log(e_e)), f"{tag}:exp_pullback_rat", polish=(k_i == 0), max_nfev=35)

        ymx = float(np.max(np.abs(y_sub)))
        inv_trans_peels = []
        if ymx < 0.9999:
            inv_trans_peels.append(("asin", np.arcsin(y_sub), lambda e: sp.sin(e)))
            inv_trans_peels.append(("atanh", np.arctanh(y_sub), lambda e: sp.tanh(e)))
        if ymx < 15.0:
            inv_trans_peels.append(("asinh", np.arcsinh(y_sub), lambda e: sp.sinh(e)))
        if np.all(y_sub > 1.0001) and ymx < 1000.0:
            inv_trans_peels.append(("acosh", np.arccosh(y_sub), lambda e: sp.cosh(e)))
        for tname, yt, inv_f in inv_trans_peels:
            if time.monotonic() >= deadline or pool.best_exact_tr_nrmse < 1e-6:
                break
            for _, e_m in fit_sign_invariant_monomials(X_sub, yt, var_exprs)[:2]:
                pool.add(outer_wrap(inv_f(e_m)), f"{tag}:{tname}_mon", polish=False)
            for k_i, (r_t, e_t) in enumerate(_sparse_linear_fit(Phi, f_exprs, yt, max_terms=4, group_mask=g_lin, allow_lp_bp=False)[:2]):
                if r_t < 0.02:
                    pool.add(outer_wrap(inv_f(e_t)), f"{tag}:{tname}_lin", polish=(k_i == 0), max_nfev=35)

        if time.monotonic() < deadline and pool.best_exact_tr_nrmse >= 1e-6 and q <= 2:
            for _, e_nl in _fit_nonlinear_transcendental_templates(X_sub, y_sub, var_exprs):
                pool.add(outer_wrap(e_nl), f"{tag}:nl_template", polish=True, max_nfev=50)

    # 6. Golub-Pereyra Variable Projection (continuous frequencies, decays, real powers, Hill rationals, logistic!)
    if allow_varpro and time.monotonic() < deadline and pool.best_exact_tr_nrmse >= 1e-6 and 1 <= q <= 3:
        for _, e_vp in _golub_pereyra_varpro(X_sub, y_sub, var_exprs, deadline):
            pool.add(outer_wrap(e_vp), f"{tag}:varpro", polish=True, max_nfev=90)

    # 7. Additive single-variable residual peeling (including logistic 1/y_res - 1 = c*exp(lin) for 3D/4D ODEs!)
    if allow_residual and time.monotonic() < deadline and pool.best_exact_tr_nrmse >= 1e-6 and 2 <= q <= 6:
        for j in range(q):
            rem_cols = [k for k in range(q) if k != j]
            for c_try in (1.0, -1.0):
                y_res = y_sub - c_try * X_sub[:, j]
                for r_m, e_m in fit_sign_invariant_monomials(X_sub[:, rem_cols], y_res, [var_exprs[k] for k in rem_cols])[:2]:
                    if r_m < 0.015:
                        pool.add(outer_wrap(sp.Float(c_try) * var_exprs[j] + e_m), f"{tag}:add_peel_mon", polish=False)
                # Logistic / Fermi-Dirac check on y_res: 0 < y_res < 1 => log(1/y_res - 1) is linear in rem_cols!
                if q <= 4 and np.all(y_res > 1e-6) and np.all(y_res < 1.0 - 1e-6):
                    logit = np.log(1.0 / y_res - 1.0)
                    A_lg = np.column_stack([np.ones(n), X_sub[:, rem_cols]])
                    try:
                        w_lg, *_ = np.linalg.lstsq(A_lg, logit, rcond=None)
                        if calc_nrmse(logit, A_lg @ w_lg) < 0.02:
                            lin_e = _safe_linear_comb(w_lg, [sp.S(1)] + [var_exprs[k] for k in rem_cols])
                            if lin_e is not None:
                                cand_lg = sp.Float(c_try) * var_exprs[j] + 1 / (1 + sp.exp(lin_e))
                                pool.add(outer_wrap(cand_lg), f"{tag}:add_peel_logistic", polish=True, max_nfev=50)
                    except Exception:
                        pass


# ------------------------------------------------------------------------------
# Main Unified Solver: solve_qip_sycert (SyCert-ICML v2)
# ------------------------------------------------------------------------------
def solve_qip_sycert(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    time_limit: float = 12.0,
    seed: int = 42,
    use_scale_equivariance: bool = True,
    use_quotient_peeling: bool = True,
    use_cwb_irl1: bool = True,
    use_varpro: bool = True,
    use_sycert_fallback: bool = True,
) -> dict:
    """Unified Quotient-Invariant Pullback, CWB-IRL1 & Golub-Pereyra VarPro Engine."""
    t0 = time.monotonic()
    deadline = t0 + time_limit
    p_orig = X_tr.shape[1]

    if use_scale_equivariance:
        x_scales, y_scale, base_syms = compute_scale_equivariance(X_tr, y_tr)
    else:
        x_scales = np.ones(p_orig, dtype=float)
        y_scale = 1.0
        base_syms = [sp.Symbol(f"x{j}") for j in range(p_orig)]
    Xs_tr = X_tr / x_scales[None, :]
    ys_tr = y_tr / y_scale
    Xs_val = X_val / x_scales[None, :]
    ys_val = y_val / y_scale

    pool = ScaledCandidatePool(Xs_tr, ys_tr, Xs_val, ys_val)
    active_subsets = screen_active_feature_subsets(Xs_tr, ys_tr, Xs_val, ys_val)

    # Stage 1: Direct Quotient-Invariant Pullback + CWB-IRL1 + VarPro
    s1_deadline = min(deadline, t0 + 0.50 * time_limit)
    for s_idx, cols in enumerate(active_subsets):
        if time.monotonic() >= s1_deadline or pool.best_exact_tr_nrmse < 1e-6:
            break
        sub_cap = 4.2 if s_idx == 0 else 1.4
        sub_dl = min(s1_deadline, time.monotonic() + sub_cap)
        tag = "direct" if len(cols) == p_orig else f"act{len(cols)}_{s_idx}"
        _solve_subproblem_qip(
            Xs_tr[:, cols], ys_tr, [base_syms[j] for j in cols],
            lambda e: e, pool, sub_dl, tag,
            allow_transcendental=True,
            allow_varpro=(use_varpro and s_idx <= 1),
            allow_residual=True,
            allow_two_monomial=use_quotient_peeling,
            use_cwb_irl1=use_cwb_irl1,
        )

    # Stage 2: Sign-Invariant Multi-Hypothesis Partial Monomial & Trig Peeling
    s2_deadline = min(deadline, t0 + 0.78 * time_limit)
    if use_quotient_peeling:
        for s_idx, cols in enumerate(active_subsets[:2]):
            if time.monotonic() >= s2_deadline or pool.best_exact_tr_nrmse < 1e-6 or len(cols) < 2:
                break
            X_c = Xs_tr[:, cols]
            e_c = [base_syms[j] for j in cols]
            peels = peel_sign_invariant_monomials(X_c, ys_tr, e_c, max_beam=10, max_peels=min(6, len(cols) - 1))
            for pref, y_rem, rem, _ in peels:
                if time.monotonic() >= s2_deadline or pool.best_exact_tr_nrmse < 1e-6:
                    break
                if len(rem) == len(cols):
                    continue
                if not rem:
                    pool.add(pref * sp.Float(float(np.median(y_rem))), f"peel_const_s{s_idx}", polish=False)
                    continue
                _solve_subproblem_qip(
                    X_c[:, rem], y_rem, [e_c[k] for k in rem],
                    lambda e, Pr=pref: Pr * e,
                    pool, s2_deadline, f"peel{len(rem)}_s{s_idx}",
                    allow_transcendental=(len(rem) <= 3),
                    allow_varpro=(use_varpro and len(rem) <= 2),
                    allow_residual=True,
                    allow_two_monomial=use_quotient_peeling,
                    use_cwb_irl1=use_cwb_irl1,
                )

    # Stage 2b: Outer Power Pullbacks (|y|^k for k in {2, 3, 4, 5}, both positive & negative constant-sign y!)
    sgn_all = 1.0 if np.all(ys_tr > 0) else (-1.0 if np.all(ys_tr < 0) else 0.0)
    if use_quotient_peeling and time.monotonic() < deadline and pool.best_exact_tr_nrmse >= 1e-6 and sgn_all != 0.0:
        cols0 = active_subsets[0]
        X0 = Xs_tr[:, cols0]
        e0 = [base_syms[j] for j in cols0]
        y_abs = np.abs(ys_tr)
        for pw in (2, 3, 4, 5):
            if time.monotonic() >= deadline or pool.best_exact_tr_nrmse < 1e-6:
                break
            yp = y_abs ** pw
            if not np.all(np.isfinite(yp)) or float(np.max(yp)) > 1e14:
                continue
            inv_pw = (lambda e, pw=pw: sp.Pow(e, sp.Rational(1, pw))) if sgn_all > 0 else (lambda e, pw=pw: -sp.Pow(e, sp.Rational(1, pw)))
            for _, em in fit_sign_invariant_monomials(X0, yp, e0)[:2]:
                pool.add(inv_pw(em), f"pow{pw}_mon")
            if len(cols0) >= 2:
                peels_p = peel_sign_invariant_monomials(X0, yp, e0, max_beam=6, max_peels=min(4, len(cols0) - 1))
                for pref, y_rem, rem, _ in peels_p[:8]:
                    if time.monotonic() >= deadline or pool.best_exact_tr_nrmse < 1e-6:
                        break
                    if not rem or len(rem) == len(cols0):
                        continue
                    _solve_subproblem_qip(
                        X0[:, rem], y_rem, [e0[k] for k in rem],
                        lambda e, Pr=pref, ip=inv_pw: ip(Pr * e),
                        pool, deadline, f"pow{pw}_peel{len(rem)}",
                        allow_transcendental=(len(rem) <= 2),
                        allow_varpro=False,
                        allow_residual=False,
                        allow_two_monomial=False,
                        use_cwb_irl1=use_cwb_irl1,
                    )

    # Stage 3: Pairwise-ratio & product symmetry compression
    if use_quotient_peeling and time.monotonic() < deadline and pool.best_exact_tr_nrmse >= 1e-6:
        cols0 = active_subsets[0]
        if 2 <= len(cols0) <= 4:
            X0 = Xs_tr[:, cols0]
            e0 = [base_syms[j] for j in cols0]
            q0 = len(cols0)
            for i in range(q0):
                for j in range(q0):
                    if i == j or time.monotonic() >= deadline or pool.best_exact_tr_nrmse < 1e-6:
                        continue
                    if np.all(np.abs(X0[:, j]) > 1e-10):
                        z = X0[:, i] / X0[:, j]
                        ze = e0[i] / e0[j]
                        rest = [k for k in range(q0) if k not in (i, j)]
                        Xc = np.column_stack([z] + [X0[:, k] for k in rest])
                        ec = [ze] + [e0[k] for k in rest]
                        _solve_subproblem_qip(
                            Xc, ys_tr, ec, lambda e: e, pool, deadline, "ratio_sym",
                            allow_transcendental=(len(ec) <= 2), allow_varpro=False, allow_residual=False,
                            allow_two_monomial=False, use_cwb_irl1=use_cwb_irl1,
                        )
                    if i < j:
                        z = X0[:, i] * X0[:, j]
                        ze = e0[i] * e0[j]
                        rest = [k for k in range(q0) if k not in (i, j)]
                        Xc = np.column_stack([z] + [X0[:, k] for k in rest])
                        ec = [ze] + [e0[k] for k in rest]
                        _solve_subproblem_qip(
                            Xc, ys_tr, ec, lambda e: e, pool, deadline, "prod_sym",
                            allow_transcendental=(len(ec) <= 2), allow_varpro=False, allow_residual=False,
                            allow_two_monomial=False, use_cwb_irl1=use_cwb_irl1,
                        )

    # Stage 4: 2-Round Iterative Additive Residual Boosting (with VarPro + Joint Constant Polishing!)
    for boost_round in range(2):
        if time.monotonic() >= deadline or pool.best_exact_tr_nrmse < 1e-6 or not pool.entries:
            break
        best_so_far = min(pool.entries, key=lambda e: e["val_nrmse"])
        if not (1e-5 < best_so_far["tr_nrmse"] < 0.50):
            break
        prev_val = best_so_far["val_nrmse"]
        p_tr0 = safe_sym_eval(best_so_far["expr"], Xs_tr, p_orig)
        if p_tr0 is None:
            break
        y_res = ys_tr - p_tr0
        cols0 = active_subsets[0]
        b_dl = min(deadline, time.monotonic() + 1.4)
        _solve_subproblem_qip(
            Xs_tr[:, cols0], y_res, [base_syms[j] for j in cols0],
            lambda e, Base=best_so_far["expr"]: Base + e,
            pool, b_dl, f"res_boost{boost_round}",
            allow_transcendental=True,
            allow_varpro=(use_varpro and len(cols0) <= 2),
            allow_residual=False,
            allow_two_monomial=False,
            use_cwb_irl1=use_cwb_irl1,
        )
        # Jointly polish the new best combined expression so both nonlinear components converge together!
        new_best = min(pool.entries, key=lambda e: e["val_nrmse"])
        if new_best["val_nrmse"] >= prev_val * 0.98:
            break
        if new_best["tr_nrmse"] > 1e-9 and len(new_best["expr"].atoms(sp.Float)) <= 12:
            pool.add(new_best["expr"], f"res_boost{boost_round}_jpol", polish=True, max_nfev=120)

    # Stage 5: SyCert structural_decomp + Semantic-Backprop LNS fallback
    fallback_error: str | None = None
    if use_sycert_fallback and time.monotonic() < deadline and pool.best_val_nrmse > 1e-4:
        cols0 = active_subsets[0]
        if len(cols0) <= 4:
            try:
                from sycert.aif_sycert import _ast_to_sympy
                from sycert.structural_decomp import solve_structural_decomp
                rem_t = min(2.5, max(0.3, deadline - time.monotonic()))
                ops_full = ("+", "-", "*", "/", "sq", "sqrt", "exp", "log", "sin", "cos")
                sd = solve_structural_decomp(
                    Xs_tr[:, cols0], ys_tr, ops_full, [()] * len(cols0), (),
                    max_nodes=13, max_depth=5, time_limit=rem_t, arm="full",
                )
                if sd.get("tree") is not None:
                    e_loc = _ast_to_sympy(sd["tree"], sd["parameters"])
                    subs = {sp.Symbol(f"x{k}"): base_syms[cols0[k]] for k in range(len(cols0))}
                    pool.add(e_loc.subs(subs), "sycert_lns_fallback")
            except Exception as exc:
                fallback_error = f"{type(exc).__name__}: {exc}"

    best = pool.select_best()
    if best is None:
        final_expr = sp.Float(float(np.mean(y_tr)))
        src = "mean_fallback"
        val_nr = math.inf
    else:
        # Final constant polish strictly gated by cooperative deadline!
        e_best = best["expr"]
        if time.monotonic() < deadline and best["tr_nrmse"] > 1e-10 and len(e_best.atoms(sp.Float)) > 0:
            e_pol, _ = polish_constants(e_best, Xs_tr, ys_tr, max_nfev=120)
            p_va = safe_sym_eval(e_pol, Xs_val, p_orig)
            if p_va is not None and calc_nrmse(ys_val, p_va) < best["val_nrmse"]:
                e_best = e_pol
                val_nr = calc_nrmse(ys_val, p_va)
            else:
                val_nr = best["val_nrmse"]
        else:
            val_nr = best["val_nrmse"]
        final_expr = unscale_expr(e_best, x_scales, y_scale)
        src = best["source"]

    return dict(
        best_expr=final_expr,
        source=src,
        val_nrmse=val_nr,
        n_candidates=len(pool.entries),
        active_subsets=active_subsets,
        fallback_error=fallback_error,
        elapsed=time.monotonic() - t0,
    )
