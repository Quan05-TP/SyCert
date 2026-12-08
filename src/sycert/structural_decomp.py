"""Multi-hypothesis structural decomposition and semantic-backpropagation subtree-block LNS.

Implements a deterministic, grammar-legal primal solver and verifiable SyCert primal oracle:
  1. Log-MSE multi-hypothesis beam: Buckingham-Pi target monomial factoring, repeated/dimensionless
     subexpression compression, multi-level outer unary/reciprocal/affine peels, and joint-basis
     additive / signed-multiplicative separability detection (strictly on training rows).
  2. Symmetric exact-residual transfer across subproblems with shared typed subtree pool.
  3. Analytical semantic-backpropagation subtree-block replacement LNS with joint bounded
     nonlinear constant re-optimization (supporting MSE, L1, and Huber losses).
"""

from __future__ import annotations

import itertools
import math
import time
import warnings
from fractions import Fraction as F

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.optimize import least_squares

if __package__:
    from . import loss_bounds as lb, typed_grammar as tg
else:
    import loss_bounds as lb
    import typed_grammar as tg

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ------------------------------------------------------------------------------
# AST & Dimensional Helpers
# ------------------------------------------------------------------------------
def ast_depth(t) -> int:
    return 0 if len(t) == 1 else 1 + max(ast_depth(c) for c in t[1:])


def ast_size(t) -> int:
    return 1 if len(t) == 1 else 1 + sum(ast_size(c) for c in t[1:])


def ast_nconst(t) -> int:
    if len(t) == 1:
        return 1 if t[0] == "cst" else 0
    return sum(ast_nconst(c) for c in t[1:])


def ast_has_var(t) -> bool:
    if len(t) == 1:
        return t[0].startswith("x")
    return any(ast_has_var(c) for c in t[1:])


def ast_unit(t, var_units):
    if not var_units or len(var_units[0]) == 0:
        return ()
    zero = tuple(F(0) for _ in var_units[0])
    op = t[0]
    if len(t) == 1:
        if op == "cst":
            return zero
        return tuple(F(v) for v in var_units[int(op[1:])])
    cu = [ast_unit(c, var_units) for c in t[1:]]
    if any(u is None for u in cu):
        return None
    return tg.result_unit(op, *cu)


def ast_valid(t, ops_set, var_units, target_unit, max_nodes, max_depth) -> bool:
    if ast_depth(t) > max_depth or ast_size(t) > max_nodes or not ast_has_var(t):
        return False

    def ok_ops(node):
        if len(node) == 1:
            return True
        if node[0] not in ops_set:
            return False
        return all(ok_ops(c) for c in node[1:])

    if not ok_ops(t):
        return False
    if target_unit and len(target_unit) > 0:
        u = ast_unit(t, var_units)
        if u is None or u != tuple(F(v) for v in target_unit):
            return False
    return True


def ast_subst_var(t, mapping):
    if len(t) == 1:
        return mapping.get(t[0], t)
    return (t[0], *(ast_subst_var(c, mapping) for c in t[1:]))


def _all_subtrees_with_paths(tree, path=()):
    yield path, tree
    if len(tree) > 1:
        for i, ch in enumerate(tree[1:], 1):
            yield from _all_subtrees_with_paths(ch, path + (i,))


def _replace_at(tree, path, new_sub):
    if not path:
        return new_sub
    i, *rest = path
    return (*tree[:i], _replace_at(tree[i], rest, new_sub), *tree[i + 1 :])


def ast_eval_fast(t, X, params):
    """Vectorized numpy evaluation returning 1D array or None on domain violation."""
    it = iter(params)
    n = len(X)

    def visit(node):
        op = node[0]
        if len(node) == 1:
            if op == "cst":
                return np.full(n, float(next(it)), dtype=float)
            return X[:, int(op[1:])]
        if len(node) == 2:
            a = visit(node[1])
            if a is None:
                return None
            if op == "sq":
                out = a * a
            elif op == "sqrt":
                if np.any(a < -1e-12):
                    return None
                out = np.sqrt(np.maximum(a, 0.0))
            elif op == "log":
                if np.any(a <= 1e-12):
                    return None
                out = np.log(a)
            elif op == "exp":
                if np.any(a > 60.0):
                    return None
                out = np.exp(a)
            elif op == "sin":
                out = np.sin(a)
            elif op == "cos":
                out = np.cos(a)
            else:
                return None
        else:
            a = visit(node[1])
            if a is None:
                return None
            b = visit(node[2])
            if b is None:
                return None
            if op == "+":
                out = a + b
            elif op == "-":
                out = a - b
            elif op == "*":
                out = a * b
            elif op == "/":
                if np.any(np.abs(b) < 1e-12):
                    return None
                out = a / b
            else:
                return None
        if not np.all(np.isfinite(out)):
            return None
        return out

    with np.errstate(all="ignore"):
        res = visit(t)
    if res is None or not np.all(np.isfinite(res)):
        return None
    return res


def _eval_loss_arr(pred, y, loss_type="mse", huber_kappa=1.0) -> float:
    if pred is None or not np.all(np.isfinite(pred)):
        return math.inf
    r = pred - y
    if loss_type == "l1":
        return float(np.mean(np.abs(r)))
    if loss_type == "huber":
        ar = np.abs(r)
        k = float(huber_kappa)
        return float(np.mean(np.where(ar <= k, 0.5 * r * r, k * (ar - 0.5 * k))))
    return float(np.mean(r * r))


def fit_tree_constants(
    tree,
    X,
    y,
    const_dom=(-10.0, 10.0),
    *,
    loss_type="mse",
    huber_kappa=1.0,
    max_nfev=65,
    n_starts=2,
    init_guess=None,
):
    """Joint bounded nonlinear constant optimization over all `cst` leaves in `tree`."""
    k = ast_nconst(tree)
    lo, hi = float(const_dom[0]), float(const_dom[1])
    if k == 0:
        pred = ast_eval_fast(tree, X, ())
        return _eval_loss_arr(pred, y, loss_type, huber_kappa), ()

    starts = []
    if init_guess is not None and len(init_guess) == k:
        starts.append(np.clip(np.asarray(init_guess, dtype=float), lo + 1e-6, hi - 1e-6))
    starts.append(np.full(k, 0.7))
    if n_starts >= 2:
        starts.append(np.full(k, 1.5))
    if n_starts >= 3:
        starts.append(np.full(k, -0.7))

    # Subsample cleanly when N is huge for fast screening; re-evaluate on full X if needed
    if len(X) > 256:
        idx = np.linspace(0, len(X) - 1, 256, dtype=int)
        Xs, ys = X[idx], y[idx]
    else:
        Xs, ys = X, y

    lsq_loss = "linear"
    f_scale = 1.0
    if loss_type == "huber":
        lsq_loss, f_scale = "huber", float(huber_kappa)
    elif loss_type == "l1":
        lsq_loss, f_scale = "soft_l1", 1e-2

    y_scale = max(float(np.std(ys)), 1e-3) if lsq_loss == "linear" else 1.0
    best_obj = math.inf
    best_p = None

    def resid(p):
        pred = ast_eval_fast(tree, Xs, p)
        if pred is None:
            return np.full(len(ys), 1e4)
        return np.clip((pred - ys) / y_scale, -1e4, 1e4)

    for st in starts[: n_starts + (1 if init_guess is not None else 0)]:
        if ast_eval_fast(tree, Xs, st) is None:
            found = False
            for cand in (0.5, 1.0, 2.0, -0.5, -1.5, 0.25, -2.0):
                st2 = np.full(k, cand)
                if ast_eval_fast(tree, Xs, st2) is not None:
                    st = st2
                    found = True
                    break
            if not found:
                continue
        try:
            res = least_squares(
                resid,
                st,
                bounds=(lo, hi),
                loss=lsq_loss,
                f_scale=f_scale,
                max_nfev=max_nfev,
                ftol=1e-12,
                xtol=1e-12,
                gtol=1e-12,
            )
            pred_full = ast_eval_fast(tree, X, res.x)
            obj = _eval_loss_arr(pred_full, y, loss_type, huber_kappa)
            if obj < best_obj:
                best_obj = obj
                best_p = tuple(float(v) for v in res.x)
                if best_obj < 1e-14:
                    break
        except Exception:
            continue
    return best_obj, best_p


# ------------------------------------------------------------------------------
# Pillar 1: Log-MSE Multi-Hypothesis Decomposition Detector (Train-Only, Robust)
# ------------------------------------------------------------------------------
def _basis_features(Z, fit_idx, deg_1d=6, deg_2d=4):
    if Z.ndim == 1:
        Z = Z[:, None]
    _, m = Z.shape
    mu = np.mean(Z[fit_idx], axis=0)
    sd = np.std(Z[fit_idx], axis=0) + 1e-12
    Zs = (Z - mu) / sd
    cols = []
    if m == 1:
        u = Zs[:, 0]
        for p in range(1, deg_1d + 1):
            cols.append(u**p)
    elif m == 2:
        u, v = Zs[:, 0], Zs[:, 1]
        for d_tot in range(1, deg_2d + 1):
            for i in range(d_tot + 1):
                cols.append((u**i) * (v ** (d_tot - i)))
    else:
        for j in range(m):
            cols.append(Zs[:, j])
            cols.append(Zs[:, j] ** 2)
        for j in range(m):
            for k in range(j + 1, m):
                cols.append(Zs[:, j] * Zs[:, k])
    return np.column_stack(cols)


def _solve_ridge(Xf, yf, reg=1e-9, robust=False):
    n_feat = Xf.shape[1]
    diag_reg = reg * np.diag([0.0] + [1.0] * (n_feat - 1))
    try:
        w = np.linalg.solve(Xf.T @ Xf + diag_reg, Xf.T @ yf)
    except np.linalg.LinAlgError:
        w, _, _, _ = np.linalg.lstsq(Xf, yf, rcond=None)
    if robust:
        # 4-step Huber IRLS for outlier-resilient structure detection
        for _ in range(4):
            r = yf - Xf @ w
            mad = float(np.median(np.abs(r - np.median(r)))) * 1.4826 + 1e-6
            delta = 1.345 * mad
            ar = np.abs(r)
            wt = np.where(ar <= delta, 1.0, delta / np.maximum(ar, 1e-12))
            Xw = Xf * wt[:, None]
            try:
                w = np.linalg.solve(Xw.T @ Xf + diag_reg, Xw.T @ yf)
            except np.linalg.LinAlgError:
                break
    return w


def _rbf_val_nmse(Z_fit, y_fit, Z_val, y_val, robust=False):
    """Return normalized held-out validation MSE (MSE_val / Var(y_val)) via smooth RBF."""
    if Z_fit.ndim == 1:
        Z_fit = Z_fit[:, None]
        Z_val = Z_val[:, None]
    mu = np.mean(Z_fit, axis=0)
    sd = np.std(Z_fit, axis=0) + 1e-12
    Zf = (Z_fit - mu) / sd
    Zv = (Z_val - mu) / sd
    var_y = float(np.var(y_val)) + 1e-30
    try:
        smooth = 1e-2 if robust else 1e-7
        rbf = RBFInterpolator(Zf, y_fit, kernel="thin_plate_spline", degree=1, smoothing=smooth)
        pred = rbf(Zv)
        if not np.all(np.isfinite(pred)):
            return 1e9
        err = y_val - pred
        if robust:
            med_sq = float(np.median(err * err))
            return med_sq / max(float(np.median((y_val - np.median(y_val)) ** 2)), 1e-30)
        return float(np.mean(err * err)) / var_y
    except Exception:
        return 1e9


def _fit_additive_joint(Za, Zb, y, fit_idx, val_idx, reg=1e-9, robust=False):
    """Joint closed-form additive fit y ~ b0 + fA(Za) + fB(Zb); returns (val_nmse, fA, fB)."""
    PhiA = _basis_features(Za, fit_idx)
    PhiB = _basis_features(Zb, fit_idx)
    nA, nB = PhiA.shape[1], PhiB.shape[1]
    X_des = np.column_stack([np.ones(len(y)), PhiA, PhiB])
    w = _solve_ridge(X_des[fit_idx], y[fit_idx], reg=reg, robust=robust)
    pred_val = X_des[val_idx] @ w
    if not np.all(np.isfinite(pred_val)):
        return 1e9, None, None
    err = y[val_idx] - pred_val
    if robust:
        denom = max(float(np.median((y[val_idx] - np.median(y[val_idx])) ** 2)), 1e-30)
        nmse = float(np.median(err * err)) / denom
    else:
        nmse = float(np.mean(err * err)) / (float(np.var(y[val_idx])) + 1e-30)
    b0 = float(w[0])
    fA = PhiA @ w[1 : 1 + nA] + 0.5 * b0
    fB = PhiB @ w[1 + nA :] + 0.5 * b0
    return nmse, fA, fB


def _fit_multiplicative_svd(Za, Zb, y, fit_idx, val_idx, reg=1e-8):
    """Sign-agnostic bilinear tensor-product SVD for y ~ fA(Za) * fB(Zb) (handles zero crossings!).

    Fits y ~ sum_{p,q} W_{p,q} phi_p(Za) psi_q(Zb), extracts the rank-1 SVD W ~ s1 * u1 * v1^T,
    and validates fA(Za) * fB(Zb) on val_idx without taking logarithms.
    """
    PhiA = np.column_stack([np.ones(len(y)), _basis_features(Za, fit_idx, deg_1d=5, deg_2d=3)])
    PhiB = np.column_stack([np.ones(len(y)), _basis_features(Zb, fit_idx, deg_1d=5, deg_2d=3)])
    pA, pB = PhiA.shape[1], PhiB.shape[1]
    if pA * pB > max(64, int(0.85 * len(fit_idx))):
        PhiA = np.column_stack([np.ones(len(y)), _basis_features(Za, fit_idx, deg_1d=4, deg_2d=2)])
        PhiB = np.column_stack([np.ones(len(y)), _basis_features(Zb, fit_idx, deg_1d=4, deg_2d=2)])
        pA, pB = PhiA.shape[1], PhiB.shape[1]
    # Kronecker row-wise tensor features
    K_mat = (PhiA[:, :, None] * PhiB[:, None, :]).reshape(len(y), pA * pB)
    Kf = K_mat[fit_idx]
    yf = y[fit_idx]
    try:
        w = np.linalg.solve(Kf.T @ Kf + reg * np.eye(pA * pB), Kf.T @ yf)
    except np.linalg.LinAlgError:
        w, _, _, _ = np.linalg.lstsq(Kf, yf, rcond=None)
    W = w.reshape(pA, pB)
    try:
        U, S, Vt = np.linalg.svd(W, full_matrices=False)
    except np.linalg.LinAlgError:
        return 1e9, None, None
    if len(S) == 0 or S[0] <= 1e-15:
        return 1e9, None, None
    fA = PhiA @ U[:, 0]
    fB = (S[0] * (PhiB @ Vt[0, :]))
    pred_val = fA[val_idx] * fB[val_idx]
    if not np.all(np.isfinite(pred_val)):
        return 1e9, None, None
    nmse = float(np.mean((y[val_idx] - pred_val) ** 2)) / (float(np.var(y[val_idx])) + 1e-30)
    return nmse, fA, fB


def _buckingham_monomials(X, var_units, target_unit, ops_set):
    """Enumerate compact monomials M(x) matching non-zero target_unit (Buckingham-Pi factoring).

    Returns tuples (m_ast, comb_op, m_vals, used_var_indices).
    """
    if not target_unit or not any(F(v) != 0 for v in target_unit):
        return []
    tu = tuple(F(v) for v in target_unit)
    vu = [tuple(F(v) for v in u) for u in var_units]
    d = len(vu)
    out = []
    for j in range(d):
        if vu[j] == tu:
            out.append(((f"x{j}",), "*", X[:, j], (j,)))
        if "/" in ops_set and tuple(-v for v in vu[j]) == tu:
            if np.all(np.abs(X[:, j]) > 1e-12):
                out.append(((f"x{j}",), "/", 1.0 / X[:, j], (j,)))
    for i in range(d):
        for j in range(d):
            if "*" in ops_set and i <= j and tuple(a + b for a, b in zip(vu[i], vu[j])) == tu:
                out.append((("*", (f"x{i}",), (f"x{j}",)), "*", X[:, i] * X[:, j], (i, j)))
            if "/" in ops_set and i != j and tuple(a - b for a, b in zip(vu[i], vu[j])) == tu:
                if np.all(np.abs(X[:, j]) > 1e-12):
                    out.append((("/", (f"x{i}",), (f"x{j}",)), "*", X[:, i] / X[:, j], (i, j)))
    return out[:6]


def detect_decomposition_hypotheses(
    X, y, ops, var_units, target_unit, *, max_hyps=16, robust=False
):
    """Build ranked multi-hypothesis decomposition beam scored by -log10(NMSE_val) (train-only!)."""
    # Subsample up to 200 rows cleanly for hypothesis detection speed at N=10,000
    if len(X) > 200:
        sub_idx = np.linspace(0, len(X) - 1, 200, dtype=int)
        Xd, yd = X[sub_idx], y[sub_idx]
    else:
        Xd, yd = X, y
    n, d = Xd.shape
    ops_set = set(ops)
    rng = np.random.default_rng(123)
    perm = rng.permutation(n)
    n_fit = max(16, int(0.75 * n))
    fit_idx, val_idx = perm[:n_fit], perm[n_fit:]

    nmse_full = _rbf_val_nmse(Xd[fit_idx], yd[fit_idx], Xd[val_idx], yd[val_idx], robust=robust)

    # Step 1: Candidate coordinate spaces (raw + dimensionless/compressed subexpressions)
    coord_spaces = [("raw", X, [(f"x{j}",) for j in range(d)], nmse_full, 0)]
    if d >= 2:
        cands_cs = []
        for i in range(d):
            for j in range(i + 1, d):
                ui = tuple(F(v) for v in var_units[i]) if (var_units and len(var_units[i])) else ()
                uj = tuple(F(v) for v in var_units[j]) if (var_units and len(var_units[j])) else ()
                for op in ("/", "*", "-", "+"):
                    if op not in ops_set:
                        continue
                    is_dim0 = False
                    if ui:
                        out_u = tg.result_unit(op, ui, uj)
                        if out_u is None:
                            continue
                        is_dim0 = all(v == 0 for v in out_u)
                    orders = [(i, j), (j, i)] if op in ("/", "-") else [(i, j)]
                    for a_idx, b_idx in orders:
                        sub_ast = (op, (f"x{a_idx}",), (f"x{b_idx}",))
                        vals_d = ast_eval_fast(sub_ast, Xd, ())
                        if vals_d is None or np.std(vals_d) < 1e-10:
                            continue
                        vals_full = ast_eval_fast(sub_ast, X, ())
                        if vals_full is None:
                            continue
                        rem_idx = [k for k in range(d) if k not in (i, j)]
                        Zd_mat = np.column_stack([vals_d] + [Xd[:, k] for k in rem_idx])
                        Z_full = np.column_stack([vals_full] + [X[:, k] for k in rem_idx])
                        asts = [sub_ast] + [(f"x{k}",) for k in rem_idx]
                        nm_c = _rbf_val_nmse(
                            Zd_mat[fit_idx], yd[fit_idx], Zd_mat[val_idx], yd[val_idx], robust=robust
                        )
                        # Accept compression if validation error is near full or tiny
                        if nm_c <= max(nmse_full * 4.0, 5e-3) or (is_dim0 and nm_c <= max(nmse_full * 8.0, 2e-2)):
                            # Score by -log10(nmse) + small dim0 priority
                            sc = -math.log10(max(nm_c, 1e-24)) + (0.6 if is_dim0 else 0.0)
                            cands_cs.append((sc, f"comp_{op}_{a_idx}_{b_idx}", Z_full, asts, nm_c, 1))
        cands_cs.sort(key=lambda item: -item[0])
        for _, cname, Zf, asts, nm_c, pen in cands_cs[:4]:
            coord_spaces.append((cname, Zf, asts, nm_c, pen))

    # Step 1B: Buckingham-Pi target-unit monomial factorizations y = M(x) * Psi(Pi(x))
    target_variants = [("id_y", y, lambda t: t, 0, ())]
    for m_ast, comb_op, m_vals, m_vars in _buckingham_monomials(X, var_units, target_unit, ops_set):
        if np.all(np.abs(m_vals) > 1e-12):
            y_norm = y / m_vals
            if np.all(np.isfinite(y_norm)) and np.std(y_norm) > 1e-12:
                if comb_op == "*":
                    wrap = lambda t, ma=m_ast: ("*", ma, t)
                    target_variants.append((f"pi_*_{m_ast}", y_norm, wrap, 1, m_vars))
                else:
                    # Include compact scaled-denominator wrap (t / (c * x1)) to save 1 depth level!
                    wrap1 = lambda t, ma=m_ast: ("/", t, ma)
                    wrap2 = lambda t, ma=m_ast: ("/", t, ("*", ("cst",), ma))
                    target_variants.append((f"pi_/_{m_ast}", y_norm, wrap1, 1, m_vars))
                    if "*" in ops_set:
                        target_variants.append((f"pi_/c_{m_ast}", y_norm, wrap2, 1, m_vars))

    # Step 2: Outer peels (unary + reciprocal + depth-2 unary) for each target variant
    def _build_peels(y_base, wrap_base, base_pen, base_tag):
        def _peel_once(y_arr, wp, pref, pen):
            out = []
            if "sqrt" in ops_set and np.all(y_arr >= 0):
                out.append((f"{pref}sqrt", y_arr * y_arr, lambda t, w=wp: w(("sqrt", t)), pen + 1))
            if "sq" in ops_set and np.all(y_arr >= 0):
                out.append((f"{pref}sq", np.sqrt(np.maximum(y_arr, 0.0)), lambda t, w=wp: w(("sq", t)), pen + 1))
            if "exp" in ops_set and np.all(y_arr > 1e-12):
                out.append((f"{pref}exp", np.log(y_arr), lambda t, w=wp: w(("exp", t)), pen + 1))
            if "log" in ops_set and np.all(np.abs(y_arr) < 15.0):
                out.append((f"{pref}log", np.exp(y_arr), lambda t, w=wp: w(("log", t)), pen + 1))
            if "sin" in ops_set and np.all(np.abs(y_arr) <= 1.0 - 1e-9):
                out.append((f"{pref}sin", np.arcsin(y_arr), lambda t, w=wp: w(("sin", t)), pen + 1))
            if "cos" in ops_set and np.all(np.abs(y_arr) <= 1.0 - 1e-9):
                out.append((f"{pref}cos", np.arccos(y_arr), lambda t, w=wp: w(("cos", t)), pen + 1))
            if "/" in ops_set and np.all(np.abs(y_arr) > 1e-9):
                out.append((f"{pref}inv", 1.0 / y_arr, lambda t, w=wp: w(("/", ("cst",), t)), pen + 1))
            return out

        peels = [(f"{base_tag}id", y_base, wrap_base, base_pen)]
        p1 = _peel_once(y_base, wrap_base, base_tag, base_pen)
        peels.extend(p1)
        for p1_name, y1, w1, pen1 in p1:
            if p1_name.endswith(("exp", "sqrt", "log", "inv")):
                for p2_name, y2, w2, pen2 in _peel_once(y1, w1, f"{p1_name}_", pen1):
                    if p2_name.endswith(("sqrt", "exp", "log")) and not (
                        (p1_name.endswith("exp") and p2_name.endswith("log"))
                        or (p1_name.endswith("log") and p2_name.endswith("exp"))
                        or (p1_name.endswith("sqrt") and p2_name.endswith("sq"))
                    ):
                        peels.append((p2_name, y2, w2, pen2))
        return peels

    all_peels = []
    for tv_name, y_tv, w_tv, tv_pen, _ in target_variants:
        if tv_name == "id_y":
            all_peels.extend(_build_peels(y_tv, w_tv, tv_pen, ""))
        else:
            all_peels.append((tv_name, y_tv, w_tv, tv_pen))
            if "exp" in ops_set and np.all(y_tv > 1e-12):
                all_peels.append((f"{tv_name}_exp", np.log(y_tv), lambda t, w=w_tv: w(("exp", t)), tv_pen + 1))
            if "sqrt" in ops_set and np.all(y_tv >= 0):
                all_peels.append((f"{tv_name}_sqrt", y_tv * y_tv, lambda t, w=w_tv: w(("sqrt", t)), tv_pen + 1))

    hypotheses = []
    # Test pure 1D dimensionless compressions on Buckingham-Pi normalized targets (e.g. P01 y/x0 = f(x1*x2), P02 y*x1 = f(x0/x1)!)
    for tv_name, y_tv, w_tv, tv_pen, m_vars in target_variants[1:]:
        yd_tv = y_tv[sub_idx] if len(X) > 200 else y_tv
        for i in range(d):
            for j in range(i + 1, d):
                ui = tuple(F(v) for v in var_units[i]) if (var_units and len(var_units[i])) else ()
                uj = tuple(F(v) for v in var_units[j]) if (var_units and len(var_units[j])) else ()
                for op in ("/", "*"):
                    if op not in ops_set:
                        continue
                    if ui:
                        ou = tg.result_unit(op, ui, uj)
                        if ou is None or any(v != 0 for v in ou):
                            continue
                    sub_ast = (op, (f"x{i}",), (f"x{j}",))
                    zv = ast_eval_fast(sub_ast, X, ())
                    if zv is None or np.std(zv) < 1e-10:
                        continue
                    zvd = zv[sub_idx] if len(X) > 200 else zv
                    # Test pure 1D dependence of y_tv on z alone!
                    nm = _rbf_val_nmse(zvd[fit_idx], yd_tv[fit_idx], zvd[val_idx], yd_tv[val_idx], robust=robust)
                    if nm < 1e-3:
                        sc = -math.log10(max(nm, 1e-24)) - 0.15 * (tv_pen + 1)
                        # If tv_name is scaled-denominator pi_/c, use scale-invariant 1D mode!
                        hypotheses.append(
                            {
                                "kind": "1d_comp",
                                "score": sc + (0.2 if tv_name.startswith("pi_/c_") else 0.0),
                                "val_nmse": nm,
                                "cs_name": f"pi_1d_{op}_{i}_{j}",
                                "peel": tv_name,
                                "wrap_fn": w_tv,
                                "Z": zv[:, None],
                                "z_asts": [sub_ast],
                                "y_peel": y_tv,
                                "scale_free": tv_name.startswith("pi_/c_"),
                            }
                        )

    # Step 3: Evaluate 1D-compressed, additive, and signed-multiplicative hypotheses
    for cs_name, Z_full, z_asts, cs_nmse, cs_pen in coord_spaces:
        Zd = Z_full[sub_idx] if len(X) > 200 else Z_full
        m = Z_full.shape[1]
        for p_name, y_peel, wrap_fn, p_pen in all_peels:
            # Skip Buckingham-Pi peels on raw compressed space that doesn't match target dimension? Keep all; ast_valid filters!
            if not np.all(np.isfinite(y_peel)) or np.std(y_peel) < 1e-12:
                continue
            yd_p = y_peel[sub_idx] if len(X) > 200 else y_peel
            if m == 1:
                nm_1d = _rbf_val_nmse(Zd[fit_idx], yd_p[fit_idx], Zd[val_idx], yd_p[val_idx], robust=robust)
                if nm_1d < 0.05:
                    sc = -math.log10(max(nm_1d, 1e-24)) - 0.15 * (cs_pen + p_pen)
                    hypotheses.append(
                        {
                            "kind": "1d_comp",
                            "score": sc,
                            "val_nmse": nm_1d,
                            "cs_name": cs_name,
                            "peel": p_name,
                            "wrap_fn": wrap_fn,
                            "Z": Z_full,
                            "z_asts": z_asts,
                            "y_peel": y_peel,
                        }
                    )
                continue

            for k_a in range(1, m // 2 + 1):
                for A in itertools.combinations(range(m), k_a):
                    B = tuple(j for j in range(m) if j not in A)
                    if k_a == m - k_a and A > B:
                        continue
                    # (a) Additive separability
                    if "+" in ops_set or "-" in ops_set:
                        nm_add, fA_d, fB_d = _fit_additive_joint(
                            Zd[:, A], Zd[:, B], yd_p, fit_idx, val_idx, robust=robust
                        )
                        if nm_add < 0.08:
                            # Compute fA, fB on full X if subsampled
                            if len(X) > 200:
                                _, fA, fB = _fit_additive_joint(
                                    Z_full[:, A], Z_full[:, B], y_peel,
                                    np.arange(0, len(X), max(1, len(X) // 200)),
                                    np.arange(min(20, len(X))), robust=robust,
                                )
                            else:
                                fA, fB = fA_d, fB_d
                            sc = -math.log10(max(nm_add, 1e-24)) - 0.15 * (cs_pen + p_pen)
                            hypotheses.append(
                                {
                                    "kind": "additive",
                                    "score": sc,
                                    "val_nmse": nm_add,
                                    "cs_name": cs_name,
                                    "peel": p_name,
                                    "wrap_fn": wrap_fn,
                                    "Z": Z_full,
                                    "z_asts": z_asts,
                                    "A": A,
                                    "B": B,
                                    "fA": fA,
                                    "fB": fB,
                                    "y_peel": y_peel,
                                }
                            )
                    # (b) Signed & unsigned multiplicative separability!
                    if "*" in ops_set or "/" in ops_set:
                        has_sign_flip = bool(np.any(yd_p > 0) and np.any(yd_p < 0))
                        if has_sign_flip:
                            # Sign-agnostic bilinear tensor-product SVD (no log singularity at zero!)
                            nm_svd, fA_d, fB_d = _fit_multiplicative_svd(
                                Zd[:, A], Zd[:, B], yd_p, fit_idx, val_idx
                            )
                            if nm_svd < 0.05:
                                if len(X) > 200:
                                    _, fA_m, fB_m = _fit_multiplicative_svd(
                                        Z_full[:, A], Z_full[:, B], y_peel,
                                        np.arange(0, len(X), max(1, len(X) // 200)),
                                        np.arange(min(20, len(X))),
                                    )
                                else:
                                    fA_m, fB_m = fA_d, fB_d
                                sc = -math.log10(max(nm_svd, 1e-24)) - 0.15 * (cs_pen + p_pen)
                                hypotheses.append(
                                    {
                                        "kind": "multiplicative",
                                        "score": sc,
                                        "val_nmse": nm_svd,
                                        "cs_name": cs_name,
                                        "peel": p_name,
                                        "wrap_fn": wrap_fn,
                                        "Z": Z_full,
                                        "z_asts": z_asts,
                                        "A": A,
                                        "B": B,
                                        "fA": fA_m,
                                        "fB": fB_m,
                                        "y_peel": y_peel,
                                    }
                                )
                        elif np.all(yd_p > 1e-9) or np.all(yd_p < -1e-9):
                            sgn = 1.0 if yd_p[0] > 0 else -1.0
                            ly = np.log(np.abs(yd_p))
                            nm_lm, hA_d, hB_d = _fit_additive_joint(
                                Zd[:, A], Zd[:, B], ly, fit_idx, val_idx, robust=robust
                            )
                            if nm_lm < 0.08:
                                if len(X) > 200:
                                    ly_f = np.log(np.abs(y_peel))
                                    _, hA, hB = _fit_additive_joint(
                                        Z_full[:, A], Z_full[:, B], ly_f,
                                        np.arange(0, len(X), max(1, len(X) // 200)),
                                        np.arange(min(20, len(X))), robust=robust,
                                    )
                                else:
                                    hA, hB = hA_d, hB_d
                                sc = -math.log10(max(nm_lm, 1e-24)) - 0.15 * (cs_pen + p_pen)
                                hypotheses.append(
                                    {
                                        "kind": "multiplicative",
                                        "score": sc,
                                        "val_nmse": nm_lm,
                                        "cs_name": cs_name,
                                        "peel": p_name,
                                        "wrap_fn": wrap_fn,
                                        "Z": Z_full,
                                        "z_asts": z_asts,
                                        "A": A,
                                        "B": B,
                                        "fA": np.exp(np.clip(hA, -30.0, 30.0)),
                                        "fB": sgn * np.exp(np.clip(hB, -30.0, 30.0)),
                                        "y_peel": y_peel,
                                    }
                                )

    hypotheses.sort(key=lambda h: -h["score"])
    selected, seen = [], set()
    for h in hypotheses:
        key = (h["kind"], h["cs_name"], h["peel"], h.get("A"))
        if key not in seen:
            seen.add(key)
            selected.append(h)
        if len(selected) >= max_hyps:
            break
    return selected, coord_spaces


# ------------------------------------------------------------------------------
# Pillar 2: Subproblem 1D Template Library (Minimal-Depth Ordered + Shift/Scale)
# ------------------------------------------------------------------------------
def build_1d_templates(ops_set, var_sym="x0", max_depth=3):
    """Structured minimal-depth-ordered 1D templates (0-1 cst, plus repeated-z blocks)."""
    z = (var_sym,)
    c = ("cst",)
    u_ops = [o for o in ("sq", "sqrt", "exp", "log", "sin", "cos") if o in ops_set]
    b_ops = [o for o in ("+", "-", "*", "/") if o in ops_set]

    d0 = [z]
    d1 = []
    for u in u_ops:
        d1.append((u, z))
    for b in b_ops:
        d1.append((b, c, z))
        if b in ("-", "/"):
            d1.append((b, z, c))

    d2 = []
    for u in u_ops:
        for t1 in d1:
            if (u, t1[0]) in (("log", "exp"), ("exp", "log"), ("sqrt", "sq"), ("sq", "sqrt")):
                continue
            d2.append((u, t1))
    for b in b_ops:
        for t1 in d1:
            if ast_nconst(t1) <= 1:
                d2.append((b, z, t1))
                if b in ("-", "/"):
                    d2.append((b, t1, z))
            if ast_nconst(t1) == 0:
                d2.append((b, c, t1))
                if b in ("-", "/"):
                    d2.append((b, t1, c))

    d3 = []
    if max_depth >= 3:
        for u1 in u_ops:
            for t2 in d2:
                if ast_nconst(t2) <= 1 and ast_size(t2) <= 5:
                    if (u1, t2[0]) in (("log", "exp"), ("exp", "log"), ("sqrt", "sq"), ("sq", "sqrt")):
                        continue
                    d3.append((u1, t2))
        for b in ("+", "-", "*"):
            if b in ops_set:
                for u1 in u_ops:
                    for t1 in d1:
                        if ast_nconst(t1) <= 1 and ast_size(t1) <= 3:
                            d3.append((b, (u1, t1), c))
        # Repeated-subexpression square lifting: u * exp(c * u) where u = sq(z) (Maxwell-Boltzmann)
        if "sq" in ops_set and "*" in ops_set and "exp" in ops_set:
            u_sq = ("sq", z)
            d3.append(("*", u_sq, ("exp", ("*", c, u_sq))))
            d3.append(("*", c, ("exp", ("*", c, u_sq))))

    return list(dict.fromkeys(d0 + d1 + d2 + d3))


def _score_pred_1d(pred, target, mode, robust=False):
    if mode == "exact":
        err = pred - target
        return float(np.median(err * err)) if robust else float(np.mean(err * err))
    if mode == "shift":
        diff = pred - target
        med = float(np.median(diff)) if robust else float(np.mean(diff))
        e = diff - med
        return float(np.median(e * e)) if robust else float(np.mean(e * e))
    if mode == "scale":
        denom = float(np.dot(pred, pred))
        if denom < 1e-20:
            return math.inf
        alpha = float(np.dot(pred, target)) / denom
        e = alpha * pred - target
        return float(np.median(e * e)) if robust else float(np.mean(e * e))
    return math.inf


def _fit_1d_with_mode(tmpl, Z1, target, const_dom, mode, p_init, robust=False):
    lo, hi = float(const_dom[0]), float(const_dom[1])
    if mode == "exact":
        return fit_tree_constants(
            tmpl, Z1, target, const_dom,
            loss_type="huber" if robust else "mse", max_nfev=45, n_starts=1, init_guess=p_init,
        )

    y_sc = max(float(np.std(target)), 1e-3)

    def resid(p):
        pred = ast_eval_fast(tmpl, Z1, p)
        if pred is None:
            return np.full(len(target), 1e4)
        if mode == "shift":
            r = (pred - target) - float(np.mean(pred - target))
        else:
            denom = float(np.dot(pred, pred))
            alpha = float(np.dot(pred, target)) / denom if denom > 1e-20 else 1.0
            r = alpha * pred - target
        return np.clip(r / y_sc, -1e4, 1e4)

    try:
        st = np.clip(np.asarray(p_init, dtype=float), lo + 1e-5, hi - 1e-5)
        res = least_squares(
            resid, st, bounds=(lo, hi), loss="huber" if robust else "linear",
            max_nfev=35, ftol=1e-11, xtol=1e-11,
        )
        pred = ast_eval_fast(tmpl, Z1, res.x)
        if pred is None:
            return math.inf, ()
        return _score_pred_1d(pred, target, mode, robust=robust), tuple(float(v) for v in res.x)
    except Exception:
        return math.inf, ()


def solve_1d_subproblem(
    z_col,
    target,
    ops_set,
    const_dom=(-10.0, 10.0),
    *,
    mode="exact",
    top_k=5,
    time_cap=1.2,
    max_depth=3,
    robust=False,
):
    """Find top_k minimal-depth 1D symbolic subtrees T(z; theta) matching `target`."""
    t0 = time.monotonic()
    # Fast vectorized screening on 48 rows so all depth-3 templates complete without early cutoff!
    if len(z_col) > 48:
        idx_sc = np.linspace(0, len(z_col) - 1, 48, dtype=int)
        Z_sc, tgt_sc = z_col[idx_sc].reshape(-1, 1), target[idx_sc]
    else:
        Z_sc, tgt_sc = z_col.reshape(-1, 1), target
    if len(z_col) > 160:
        idx_rf = np.linspace(0, len(z_col) - 1, 160, dtype=int)
        Z1, tgt = z_col[idx_rf].reshape(-1, 1), target[idx_rf]
    else:
        Z1, tgt = z_col.reshape(-1, 1), target
    templates = build_1d_templates(ops_set, var_sym="x0", max_depth=max_depth)
    c_probes = (-1.5, -0.5, 0.5, 0.8, 1.0, 1.5, 3.0)

    screened = []
    for tmpl in templates:
        if time.monotonic() - t0 > time_cap * 0.65:
            break
        k = ast_nconst(tmpl)
        if k == 0:
            pred = ast_eval_fast(tmpl, Z_sc, ())
            if pred is None:
                continue
            sc = _score_pred_1d(pred, tgt_sc, mode, robust=robust)
            if math.isfinite(sc):
                screened.append((sc, tmpl, ()))
        elif k == 1:
            best_sc, best_c = math.inf, 0.7
            for cv in c_probes:
                pred = ast_eval_fast(tmpl, Z_sc, (cv,))
                if pred is None:
                    continue
                sc = _score_pred_1d(pred, tgt_sc, mode, robust=robust)
                if sc < best_sc:
                    best_sc, best_c = sc, cv
            if math.isfinite(best_sc):
                screened.append((best_sc, tmpl, (best_c,)))
        else:
            best_sc, best_p = math.inf, (0.7,) * k
            for p_try in ((0.7, -0.5), (0.5, -0.5), (1.0, 1.0), (-0.5, 0.5)):
                if len(p_try) != k:
                    p_try = (0.7,) * k
                pred = ast_eval_fast(tmpl, Z_sc, p_try)
                if pred is None:
                    continue
                sc = _score_pred_1d(pred, tgt_sc, mode, robust=robust)
                if sc < best_sc:
                    best_sc, best_p = sc, p_try
            if math.isfinite(best_sc):
                screened.append((best_sc, tmpl, best_p))

    screened.sort(key=lambda x: (x[0], ast_depth(x[1]), ast_size(x[1])))
    refined = []
    for sc, tmpl, p_init in screened[: max(20, top_k * 4)]:
        if time.monotonic() - t0 > time_cap:
            break
        k = ast_nconst(tmpl)
        if k == 0:
            refined.append((sc, tmpl, ()))
            if sc < 1e-13 and mode == "exact":
                break
            continue
        mse, p = _fit_1d_with_mode(tmpl, Z1, tgt, const_dom, mode, p_init, robust=robust)
        if math.isfinite(mse):
            refined.append((mse, tmpl, p))
            if mse < 1e-13 and mode == "exact":
                break

    refined.sort(key=lambda x: (round(x[0], 11) if x[0] < 1e-9 else x[0], ast_depth(x[1]), ast_size(x[1])))
    return refined[:top_k]


# ------------------------------------------------------------------------------
# Pillar 3: Analytical Semantic Backpropagation Subtree-Block LNS
# ------------------------------------------------------------------------------
def semantic_backprop_target(tree, X, params, path, y_target):
    """Analytically invert the root-to-`path` operators to compute desired output y_u* at `path`.

    Returns 1D desired target array (same shape as y_target), or None if inversion is invalid.
    """
    # First evaluate all subtrees of `tree` along the current parameter vector
    vals = {}
    it = iter(params)

    def eval_all(node, pth):
        op = node[0]
        if len(node) == 1:
            v = np.full(len(X), float(next(it))) if op == "cst" else X[:, int(op[1:])]
            vals[pth] = v
            return v
        cv = [eval_all(c, pth + (idx,)) for idx, c in enumerate(node[1:], 1)]
        if any(a is None for a in cv):
            vals[pth] = None
            return None
        v = ast_eval_fast((op, *(("x0",) if idx == 0 else ("x1",) for idx in range(len(cv)))),
                          np.column_stack(cv), ())
        vals[pth] = v
        return v

    eval_all(tree, ())
    cur_t = tree
    cur_p = ()
    des = y_target.copy()
    with np.errstate(all="ignore"):
        for step in path:
            op = cur_t[0]
            if len(cur_t) == 2:
                if op == "sqrt":
                    if np.any(des < 0):
                        return None
                    des = des * des
                elif op == "sq":
                    if np.any(des < 0):
                        return None
                    prev_v = vals.get(cur_p + (1,))
                    sgn = np.where(prev_v >= 0, 1.0, -1.0) if prev_v is not None else 1.0
                    des = sgn * np.sqrt(np.maximum(des, 0.0))
                elif op == "exp":
                    if np.any(des <= 1e-12):
                        return None
                    des = np.log(des)
                elif op == "log":
                    if np.any(np.abs(des) > 25.0):
                        return None
                    des = np.exp(des)
                elif op == "sin":
                    if np.any(np.abs(des) > 1.0):
                        return None
                    des = np.arcsin(des)
                elif op == "cos":
                    if np.any(np.abs(des) > 1.0):
                        return None
                    des = np.arccos(des)
                else:
                    return None
                cur_t = cur_t[1]
                cur_p = cur_p + (1,)
            else:
                sib_idx = 2 if step == 1 else 1
                sib_v = vals.get(cur_p + (sib_idx,))
                if sib_v is None:
                    return None
                if op == "+":
                    des = des - sib_v
                elif op == "-":
                    des = (des + sib_v) if step == 1 else (sib_v - des)
                elif op == "*":
                    if np.any(np.abs(sib_v) < 1e-10):
                        return None
                    des = des / sib_v
                elif op == "/":
                    if step == 1:
                        des = des * sib_v
                    else:
                        if np.any(np.abs(des) < 1e-10):
                            return None
                        des = sib_v / des
                else:
                    return None
                cur_t = cur_t[step]
                cur_p = cur_p + (step,)
            if not np.all(np.isfinite(des)):
                return None
    return des


# ------------------------------------------------------------------------------
# Main Solver: Multi-Hypothesis Decomposition + Semantic-Backprop Subtree LNS
# ------------------------------------------------------------------------------
def solve_structural_decomp(
    X_tr,
    y_tr,
    ops,
    var_units,
    target_unit,
    *,
    max_nodes=13,
    max_depth=5,
    const_dom=(-10.0, 10.0),
    loss_type="mse",
    huber_kappa=1.0,
    time_limit=10.0,
    arm="full",  # "local_search" | "greedy" | "multihyp" | "full"
    exact_tol=1e-10,
):
    """Run structural decomposition + semantic-backprop subtree-block LNS strictly on (X_tr, y_tr)."""
    t0 = time.monotonic()
    deadline = t0 + float(time_limit)
    ops_set = set(ops)
    d = X_tr.shape[1]
    robust = loss_type in ("l1", "huber")

    best_obj = math.inf
    best_tree = None
    best_params = ()
    best_depth = 999
    best_size = 999
    shared_pool = []  # (sub_tree, unit)
    pool_seen = set()
    beam = []  # (obj, depth, size, tree, params, hyp_id)

    def add_to_pool(sub_t):
        if sub_t not in pool_seen and ast_depth(sub_t) <= 3 and ast_size(sub_t) <= 7:
            u = ast_unit(sub_t, var_units)
            if u is not None:
                pool_seen.add(sub_t)
                shared_pool.append((sub_t, u))

    def is_better(obj, tr):
        dp, sz = ast_depth(tr), ast_size(tr)
        if obj <= exact_tol and best_obj <= exact_tol:
            return (dp, sz, obj) < (best_depth, best_size, best_obj)
        return obj < best_obj

    def register(tree, params_init=None, hyp_id=0, max_nfev=60, n_starts=2):
        nonlocal best_obj, best_tree, best_params, best_depth, best_size
        if time.monotonic() >= deadline:
            return math.inf
        if not ast_valid(tree, ops_set, var_units, target_unit, max_nodes, max_depth):
            return math.inf
        obj, params = fit_tree_constants(
            tree, X_tr, y_tr, const_dom=const_dom, loss_type=loss_type, huber_kappa=huber_kappa,
            max_nfev=max_nfev, n_starts=n_starts, init_guess=params_init,
        )
        if is_better(obj, tree):
            best_obj, best_tree, best_params = obj, tree, params
            best_depth, best_size = ast_depth(tree), ast_size(tree)
        if math.isfinite(obj):
            beam.append((obj, ast_depth(tree), ast_size(tree), tree, params, hyp_id))
            for _, st in _all_subtrees_with_paths(tree):
                if 1 <= ast_depth(st) <= 3 and ast_nconst(st) <= 1:
                    add_to_pool(st)
        return obj

    # Seed shared pool with variables & depth-1 binary pairs
    for j in range(d):
        add_to_pool((f"x{j}",))
    for i in range(d):
        for j in range(d):
            for op in ("/", "*", "+", "-"):
                if op in ops_set:
                    add_to_pool((op, (f"x{i}",), (f"x{j}",)))

    # Fast minimal-depth check (depth <= 2 with <= 1 cst) so true depth-2 laws NEVER return depth-4 equivalents!
    try:
        dag_d2 = tg.reachable_typed_states(
            var_units, target_unit, ops, min(max_nodes, 7), min(max_depth, 2), canonical=True
        )
        for it, t in enumerate(dag_d2.trees()):
            if it >= 160 or time.monotonic() >= t0 + min(0.7, time_limit * 0.12):
                break
            if ast_nconst(t) <= 1:
                register(t, max_nfev=25, n_starts=1)
                if best_obj <= exact_tol and best_depth <= 2:
                    return _pack(best_obj, best_tree, best_params, time.monotonic() - t0, 0, 0, 0)
    except Exception:
        pass

    # ARM 1: Single-node local search baseline (STreCH-style)
    if arm == "local_search":
        u_ops = [o for o in ("sq", "sqrt", "exp", "log", "sin", "cos") if o in ops_set]
        b_ops = [o for o in ("+", "-", "*", "/") if o in ops_set]
        leaves = [(f"x{j}",) for j in range(d)] + [("cst",)]
        visited = set()
        while time.monotonic() < deadline and best_obj > exact_tol:
            beam.sort(key=lambda x: (x[0], x[1], x[2]))
            top_cands = beam[:4]
            if not top_cands:
                break
            improved = False
            for _, _, _, cand, _, _ in top_cands:
                if time.monotonic() >= deadline or best_obj <= exact_tol:
                    break
                for path, sub in _all_subtrees_with_paths(cand):
                    if time.monotonic() >= deadline or best_obj <= exact_tol:
                        break
                    neighbors = []
                    if len(sub) == 2:
                        neighbors.extend((u, sub[1]) for u in u_ops if u != sub[0])
                        neighbors.append(sub[1])
                    elif len(sub) == 3:
                        neighbors.extend((b, sub[1], sub[2]) for b in b_ops if b != sub[0])
                    else:
                        neighbors.extend(lf for lf in leaves if lf != sub)
                    neighbors.extend((u, sub) for u in u_ops)
                    for b in b_ops:
                        for lf in leaves:
                            neighbors.append((b, sub, lf))
                            if b in ("-", "/"):
                                neighbors.append((b, lf, sub))
                    for nb in neighbors:
                        if time.monotonic() >= deadline or best_obj <= exact_tol:
                            break
                        nt = _replace_at(cand, path, nb)
                        if nt in visited:
                            continue
                        visited.add(nt)
                        prev = best_obj
                        if register(nt, max_nfev=25, n_starts=1) < prev * 0.999:
                            improved = True
            if not improved:
                break
        return _pack(best_obj, best_tree, best_params, time.monotonic() - t0, 0, -1, 0)

    # ARMS 2, 3, 4: Structural Decomposition
    max_hyps = 1 if arm == "greedy" else 14
    hyps, coord_spaces = detect_decomposition_hypotheses(
        X_tr, y_tr, ops, var_units, target_unit, max_hyps=max_hyps, robust=robust
    )
    decomp_deadline = t0 + (time_limit * 0.78 if arm == "full" else time_limit)
    win_rank = -1
    n_hyps_tried = 0

    # Fast (<10ms) repeated-subexpression multiplicative peel from ALL detected compressed spaces
    # (immediately recovers non-separable repeated-z laws such as ((c + x0/x1) + x2) * (x0/x1)!)
    if arm in ("multihyp", "full") and best_obj > exact_tol and time.monotonic() < decomp_deadline:
        for _, Z_c, z_asts, _, _ in coord_spaces[1:]:
            if time.monotonic() >= decomp_deadline or best_obj <= exact_tol:
                break
            z_ast = z_asts[0]
            zv = Z_c[:, 0]
            if np.any(np.abs(zv) < 1e-9) or Z_c.shape[1] < 2:
                continue
            xr_ast = z_asts[1]
            xrv = Z_c[:, 1]
            for outer_op, y_rem in [("*", y_tr / zv), ("/", y_tr * zv)]:
                if outer_op not in ops_set or not np.all(np.isfinite(y_rem)):
                    continue
                A_lin = np.column_stack([np.ones(len(X_tr)), zv, xrv])
                w = _solve_ridge(A_lin, y_rem, reg=1e-10, robust=robust)
                nm_lin = float(np.mean((A_lin @ w - y_rem) ** 2)) / (float(np.var(y_rem)) + 1e-30)
                if nm_lin < 1e-4:
                    for ti in (
                        ("+", ("+", ("cst",), z_ast), xr_ast),
                        ("+", ("-", ("cst",), z_ast), xr_ast),
                        ("+", ("+", ("*", ("cst",), z_ast), xr_ast), ("cst",)),
                        ("+", ("*", ("cst",), z_ast), xr_ast),
                    ):
                        if register((outer_op, ti, z_ast), max_nfev=80, n_starts=2) <= exact_tol:
                            win_rank = 1
                            break

    for h_idx, hyp in enumerate(hyps):
        if time.monotonic() >= decomp_deadline or best_obj <= exact_tol:
            break
        n_hyps_tried += 1
        rem_t = max(0.45, (decomp_deadline - time.monotonic()) / max(1, min(len(hyps) - h_idx, 6)))
        Z = hyp["Z"]
        z_asts = hyp["z_asts"]
        y_peel = hyp["y_peel"]
        wrap_fn = hyp["wrap_fn"]
        kind = hyp["kind"]

        if kind == "1d_comp":
            modes_1d = ("scale", "exact") if hyp.get("scale_free") else ("exact", "shift")
            for sub_mode in modes_1d:
                if time.monotonic() >= decomp_deadline or best_obj <= exact_tol:
                    break
                if sub_mode == "shift" and "+" not in ops_set:
                    continue
                sub_res = solve_1d_subproblem(
                    Z[:, 0], y_peel, ops_set, const_dom=const_dom, mode=sub_mode,
                    top_k=5, time_cap=min(rem_t * 0.55, 1.5), max_depth=3, robust=robust,
                )
                for _, t_sub, p_sub in sub_res:
                    if time.monotonic() >= decomp_deadline or best_obj <= exact_tol:
                        break
                    core = ast_subst_var(t_sub, {"x0": z_asts[0]})
                    if sub_mode == "shift":
                        full_t = wrap_fn(("+", core, ("cst",)))
                        val_c = ast_eval_fast(t_sub, Z[:, [0]], p_sub)
                        shift_g = float(np.median(y_peel - val_c)) if val_c is not None else 0.0
                        p_init = (*p_sub, shift_g)
                    else:
                        full_t = wrap_fn(core)
                        p_init = p_sub
                    # Align parameter guess if wrapper added a leading/trailing constant (e.g. inv or pi_/c)
                    k_full = ast_nconst(full_t)
                    if len(p_init) + 1 == k_full:
                        p_init = (1.0, *p_init) if "inv" in hyp["peel"] else (*p_init, 1.0)
                    if register(full_t, params_init=p_init, hyp_id=h_idx, max_nfev=110, n_starts=2) <= exact_tol:
                        win_rank = h_idx + 1
                        break

        elif kind in ("additive", "multiplicative"):
            A, B = hyp["A"], hyp["B"]
            fA, fB = hyp["fA"], hyp["fB"]
            is_add = kind == "additive"
            sub_mode = "shift" if is_add else "scale"
            for first_idx, second_idx, f_first, _ in ((A, B, fA, fB), (B, A, fB, fA)):
                if time.monotonic() >= decomp_deadline or best_obj <= exact_tol:
                    break
                if len(first_idx) != 1 or len(second_idx) != 1:
                    continue
                i1, i2 = first_idx[0], second_idx[0]
                cands_1 = solve_1d_subproblem(
                    Z[:, i1], f_first, ops_set, const_dom=const_dom, mode=sub_mode,
                    top_k=5, time_cap=min(rem_t * 0.3, 1.0), max_depth=3, robust=robust,
                )
                for _, t1, p1 in cands_1:
                    if time.monotonic() >= decomp_deadline or best_obj <= exact_tol:
                        break
                    t1_orig = ast_subst_var(t1, {"x0": z_asts[i1]})
                    add_to_pool(t1_orig)
                    val1 = ast_eval_fast(t1, Z[:, [i1]], p1)
                    if val1 is None:
                        continue
                    if is_add:
                        res_list = [("+", y_peel - val1), ("-", val1 - y_peel)]
                    else:
                        if np.any(np.abs(val1) < 1e-10):
                            continue
                        res_list = [
                            ("*", y_peel / val1),
                            ("/", val1 / np.where(np.abs(y_peel) > 1e-10, y_peel, 1e-10)),
                        ]
                    for comb_op, resid_target in res_list:
                        if comb_op not in ops_set or not np.all(np.isfinite(resid_target)):
                            continue
                        if time.monotonic() >= decomp_deadline or best_obj <= exact_tol:
                            break
                        cands_2 = solve_1d_subproblem(
                            Z[:, i2], resid_target, ops_set, const_dom=const_dom, mode="exact",
                            top_k=3, time_cap=min(rem_t * 0.25, 0.9), max_depth=3, robust=robust,
                        )
                        for _, t2, p2 in cands_2:
                            if time.monotonic() >= decomp_deadline or best_obj <= exact_tol:
                                break
                            t2_orig = ast_subst_var(t2, {"x0": z_asts[i2]})
                            add_to_pool(t2_orig)
                            full_t = wrap_fn((comb_op, t1_orig, t2_orig))
                            if register(full_t, params_init=(*p1, *p2), hyp_id=h_idx, max_nfev=100, n_starts=2) <= exact_tol:
                                win_rank = h_idx + 1
                                break
                            if comb_op in ("-", "/") and best_obj > exact_tol:
                                full_t2 = wrap_fn((comb_op, t2_orig, t1_orig))
                                if register(full_t2, params_init=(*p2, *p1), hyp_id=h_idx, max_nfev=65, n_starts=1) <= exact_tol:
                                    win_rank = h_idx + 1
                                    break

    # Pillar 3 (arm == "full"): Analytical Semantic Backpropagation Subtree-Block LNS
    lns_moves = 0
    if arm == "full" and best_obj > exact_tol and time.monotonic() < deadline:
        # Pre-evaluate parameter-free pool blocks on X_tr for instant O(1) semantic matching
        pool_by_unit = {}
        pool_vals = {}
        for st, u in shared_pool:
            pool_by_unit.setdefault(u, []).append(st)
            if ast_nconst(st) == 0:
                v = ast_eval_fast(st, X_tr, ())
                if v is not None:
                    pool_vals[st] = v

        tried_lns = set()
        for _round in range(3):
            if time.monotonic() >= deadline or best_obj <= exact_tol:
                break
            beam.sort(key=lambda x: (x[0], x[1], x[2]))
            top_unique, seen_t = [], set()
            for item in beam:
                if item[3] not in seen_t:
                    seen_t.add(item[3])
                    top_unique.append(item)
                if len(top_unique) >= 4:
                    break
            improved = False
            for _, _, _, base_t, base_p, hid in top_unique:
                if time.monotonic() >= deadline or best_obj <= exact_tol:
                    break
                for path, sub in _all_subtrees_with_paths(base_t):
                    if not path or time.monotonic() >= deadline or best_obj <= exact_tol:
                        continue
                    sub_u = ast_unit(sub, var_units)
                    if sub_u is None:
                        continue
                    # Compute exact analytical desired target y_u* at node `path`!
                    y_des = semantic_backprop_target(base_t, X_tr, base_p, path, y_tr)
                    candidates_rep = []
                    if y_des is not None and np.std(y_des) > 1e-12:
                        # 1) Rank pool blocks directly against y_u* (semantic matching!)
                        scored_pool = []
                        for rep in pool_by_unit.get(sub_u, []):
                            if rep == sub:
                                continue
                            if rep in pool_vals:
                                err = float(np.mean((pool_vals[rep] - y_des) ** 2))
                                scored_pool.append((err, rep))
                        scored_pool.sort(key=lambda x: x[0])
                        candidates_rep.extend(r for _, r in scored_pool[:5])
                        # 2) Targeted 1D synthesis against y_u* using top compressed coordinate!
                        for _, Z_c, z_asts, _, _ in coord_spaces[:2]:
                            for col_k, z_ast in enumerate(z_asts):
                                if time.monotonic() >= deadline:
                                    break
                                synth = solve_1d_subproblem(
                                    Z_c[:, col_k], y_des, ops_set, const_dom=const_dom,
                                    mode="exact", top_k=2, time_cap=0.25, max_depth=2, robust=robust,
                                )
                                for _, ts, _ in synth:
                                    rep_t = ast_subst_var(ts, {"x0": z_ast})
                                    if ast_unit(rep_t, var_units) == sub_u:
                                        candidates_rep.append(rep_t)
                    else:
                        candidates_rep = [r for r in pool_by_unit.get(sub_u, [])[:8] if r != sub]

                    for rep in dict.fromkeys(candidates_rep):
                        if time.monotonic() >= deadline or best_obj <= exact_tol:
                            break
                        new_t = _replace_at(base_t, path, rep)
                        if new_t in tried_lns:
                            continue
                        tried_lns.add(new_t)
                        lns_moves += 1
                        prev = best_obj
                        if register(new_t, hyp_id=hid, max_nfev=50, n_starts=2) < prev * 0.99:
                            improved = True
            if not improved:
                break

    return _pack(best_obj, best_tree, best_params, time.monotonic() - t0, n_hyps_tried, win_rank, lns_moves)


def _pack(obj, tree, params, elapsed, n_hyps, win_rank, lns_moves):
    return {
        "train_obj": float(obj),
        "tree": tree,
        "parameters": params,
        "depth": None if tree is None else ast_depth(tree),
        "size": None if tree is None else ast_size(tree),
        "elapsed": float(elapsed),
        "n_hyps": int(n_hyps),
        "win_rank": int(win_rank),
        "lns_moves": int(lns_moves),
    }


class StructuralDecompOracle:
    """Verifiable SyCert primal_oracle adapter wrapping solve_structural_decomp.

    Caches a single decomposition run across depth levels d = 0..D_max so repeated
    depth calls reuse discovered minimal-depth trees with zero redundant wall time.
    """

    def __init__(
        self,
        *,
        budget_seconds=3.5,
        arm="full",
        loss_type="mse",
        huber_kappa=1.0,
        const_dom=(-10.0, 10.0),
    ):
        self.budget_seconds = float(budget_seconds)
        self.arm = arm
        self.loss_type = loss_type
        self.huber_kappa = float(huber_kappa)
        self.const_dom = tuple(const_dom)
        self._cache = {}

    def __call__(
        self,
        X_tr,
        y_tr,
        operators,
        var_units,
        target_unit,
        max_nodes,
        max_depth,
        seed=42,
        total_time_budget=5.0,
        dag=None,
    ):
        # Cache keyed by (shape, first/last y, operators, max_nodes) across nested depth sweeps
        key = (X_tr.shape, float(y_tr[0]), float(y_tr[-1]), tuple(operators), int(max_nodes))
        if key not in self._cache:
            vu = [()] * X_tr.shape[1] if var_units is None else var_units
            tu = () if target_unit is None else target_unit
            # Run once at target ceiling depth <= 5 (or current max_depth if larger)
            search_depth = max(int(max_depth), 5)
            cap = min(self.budget_seconds, max(0.5, float(total_time_budget) * 0.6))
            self._cache[key] = solve_structural_decomp(
                X_tr,
                y_tr,
                operators,
                vu,
                tu,
                max_nodes=int(max_nodes),
                max_depth=search_depth,
                const_dom=self.const_dom,
                loss_type=self.loss_type,
                huber_kappa=self.huber_kappa,
                time_limit=cap,
                arm=self.arm,
            )
        cached = self._cache[key]
        tree = cached["tree"]
        if tree is None or ast_depth(tree) > int(max_depth) or ast_size(tree) > int(max_nodes):
            return None
        params = cached["parameters"]
        if dag is not None and getattr(dag, "canonical", False):
            tree, params = tg.canonicalize_ast(tree, dag.var_units, params)
        if dag is not None and not dag.accepts(tree):
            return None
        return {"tree": tree, "parameters": tuple(lb.rational(v) for v in params)}
