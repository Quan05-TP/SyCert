"""
evo_minlp.py — Evolutionary-MINLP Dimensional-Flow Matheuristic (EvoMINLP-DF)
and modular ablation variants for fair JoC-grade comparison:

Variants supported via `method`:
  - "pysr_base":             Native PySR (no scaling, no units, no MINLP)
  - "pysr_soft_units":       Native PySR with built-in X_units / y_units soft penalty
  - "routeA_canon_vp":       PySR + Characteristic-Scale Norm + Canonicalization + Multi-Start VarPro Constant Rescue
  - "routeA_dim_buckingham": + Buckingham-Pi Physical Dimensional Reduction & Hard Dimensional Filtering
  - "routeA_full":           Full EvoMINLP-DF: + Coreset-CEGIS Warm-Start Local-Branching MINLP
                             & Surgical Residual/Pi-Space MINLP with Full-Tree Dimensional Flow Cuts (SCIP 10.0)
  - "joc_minlp_impfi":       Standalone Kim et al. (2023) Imp-FI on SCIP 10.0
  - "joc_strech":            Standalone Kim et al. (2023) STreCH on SCIP 10.0
  - "joc_minlp_dimflow":     Standalone Imp-FI + Our Full-Tree Dimensional Flow Cuts on SCIP 10.0
"""
import itertools
import math
import time
import warnings
import numpy as np
import sympy as sp
from scipy.optimize import least_squares

if __package__:
    from .sym_eval import (
    safe_sympify,
    expr_complexity,
    canonicalize_expr,
    eval_sympy_safe,
    compute_regression_metrics,
)
    from .minlp_core import (
    solve_single_minlp,
    run_strech,
    sympy_to_tree_dict,
)
else:
    from sym_eval import (
    safe_sympify,
    expr_complexity,
    canonicalize_expr,
    eval_sympy_safe,
    compute_regression_metrics,
)
    from minlp_core import (
    solve_single_minlp,
    run_strech,
    sympy_to_tree_dict,
)

warnings.filterwarnings("ignore")

# SI base units for PySR native unit strings: [M, L, T, I, Theta]
_SI_NAMES = ["kg", "m", "s", "A", "K"]


def dim_vec_to_pysr_unit(u):
    """Convert SI exponent vector [M, L, T, I, Theta] into DynamicQuantities string for PySR."""
    if u is None:
        return None
    parts = []
    for name, exp in zip(_SI_NAMES, u):
        if abs(exp) > 1e-9:
            if abs(exp - round(exp)) < 1e-6:
                e_int = int(round(exp))
                parts.append(name if e_int == 1 else f"{name}^{e_int}")
            else:
                parts.append(f"{name}^{exp:g}")
    return "*".join(parts) if parts else ""


# ---------------------------------------------------------------------
# 1. Leak-Free Characteristic Power-of-10 Scaling (Crucial for SRSD 10^-34..10^30)
# ---------------------------------------------------------------------
def compute_power10_scaling(X_tr, y_tr, force=False):
    """
    Compute clean power-of-10 scales strictly from (X_tr, y_tr) so variables & target
    are O(1) while preserving exact analytical structure.
    """
    d = X_tr.shape[1]
    abs_x = np.abs(X_tr)
    pos_x = abs_x[abs_x > 0]
    abs_y = np.abs(y_tr)
    pos_y = abs_y[abs_y > 0]
    if len(pos_x) == 0 or len(pos_y) == 0:
        return np.ones(d), 1.0, False

    mag_span = math.log10(float(pos_x.max()) / float(pos_x.min() + 1e-300))
    y_med = float(np.median(pos_y))
    x_meds = np.array([float(np.median(abs_x[:, j][abs_x[:, j] > 0])) if np.any(abs_x[:, j] > 0) else 1.0 for j in range(d)])

    needs_scaling = force or (mag_span > 3.5) or (y_med < 1e-4) or (y_med > 1e5) or np.any(x_meds < 1e-4) or np.any(x_meds > 1e5)
    if not needs_scaling:
        return np.ones(d), 1.0, False

    sx = np.ones(d)
    for j in range(d):
        col = abs_x[:, j]
        col_pos = col[col > 0]
        if len(col_pos) > 0:
            p = int(round(float(np.mean(np.log10(col_pos)))))
            sx[j] = 10.0 ** p
    py = int(round(float(np.mean(np.log10(pos_y)))))
    sy = 10.0 ** py
    return sx, sy, True


def unscale_expr(expr_scaled, sx, sy, d):
    """Map f_scaled(x_tilde) back to original physical coordinates: sy * f_scaled(x / sx)."""
    if expr_scaled is None:
        return None
    if np.allclose(sx, 1.0) and abs(sy - 1.0) < 1e-12:
        return expr_scaled
    x_syms = [sp.Symbol(f"x{j}", real=True) for j in range(d)]
    subs = {x_syms[j]: x_syms[j] / sp.Float(float(sx[j])) for j in range(d)}
    return sp.Float(float(sy)) * expr_scaled.xreplace(subs)


# ---------------------------------------------------------------------
# 2. Automatic Buckingham-Pi Dimensional Reduction (Physics-Exact)
# ---------------------------------------------------------------------
def compute_buckingham_pi(X_tr, y_tr, var_units, target_unit):
    """
    Construct a clean Buckingham-Pi basis B of size r = rank(D) such that:
      - Prefactor P(x) = prod_{b in B} x_b^{alpha_b} matches target_unit exactly
      - Dimensionless Pi-groups Pi_m(x) = x_{j_m} * prod_{b in B} x_b^{-beta_{m,b}}
      - All exponents are small half-integers (|exp| <= 4) and P(x) != 0 on X_tr.
    Returns dict with prefactor_sym, pi_syms, transform_X, transform_y, lift_expr, or None.
    """
    if var_units is None or target_unit is None:
        return None
    D = np.asarray(var_units, dtype=float).T  # shape (K, d)
    dz = np.asarray(target_unit, dtype=float)  # shape (K,)
    K, d = D.shape
    rank = int(np.linalg.matrix_rank(D))
    if rank == 0:
        return None

    # Identify active independent rows of D
    nz_rows = [k for k in range(K) if np.any(np.abs(D[k]) > 1e-9) or abs(dz[k]) > 1e-9]
    D_red = D[nz_rows, :]
    dz_red = dz[nz_rows]
    # Check dimensional feasibility: dz must lie in column space of D
    alpha_ls, _, _, _ = np.linalg.lstsq(D_red, dz_red, rcond=None)
    if not np.allclose(D_red @ alpha_ls, dz_red, atol=1e-6):
        return None

    # Candidate strictly-nonzero columns for basis
    nonzero_cols = [j for j in range(d) if np.all(np.abs(X_tr[:, j]) > 1e-12)]
    if len(nonzero_cols) < rank:
        return None

    # Search best basis B (prefer smallest integer exponents and simplest prefactor)
    best_choice = None
    best_score = float("inf")
    for comb in itertools.combinations(nonzero_cols, rank):
        DB = D_red[:, list(comb)]
        if np.linalg.matrix_rank(DB) < rank:
            continue
        # Solve DB @ alpha = dz_red
        alpha, _, _, _ = np.linalg.lstsq(DB, dz_red, rcond=None)
        if not np.allclose(DB @ alpha, dz_red, atol=1e-6):
            continue
        # Require clean half-integer exponents (and only integer if any variable can be negative)
        ok = True
        for idx_b, a in zip(comb, alpha):
            if abs(a) > 4.01:
                ok = False
                break
            if np.any(X_tr[:, idx_b] < 0):
                if abs(a - round(a)) > 1e-5:
                    ok = False
                    break
            else:
                if abs(2 * a - round(2 * a)) > 1e-5:
                    ok = False
                    break
        if not ok:
            continue

        non_basis = [j for j in range(d) if j not in comb]
        betas = []
        for j in non_basis:
            beta, _, _, _ = np.linalg.lstsq(DB, D_red[:, j], rcond=None)
            if not np.allclose(DB @ beta, D_red[:, j], atol=1e-6):
                ok = False
                break
            for idx_b, b in zip(comb, beta):
                if abs(b) > 4.01:
                    ok = False
                    break
                if np.any(X_tr[:, idx_b] < 0):
                    if abs(b - round(b)) > 1e-5:
                        ok = False
                        break
                else:
                    if abs(2 * b - round(2 * b)) > 1e-5:
                        ok = False
                        break
            if not ok:
                break
            betas.append(beta)
        if not ok:
            continue

        # Score: sum of |alpha| + sum of |beta| + fractional penalty
        score = float(np.sum(np.abs(alpha))) + sum(float(np.sum(np.abs(b))) for b in betas)
        score += 2.0 * float(np.sum(np.abs(alpha - np.round(alpha)) > 1e-4))
        score += 2.0 * sum(float(np.sum(np.abs(b - np.round(b)) > 1e-4)) for b in betas)
        if score < best_score:
            best_score = score
            best_choice = (list(comb), alpha, non_basis, betas)

    if best_choice is None:
        return None

    basis, alpha, non_basis, betas = best_choice
    x_syms = [sp.Symbol(f"x{j}", real=True) for j in range(d)]

    def _to_rat(val):
        r2 = int(round(2 * val))
        return sp.Rational(r2, 2)

    pref_sym = sp.Integer(1)
    for idx_b, a in zip(basis, alpha):
        ra = _to_rat(a)
        if ra != 0:
            pref_sym = pref_sym * (x_syms[idx_b] ** ra)

    pi_exprs = []
    for j, beta in zip(non_basis, betas):
        pe = x_syms[j]
        for idx_b, b in zip(basis, beta):
            rb = _to_rat(b)
            if rb != 0:
                pe = pe * (x_syms[idx_b] ** (-rb))
        pi_exprs.append(pe)

    pref_fn = sp.lambdify(x_syms, pref_sym, modules=["numpy"])
    pi_fns = [sp.lambdify(x_syms, pe, modules=["numpy"]) for pe in pi_exprs]

    def transform_X_y(X, y=None):
        args = [X[:, j] for j in range(d)]
        with np.errstate(all="ignore"):
            P = np.asarray(pref_fn(*args), dtype=float)
            if P.ndim == 0:
                P = np.full(X.shape[0], float(P))
            if len(pi_fns) > 0:
                X_pi = np.column_stack([np.asarray(fn(*args), dtype=float) for fn in pi_fns])
            else:
                X_pi = np.zeros((X.shape[0], 0))
            y_pi = (y / P) if y is not None else None
        return X_pi, y_pi, P

    def lift_expr(expr_pi):
        if expr_pi is None:
            return None
        subs = {sp.Symbol(f"x{m}", real=True): pi_exprs[m] for m in range(len(pi_exprs))}
        return pref_sym * expr_pi.xreplace(subs)

    X_pi_tr, y_pi_tr, P_tr = transform_X_y(X_tr, y_tr)
    if not np.all(np.isfinite(P_tr)) or np.any(np.abs(P_tr) < 1e-100):
        return None
    if X_pi_tr.shape[1] > 0 and not np.all(np.isfinite(X_pi_tr)):
        return None
    if not np.all(np.isfinite(y_pi_tr)):
        return None

    return {
        "basis": basis,
        "non_basis": non_basis,
        "pref_sym": pref_sym,
        "pi_exprs": pi_exprs,
        "num_pi": len(pi_exprs),
        "transform": transform_X_y,
        "lift": lift_expr,
    }


# ---------------------------------------------------------------------
# 3. Variable-Projection & Multi-Start Nonlinear Constant Rescue
# ---------------------------------------------------------------------
def refit_constants_multistart(expr, num_vars, X_tr, y_tr, max_nfev=120):
    """
    Extract floating constants in `expr`, re-optimize them on full (X_tr, y_tr) via
    multi-start nonlinear least squares + closed-form outer scaling check.
    """
    if expr is None:
        return None
    # Collect Float leaves (skip integers like exponents 2, 3, -1)
    theta_syms = []
    theta_init = []

    def _replace_floats(e, is_exp=False):
        if e.is_Float and not is_exp:
            idx = len(theta_syms)
            s = sp.Symbol(f"_c{idx}", real=True)
            theta_syms.append(s)
            theta_init.append(float(e))
            return s
        if e.is_Pow:
            return sp.Pow(_replace_floats(e.args[0], False), _replace_floats(e.args[1], True))
        if e.is_Atom:
            return e
        return e.func(*[_replace_floats(a, False) for a in e.args])

    tmpl = _replace_floats(expr)
    x_syms = [sp.Symbol(f"x{j}", real=True) for j in range(num_vars)]

    best_expr = expr
    yp0 = eval_sympy_safe(expr, num_vars, X_tr)
    best_mse = float(np.mean((yp0 - y_tr) ** 2)) if np.all(np.isfinite(yp0)) else float("inf")

    if len(theta_syms) == 0:
        # Check if simple scalar multiplier improves fit (variable projection)
        if np.all(np.isfinite(yp0)) and np.dot(yp0, yp0) > 1e-24:
            a = float(np.dot(yp0, y_tr) / np.dot(yp0, yp0))
            mse_a = float(np.mean((a * yp0 - y_tr) ** 2))
            if mse_a < best_mse * 0.999 and abs(a - 1.0) > 1e-5:
                return sp.Float(a) * expr
        return expr

    if len(theta_syms) > 8:
        return expr

    # Subsample at most 400 points for fast least_squares if N is huge
    if len(X_tr) > 400:
        idx_sub = np.linspace(0, len(X_tr) - 1, 400, dtype=int)
        Xs, ys = X_tr[idx_sub], y_tr[idx_sub]
    else:
        Xs, ys = X_tr, y_tr

    try:
        fn = sp.lambdify(x_syms + theta_syms, tmpl, modules=["numpy"])
        x_args = [Xs[:, j] for j in range(num_vars)]
        y_scale = float(np.std(ys))
        if not np.isfinite(y_scale) or y_scale < 1e-300:
            y_scale = float(np.median(np.abs(ys))) + 1e-300

        def resid(th):
            with np.errstate(all="ignore"):
                pred = fn(*x_args, *th)
            pred = np.asarray(pred, dtype=float)
            if pred.ndim == 0:
                pred = np.full(len(ys), float(pred))
            r = (pred - ys) / y_scale
            if not np.all(np.isfinite(r)):
                return np.full(len(ys), 1e6)
            return np.clip(r, -1e8, 1e8)

        init_arr = np.asarray(theta_init, dtype=float)
        starts = [init_arr]
        # Scale-aware multi-starts (works seamlessly across 1e-34 .. 1e30 physical constants!)
        rng = np.random.default_rng(12345)
        starts.append(init_arr * rng.uniform(0.7, 1.3, size=len(init_arr)))
        starts.append(init_arr * rng.uniform(0.85, 1.15, size=len(init_arr)))

        for st in starts:
            try:
                res = least_squares(
                    resid, st,
                    method="trf" if len(ys) < len(st) else "lm",
                    x_scale="jac",
                    ftol=1e-12, xtol=1e-12, gtol=1e-12,
                    max_nfev=max_nfev,
                )
                cand = tmpl.xreplace({theta_syms[i]: sp.Float(float(res.x[i])) for i in range(len(theta_syms))})
                yp = eval_sympy_safe(cand, num_vars, X_tr)
                if np.all(np.isfinite(yp)):
                    m = float(np.mean((yp - y_tr) ** 2))
                    if m < best_mse:
                        best_mse = m
                        best_expr = cand
            except Exception:
                continue
    except Exception:
        pass
    return best_expr


# ---------------------------------------------------------------------
# 4. Coreset-CEGIS Selector (MaxMin Geometric Spread + High-Residual Points)
# ---------------------------------------------------------------------
def select_coreset_cegis(X_tr, y_tr, y_pred_incumbent=None, m=12, seed=42):
    """
    Select m representative points strictly from X_tr:
      - If N <= m: return all points.
      - Otherwise: 2/3 greedy MaxMin farthest-point spread in standardized X space
                   + 1/3 highest-residual counterexample points (CEGIS) if incumbent provided.
    """
    n = X_tr.shape[0]
    if n <= m:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    # Standardize X_tr for distance computation
    med = np.median(X_tr, axis=0)
    iqr = np.percentile(X_tr, 75, axis=0) - np.percentile(X_tr, 25, axis=0)
    scale = np.where(iqr > 1e-12, iqr, np.std(X_tr, axis=0) + 1e-12)
    Xn = (X_tr - med) / scale

    selected = []
    # CEGIS top-residual points (avoid extreme single-point noise outliers by picking stratified top residual quantiles)
    n_cegis = min(4, m // 3) if (y_pred_incumbent is not None and np.all(np.isfinite(y_pred_incumbent))) else 0
    if n_cegis > 0:
        abs_res = np.abs(y_tr - y_pred_incumbent)
        order = np.argsort(abs_res)[::-1]
        # Skip top 2% extreme noise outliers when N >= 100
        start = max(0, int(0.02 * n)) if n >= 100 else 0
        pool = order[start:start + max(40, n_cegis * 6)]
        # Pick n_cegis spatially diverse points from high-residual pool
        if len(pool) > 0:
            selected.append(int(pool[0]))
            while len(selected) < n_cegis and len(selected) < len(pool):
                dmin = np.min(np.linalg.norm(Xn[pool][:, None, :] - Xn[selected][None, :, :], axis=2), axis=1)
                dmin[np.isin(pool, selected)] = -1.0
                best_p = int(pool[int(np.argmax(dmin))])
                if best_p in selected:
                    break
                selected.append(best_p)

    # Greedy MaxMin farthest-point sampling for geometric coverage
    if len(selected) == 0:
        # Start near median point
        d0 = np.linalg.norm(Xn, axis=1)
        selected.append(int(np.argmin(d0)))
    # Subsample candidate pool if N > 1500 for speed
    cand_idx = rng.choice(n, size=min(n, 1500), replace=False) if n > 1500 else np.arange(n)
    while len(selected) < m:
        dists = np.min(np.linalg.norm(Xn[cand_idx][:, None, :] - Xn[selected][None, :, :], axis=2), axis=1)
        dists[np.isin(cand_idx, selected)] = -1.0
        nxt = int(cand_idx[int(np.argmax(dists))])
        if nxt in selected:
            break
        selected.append(nxt)
    return np.array(selected[:m], dtype=int)


# ---------------------------------------------------------------------
# 5. PySR Runner Wrapper (Unified Fair Budget Interface)
# ---------------------------------------------------------------------
def _run_pysr_core(
    X_tr, y_tr,
    operators=("+", "-", "*", "/", "sqrt"),
    time_budget=20.0,
    max_complexity=25,
    X_units=None,
    y_unit=None,
    dim_penalty=1000.0,
    seed=42,
):
    from pysr import PySRRegressor

    bin_ops = [o for o in operators if o in ("+", "-", "*", "/")]
    un_map = {"sqrt": "sqrt", "sq": "square", "exp": "exp", "log": "log", "sin": "sin", "cos": "cos"}
    un_ops = [un_map[o] for o in operators if o in un_map]
    # Note: PySR natively handles negative sqrt safely via protected ops in Julia
    n = X_tr.shape[0]
    use_batch = bool(n > 600)

    nested = {}
    if "sqrt" in un_ops:
        nested["sqrt"] = {"sqrt": 1}
    if "exp" in un_ops:
        nested["exp"] = {"exp": 0, "log": 0}
    if "log" in un_ops:
        nested["log"] = {"log": 0, "exp": 0}
    if "sin" in un_ops:
        nested["sin"] = {"sin": 0, "cos": 0}
    if "cos" in un_ops:
        nested["cos"] = {"cos": 0, "sin": 0}

    kwargs = dict(
        niterations=2000,                  # capped strictly by timeout_in_seconds!
        timeout_in_seconds=max(3.0, float(time_budget)),
        binary_operators=bin_ops,
        unary_operators=un_ops,
        maxsize=max_complexity,
        populations=12,
        population_size=33,
        ncycles_per_iteration=350,
        batching=use_batch,
        batch_size=min(256, n) if use_batch else 50,
        parallelism="serial",              # deterministic per-worker (outer parallelism runs 16 equations at once!)
        deterministic=True,
        random_state=int(seed),
        nested_constraints=nested if nested else None,
        progress=False,
        verbosity=0,
        temp_equation_file=True,
        delete_tempfiles=True,
        precision=64,
        turbo=False,
    )
    if X_units is not None and y_unit is not None:
        kwargs["dimensional_constraint_penalty"] = float(dim_penalty)

    model = PySRRegressor(**kwargs)
    fit_kwargs = {}
    if X_units is not None and y_unit is not None:
        fit_kwargs["X_units"] = X_units
        fit_kwargs["y_units"] = y_unit

    try:
        model.fit(X_tr, y_tr, **fit_kwargs)
    except Exception:
        # Fallback without units if DynamicQuantities rejects an edge case
        kwargs.pop("dimensional_constraint_penalty", None)
        model = PySRRegressor(**kwargs)
        model.fit(X_tr, y_tr)

    eqs = []
    if hasattr(model, "equations_") and model.equations_ is not None and len(model.equations_) > 0:
        for _, row in model.equations_.iterrows():
            ex = safe_sympify(str(row["equation"]), X_tr.shape[1])
            if ex is not None:
                eqs.append((int(row["complexity"]), float(row["loss"]), ex))
    return eqs


# ---------------------------------------------------------------------
# 6. Main Unified Entrypoint for ALL Methods & Ablations
# ---------------------------------------------------------------------
def run_sr_method(
    method,
    X_tr, y_tr,
    X_val, y_val,
    operators=("+", "-", "*", "/", "sqrt"),
    var_units=None,
    target_unit=None,
    total_time_budget=30.0,
    seed=42,
):
    """
    Strictly leak-free unified runner (NEVER sees test set!).
    Returns dict:
      - best_expr: SymPy expression in original coordinates x0..x_{d-1}
      - best_expr_str: str
      - val_metrics: dict
      - pareto_front: list of (complexity, val_nmse, expr_str)
      - elapsed: wall-clock seconds
      - diag: detailed diagnostic info (stage gains, coreset MINLP stats, etc.)
    """
    t0 = time.perf_counter()
    d = X_tr.shape[1]
    y_val_var = float(np.var(y_val)) + 1e-300
    pos_vars = [j for j in range(d) if np.all(X_tr[:, j] > 0)]

    # Candidate pool: dict canonical_str -> (expr, complexity, val_mse, val_nrmse, source_tag)
    pool = {}

    def register_candidate(expr, source_tag):
        if expr is None:
            return float("inf")
        ex_c = canonicalize_expr(expr, positive_vars=pos_vars)
        if ex_c is None:
            ex_c = expr
        yp_va = eval_sympy_safe(ex_c, d, X_val)
        if not np.all(np.isfinite(yp_va)):
            return float("inf")
        met = compute_regression_metrics(y_val, yp_va)
        if not np.isfinite(met["rmse"]):
            return float("inf")
        comp = expr_complexity(ex_c)
        val_mse = met["rmse"] ** 2
        key = str(ex_c)
        if key not in pool or val_mse < pool[key][2]:
            pool[key] = (ex_c, comp, val_mse, met["nrmse"], source_tag)
        return met["nrmse"]

    def best_in_pool():
        if not pool:
            return None, 999, float("inf"), float("inf"), "none"
        # Noise-aware parsimony validation selection: prefer simpler tree when val NRMSE is tied within noise tolerance
        items = list(pool.values())
        min_nrmse = min(it[3] for it in items)
        nrmse_tol = max(min_nrmse * 1.03, min_nrmse + 1.5e-4) if min_nrmse < 5e-3 else min_nrmse * 1.01
        near_best = [it for it in items if it[3] <= nrmse_tol]
        near_best.sort(key=lambda it: (it[1], it[2]))
        return near_best[0]

    diag = {"method": method, "scaled": False, "pi_used": False, "minlp_called": False, "minlp_improved": False}

    # ------------------------------------------------------------------
    # Standalone JoC 2023 MINLP / STreCH Baselines (on SCIP 10.0)
    # ------------------------------------------------------------------
    if method in ("joc_minlp_impfi", "joc_strech", "joc_minlp_dimflow"):
        sx, sy, did_scale = compute_power10_scaling(X_tr, y_tr)
        Xs_tr = X_tr / sx
        ys_tr = y_tr / sy
        diag["scaled"] = did_scale
        # Coreset cap at 8 points if large-N so SCIP solves depth-2 fast & fairly
        if len(Xs_tr) > 8:
            c_idx = select_coreset_cegis(Xs_tr, ys_tr, None, m=8, seed=seed)
            Xm, ym = Xs_tr[c_idx], ys_tr[c_idx]
        else:
            Xm, ym = Xs_tr, ys_tr
        minlp_ops = tuple(o for o in operators if o in ("+", "-", "*", "/", "sqrt", "exp", "log"))
        form = "Imp-FI-DF" if (method == "joc_minlp_dimflow" and var_units is not None) else "Imp-FI"
        if method == "joc_strech":
            res = run_strech(
                Xm, ym, max_depth=3, init_depth=2, operators=minlp_ops,
                formulation=form, var_units=var_units, target_unit=target_unit,
                total_time_limit=total_time_budget, seed=seed,
            )
            diag["bnb_nodes"] = res["bnb_nodes"]
            for _, ex in res["candidates"]:
                register_candidate(unscale_expr(ex, sx, sy, d), method)
        else:
            # Try depth 2 then depth 3 portfolio (matching Kim et al. 2023 Section 4.2.1!)
            res2 = solve_single_minlp(
                Xm, ym, max_depth=2, operators=minlp_ops, formulation=form,
                var_units=var_units, target_unit=target_unit,
                time_limit=total_time_budget * 0.4, seed=seed,
            )
            diag["bnb_nodes"] = res2["bnb_nodes"]
            for _, ex in res2["candidates"]:
                register_candidate(unscale_expr(ex, sx, sy, d), f"{method}_d2")
            rem = total_time_budget - (time.perf_counter() - t0)
            _, _, _, cur_nrmse, _ = best_in_pool()
            if rem > 3.0 and cur_nrmse > 1e-4:
                res3 = solve_single_minlp(
                    Xm, ym, max_depth=3, operators=minlp_ops, formulation=form,
                    var_units=var_units, target_unit=target_unit,
                    time_limit=rem, seed=seed,
                )
                diag["bnb_nodes"] = diag.get("bnb_nodes", 0) + res3["bnb_nodes"]
                for _, ex in res3["candidates"]:
                    register_candidate(unscale_expr(ex, sx, sy, d), f"{method}_d3")

    # ------------------------------------------------------------------
    # Native PySR Baselines (pysr_base, pysr_soft_units)
    # ------------------------------------------------------------------
    elif method in ("pysr_base", "pysr_soft_units"):
        xu = [dim_vec_to_pysr_unit(u) for u in var_units] if (method == "pysr_soft_units" and var_units is not None) else None
        yu = dim_vec_to_pysr_unit(target_unit) if (method == "pysr_soft_units" and target_unit is not None) else None
        eqs = _run_pysr_core(
            X_tr, y_tr, operators=operators, time_budget=total_time_budget,
            X_units=xu, y_unit=yu, seed=seed,
        )
        for comp, loss, ex in eqs:
            # Strictly evaluate on validation set (native PySR has no canonicalization/VarPro/MINLP)
            yp_va = eval_sympy_safe(ex, d, X_val)
            if np.all(np.isfinite(yp_va)):
                met = compute_regression_metrics(y_val, yp_va)
                if np.isfinite(met["rmse"]):
                    pool[str(ex)] = (ex, comp, met["rmse"] ** 2, met["nrmse"], method)

    # ------------------------------------------------------------------
    # EvoMINLP-DF Ablations and Full Matheuristic
    # ------------------------------------------------------------------
    elif method in ("routeA_canon_vp", "routeA_dim_buckingham", "routeA_full_nounit", "routeA_full"):
        use_buckingham = method in ("routeA_dim_buckingham", "routeA_full")
        use_minlp = method in ("routeA_full_nounit", "routeA_full")
        use_units_here = method in ("routeA_dim_buckingham", "routeA_full")
        if not use_units_here:
            var_units = None
            target_unit = None

        # Pre-Stage A: Power-of-10 Characteristic Scaling (leak-free on X_tr, y_tr)
        sx, sy, did_scale = compute_power10_scaling(X_tr, y_tr)
        Xs_tr = X_tr / sx
        ys_tr = y_tr / sy
        diag["scaled"] = did_scale

        # Pre-Stage B: Buckingham-Pi Dimensional Reduction Branch (when units available)
        pi_info = None
        if use_buckingham and var_units is not None and target_unit is not None:
            pi_info = compute_buckingham_pi(X_tr, y_tr, var_units, target_unit)
            if pi_info is not None:
                diag["pi_used"] = True
                diag["num_pi"] = pi_info["num_pi"]
                X_pi_tr, y_pi_tr, _ = pi_info["transform"](X_tr, y_tr)
                # Case 0: Zero dimensionless groups => y = c * P(x) is an exact 1-parameter law!
                if pi_info["num_pi"] == 0:
                    c_opt = float(np.median(y_pi_tr))
                    cand = pi_info["lift"](sp.Float(c_opt))
                    cand = refit_constants_multistart(cand, d, X_tr, y_tr)
                    register_candidate(cand, "buckingham_const")
                else:
                    # Run quick Pi-space search (both fast MINLP if routeA_full & num_pi<=3, and/or PySR!)
                    sx_p, sy_p, _ = compute_power10_scaling(X_pi_tr, y_pi_tr)
                    X_pi_s = X_pi_tr / sx_p
                    y_pi_s = y_pi_tr / sy_p

                    # First: if routeA_full and num_pi <= 3, try ultra-fast depth-2/3 Coreset MINLP in Pi-space!
                    if use_minlp and pi_info["num_pi"] <= 3:
                        diag["minlp_called"] = True
                        c_idx = select_coreset_cegis(X_pi_s, y_pi_s, None, m=10, seed=seed)
                        minlp_ops_pi = tuple(o for o in operators if o in ("+", "-", "*", "/", "sqrt", "exp", "log"))
                        res_pi = solve_single_minlp(
                            X_pi_s[c_idx], y_pi_s[c_idx],
                            max_depth=2 if pi_info["num_pi"] >= 2 else 3,
                            operators=minlp_ops_pi,
                            formulation="Imp-FI",
                            time_limit=min(6.0, total_time_budget * 0.2),
                            seed=seed,
                        )
                        for _, ex_pi in res_pi["candidates"][:5]:
                            ex_pi_un = unscale_expr(ex_pi, sx_p, sy_p, pi_info["num_pi"])
                            ex_full = pi_info["lift"](ex_pi_un)
                            ex_full = refit_constants_multistart(ex_full, d, X_tr, y_tr)
                            register_candidate(ex_full, "pi_minlp")

                    # Check if already exact; if not, run PySR in compact Pi-space!
                    _, _, _, cur_nrmse, _ = best_in_pool()
                    if cur_nrmse > 1e-5:
                        pi_pysr_budget = min(total_time_budget * 0.45, max(4.0, (total_time_budget - (time.perf_counter() - t0)) * 0.5))
                        if pi_pysr_budget > 2.5:
                            eqs_pi = _run_pysr_core(
                                X_pi_s, y_pi_s, operators=operators,
                                time_budget=pi_pysr_budget, seed=seed,
                            )
                            for _, _, ex_pi in eqs_pi:
                                ex_pi_un = unscale_expr(ex_pi, sx_p, sy_p, pi_info["num_pi"])
                                ex_full = pi_info["lift"](ex_pi_un)
                                register_candidate(ex_full, "pi_pysr")
                            # VarPro rescue on top-3 Pi-PySR candidates
                            top_pi = sorted(pool.values(), key=lambda it: it[2])[:3]
                            for ex_c, _, _, _, _ in top_pi:
                                ex_rf = refit_constants_multistart(ex_c, d, X_tr, y_tr)
                                register_candidate(ex_rf, "pi_pysr_vp")

        # Stage 1: Direct Global Evolutionary Exploration (PySR on power-of-10 scaled space)
        _, _, _, cur_nrmse, _ = best_in_pool()
        rem = total_time_budget - (time.perf_counter() - t0)
        if cur_nrmse > 1e-4 and rem > 3.0:
            pysr_budget = rem * (0.72 if use_minlp else 0.92)
            pysr_budget = max(3.5, pysr_budget)
            xu = [dim_vec_to_pysr_unit(u) for u in var_units] if (use_buckingham and var_units is not None) else None
            yu = dim_vec_to_pysr_unit(target_unit) if (use_buckingham and target_unit is not None) else None
            eqs_dir = _run_pysr_core(
                Xs_tr, ys_tr, operators=operators, time_budget=pysr_budget,
                X_units=xu, y_unit=yu, seed=seed,
            )
            for _, _, ex_s in eqs_dir:
                ex_orig = unscale_expr(ex_s, sx, sy, d)
                register_candidate(ex_orig, "pysr_scaled")

            # Stage 2: Algebraic Canonicalization & Multi-Start VarPro Constant Rescue on Top-5
            top_cands = sorted(pool.values(), key=lambda it: it[2])[:5]
            for ex_c, _, _, _, _ in top_cands:
                ex_rf = refit_constants_multistart(ex_c, d, X_tr, y_tr)
                register_candidate(ex_rf, "varpro_rescue")

        # Stage 3: Coreset-CEGIS Warm-Start Local-Branching MINLP & Surgical Residual MINLP (EvoMINLP-DF Core)
        best_before_minlp = best_in_pool()
        val_nrmse_before = best_before_minlp[3]
        rem = total_time_budget - (time.perf_counter() - t0)
        if use_minlp and val_nrmse_before > 5e-4 and rem > 3.5:
            diag["minlp_called"] = True
            inc_expr = best_before_minlp[0]
            yp_tr_inc = eval_sympy_safe(inc_expr, d, X_tr) if inc_expr is not None else None
            # m=8 coreset points in O(1) scaled space => 3-4x faster SCIP depth-2 global optimality!
            c_idx = select_coreset_cegis(Xs_tr, ys_tr, (yp_tr_inc / sy) if yp_tr_inc is not None else None, m=8, seed=seed)
            Xm, ym = Xs_tr[c_idx], ys_tr[c_idx]
            minlp_ops = tuple(o for o in operators if o in ("+", "-", "*", "/", "sqrt", "exp", "log"))
            if "sq" not in minlp_ops and "*" in minlp_ops:
                minlp_ops = minlp_ops + ("sq",)
            df_form = "Imp-FI-DF" if (var_units is not None and target_unit is not None) else "Imp-FI"

            # Move 3a: Fast-primal depth-2 global MINLP (with Dimensional Flow if units available)
            # or warm-started depth-3 Local-Branching with fixed root when incumbent fits depth<=3
            inc_scaled = None
            if inc_expr is not None:
                x_syms = [sp.Symbol(f"x{j}", real=True) for j in range(d)]
                inc_scaled = inc_expr.xreplace({x_syms[j]: sp.Float(float(sx[j])) * x_syms[j] for j in range(d)}) / sp.Float(float(sy))
            warm_y, warm_c = (sympy_to_tree_dict(inc_scaled, max_depth=3, operators=minlp_ops) if inc_scaled is not None else (None, None))

            rem = total_time_budget - (time.perf_counter() - t0)
            if rem > 3.0:
                t_m3a = min(rem * 0.45, 7.0)
                if warm_y is not None and len(warm_y) <= 15:
                    fixed_root = [1] if 1 in warm_y else None
                    res_lb = solve_single_minlp(
                        Xm, ym, max_depth=3, operators=minlp_ops, formulation=df_form,
                        var_units=var_units, target_unit=target_unit,
                        time_limit=t_m3a, warm_y=warm_y, warm_c=warm_c,
                        lb_min_dist=0, lb_max_dist=3, fixed_nodes=fixed_root,
                        fast_primal=True, seed=seed,
                    )
                else:
                    res_lb = solve_single_minlp(
                        Xm, ym, max_depth=2, operators=minlp_ops, formulation=df_form,
                        var_units=var_units, target_unit=target_unit,
                        time_limit=t_m3a, fast_primal=True, seed=seed,
                    )
                for _, ex_m in res_lb["candidates"][:5]:
                    ex_u = unscale_expr(ex_m, sx, sy, d)
                    ex_u = refit_constants_multistart(ex_u, d, X_tr, y_tr)
                    register_candidate(ex_u, "minlp_lb")

            # Move 3b: Surgical Residual MINLP (Additive & Multiplicative depth-2 exact correction!)
            cur_best = best_in_pool()
            rem = total_time_budget - (time.perf_counter() - t0)
            if cur_best[0] is not None and cur_best[3] > 5e-4 and rem > 2.5:
                inc_e = cur_best[0]
                yp_tr_now = eval_sympy_safe(inc_e, d, X_tr)
                if np.all(np.isfinite(yp_tr_now)):
                    c_idx2 = select_coreset_cegis(Xs_tr, ys_tr, yp_tr_now / sy, m=8, seed=seed + 1)
                    Xm2 = Xs_tr[c_idx2]
                    yp_m2 = yp_tr_now[c_idx2] / sy
                    ym2 = ys_tr[c_idx2]

                    # 3b-i: Additive residual correction y - T(x) (depth-2, fast_primal=True)
                    r_add = ym2 - yp_m2
                    r_add_scale = float(np.std(r_add)) + 1e-12
                    if r_add_scale > 1e-8 and (total_time_budget - (time.perf_counter() - t0)) > 2.0:
                        res_add = solve_single_minlp(
                            Xm2, r_add / r_add_scale, max_depth=2, operators=minlp_ops,
                            formulation=df_form, var_units=var_units, target_unit=target_unit,
                            time_limit=min((total_time_budget - (time.perf_counter() - t0)) * 0.5, 5.0),
                            fast_primal=True, seed=seed + 2,
                        )
                        for _, ex_r in res_add["candidates"][:3]:
                            delta = unscale_expr(sp.Float(r_add_scale) * ex_r, sx, sy, d)
                            cand_add = refit_constants_multistart(inc_e + delta, d, X_tr, y_tr)
                            register_candidate(cand_add, "minlp_res_add")

                    # 3b-ii: Multiplicative residual correction y / T(x) (dimensionless target!)
                    if np.all(np.abs(yp_m2) > 1e-3 * (np.median(np.abs(ym2)) + 1e-12)) and (total_time_budget - (time.perf_counter() - t0)) > 2.0:
                        r_mul = ym2 / yp_m2
                        if np.all(np.isfinite(r_mul)) and np.max(np.abs(r_mul)) < 1e3:
                            zero_u = np.zeros(len(target_unit)) if target_unit is not None else None
                            res_mul = solve_single_minlp(
                                Xm2, r_mul, max_depth=2, operators=minlp_ops,
                                formulation=df_form, var_units=var_units, target_unit=zero_u,
                                time_limit=min((total_time_budget - (time.perf_counter() - t0)) * 0.85, 5.0),
                                fast_primal=True, seed=seed + 3,
                            )
                            for _, ex_m in res_mul["candidates"][:3]:
                                factor = unscale_expr(ex_m, sx, 1.0, d)
                                cand_mul = refit_constants_multistart(inc_e * factor, d, X_tr, y_tr)
                                register_candidate(cand_mul, "minlp_res_mul")

            best_after_minlp = best_in_pool()
            if best_after_minlp[2] < best_before_minlp[2] * 0.995:
                diag["minlp_improved"] = True
                diag["minlp_gain_ratio"] = float((best_before_minlp[3] - best_after_minlp[3]) / (best_before_minlp[3] + 1e-12))
    else:
        raise ValueError(f"Unknown method: {method}")

    best_expr, best_comp, best_vmse, best_vnrmse, best_src = best_in_pool()
    if best_expr is None:
        # Constant mean fallback
        best_expr = sp.Float(float(np.mean(y_tr)))
        best_comp = 1
        best_src = "const_fallback"
        best_vmse = float(np.mean((y_val - float(np.mean(y_tr))) ** 2))
        best_vnrmse = math.sqrt(best_vmse) / (float(np.std(y_val)) + 1e-300)

    # Extract Pareto frontier on validation set (complexity, val_nmse, expr_str)
    pareto_raw = []
    for ex_c, comp, vmse, vnrmse, src in pool.values():
        pareto_raw.append((int(comp), float(vmse / y_val_var), str(ex_c)))
    pareto_raw.sort(key=lambda t: (t[0], t[1]))
    pareto_front = []
    best_nm = float("inf")
    for c, nm, es in pareto_raw:
        if nm < best_nm:
            pareto_front.append((c, nm, es))
            best_nm = nm

    diag["best_source"] = best_src
    diag["pool_size"] = len(pool)

    return {
        "best_expr": best_expr,
        "best_expr_str": str(best_expr),
        "best_complexity": int(best_comp),
        "val_nrmse": float(best_vnrmse),
        "pareto_front": pareto_front,
        "elapsed": float(time.perf_counter() - t0),
        "diag": diag,
    }
