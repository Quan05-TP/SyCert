"""
evo_minlp_ext.py — Extended EvoMINLP-DF: Unified Evolutionary-MINLP Matheuristic with:
  Pillar 1: Transcendental Full-Tree Dimensional Flow Cuts (Imp-FI-DF-T: sin, cos, exp, log + 0-1 leaf-unit cuts)
  Pillar 2: Adaptive Multi-Decade Skew Handling (Relative-Weighted PySR & VarPro + Log-Space Dual Branch + Noise-Adaptive Parsimony)
  Pillar 3: Unified Lie-Group Differential Invariance & Exact Leave-One-Out Power-Factorization (lie_symmetry.py)
  Pillar 4: Upgraded sq-Enabled Buckingham-Pi + Perturbative Residual Amplification & Padé/Radical Resummation + Adaptive-Gate Coreset MINLP

Strictly leak-free (NEVER touches test set). Single unified Adaptive-Gate method `evo_minlp_df_v2`.
"""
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
    sympy_to_tree_dict,
)
    from .evo_minlp import (
    dim_vec_to_pysr_unit,
    compute_power10_scaling,
    unscale_expr,
    compute_buckingham_pi,
    select_coreset_cegis,
)
    from .lie_symmetry import (
    probe_exact_monomial,
    discover_lie_reduction,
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
    sympy_to_tree_dict,
)
    from evo_minlp import (
    dim_vec_to_pysr_unit,
    compute_power10_scaling,
    unscale_expr,
    compute_buckingham_pi,
    select_coreset_cegis,
)
    from lie_symmetry import (
    probe_exact_monomial,
    discover_lie_reduction,
)

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------
# 1. Skew-Aware Multi-Start Variable-Projection Constant Rescue
# ---------------------------------------------------------------------
def refit_constants_v2(expr, num_vars, X_tr, y_tr, relative_mode=False, max_nfev=140):
    """
    Scale- & skew-aware multi-start nonlinear least squares constant rescue.
    When relative_mode=True (heavy-tailed multi-decade targets), minimizes relative error
    (pred - y) / (|y| + tau) so extreme outliers don't drown out 99% of points.
    """
    if expr is None:
        return None
    theta_syms, theta_init = [], []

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

    abs_y = np.abs(y_tr)
    pos_y = abs_y[abs_y > 1e-300]
    y_med = float(np.median(pos_y)) if len(pos_y) > 0 else 1.0
    tau = max(0.05 * y_med, 1e-300)
    y_std = float(np.std(y_tr))
    if not math.isfinite(y_std) or y_std < 1e-300:
        y_std = y_med + 1e-300

    def _loss(yp):
        if not np.all(np.isfinite(yp)):
            return float("inf")
        if relative_mode:
            return float(np.mean(((yp - y_tr) / (abs_y + tau)) ** 2))
        return float(np.mean(((yp - y_tr) / y_std) ** 2))

    best_expr = expr
    yp0 = eval_sympy_safe(expr, num_vars, X_tr)
    best_loss = _loss(yp0)

    if len(theta_syms) == 0:
        if np.all(np.isfinite(yp0)):
            if relative_mode:
                w = 1.0 / ((abs_y + tau) ** 2)
                denom = float(np.sum(w * yp0 * yp0))
                a = float(np.sum(w * yp0 * y_tr) / denom) if denom > 1e-300 else 1.0
            else:
                denom = float(np.dot(yp0, yp0))
                a = float(np.dot(yp0, y_tr) / denom) if denom > 1e-300 else 1.0
            if math.isfinite(a) and abs(a - 1.0) > 1e-5:
                la = _loss(a * yp0)
                if la < best_loss * 0.999:
                    return sp.Float(a) * expr
        return expr

    if len(theta_syms) > 8:
        return expr

    if len(X_tr) > 400:
        idx_sub = np.linspace(0, len(X_tr) - 1, 400, dtype=int)
        Xs, ys = X_tr[idx_sub], y_tr[idx_sub]
    else:
        Xs, ys = X_tr, y_tr

    abs_ys = np.abs(ys)
    try:
        fn = sp.lambdify(x_syms + theta_syms, tmpl, modules=["numpy"])
        x_args = [Xs[:, j] for j in range(num_vars)]

        def resid(th):
            with np.errstate(all="ignore"):
                pred = fn(*x_args, *th)
            pred = np.asarray(pred, dtype=float)
            if pred.ndim == 0:
                pred = np.full(len(ys), float(pred))
            if relative_mode:
                r = (pred - ys) / (abs_ys + tau)
            else:
                r = (pred - ys) / y_std
            if not np.all(np.isfinite(r)):
                return np.full(len(ys), 1e6)
            return np.clip(r, -1e8, 1e8)

        init_arr = np.asarray(theta_init, dtype=float)
        rng = np.random.default_rng(12345)
        starts = [
            init_arr,
            init_arr * rng.uniform(0.75, 1.25, size=len(init_arr)),
            init_arr * rng.uniform(0.5, 1.8, size=len(init_arr)),
        ]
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
                l = _loss(yp)
                if l < best_loss:
                    best_loss = l
                    best_expr = cand
            except Exception:
                continue
    except Exception:
        pass
    return best_expr


# ---------------------------------------------------------------------
# 2. Skew- & Square-Enabled PySR Wrapper
# ---------------------------------------------------------------------
def _clean_dust_and_cancel(expr, allow_coeff_prune=True):
    """Prune floating-point dust terms (ONLY on unscaled O(1) coords!) and cancel common factors."""
    if expr is None:
        return None
    try:
        def _prune(e):
            if e.is_Atom:
                return e
            args = [_prune(a) for a in e.args]
            if e.is_Add and allow_coeff_prune:
                coeffs = []
                for a in args:
                    c, _ = a.as_coeff_Mul()
                    try:
                        coeffs.append(abs(float(c)))
                    except Exception:
                        coeffs.append(1.0)
                mx = max(coeffs) if coeffs else 0.0
                if mx > 0:
                    kept = [a for a, cv in zip(args, coeffs) if cv >= 1e-11 * mx]
                    if kept:
                        return sp.Add(*kept)
            return e.func(*args)
        e2 = _prune(expr)
        if e2.is_rational_function():
            e3 = sp.cancel(e2)
            if expr_complexity(e3) <= expr_complexity(e2) + 2:
                e2 = e3
            # Also try exact factor cancellation via rationalized coefficients (only on unscaled O(1) coords!)
            if allow_coeff_prune:
                try:
                    if expr_complexity(e2) >= 12:
                        e_rat = sp.cancel(sp.nsimplify(e2, rational=False, tolerance=1e-7))
                        if expr_complexity(e_rat) + 3 <= expr_complexity(e2):
                            e2 = e_rat
                except Exception:
                    pass
        return e2
    except Exception:
        return expr


def _run_pysr_v2(
    X_tr, y_tr,
    operators=("+", "-", "*", "/", "sqrt", "sq"),
    time_budget=18.0,
    max_complexity=25,
    weights=None,
    X_units=None,
    y_unit=None,
    dim_penalty=1000.0,
    seed=42,
):
    from pysr import PySRRegressor

    bin_ops = [o for o in operators if o in ("+", "-", "*", "/")]
    un_map = {"sqrt": "sqrt", "sq": "square", "exp": "exp", "log": "log", "sin": "sin", "cos": "cos"}
    un_ops = [un_map[o] for o in operators if o in un_map]
    if "square" not in un_ops and "*" in bin_ops and ("sqrt" in operators or X_tr.shape[1] >= 3):
        un_ops.append("square")

    n = X_tr.shape[0]
    use_batch = bool(n > 600)

    nested = {}
    if "sqrt" in un_ops:
        nested["sqrt"] = {"sqrt": 1}
    if "square" in un_ops:
        sq_nest = {"square": 1}
        if "sqrt" in un_ops:
            sq_nest["sqrt"] = 0
        nested["square"] = sq_nest
    if "exp" in un_ops:
        nested["exp"] = {"exp": 0, "log": 0}
    if "log" in un_ops:
        nested["log"] = {"log": 0, "exp": 0}
    if "sin" in un_ops:
        nested["sin"] = {"sin": 0, "cos": 0}
    if "cos" in un_ops:
        nested["cos"] = {"cos": 0, "sin": 0}

    kwargs = dict(
        niterations=2000,
        timeout_in_seconds=max(2.5, float(time_budget)),
        binary_operators=bin_ops,
        unary_operators=un_ops,
        maxsize=max_complexity,
        populations=12,
        population_size=33,
        ncycles_per_iteration=350,
        batching=use_batch,
        batch_size=min(256, n) if use_batch else 50,
        parallelism="serial",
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
    if weights is not None:
        fit_kwargs["weights"] = np.asarray(weights, dtype=float)
    if X_units is not None and y_unit is not None:
        fit_kwargs["X_units"] = X_units
        fit_kwargs["y_units"] = y_unit

    try:
        model.fit(X_tr, y_tr, **fit_kwargs)
    except Exception:
        kwargs.pop("dimensional_constraint_penalty", None)
        fit_kwargs.pop("X_units", None)
        fit_kwargs.pop("y_units", None)
        model = PySRRegressor(**kwargs)
        model.fit(X_tr, y_tr, **fit_kwargs)

    eqs = []
    if hasattr(model, "equations_") and model.equations_ is not None and len(model.equations_) > 0:
        for _, row in model.equations_.iterrows():
            ex = safe_sympify(str(row["equation"]), X_tr.shape[1])
            if ex is not None:
                eqs.append((int(row["complexity"]), float(row["loss"]), ex))
    return eqs


def _compute_relative_weights(y_s):
    """Relative-squared-error sample weights w_i = 1 / (|y_i| + tau)^2, clipped & normalized."""
    ab = np.abs(y_s)
    pos = ab[ab > 1e-300]
    med = float(np.median(pos)) if len(pos) > 0 else 1.0
    tau = max(0.05 * med, 1e-12)
    w = 1.0 / ((ab + tau) ** 2)
    w = w / (float(np.median(w)) + 1e-300)
    w = np.clip(w, 1e-8, 1e4)
    w = w / (float(np.mean(w)) + 1e-300)
    return w


# ---------------------------------------------------------------------
# 3. Unified EvoMINLP-DF v2 Runner
# ---------------------------------------------------------------------
def run_evo_minlp_v2(
    X_tr, y_tr,
    X_val, y_val,
    operators=("+", "-", "*", "/", "sqrt"),
    var_units=None,
    target_unit=None,
    total_time_budget=25.0,
    seed=42,
    enable_lie=True,
    enable_skew=True,
    enable_perturb=True,
    enable_minlp=True,
):
    """
    Unified Adaptive-Gate EvoMINLP-DF v2 (strictly leak-free on (X_tr, y_tr, X_val, y_val)).
    """
    t0 = time.perf_counter()
    n, d = X_tr.shape
    has_units = (var_units is not None and target_unit is not None
                 and bool(np.any(var_units) or np.any(target_unit)))
    pos_vars = [j for j in range(d) if np.all(X_tr[:, j] > 0)]
    y_val_var = float(np.var(y_val)) + 1e-300

    # Leak-free skew detection strictly from y_tr
    abs_y_tr = np.abs(y_tr)
    pos_y_tr = abs_y_tr[abs_y_tr > 1e-300]
    y_med_tr = float(np.median(pos_y_tr)) if len(pos_y_tr) > 0 else 1.0
    y_skew = float(np.max(abs_y_tr) / (y_med_tr + 1e-300)) if len(pos_y_tr) > 0 else 1.0
    is_skewed = bool(enable_skew and y_skew > 30.0)
    tau_val = max(0.05 * y_med_tr, 1e-300)
    abs_y_val = np.abs(y_val)

    # Pre-Stage: Power-of-10 Characteristic Scaling
    sx, sy, did_scale = compute_power10_scaling(X_tr, y_tr)
    Xs_tr = X_tr / sx
    ys_tr = y_tr / sy
    allow_prune = not did_scale

    # Candidate pool: key -> (expr, complexity, val_mse, sel_err, val_nrmse, val_rel_rmse, source_tag)
    pool = {}

    def register_candidate(expr, source_tag):
        if expr is None:
            return float("inf")
        expr = _clean_dust_and_cancel(expr, allow_coeff_prune=allow_prune)
        ex_c = canonicalize_expr(expr, positive_vars=pos_vars)
        if ex_c is None:
            ex_c = expr
        ex_c = _clean_dust_and_cancel(ex_c, allow_coeff_prune=allow_prune)
        yp_va = eval_sympy_safe(ex_c, d, X_val)
        if not np.all(np.isfinite(yp_va)):
            return float("inf")
        met = compute_regression_metrics(y_val, yp_va)
        if not np.isfinite(met["rmse"]):
            return float("inf")
        val_nrmse = float(met["nrmse"])
        val_rel = float(np.sqrt(np.mean(((yp_va - y_val) / (abs_y_val + tau_val)) ** 2)))
        if not math.isfinite(val_rel):
            val_rel = val_nrmse
        # Primary selection metric is ALWAYS standard val_nrmse (prevents additive-noise SNR blowup on small points!)
        sel_err = val_nrmse
        comp = expr_complexity(ex_c)
        val_mse = float(met["rmse"] ** 2)
        key = str(ex_c)
        if key not in pool or sel_err < pool[key][3]:
            pool[key] = (ex_c, comp, val_mse, sel_err, val_nrmse, val_rel, source_tag)
        return sel_err

    def best_in_pool():
        if not pool:
            return None, 999, float("inf"), float("inf"), float("inf"), float("inf"), "none"
        items = list(pool.values())
        min_err = min(it[3] for it in items)
        # NOISE-ADAPTIVE PARSIMONY:
        #   - Clean exact regime (<1e-6): tight multiplicative tolerance (never drops 1e-4 relativistic laws!)
        #   - Noisy regime (>=1e-4): noise-robust buffer prevents overfitting Gaussian noise!
        if min_err < 1e-7:
            tol = max(min_err * 3.0, 1e-11)
        elif min_err < 1e-4:
            tol = min_err * 1.12
        elif min_err < 5e-3:
            tol = max(min_err * 1.06, min_err + 1.2e-4)
        else:
            tol = min_err * 1.02
        near = [it for it in items if it[3] <= tol]
        near.sort(key=lambda it: (it[1], it[3], it[2]))
        return near[0]

    diag = {
        "method": "evo_minlp_df_v2",
        "y_skew": round(y_skew, 2),
        "is_skewed": is_skewed,
        "scaled": bool(did_scale),
        "monomial_hit": False,
        "lie_desc": None,
        "pi_used": False,
        "log_branch_used": False,
        "perturb_used": False,
        "minlp_called": False,
        "minlp_improved": False,
    }

    # Pre-stage scaling already computed above!
    # MINLP operator set (now includes sq, sin, cos, exp, log!)
    minlp_ops_all = tuple(o for o in operators if o in ("+", "-", "*", "/", "sqrt", "sq", "exp", "log", "sin", "cos"))
    if "sq" not in minlp_ops_all and "*" in minlp_ops_all and ("sqrt" in operators or d >= 3):
        minlp_ops_all = minlp_ops_all + ("sq",)

    # ------------------------------------------------------------------
    # Stage 0: Fast Exact Log-Linear Monomial Probe (< 2ms!)
    # ------------------------------------------------------------------
    mono_s = probe_exact_monomial(Xs_tr, ys_tr)
    if mono_s is not None:
        mono_orig = unscale_expr(mono_s, sx, sy, d)
        mono_orig = refit_constants_v2(mono_orig, d, X_tr, y_tr, relative_mode=False)
        err_m = register_candidate(mono_orig, "exact_monomial")
        if err_m < 1e-8:
            diag["monomial_hit"] = True

    # ------------------------------------------------------------------
    # Stage 1A: Unified Lie-Group Symmetry & Power-Factor Reduction
    # ------------------------------------------------------------------
    # Track Lie prefactor as optional leading-order perturbation base
    lie_pref_orig = None
    cur_err = best_in_pool()[3]
    if enable_lie and cur_err > 1e-8 and d >= 2 and n >= 40:
        lie = discover_lie_reduction(Xs_tr, ys_tr, var_units=var_units, seed=seed)
        if lie is not None:
            diag["lie_desc"] = lie["desc"]
            diag["lie_num_red"] = lie["num_red"]
            if lie["pref_sym"] != 1:
                lie_pref_orig = unscale_expr(lie["pref_sym"], sx, sy, d)
                register_candidate(refit_constants_v2(lie_pref_orig, d, X_tr, y_tr, relative_mode=False), "lie_pref_lead")
            Xr_tr, yr_tr, _ = lie["transform"](Xs_tr, ys_tr)
            if lie["num_red"] == 0:
                c_med = float(np.median(yr_tr))
                cand = unscale_expr(lie["lift"](sp.Float(c_med)), sx, sy, d)
                cand = refit_constants_v2(cand, d, X_tr, y_tr, relative_mode=False)
                register_candidate(cand, "lie_const")
            else:
                sx_r, sy_r, _ = compute_power10_scaling(Xr_tr, yr_tr)
                Xr_s = Xr_tr / sx_r
                yr_s = yr_tr / sy_r
                rem_u = lie["reduced_units"]
                rem_tu = (np.asarray(target_unit, dtype=float) - lie["pref_unit"]) if (target_unit is not None and lie["pref_unit"] is not None) else None

                # Quick check: is reduced 1D problem linear/sqrt/inverse/square? Try ultra-fast Coreset MINLP!
                if enable_minlp and lie["num_red"] <= 2 and (total_time_budget - (time.perf_counter() - t0)) > 4.0:
                    diag["minlp_called"] = True
                    c_idx = select_coreset_cegis(Xr_s, yr_s, None, m=8, seed=seed)
                    form_r = "Imp-FI-DF" if (rem_u is not None and rem_tu is not None) else "Imp-FI"
                    res_lr = solve_single_minlp(
                        Xr_s[c_idx], yr_s[c_idx],
                        max_depth=2,
                        operators=minlp_ops_all,
                        formulation=form_r,
                        var_units=rem_u,
                        target_unit=rem_tu,
                        time_limit=min(4.0, total_time_budget * 0.16),
                        fast_primal=True,
                        seed=seed,
                    )
                    for _, ex_r in res_lr["candidates"][:4]:
                        ex_full = unscale_expr(lie["lift"](unscale_expr(ex_r, sx_r, sy_r, lie["num_red"])), sx, sy, d)
                        ex_full = refit_constants_v2(ex_full, d, X_tr, y_tr, relative_mode=False)
                        register_candidate(ex_full, "lie_minlp")

                # If units exist and Lie only did power-factoring (no trans/rot), let Buckingham-Pi run first!
                has_geom_sym = ("rot" in lie["desc"]) or ("trans" in lie["desc"])
                skip_lie_pysr_for_pi = (var_units is not None and target_unit is not None and not has_geom_sym)

                # If reduced target is heavily skewed (>1e3) and mostly single-sign, run fast Log-Space Dual in Lie space!
                cur_err = best_in_pool()[3]
                rem = total_time_budget - (time.perf_counter() - t0)
                yr_abs = np.abs(yr_s)
                yr_pos = yr_abs[yr_abs > 1e-300]
                yr_med = float(np.median(yr_pos)) if len(yr_pos) > 0 else 1.0
                yr_skew = float(np.max(yr_abs) / (yr_med + 1e-300)) if len(yr_pos) > 0 else 1.0

                if enable_skew and not skip_lie_pysr_for_pi and yr_skew > 1e3 and cur_err > 1e-6 and rem > 4.0:
                    pf, nf = float(np.mean(yr_s > 0)), float(np.mean(yr_s < 0))
                    # Works for BOTH single-signed heavy tails (pf>0.9) AND one-sided exponential tails (e.g. exp(u)-1 where u crosses 0!)
                    pos_max_skew = float(np.max(yr_s) / (yr_med + 1e-300))
                    neg_max_skew = float(np.max(-yr_s) / (yr_med + 1e-300))
                    if pf > 0.90 or nf > 0.90 or pos_max_skew > 1e4 or neg_max_skew > 1e4:
                        diag["log_branch_used"] = True
                        sgn_r = 1.0 if pos_max_skew >= neg_max_skew else -1.0
                        if max(pos_max_skew, neg_max_skew) > 1e5:
                            # Deep upper tail where exp(u) >> const shift (so log|y| == u to high precision!)
                            thr_hi = max(20.0 * yr_med, float(np.percentile(sgn_r * yr_s, 75)))
                            m_tail = (sgn_r * yr_s) > max(thr_hi, 1e-12)
                        else:
                            m_tail = (sgn_r * yr_s) > 1e-300
                        if np.sum(m_tail) >= max(20, int(0.15 * len(yr_s))):
                            ly_r = np.log(np.abs(yr_s[m_tail]))
                            # Unscaled physical target y_tr / P_orig removes artificial ln(sy) shift from exp(u) - 1!
                            _, yr_orig_all, _ = lie["transform"](X_tr, y_tr)
                            ly_unsc = np.log(np.abs(yr_orig_all[m_tail])) if (yr_orig_all is not None and np.all(np.isfinite(yr_orig_all[m_tail])) and np.all(np.abs(yr_orig_all[m_tail]) > 1e-300)) else None
                            log_cands_r = []
                            # 1ms exact monomial check on unscaled log|y/P_orig| (zero shift!) AND scaled log|yr_s|
                            if ly_unsc is not None:
                                g_mono_u = probe_exact_monomial(Xr_s[m_tail], ly_unsc, tol=3e-2)
                                if g_mono_u is not None:
                                    log_cands_r.append((g_mono_u, "unscaled"))
                            g_mono_s = probe_exact_monomial(Xr_s[m_tail], ly_r, tol=3e-2)
                            if g_mono_s is not None:
                                log_cands_r.append((g_mono_s, "scaled"))
                            if not log_cands_r and (total_time_budget - (time.perf_counter() - t0)) > 4.0:
                                eqs_lr = _run_pysr_v2(
                                    Xr_s[m_tail], ly_r, operators=operators,
                                    time_budget=min(rem * 0.25, 4.0), max_complexity=18, seed=seed + 17,
                                )
                                log_cands_r.extend([(g_r, "scaled") for _, _, g_r in eqs_lr[:6]])
                            for g_r, lmode in log_cands_r:
                                if lmode == "unscaled":
                                    # g_r is in Xr_s coords directly modeling u where y = P_orig * (exp(u) or exp(u)-1)
                                    g_xr = unscale_expr(g_r, sx_r, 1.0, lie["num_red"])
                                    # Map Xr (in Xs_tr coords) to original X_tr coords via unscale_expr(..., sx, 1.0, d)
                                    g_orig = unscale_expr(lie["lift"](g_xr) / lie["pref_sym"], sx, 1.0, d)
                                    for lift_orig in (lie["pref_sym"] * sp.Float(sgn_r) * sp.exp(g_orig),
                                                      lie["pref_sym"] * sp.Float(sgn_r) * (sp.exp(g_orig) - 1)):
                                        ex_full = refit_constants_v2(lift_orig, d, X_tr, y_tr, relative_mode=True)
                                        register_candidate(ex_full, "lie_log_dual")
                                else:
                                    for lift_core in (sp.Float(sgn_r) * sp.exp(g_r), sp.Float(sgn_r) * (sp.exp(g_r) - 1)):
                                        ex_full = unscale_expr(lie["lift"](unscale_expr(lift_core, sx_r, sy_r, lie["num_red"])), sx, sy, d)
                                        ex_full = refit_constants_v2(ex_full, d, X_tr, y_tr, relative_mode=True)
                                        register_candidate(ex_full, "lie_log_dual")

                # If not yet exact, run compact PySR in the reduced Lie space!
                # Use unweighted PySR first (noise-safe!), and ONLY weight if heavily skewed (>100) AND unweighted stalls!
                cur_err = best_in_pool()[3]
                rem = total_time_budget - (time.perf_counter() - t0)
                if not skip_lie_pysr_for_pi and cur_err > 1e-8 and rem > 3.5:
                    lie_budget = min(rem * 0.36, 7.0)
                    # Only apply relative weights directly if extreme skew (>200) where unweighted MSE is guaranteed blind
                    w_r = _compute_relative_weights(yr_s) if (enable_skew and yr_skew > 200.0) else None
                    eqs_r = _run_pysr_v2(
                        Xr_s, yr_s, operators=operators, time_budget=lie_budget,
                        weights=w_r, seed=seed,
                    )
                    for _, _, ex_r in eqs_r:
                        ex_full = unscale_expr(lie["lift"](unscale_expr(ex_r, sx_r, sy_r, lie["num_red"])), sx, sy, d)
                        register_candidate(ex_full, "lie_pysr")
                    # VarPro rescue top-3 Lie candidates (always unweighted MSE first for noise-robustness!)
                    top_l = sorted(pool.values(), key=lambda it: it[3])[:3]
                    for it_c in top_l:
                        ex_rf = refit_constants_v2(it_c[0], d, X_tr, y_tr, relative_mode=False)
                        register_candidate(ex_rf, "lie_pysr_vp")
                        if is_skewed and best_in_pool()[3] > 1e-3:
                            ex_rf2 = refit_constants_v2(it_c[0], d, X_tr, y_tr, relative_mode=True)
                            register_candidate(ex_rf2, "lie_pysr_vp")

    # ------------------------------------------------------------------
    # Stage 1B: Upgraded sq-Enabled Buckingham-Pi Branch (when units available)
    # ------------------------------------------------------------------
    cur_err = best_in_pool()[3]
    rem = total_time_budget - (time.perf_counter() - t0)
    if var_units is not None and target_unit is not None and cur_err > 1e-8 and rem > 3.5:
        pi_info = compute_buckingham_pi(X_tr, y_tr, var_units, target_unit)
        if pi_info is not None:
            diag["pi_used"] = True
            diag["num_pi"] = pi_info["num_pi"]
            X_pi_tr, y_pi_tr, _ = pi_info["transform"](X_tr, y_tr)
            if pi_info["num_pi"] == 0:
                c_opt = float(np.median(y_pi_tr))
                cand = refit_constants_v2(pi_info["lift"](sp.Float(c_opt)), d, X_tr, y_tr, relative_mode=False)
                register_candidate(cand, "buckingham_const")
            else:
                sx_p, sy_p, _ = compute_power10_scaling(X_pi_tr, y_pi_tr)
                X_pi_s = X_pi_tr / sx_p
                y_pi_s = y_pi_tr / sy_p

                # Fast sq-enabled Coreset MINLP in compact Pi-space (depth 3 for univariate num_pi==1!)
                if enable_minlp and pi_info["num_pi"] <= 3:
                    diag["minlp_called"] = True
                    c_idx = select_coreset_cegis(X_pi_s, y_pi_s, None, m=10, seed=seed)
                    res_pi = solve_single_minlp(
                        X_pi_s[c_idx], y_pi_s[c_idx],
                        max_depth=3 if pi_info["num_pi"] == 1 else 2,
                        operators=minlp_ops_all,
                        formulation="Imp-FI",
                        time_limit=min(5.5, rem * 0.25),
                        fast_primal=True,
                        seed=seed,
                    )
                    for _, ex_pi in res_pi["candidates"][:5]:
                        ex_full = pi_info["lift"](unscale_expr(ex_pi, sx_p, sy_p, pi_info["num_pi"]))
                        ex_full = refit_constants_v2(ex_full, d, X_tr, y_tr, relative_mode=False)
                        register_candidate(ex_full, "pi_minlp_v2")

                cur_err = best_in_pool()[3]
                rem = total_time_budget - (time.perf_counter() - t0)
                if cur_err > 1e-8 and rem > 3.0:
                    yp_skew = float(np.max(np.abs(y_pi_s)) / (np.median(np.abs(y_pi_s[np.abs(y_pi_s) > 1e-300])) + 1e-300)) if np.any(np.abs(y_pi_s) > 1e-300) else 1.0
                    w_p = _compute_relative_weights(y_pi_s) if (enable_skew and yp_skew > 200.0) else None
                    pi_budget = min(rem * 0.48, 8.5)
                    eqs_pi = _run_pysr_v2(
                        X_pi_s, y_pi_s, operators=operators, time_budget=pi_budget,
                        weights=w_p, seed=seed,
                    )
                    for _, _, ex_pi in eqs_pi:
                        ex_full = pi_info["lift"](unscale_expr(ex_pi, sx_p, sy_p, pi_info["num_pi"]))
                        register_candidate(ex_full, "pi_pysr_v2")
                    top_pi = sorted(pool.values(), key=lambda it: it[3])[:3]
                    for it_c in top_pi:
                        ex_rf = refit_constants_v2(it_c[0], d, X_tr, y_tr, relative_mode=False)
                        register_candidate(ex_rf, "pi_pysr_vp_v2")

    # ------------------------------------------------------------------
    # Stage 2A: Log-Space Dual Branch (for extreme exponential/skew targets, e.g. skew > 1e3!)
    # ------------------------------------------------------------------
    cur_err = best_in_pool()[3]
    rem = total_time_budget - (time.perf_counter() - t0)
    if enable_skew and y_skew > 1e3 and cur_err > 1e-5 and rem > 6.0:
        pos_frac = float(np.mean(ys_tr > 0))
        neg_frac = float(np.mean(ys_tr < 0))
        if pos_frac > 0.90 or neg_frac > 0.90:
            diag["log_branch_used"] = True
            sgn = 1.0 if pos_frac >= neg_frac else -1.0
            mask_s = (ys_tr > 1e-300) if sgn > 0 else (ys_tr < -1e-300)
            if np.sum(mask_s) >= max(20, int(0.7 * n)):
                ly_tr = np.log(np.abs(ys_tr[mask_s]))
                eqs_log = _run_pysr_v2(
                    Xs_tr[mask_s], ly_tr, operators=operators,
                    time_budget=min(rem * 0.30, 5.0), seed=seed + 11,
                )
                for _, _, g_s in eqs_log[:8]:
                    # Candidate 1: sgn * exp(g)
                    c1 = unscale_expr(sp.Float(sgn) * sp.exp(g_s), sx, sy, d)
                    c1 = refit_constants_v2(c1, d, X_tr, y_tr, relative_mode=True)
                    register_candidate(c1, "log_dual_exp")
                    # Candidate 2: if g = a + b (e.g. log(x0) + c*x1*x2/x3), try shifted exp(a)*(exp(b) - 1)
                    if g_s.is_Add and len(g_s.args) == 2:
                        a, b = g_s.args
                        for (t_pre, t_exp) in ((a, b), (b, a)):
                            if t_pre.has(sp.log):
                                c2 = unscale_expr(sp.Float(sgn) * sp.exp(t_pre) * (sp.exp(t_exp) - 1), sx, sy, d)
                                c2 = refit_constants_v2(c2, d, X_tr, y_tr, relative_mode=True)
                                register_candidate(c2, "log_dual_shifted")

    # ------------------------------------------------------------------
    # Stage 2B: Direct Global PySR Exploration (Unweighted first — noise-safe!;
    #           Relative-Weighted backup ONLY if unweighted stalls on extreme skew > 200!)
    # ------------------------------------------------------------------
    cur_err = best_in_pool()[3]
    rem = total_time_budget - (time.perf_counter() - t0)
    if cur_err > 1e-7 and rem > 3.0:
        reserve_s3 = has_units or (enable_perturb and d <= 3 and 1e-7 < cur_err < 5e-2)
        pysr_budget = rem * (0.68 if (enable_minlp and reserve_s3) else 0.92)
        pysr_budget = max(3.0, pysr_budget)
        xu = [dim_vec_to_pysr_unit(u) for u in var_units] if var_units is not None else None
        yu = dim_vec_to_pysr_unit(target_unit) if target_unit is not None else None

        # Always run unweighted PySR first (zero additive-noise SNR distortion!)
        unw_budget = pysr_budget * (0.60 if (enable_skew and y_skew > 200.0) else 1.0)
        eqs_dir = _run_pysr_v2(
            Xs_tr, ys_tr, operators=operators, time_budget=max(3.0, unw_budget),
            weights=None, X_units=xu, y_unit=yu, seed=seed,
        )
        for _, _, ex_s in eqs_dir:
            register_candidate(unscale_expr(ex_s, sx, sy, d), "pysr_v2")

        # Multi-start VarPro rescue (unweighted first!)
        top_cands = sorted(pool.values(), key=lambda it: it[3])[:5]
        for it_c in top_cands:
            register_candidate(refit_constants_v2(it_c[0], d, X_tr, y_tr, relative_mode=False), "varpro_v2")

        # Relative-weighted fallback ONLY if extreme skew (>200) AND unweighted failed (err > 0.02)!
        if enable_skew and y_skew > 200.0 and best_in_pool()[3] > 2e-2:
            rem_w = total_time_budget - (time.perf_counter() - t0)
            if rem_w > 3.5:
                w_dir = _compute_relative_weights(ys_tr)
                eqs_w = _run_pysr_v2(
                    Xs_tr, ys_tr, operators=operators, time_budget=min(rem_w * 0.7, 6.5),
                    weights=w_dir, X_units=xu, y_unit=yu, seed=seed + 31,
                )
                for _, _, ex_s in eqs_w:
                    ex_o = unscale_expr(ex_s, sx, sy, d)
                    register_candidate(ex_o, "pysr_skew_w")
                top_w = sorted(pool.values(), key=lambda it: it[3])[:3]
                for it_c in top_w:
                    register_candidate(refit_constants_v2(it_c[0], d, X_tr, y_tr, relative_mode=False), "varpro_v2")
                    register_candidate(refit_constants_v2(it_c[0], d, X_tr, y_tr, relative_mode=True), "varpro_skew_w")

    # ------------------------------------------------------------------
    # Stage 3A: Perturbative Residual Amplification & Padé/Radical Resummation
    #   Always runs fast (<0.1s) monomial perturbation check when incumbent captures
    #   leading-order physics (1e-10 < err < 5e-2), amplifying O(1e-4) corrections to O(1)!
    # ------------------------------------------------------------------
    best_now = best_in_pool()
    cur_err = best_now[3]
    if enable_perturb and best_now[0] is not None and (1e-12 < cur_err < 5e-2):
        # Test: (1) current best, (2) unit-normalized leading base (strips tiny 1.0001 bias!), (3) simplest lead in pool
        base_cands = [best_now[0]]
        c0_lead, rest_lead = best_now[0].as_coeff_Mul()
        try:
            c0_f = float(c0_lead)
            if rest_lead != 1 and 0.90 < abs(c0_f) < 1.10 and abs(abs(c0_f) - 1.0) > 1e-7:
                base_cands.append(sp.Float(1.0 if c0_f > 0 else -1.0) * rest_lead)
        except Exception:
            pass
        simple_leads = [it for it in pool.values() if it[3] < 5e-2 and it[1] <= max(4, best_now[1] - 2)]
        if simple_leads:
            simple_leads.sort(key=lambda it: (it[1], it[3]))
            for sl in simple_leads[:2]:
                if str(sl[0]) not in {str(b) for b in base_cands}:
                    base_cands.append(sl[0])
                c_sl, r_sl = sl[0].as_coeff_Mul()
                try:
                    c_slf = float(c_sl)
                    if r_sl != 1 and 0.90 < abs(c_slf) < 1.10 and abs(abs(c_slf) - 1.0) > 1e-7:
                        u_sl = sp.Float(1.0 if c_slf > 0 else -1.0) * r_sl
                        if str(u_sl) not in {str(b) for b in base_cands}:
                            base_cands.append(u_sl)
                except Exception:
                    pass

        for b_idx, inc_e in enumerate(base_cands):
            if best_in_pool()[3] < 1e-10:
                break
            yp_tr_inc = eval_sympy_safe(inc_e, d, X_tr)
            if not np.all(np.isfinite(yp_tr_inc)):
                continue
            diag["perturb_used"] = True
            # 1) Amplified multiplicative deviation: u(x) = y / y_hat - 1
            valid_m = np.abs(yp_tr_inc) > 1e-4 * (y_med_tr + 1e-300)
            if np.mean(valid_m) > 0.90:
                rm_raw = (y_tr[valid_m] / yp_tr_inc[valid_m]) - 1.0
                rm_std = float(np.std(rm_raw))
                if 1e-12 < rm_std < 0.35 and math.isfinite(rm_std):
                    s_rm = 10.0 ** int(round(math.log10(rm_std)))
                    rm_amp = rm_raw / s_rm
                    pert_exprs = []
                    # Fast 1ms monomial perturbation check (ZERO Julia overhead!)
                    mono_p = probe_exact_monomial(Xs_tr[valid_m], rm_amp, tol=3e-2)
                    if mono_p is not None:
                        pert_exprs.append(mono_p)
                    # Optional micro-PySR on amplified perturbation if budget remains and monomial didn't already nail it
                    rem_p = total_time_budget - (time.perf_counter() - t0)
                    if b_idx == 0 and rem_p > 3.5 and mono_p is None:
                        w_rm = _compute_relative_weights(rm_amp) if (np.max(np.abs(rm_amp)) / (np.median(np.abs(rm_amp)) + 1e-12) > 30.0) else None
                        eqs_p = _run_pysr_v2(
                            Xs_tr[valid_m], rm_amp, operators=operators,
                            time_budget=min(rem_p * 0.45, 4.0), max_complexity=15, weights=w_rm, seed=seed + 23,
                        )
                        pert_exprs.extend([ex_p for _, _, ex_p in eqs_p[:5]])

                    def _try_register_perturb(cand_e, tag_p, base_err_ref):
                        cand_e = refit_constants_v2(cand_e, d, X_tr, y_tr, relative_mode=False)
                        if cand_e is None:
                            return
                        yp_chk = eval_sympy_safe(cand_e, d, X_val)
                        if np.all(np.isfinite(yp_chk)):
                            err_chk = float(compute_regression_metrics(y_val, yp_chk)["nrmse"])
                            # Strict 5x validation-error reduction gate: prevents overfitting Gaussian noise!
                            if err_chk < 0.20 * base_err_ref:
                                register_candidate(cand_e, tag_p)

                    base_err_now = float(best_in_pool()[3])
                    for h_s in pert_exprs:
                        h_orig = unscale_expr(sp.Float(s_rm) * h_s, sx, 1.0, d)
                        _try_register_perturb(inc_e * (1 + h_orig), "perturb_lin", base_err_now)
                        _try_register_perturb(inc_e / (1 - h_orig), "perturb_pade", base_err_now)
                        if "sqrt" in operators:
                            _try_register_perturb(inc_e / sp.sqrt(1 - 2 * h_orig), "perturb_rad", base_err_now)

            # 2) Amplified additive deviation: (y - y_hat) / s_ra (1ms monomial check, strict 5x gate!)
            if best_in_pool()[3] > 1e-8:
                ra_raw = (y_tr - yp_tr_inc) / sy
                ra_std = float(np.std(ra_raw))
                if 1e-12 < ra_std < 0.35 and math.isfinite(ra_std):
                    s_ra = 10.0 ** int(round(math.log10(ra_std)))
                    ra_amp = ra_raw / s_ra
                    mono_a = probe_exact_monomial(Xs_tr, ra_amp, tol=3e-2)
                    if mono_a is not None:
                        delta_a = unscale_expr(sp.Float(s_ra) * mono_a, sx, sy, d)
                        c_add = refit_constants_v2(inc_e + delta_a, d, X_tr, y_tr, relative_mode=False)
                        yp_chk = eval_sympy_safe(c_add, d, X_val)
                        if np.all(np.isfinite(yp_chk)) and float(compute_regression_metrics(y_val, yp_chk)["nrmse"]) < 0.20 * float(best_in_pool()[3]):
                            register_candidate(c_add, "perturb_add_mono")

    # ------------------------------------------------------------------
    # Stage 3B: Adaptive-Gate Coreset-CEGIS MINLP (`Imp-FI-DF-T`)
    #   Triggered ONLY when (has_units) OR (d <= 3 and 1e-7 < err < 0.25)!
    # ------------------------------------------------------------------
    best_before_m = best_in_pool()
    cur_err = best_before_m[3]
    rem = total_time_budget - (time.perf_counter() - t0)
    gate_minlp = enable_minlp and (
        (has_units and cur_err > 1e-7)
        or (d <= 3 and 1e-7 < cur_err < 0.25)
    )
    if gate_minlp and rem > 3.0:
        diag["minlp_called"] = True
        inc_e = best_before_m[0]
        yp_tr_inc = eval_sympy_safe(inc_e, d, X_tr) if inc_e is not None else None
        c_idx = select_coreset_cegis(Xs_tr, ys_tr, (yp_tr_inc / sy) if yp_tr_inc is not None else None, m=8, seed=seed)
        Xm, ym = Xs_tr[c_idx], ys_tr[c_idx]
        df_form = "Imp-FI-DF" if (var_units is not None and target_unit is not None) else "Imp-FI"

        inc_scaled = None
        if inc_e is not None:
            x_syms = [sp.Symbol(f"x{j}", real=True) for j in range(d)]
            inc_scaled = inc_e.xreplace({x_syms[j]: sp.Float(float(sx[j])) * x_syms[j] for j in range(d)}) / sp.Float(float(sy))
        warm_y, warm_c = (sympy_to_tree_dict(inc_scaled, max_depth=3, operators=minlp_ops_all) if inc_scaled is not None else (None, None))

        t_m = min(rem * 0.55, 6.0)
        if warm_y is not None and len(warm_y) <= 15:
            res_m = solve_single_minlp(
                Xm, ym, max_depth=3, operators=minlp_ops_all, formulation=df_form,
                var_units=var_units, target_unit=target_unit,
                time_limit=t_m, warm_y=warm_y, warm_c=warm_c,
                lb_min_dist=0, lb_max_dist=3, fixed_nodes=[1] if 1 in warm_y else None,
                fast_primal=True, seed=seed,
            )
        else:
            res_m = solve_single_minlp(
                Xm, ym, max_depth=2, operators=minlp_ops_all, formulation=df_form,
                var_units=var_units, target_unit=target_unit,
                time_limit=t_m, fast_primal=True, seed=seed,
            )
        for _, ex_m in res_m["candidates"][:4]:
            ex_u = refit_constants_v2(unscale_expr(ex_m, sx, sy, d), d, X_tr, y_tr, relative_mode=False)
            register_candidate(ex_u, "minlp_df_v2")

        best_after_m = best_in_pool()
        if best_after_m[3] < best_before_m[3] * 0.995:
            diag["minlp_improved"] = True

    best_expr, best_comp, best_vmse, best_sel, best_vnrmse, best_vrel, best_src = best_in_pool()
    if best_expr is None:
        best_expr = sp.Float(float(np.mean(y_tr)))
        best_comp = 1
        best_src = "const_fallback"
        best_vmse = float(np.mean((y_val - float(np.mean(y_tr))) ** 2))
        best_vnrmse = math.sqrt(best_vmse) / (float(np.std(y_val)) + 1e-300)

    diag["best_source"] = best_src
    diag["pool_size"] = len(pool)

    return {
        "best_expr": best_expr,
        "best_expr_str": str(best_expr),
        "best_complexity": int(best_comp),
        "val_nrmse": float(best_vnrmse),
        "elapsed": float(time.perf_counter() - t0),
        "diag": diag,
    }
