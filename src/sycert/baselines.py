"""Same-machine, same-budget external Symbolic Regression baseline wrappers.

Provides uniform (X_tr, y_tr, X_val, y_val, time_limit, seed) -> dict interfaces for:
  - PyOperon (Burlacu et al., GECCO 2020 — C++ GP + Levenberg-Marquardt), both raw and
    PyOperon-Scaled (power-of-10 multiplicative rescaling to keep internal float32 in range)
  - gplearn (Stephens 2016; Matsubara et al. SRSD baseline) with anytime warm-start loop
  - OMP-Elem (simple greedy OMP over frozen G_elem without scaling/peeling/pullbacks/IRL1)

All external wrappers return BOTH exported SymPy expressions (precision=12 for PyOperon)
AND native predictor callables ('predict_fn') so numerical metrics reflect exact native
semantics (including gplearn protected div/log) while logging native-vs-SymPy agreement.
"""

from __future__ import annotations

import math
import re
import time
import warnings

import numpy as np
import sympy as sp

from sycert.qip_sr import (
    _HardTimeout,
    _hard_time_limit,
    build_elementary_algebraic_dict,
    build_elementary_transcendental_dict,
    calc_nrmse,
    safe_sym_eval,
    sparse_linear_recover,
)

warnings.filterwarnings("ignore")


def _parse_operon_expr(expr_str: str, n_vars: int) -> sp.Expr | None:
    if not expr_str:
        return None
    s = str(expr_str).strip().replace("^", "**")
    for j in range(n_vars, 0, -1):
        s = re.sub(rf"\bX{j}\b", f"x{j - 1}", s)
    local_d = {f"x{j}": sp.Symbol(f"x{j}") for j in range(n_vars)}
    local_d.update({
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "exp": sp.exp,
        "log": sp.log,
        "logabs": lambda a: sp.log(sp.Abs(a)),
        "sqrt": sp.sqrt,
        "sqrtabs": lambda a: sp.sqrt(sp.Abs(a)),
        "square": lambda a: a**2,
        "abs": sp.Abs,
        "tanh": sp.tanh,
        "pow": sp.Pow,
        "aq": lambda a, b: a / sp.sqrt(1 + b**2),
    })
    try:
        return sp.sympify(s, locals=local_d)
    except Exception:
        return None


def _fit_pyoperon_core(
    X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
    *, time_limit: float = 8.0, seed: int = 42,
) -> tuple[sp.Expr, float, bool, str, object | None]:
    from pyoperon.sklearn import SymbolicRegressor

    n_vars = X_tr.shape[1]
    best_expr = sp.Float(float(np.mean(y_tr)))
    val_nr = math.inf
    timed_out = False
    status = "ok"
    best_native = None

    try:
        inner_sec = max(1, int(math.floor(time_limit - 1.0)))
        reg = SymbolicRegressor(
            allowed_symbols="add,sub,mul,div,constant,variable,sin,cos,exp,logabs,sqrtabs,square,pow",
            population_size=300,
            generations=200,
            optimizer_iterations=10,
            max_length=25,
            max_depth=8,
            n_threads=1,
            max_time=inner_sec,
            random_state=int(seed),
            objectives=["rmse", "length"],
        )
        with _hard_time_limit(max(0.1, time_limit - 0.08)):
            reg.fit(np.asarray(X_tr, dtype=np.float64), np.asarray(y_tr, dtype=np.float64))
            cand_strs = []
            if hasattr(reg, "pareto_front_") and reg.pareto_front_:
                for item in reg.pareto_front_:
                    if isinstance(item, dict):
                        if "tree" in item:
                            try:
                                cand_strs.append(reg.get_model_string(item["tree"], precision=12))
                                continue
                            except Exception:
                                pass
                        if "model" in item:
                            cand_strs.append(str(item["model"]))
            model_str = None
            try:
                model_str = reg.get_model_string(reg.model_, precision=12)
                cand_strs.append(model_str)
            except Exception:
                pass
            model_expr = _parse_operon_expr(model_str, n_vars) if model_str is not None else None
            parsed_any = False
            for cs in cand_strs:
                e = _parse_operon_expr(cs, n_vars)
                if e is None:
                    continue
                parsed_any = True
                pv = safe_sym_eval(e, X_val, n_vars)
                if pv is not None:
                    rv = calc_nrmse(y_val, pv)
                    if rv < val_nr:
                        val_nr, best_expr = rv, e
            if not parsed_any:
                status = "parse_error"
            # Strict single-tree consistency: only attach native reg.predict if reg.model_
            # BOTH parses into SymPy AND ties/beats the Pareto selection on validation;
            # when selected, sync best_expr = model_expr so numerical and symbolic metrics
            # ALWAYS evaluate the exact same tree!
            if model_expr is not None:
                try:
                    pn = np.asarray(reg.predict(np.asarray(X_val, dtype=np.float64)), dtype=float)
                    if np.all(np.isfinite(pn)):
                        rn = calc_nrmse(y_val, pn)
                        if rn <= val_nr + 1e-12:
                            best_native = reg
                            best_expr = model_expr
                            val_nr = rn
                except Exception:
                    pass
    except _HardTimeout:
        timed_out = True
        status = "timeout"
    except Exception:
        status = "fit_error"

    return best_expr, val_nr, timed_out, status, best_native


def run_pyoperon(
    X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
    *, time_limit: float = 8.0, seed: int = 42,
) -> dict:
    """Official C++ PyOperon SymbolicRegressor (raw input scale) under identical hard wall-clock budget."""
    t0 = time.monotonic()
    best_expr, val_nr, timed_out, status, reg = _fit_pyoperon_core(X_tr, y_tr, X_val, y_val, time_limit=time_limit, seed=seed)
    pred_fn = (lambda X: np.asarray(reg.predict(np.asarray(X, dtype=np.float64)), dtype=float)) if reg is not None else None
    return dict(
        best_expr=best_expr, source="pyoperon", val_nrmse=float(val_nr),
        timed_out=timed_out, status=status, predict_fn=pred_fn, elapsed=time.monotonic() - t0,
    )


def _pow10_scale(v: np.ndarray) -> float:
    a = np.abs(v[np.isfinite(v)])
    a = a[a > 0.0]
    if len(a) == 0:
        return 1.0
    med = float(np.median(a))
    if not math.isfinite(med) or med <= 0.0:
        return 1.0
    return float(10.0 ** int(round(math.log10(med))))


def run_pyoperon_scaled(
    X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
    *, time_limit: float = 8.0, seed: int = 42,
) -> dict:
    """Power-of-10 multiplicatively scaled PyOperon (keeps internal float32 within dynamic range)."""
    t0 = time.monotonic()
    n_vars = X_tr.shape[1]
    sx = np.asarray([_pow10_scale(X_tr[:, j]) for j in range(n_vars)], dtype=float)
    sy = _pow10_scale(y_tr)

    X_tr_s = X_tr / sx[None, :]
    y_tr_s = y_tr / sy
    X_val_s = X_val / sx[None, :]
    y_val_s = y_val / sy

    e_s, _, timed_out, status, reg = _fit_pyoperon_core(X_tr_s, y_tr_s, X_val_s, y_val_s, time_limit=time_limit, seed=seed)
    subs_map = {sp.Symbol(f"x{j}"): sp.Symbol(f"x{j}") / sp.Float(sx[j]) for j in range(n_vars)}
    best_expr = sp.Float(sy) * e_s.subs(subs_map)
    pv = safe_sym_eval(best_expr, X_val, n_vars)
    val_nr = calc_nrmse(y_val, pv) if pv is not None else math.inf
    pred_fn = (lambda X: sy * np.asarray(reg.predict(np.asarray(X / sx[None, :], dtype=np.float64)), dtype=float)) if reg is not None else None
    return dict(
        best_expr=best_expr, source="pyoperon_scaled", val_nrmse=float(val_nr),
        timed_out=timed_out, status=status, predict_fn=pred_fn, elapsed=time.monotonic() - t0,
    )


def _gplearn_program_to_sympy(prog, n_vars: int) -> sp.Expr | None:
    s = str(prog)
    local_d = {f"X{j}": sp.Symbol(f"x{j}") for j in range(n_vars)}
    local_d.update({
        "add": lambda a, b: a + b,
        "sub": lambda a, b: a - b,
        "mul": lambda a, b: a * b,
        "div": lambda a, b: a / b,
        "sqrt": lambda a: sp.sqrt(sp.Abs(a)),
        "log": lambda a: sp.log(sp.Abs(a)),
        "sin": sp.sin,
        "cos": sp.cos,
        "neg": lambda a: -a,
        "inv": lambda a: 1 / a,
    })
    try:
        return sp.sympify(s, locals=local_d)
    except Exception:
        return None


def run_gplearn(
    X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
    *, time_limit: float = 8.0, seed: int = 42,
) -> dict:
    """Official gplearn SymbolicRegressor returning exact native predictor + SymPy export under hard budget."""
    from gplearn.genetic import SymbolicRegressor

    t0 = time.monotonic()
    n_vars = X_tr.shape[1]
    best_expr = sp.Float(float(np.mean(y_tr)))
    val_nr = math.inf
    timed_out = False
    status = "ok"
    best_prog = None

    X_tr_f = np.asarray(X_tr, dtype=np.float64)
    y_tr_f = np.asarray(y_tr, dtype=np.float64)
    X_val_f = np.asarray(X_val, dtype=np.float64)

    try:
        est = SymbolicRegressor(
            population_size=300,
            generations=1,
            warm_start=True,
            stopping_criteria=1e-6,
            p_crossover=0.7,
            p_subtree_mutation=0.1,
            p_hoist_mutation=0.05,
            p_point_mutation=0.1,
            function_set=("add", "sub", "mul", "div", "sqrt", "log", "sin", "cos"),
            parsimony_coefficient=0.005,
            random_state=int(seed),
            n_jobs=1,
        )
        with _hard_time_limit(max(0.1, time_limit - 0.08)):
            for gen in range(1, 26):
                if time.monotonic() - t0 > time_limit - 0.45:
                    break
                est.set_params(generations=gen)
                est.fit(X_tr_f, y_tr_f)
                # Evaluate exact native gplearn semantics (protected div/log) on validation set!
                pv_nat = np.asarray(est.predict(X_val_f), dtype=float)
                if np.all(np.isfinite(pv_nat)):
                    rv = calc_nrmse(y_val, pv_nat)
                    if rv < val_nr:
                        val_nr = rv
                        best_prog = est._program
                        e = _gplearn_program_to_sympy(est._program, n_vars)
                        if e is not None:
                            best_expr = e
                if val_nr < 1e-6:
                    break
    except _HardTimeout:
        timed_out = True
        status = "timeout"
    except Exception:
        status = "fit_error"

    pred_fn = (lambda X: np.asarray(best_prog.execute(np.asarray(X, dtype=np.float64)), dtype=float)) if best_prog is not None else None
    return dict(
        best_expr=best_expr, source="gplearn", val_nrmse=float(val_nr),
        timed_out=timed_out, status=status, predict_fn=pred_fn, elapsed=time.monotonic() - t0,
    )


def run_omp_elem(
    X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
    *, time_limit: float = 8.0, seed: int = 42,
) -> dict:
    """Simple unscaled greedy OMP baseline over frozen G_elem (no scale/peel/pullback/IRL1)."""
    t0 = time.monotonic()
    n_vars = X_tr.shape[1]
    syms = [sp.Symbol(f"x{j}") for j in range(n_vars)]
    best_expr = sp.Float(float(np.mean(y_tr)))
    val_nr = math.inf
    timed_out = False
    status = "ok"

    try:
        with _hard_time_limit(max(0.1, time_limit - 0.08)):
            Phi_a, exprs_a, _ = build_elementary_algebraic_dict(X_tr, syms)
            cands = list(sparse_linear_recover(Phi_a, exprs_a, y_tr, max_terms=6, sparse_solver="omp"))
            if n_vars <= 4:
                Phi_t, exprs_t = build_elementary_transcendental_dict(X_tr, syms)
                cands.extend(sparse_linear_recover(Phi_t, exprs_t, y_tr, max_terms=8, sparse_solver="omp"))
            for _, e in cands:
                pv = safe_sym_eval(e, X_val, n_vars)
                if pv is not None:
                    rv = calc_nrmse(y_val, pv)
                    if rv < val_nr:
                        val_nr, best_expr = rv, e
    except _HardTimeout:
        timed_out = True
        status = "timeout"
    except Exception:
        status = "fit_error"

    return dict(
        best_expr=best_expr, source="omp_elem", val_nrmse=float(val_nr),
        timed_out=timed_out, status=status, predict_fn=None, elapsed=time.monotonic() - t0,
    )
