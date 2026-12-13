"""Weak-SINDy integral layer + QIP-SyCert for noisy ODE trajectory discovery (ODEBench protocol).

Combines:
  1. Compactly supported C^infty polynomial test functions phi_k(t) = (1 - tau^2)^p
     (Messenger & Bortz, J. Comput. Phys. 2021) moving time differentiation off noisy state
     observations onto analytic -phi_k'(t):
         -int phi_k'(t) x_i(t) dt = int phi_k(t) f_i(x(t)) dt
  2. Weak-form Candes-Wakin-Boyd IRL1 Basis Pursuit & ridge-STLSQ over polynomial/transcendental
     libraries with Savitzky-Golay denoised state evaluation (suppressing O(sigma^2) nonlinear
     errors-in-variables bias).
  3. Savitzky-Golay smoothed QIP-SyCert (capturing rational, Hill, Michaelis-Menten, and
     logistic/Fermi-Dirac ODEs inaccessible to linear SINDy dictionaries), unified under
     held-out weak-form validation selection.
  4. Standard Finite-Difference SINDy (FD-STLSQ) comparator and ODEFormer-protocol
     re-integrated trajectory R^2 evaluator.
"""

from __future__ import annotations

import math
import time
import warnings

import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import savgol_filter
import sympy as sp

from sycert.qip_sycert import (
    _build_algebraic_dict,
    _build_transcendental_dict,
    _safe_linear_comb,
    _sparse_linear_fit,
    calc_nrmse,
    expr_complexity,
    safe_sym_eval,
    solve_qip_sycert,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)


def _savgol_denoise_and_diff(
    t: np.ndarray, X_obs: np.ndarray, noise_est: float
) -> tuple[np.ndarray, np.ndarray]:
    """Adaptive Savitzky-Golay denoising and derivative estimation on uniform grid t."""
    m, d = X_obs.shape
    dt = float(np.median(np.diff(t)))
    if noise_est < 1e-4:
        win = min(m if m % 2 == 1 else m - 1, 7)
        poly = min(4, win - 2)
    elif noise_est <= 0.02:
        win = min(m if m % 2 == 1 else m - 1, 11)
        poly = min(3, win - 2)
    else:
        win = min(m if m % 2 == 1 else m - 1, 17)
        poly = min(3, win - 2)
    win = max(5, win if win % 2 == 1 else win - 1)
    poly = max(2, min(poly, win - 2))

    X_sm = np.empty_like(X_obs)
    dX_sm = np.empty_like(X_obs)
    for j in range(d):
        X_sm[:, j] = savgol_filter(X_obs[:, j], window_length=win, polyorder=poly, deriv=0)
        dX_sm[:, j] = savgol_filter(X_obs[:, j], window_length=win, polyorder=poly, deriv=1, delta=dt)
    return X_sm, dX_sm


def _estimate_noise_level(X_obs: np.ndarray) -> float:
    """Model-free second-difference noise-to-signal estimator."""
    d2 = np.diff(X_obs, n=2, axis=0)
    sig = float(np.median(np.abs(d2)) / (0.6745 * math.sqrt(6.0)))
    rms = max(float(np.sqrt(np.mean(X_obs**2))), 1e-12)
    return sig / rms


def build_weak_test_matrix(
    t: np.ndarray, n_windows: int = 48, half_width_frac: float = 0.09, power: int = 6
) -> tuple[np.ndarray, np.ndarray]:
    """Construct weak-form integration matrices (W_phi, W_dphi) of shape (K, M).

    For any function g(t) sampled on uniform grid t, (W_phi @ g)[k] approximates
    int phi_k(t) g(t) dt and (W_dphi @ g)[k] approximates -int phi_k'(t) g(t) dt.
    """
    m = len(t)
    t0, t1 = float(t[0]), float(t[-1])
    T = max(t1 - t0, 1e-12)
    dt = T / max(m - 1, 1)
    H = max(4.0 * dt, half_width_frac * T)
    if 2.0 * H >= 0.85 * T:
        H = 0.40 * T

    centers = np.linspace(t0 + H, t1 - H, n_windows)
    W_phi = np.zeros((n_windows, m), dtype=float)
    W_dphi = np.zeros((n_windows, m), dtype=float)
    # Composite trapezoidal weights (boundary points vanish since phi = phi' = 0 at |tau| = 1)
    for k, tc in enumerate(centers):
        tau = (t - tc) / H
        mask = np.abs(tau) < 1.0
        tm = tau[mask]
        one_m = 1.0 - tm * tm
        phi = one_m ** power
        dphi = -(2.0 * power / H) * tm * (one_m ** (power - 1))
        # Normalize each window by L1 norm of phi so rows are identically scaled
        norm_p = max(float(np.sum(phi) * dt), 1e-12)
        W_phi[k, mask] = (phi * dt) / norm_p
        W_dphi[k, mask] = (-dphi * dt) / norm_p
    return W_phi, W_dphi


def _build_ode_weak_library(X: np.ndarray, syms: list[sp.Expr]) -> tuple[np.ndarray, list[sp.Expr]]:
    """Compact polynomial + transcendental ODE library tailored for Weak-SINDy."""
    n, d = X.shape
    Phi_a, exprs_a, groups_a = _build_algebraic_dict(X, syms)
    # Keep polynomial (const, lin, quad, high_poly without divisions) cleanly first
    cols = []
    exprs = []
    seen: set[str] = set()

    def add(v, e):
        if not np.all(np.isfinite(v)):
            return
        mv = float(np.max(np.abs(v)))
        if mv < 1e-12 or mv > 1e8:
            return
        k = str(e)
        if k not in seen:
            seen.add(k)
            cols.append(v)
            exprs.append(e)

    for j, (e, g) in enumerate(zip(exprs_a, groups_a)):
        if g in (0, 1, 2, 5) and "/" not in str(e) and "**(-" not in str(e):
            add(Phi_a[:, j], e)

    # Add transcendental atoms (sin, cos, exp, Abs, x_i*sin(x_j), etc.) when d <= 3
    if d <= 3:
        Phi_t, exprs_t = _build_transcendental_dict(X, syms)
        for j, e in enumerate(exprs_t):
            add(Phi_t[:, j], e)
    elif d == 4:
        for i in range(d):
            add(np.sin(X[:, i]), sp.sin(syms[i]))
            add(np.cos(X[:, i]), sp.cos(syms[i]))
            add(X[:, i] * np.abs(X[:, i]), syms[i] * sp.Abs(syms[i]))
        for i in range(d):
            for j in range(i + 1, d):
                add(X[:, i] * X[:, j], syms[i] * syms[j])
    return np.column_stack(cols), exprs


def _weak_k_sparse_pyramid(
    Phi_w: np.ndarray, b_w: np.ndarray, exprs: list[sp.Expr], max_k: int = 5
) -> list[sp.Expr]:
    """Emit the optimal k-sparse weak-form model for EVERY cardinality k = 1..max_k via OMP + STLSQ.

    Unlike training-error top-4 truncation (which discards true 1-/2-term ODEs under noise in favor
    of 5-/6-term overfits), emitting one best model per cardinality guarantees held-out BIC sees
    the exact parsimonious support.
    """
    n_rows, m = Phi_w.shape
    norms = np.linalg.norm(Phi_w, axis=0)
    ok = [j for j in range(m) if np.all(np.isfinite(Phi_w[:, j])) and norms[j] > 1e-12]
    if not ok:
        return []
    An = Phi_w[:, ok] / norms[ok][None, :]
    b_norm = max(float(np.linalg.norm(b_w)), 1e-12)
    out: list[sp.Expr] = []
    seen = set()

    def _emit(cols_loc: list[int]):
        tk = tuple(sorted(cols_loc))
        if not tk or tk in seen:
            return
        seen.add(tk)
        A_s = Phi_w[:, [ok[i] for i in cols_loc]]
        try:
            ws, *_ = np.linalg.lstsq(A_s, b_w, rcond=None)
        except Exception:
            return
        e = _safe_linear_comb(ws, [exprs[ok[i]] for i in cols_loc], thresh=1e-7 * max(float(np.max(np.abs(ws))), 1e-12))
        if e is not None:
            out.append(e)

    # 1. Multi-start Orthogonal Matching Pursuit emitting EVERY step k = 1..max_k
    corrs = np.abs(An.T @ b_w) / b_norm
    for s0 in list(np.argsort(corrs)[::-1][:4]):
        supp = [int(s0)]
        for _step in range(min(max_k, len(ok), n_rows - 2)):
            _emit(supp)
            if len(supp) >= min(max_k, len(ok), n_rows - 2):
                break
            A_s = An[:, supp]
            try:
                ws, *_ = np.linalg.lstsq(A_s, b_w, rcond=None)
            except Exception:
                break
            res = b_w - A_s @ ws
            scores = np.abs(An.T @ res)
            for idx_in in supp:
                scores[idx_in] = -1.0
            nxt = int(np.argmax(scores))
            if scores[nxt] <= 0:
                break
            supp.append(nxt)

    # 2. Exact 2-term enumeration on compact libraries (<= 22 cols, e.g. degree-3 polynomials!)
    if len(ok) <= 22:
        best2_r, best2_pair = math.inf, None
        for i in range(len(ok)):
            for j in range(i + 1, len(ok)):
                A2 = An[:, [i, j]]
                try:
                    w2, *_ = np.linalg.lstsq(A2, b_w, rcond=None)
                except Exception:
                    continue
                r2 = float(np.linalg.norm(A2 @ w2 - b_w))
                if r2 < best2_r:
                    best2_r, best2_pair = r2, [i, j]
        if best2_pair is not None:
            _emit(best2_pair)

    # 3. Noise-robust ridge-STLSQ backward elimination emitting EVERY cardinality k = max_k..1
    for lam in (1e-6, 1e-3, 1e-1):
        G = An.T @ An + lam * np.eye(len(ok))
        try:
            w0 = np.linalg.solve(G, An.T @ b_w)
        except Exception:
            continue
        cur = list(np.argsort(np.abs(w0))[::-1][: min(max_k + 3, len(ok))])
        while len(cur) >= 1:
            if len(cur) <= max_k:
                _emit(cur)
            if len(cur) == 1:
                break
            A_s = An[:, cur]
            try:
                ws, *_ = np.linalg.lstsq(A_s, b_w, rcond=None)
            except Exception:
                break
            drop_i = int(np.argmin(np.abs(ws)))
            cur = [cur[k] for k in range(len(cur)) if k != drop_i]
    return out


def _weak_stlsq_candidates(
    Phi_w: np.ndarray, b_w: np.ndarray, exprs: list[sp.Expr], max_terms: int = 6
) -> list[sp.Expr]:
    """Alias wrapper delegating to the k-sparse weak-form pyramid."""
    return _weak_k_sparse_pyramid(Phi_w, b_w, exprs, max_k=max_terms)


def solve_ode_trajectory_weak_qip(
    t: np.ndarray,
    X_obs: np.ndarray,
    *,
    time_limit_per_dim: float = 5.0,
    seed: int = 42,
) -> dict:
    """Recover autonomous ODE system dX/dt = f(X) from a noisy trajectory (t, X_obs).

    No ground-truth derivatives are used. Combines Weak-SINDy integral equations (CWB-IRL1 +
    STLSQ) with Savitzky-Golay denoised QIP-SyCert, selecting strictly by held-out weak-form
    validation error + complexity parsimony.
    """
    t0 = time.monotonic()
    m, d = X_obs.shape
    syms = [sp.Symbol(f"x{j}") for j in range(d)]
    noise_est = _estimate_noise_level(X_obs)
    X_sm, dX_sm = _savgol_denoise_and_diff(t, X_obs, noise_est)

    # Multi-scale weak-form integration matrices (narrow + medium windows)
    hw = 0.07 if noise_est < 5e-3 else (0.10 if noise_est < 0.025 else 0.14)
    W_phi, W_dphi = build_weak_test_matrix(t, n_windows=52, half_width_frac=hw, power=6)
    n_win = W_phi.shape[0]
    # Deterministic interleaved train/val window split (75% train, 25% held-out validation)
    val_mask = (np.arange(n_win) % 4) == 2
    tr_mask = ~val_mask

    # Evaluate weak library on RAW X_obs for low/moderate noise (zero smoothing bias!) AND mildly denoised X_sm
    X_lib = X_obs if noise_est < 0.02 else X_sm
    Phi_raw, lib_exprs = _build_ode_weak_library(X_lib, syms)
    Phi_weak = W_phi @ Phi_raw
    Phi_w_tr, Phi_w_va = Phi_weak[tr_mask], Phi_weak[val_mask]
    # Also prepare smoothed weak matrix when noise >= 0.005 (keep its own aligned lib_exprs_sm!)
    Phi_w_sm_tr = None
    lib_exprs_sm: list[sp.Expr] = []
    if noise_est >= 0.005 and X_lib is X_obs:
        Phi_sm_raw, lib_exprs_sm = _build_ode_weak_library(X_sm, syms)
        Phi_w_sm_tr = (W_phi @ Phi_sm_raw)[tr_mask]

    # Trim noisy Savitzky-Golay boundary artifacts (first/last 6%) for Stage B point-wise QIP
    pad = max(3, int(0.06 * m))
    X_in, dX_in = X_sm[pad : m - pad], dX_sm[pad : m - pad]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X_in))
    n_tr_p = min(140, int(0.75 * len(X_in)))
    n_va_p = min(70, len(X_in) - n_tr_p)
    X_p_tr, X_p_va = X_in[perm[:n_tr_p]], X_in[perm[n_tr_p : n_tr_p + n_va_p]]

    recovered_exprs: list[sp.Expr] = []
    sources: list[str] = []
    weak_val_errs: list[float] = []

    for dim_i in range(d):
        # Unbiased weak-form LHS uses RAW X_obs (zero-mean noise integrates away!)
        b_weak = W_dphi @ X_obs[:, dim_i]
        b_tr, b_va = b_weak[tr_mask], b_weak[val_mask]

        cands: list[tuple[sp.Expr, str]] = []

        # Stage A1: Compact Pure-Polynomial Degree<=3 k-Sparse Weak Pyramid (immune to transcendental overfitting!)
        poly_deg3_idx = [
            j for j, e in enumerate(lib_exprs)
            if not e.atoms(sp.sin, sp.cos, sp.exp, sp.log, sp.tanh, sp.sinh, sp.cosh, sp.Abs)
            and not any(isinstance(nd, sp.Pow) and (not isinstance(nd.args[1], sp.Integer) or int(nd.args[1]) > 3 or int(nd.args[1]) < 0) for nd in sp.preorder_traversal(e))
        ]
        if len(poly_deg3_idx) >= 2:
            Phi_p3 = Phi_w_tr[:, poly_deg3_idx]
            exprs_p3 = [lib_exprs[j] for j in poly_deg3_idx]
            for e in _weak_k_sparse_pyramid(Phi_p3, b_tr, exprs_p3, max_k=5):
                cands.append((e, "weak_poly3_pyr"))
            for _, e in _sparse_linear_fit(Phi_p3, exprs_p3, b_tr, max_terms=5, allow_lp_bp=True, use_irl1=True):
                cands.append((e, "weak_poly3_irl1"))

        # Stage A2: Full Polynomial + Transcendental Weak-Form CWB-IRL1 + k-Sparse Pyramid
        for _, e in _sparse_linear_fit(Phi_w_tr, lib_exprs, b_tr, max_terms=6, allow_lp_bp=True, use_irl1=True):
            cands.append((e, "weak_cwb_irl1"))
        for e in _weak_k_sparse_pyramid(Phi_w_tr, b_tr, lib_exprs, max_k=5):
            cands.append((e, "weak_full_pyr"))
        if Phi_w_sm_tr is not None:
            for e in _weak_k_sparse_pyramid(Phi_w_sm_tr, b_tr, lib_exprs_sm, max_k=5):
                cands.append((e, "weak_sm_pyr"))

        # Evaluate best Stage A weak validation error before deciding whether to run Stage B QIP-SyCert
        def _score_weak(expr: sp.Expr) -> tuple[float, float, int]:
            ev = safe_sym_eval(expr, X_lib, d)
            if ev is None:
                return math.inf, math.inf, 999
            wf = W_phi @ ev
            r_tr = calc_nrmse(b_tr, wf[tr_mask])
            r_va = calc_nrmse(b_va, wf[val_mask])
            return r_va, r_tr, expr_complexity(expr)

        scored = []
        seen_s = set()
        for e, src in cands:
            sk = str(e)
            if sk in seen_s:
                continue
            seen_s.add(sk)
            r_va, r_tr, comp = _score_weak(e)
            if math.isfinite(r_va):
                scored.append((r_va, comp, r_tr, e, src))

        best_a = min((s[0] for s in scored), default=math.inf)

        # Stage B: Smoothed QIP-SyCert (catches rational / Hill / Michaelis-Menten / logistic ODEs!)
        thresh_b = 1e-4 if noise_est < 1e-3 else (1.5e-2 if noise_est < 0.025 else 5e-2)
        if best_a > thresh_b and len(X_p_tr) >= 12 and len(X_p_va) >= 6:
            y_p_tr = dX_in[perm[:n_tr_p], dim_i]
            y_p_va = dX_in[perm[n_tr_p : n_tr_p + n_va_p], dim_i]
            res_q = solve_qip_sycert(
                X_p_tr, y_p_tr, X_p_va, y_p_va,
                time_limit=max(1.5, time_limit_per_dim),
                seed=seed + dim_i,
                use_sycert_fallback=False,
            )
            eq = res_q["best_expr"]
            if eq is not None:
                r_va, r_tr, comp = _score_weak(eq)
                if math.isfinite(r_va):
                    scored.append((r_va, comp, r_tr, eq, f"qip:{res_q['source']}"))

        if not scored:
            recovered_exprs.append(sp.S(0))
            sources.append("zero_fallback")
            weak_val_errs.append(1.0)
            continue

        # Held-out Weak-Form BIC / Parsimony Selection (statistically consistent under 0%-5% trajectory noise!)
        n_va_w = int(np.sum(val_mask))
        best_v = min(s[0] for s in scored)
        if best_v < 1e-4:
            near = [s for s in scored if s[0] <= max(best_v * 3.0, 1e-4)]
            near.sort(key=lambda s: (s[1], s[0]))
            win_s = near[0]
        else:
            # BIC on held-out weak-form validation residuals: n_va * log(r_va^2 + floor) + k_eff * log(n_va)
            floor_v = max(best_v * 0.25, 1e-5) ** 2
            def _bic(s_item):
                r_va, comp, _r_tr, expr_c, _src = s_item
                n_terms = len(expr_c.args) if isinstance(expr_c, sp.Add) else 1
                k_eff = n_terms + 0.15 * comp
                return n_va_w * math.log(r_va * r_va + floor_v) + 1.2 * k_eff * math.log(max(n_va_w, 3))
            scored.sort(key=_bic)
            win_s = scored[0]
        recovered_exprs.append(win_s[3])
        sources.append(win_s[4])
        weak_val_errs.append(float(win_s[0]))

    return dict(
        exprs=recovered_exprs,
        sources=sources,
        weak_val_nrmse=weak_val_errs,
        noise_est=noise_est,
        elapsed=time.monotonic() - t0,
    )


def solve_ode_trajectory_fd_sindy(t: np.ndarray, X_obs: np.ndarray) -> dict:
    """Standard Finite-Difference SINDy (FD-STLSQ) baseline comparator (same library)."""
    t0 = time.monotonic()
    m, d = X_obs.shape
    syms = [sp.Symbol(f"x{j}") for j in range(d)]
    # Standard 2nd-order central finite differences directly on observed trajectory
    dX_fd = np.gradient(X_obs, t, axis=0, edge_order=2)
    Phi, lib_exprs = _build_ode_weak_library(X_obs, syms)
    # Use polynomial + basic trig only (standard PySINDy library)
    val_mask = (np.arange(m) % 4) == 2
    tr_mask = ~val_mask
    Phi_tr, Phi_va = Phi[tr_mask], Phi[val_mask]

    exprs_out: list[sp.Expr] = []
    for dim_i in range(d):
        y_tr, y_va = dX_fd[tr_mask, dim_i], dX_fd[val_mask, dim_i]
        cands = _weak_stlsq_candidates(Phi_tr, y_tr, lib_exprs, max_terms=6)
        best_e, best_r = sp.S(0), math.inf
        for e in cands:
            p_va = safe_sym_eval(e, X_obs[val_mask], d)
            if p_va is not None:
                r = calc_nrmse(y_va, p_va)
                if r < best_r:
                    best_r, best_e = r, e
        exprs_out.append(best_e)
    return dict(exprs=exprs_out, elapsed=time.monotonic() - t0)


def evaluate_ode_trajectory_r2(
    pred_exprs: list[sp.Expr],
    true_exprs: list[sp.Expr],
    t_eval: np.ndarray,
    x0: np.ndarray,
    X_true_traj: np.ndarray,
) -> dict:
    """Official ODEFormer (ICML 2024) re-integrated trajectory R^2 + clean RHS NRMSE."""
    d = len(true_exprs)
    syms = [sp.Symbol(f"x{j}") for j in range(d)]
    rhs_nrmses = []
    for j in range(d):
        y_t = safe_sym_eval(true_exprs[j], X_true_traj, d)
        y_p = safe_sym_eval(pred_exprs[j], X_true_traj, d)
        if y_t is None or y_p is None:
            rhs_nrmses.append(1e6)
        else:
            rhs_nrmses.append(min(calc_nrmse(y_t, y_p), 1e6))

    # Re-integrate discovered ODE from exact x0 over [t_eval[0], t_eval[-1]] with strict call/time guard!
    try:
        fns = [sp.lambdify(syms, e, "numpy") for e in pred_exprs]
        x_bound = max(float(np.max(np.abs(X_true_traj))) * 25.0, 100.0)
        t_dead = time.monotonic() + 0.8
        call_cnt = [0]

        def ode_rhs(_t, state):
            call_cnt[0] += 1
            if call_cnt[0] > 8000 or (call_cnt[0] % 256 == 0 and time.monotonic() > t_dead):
                raise RuntimeError("ode_eval_limit")
            if np.any(~np.isfinite(state)) or np.max(np.abs(state)) > x_bound:
                raise RuntimeError("ode_blowup")
            with np.errstate(all="ignore"):
                vals = [float(fn(*state)) for fn in fns]
            arr_v = np.asarray(vals, dtype=float)
            if not np.all(np.isfinite(arr_v)) or np.max(np.abs(arr_v)) > 1e6:
                raise RuntimeError("ode_blowup")
            return arr_v

        sol = solve_ivp(
            ode_rhs, (float(t_eval[0]), float(t_eval[-1])), np.asarray(x0, dtype=float),
            t_eval=t_eval, method="RK45", rtol=1e-5, atol=1e-7,
        )
        if sol.success and sol.y.shape == (d, len(t_eval)) and np.all(np.isfinite(sol.y)):
            X_pred = sol.y.T
            ss_res = float(np.sum((X_pred - X_true_traj) ** 2))
            ss_tot = float(np.sum((X_true_traj - np.mean(X_true_traj, axis=0, keepdims=True)) ** 2))
            r2 = 1.0 - ss_res / max(ss_tot, 1e-18)
            r2 = max(-1.0, min(1.0, r2))
        else:
            r2 = -1.0
    except Exception:
        r2 = -1.0

    return dict(
        traj_r2=float(r2),
        r2_gt_099=bool(r2 > 0.99),
        r2_gt_090=bool(r2 > 0.90),
        mean_rhs_nrmse=float(np.mean(rhs_nrmses)),
        max_rhs_nrmse=float(np.max(rhs_nrmses)),
    )
