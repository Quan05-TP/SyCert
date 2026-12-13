"""Disjoint-window Weak-QIP-SR & Official PySINDy Comparators for Noisy ODE Trajectory Discovery.

Enforces zero temporal leakage and fair matched-library + native comparisons:
  1. Strictly disjoint contiguous temporal split: training observations X_obs[:cut] (first 75%)
     and validation observations X_obs[cut:] (final 25%). Training noise estimation, smoothing,
     and candidate generation depend EXCLUSIVELY on X_obs[:cut] — ZERO validation information
     crosses the split.
  2. Identical raw-state weak-form BIC selection on X_obs[cut:] across EVERY method.
  3. Supports BOTH:
       - matched_library=True ('Weak-QIP-Matched'): exact same degree-3 polynomial + 1st-frequency
         Fourier library as PySINDy-Weak with zero extra atoms or rational fallback, isolating
         sparse recovery (IRL1+Pyramid vs STLSQ).
       - matched_library=False ('Weak-QIP-SR'): native frozen G_elem weak library + optional
         QIP-SR rational/quotient fallback (with explicit use_qip_fallback ablation flag).
  4. Enforces POSIX SIGALRM hard wall-clock budget and explicit RNG seeding across ALL ODE methods.
  5. Evaluates scale-invariant RK45 rollout R^2 on unseen future horizon [T, 1.5T] AND unseen
     second initial condition init[1].
"""

from __future__ import annotations

import itertools
import math
import re
import time
import warnings

import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import savgol_filter
import sympy as sp

from sycert.qip_sr import (
    _HardTimeout,
    _hard_time_limit,
    _safe_linear_comb,
    _safe_rms,
    build_elementary_algebraic_dict,
    build_elementary_transcendental_dict,
    calc_nrmse,
    expr_complexity,
    safe_sym_eval,
    solve_qip_sr,
    sparse_linear_recover,
)

warnings.filterwarnings("ignore")


def _estimate_noise_level(X_seg: np.ndarray) -> float:
    """Estimate relative observation noise strictly from a single contiguous trajectory segment."""
    d2 = np.diff(X_seg, n=2, axis=0)
    sig = float(np.median(np.abs(d2)) / (0.6745 * math.sqrt(6.0)))
    rms = _safe_rms(X_seg)
    return sig / rms if rms > 0.0 else 0.0


def _savgol_denoise_and_diff(t: np.ndarray, X_seg: np.ndarray, noise_est: float) -> tuple[np.ndarray, np.ndarray]:
    m, d = X_seg.shape
    dt = float(np.median(np.diff(t)))
    if noise_est < 1e-4:
        win, poly = min(m if m % 2 == 1 else m - 1, 7), 4
    elif noise_est <= 0.02:
        win, poly = min(m if m % 2 == 1 else m - 1, 11), 3
    else:
        win, poly = min(m if m % 2 == 1 else m - 1, 17), 3
    win = max(5, win if win % 2 == 1 else win - 1)
    poly = max(2, min(poly, win - 2))
    X_sm, dX_sm = np.empty_like(X_seg), np.empty_like(X_seg)
    for j in range(d):
        X_sm[:, j] = savgol_filter(X_seg[:, j], window_length=win, polyorder=poly, deriv=0)
        dX_sm[:, j] = savgol_filter(X_seg[:, j], window_length=win, polyorder=poly, deriv=1, delta=dt)
    return X_sm, dX_sm


def build_disjoint_weak_matrices(
    t: np.ndarray, train_frac: float = 0.75, n_tr_win: int = 36, n_va_win: int = 12, power: int = 6
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Build strictly NON-OVERLAPPING contiguous train [0, cut) and validation [cut, M) weak matrices."""
    m = len(t)
    cut = max(24, min(m - 20, int(round(train_frac * m))))

    def _block(t_seg: np.ndarray, n_win: int, hw_frac: float):
        ms = len(t_seg)
        t0, t1 = float(t_seg[0]), float(t_seg[-1])
        T = max(t1 - t0, 1e-12)
        dt = T / max(ms - 1, 1)
        H = max(4.0 * dt, hw_frac * T)
        if 2.0 * H >= 0.85 * T:
            H = 0.40 * T
        centers = np.linspace(t0 + H, t1 - H, n_win)
        Wp = np.zeros((n_win, ms), dtype=float)
        Wd = np.zeros((n_win, ms), dtype=float)
        for k, tc in enumerate(centers):
            tau = (t_seg - tc) / H
            mask = np.abs(tau) < 1.0
            tm = tau[mask]
            om = 1.0 - tm * tm
            phi = om ** power
            dphi = -(2.0 * power / H) * tm * (om ** (power - 1))
            np_norm = max(float(np.sum(phi) * dt), 1e-12)
            Wp[k, mask] = (phi * dt) / np_norm
            Wd[k, mask] = (-dphi * dt) / np_norm
        return Wp, Wd

    Wp_tr, Wd_tr = _block(t[:cut], n_tr_win, hw_frac=0.12)
    Wp_va, Wd_va = _block(t[cut:], n_va_win, hw_frac=0.28)
    return Wp_tr, Wd_tr, Wp_va, Wd_va, cut


def _build_poly_fourier_matched_library(X: np.ndarray, syms: list[sp.Expr]) -> tuple[np.ndarray, list[sp.Expr]]:
    """Exact matched degree-<=3 polynomial + 1st-frequency Fourier (for d<=3) library identical to PySINDy."""
    n, d = X.shape
    cols = [np.ones(n, dtype=float)]
    exprs: list[sp.Expr] = [sp.S(1)]
    for deg in (1, 2, 3):
        for comb in itertools.combinations_with_replacement(range(d), deg):
            v = np.ones(n, dtype=float)
            e = sp.S(1)
            for idx in comb:
                v = v * X[:, idx]
                e = e * syms[idx]
            if np.all(np.isfinite(v)) and float(np.max(np.abs(v))) < 1e12:
                cols.append(v)
                exprs.append(e)
    if d <= 3:
        for j in range(d):
            cols.append(np.sin(X[:, j])); exprs.append(sp.sin(syms[j]))
            cols.append(np.cos(X[:, j])); exprs.append(sp.cos(syms[j]))
    return np.column_stack(cols), exprs


def _build_frozen_ode_library(X: np.ndarray, syms: list[sp.Expr]) -> tuple[np.ndarray, list[sp.Expr]]:
    """Frozen elementary ODE dictionary built directly from G_elem (no custom ODE templates)."""
    n, d = X.shape
    Phi_a, exprs_a, groups_a = build_elementary_algebraic_dict(X, syms)
    cols, exprs, seen = [], [], set()

    def add(v, e):
        if not np.all(np.isfinite(v)):
            return
        mv = float(np.max(np.abs(v)))
        if mv < 1e-12 or mv > 1e8:
            return
        k = str(e)
        if k not in seen:
            seen.add(k)
            cols.append(v); exprs.append(e)

    for j, (e, g) in enumerate(zip(exprs_a, groups_a)):
        is_poly3 = (
            g in (0, 1, 2, 5)
            and "/" not in str(e)
            and "**(-" not in str(e)
            and all(
                not isinstance(nd, sp.Pow) or (isinstance(nd.args[1], sp.Integer) and 1 <= int(nd.args[1]) <= 3)
                for nd in sp.preorder_traversal(e)
            )
        )
        if is_poly3:
            add(Phi_a[:, j], e)

    if d <= 3:
        Phi_t, exprs_t = build_elementary_transcendental_dict(X, syms)
        for j, e in enumerate(exprs_t):
            if "/" not in str(e) and "**(-" not in str(e):
                add(Phi_t[:, j], e)
    elif d == 4:
        for i in range(d):
            add(np.sin(X[:, i]), sp.sin(syms[i]))
            add(np.cos(X[:, i]), sp.cos(syms[i]))
        for i in range(d):
            for j in range(i + 1, d):
                add(X[:, i] * X[:, j], syms[i] * syms[j])
    return np.column_stack(cols), exprs


def _weak_k_sparse_pyramid(Phi_w: np.ndarray, b_w: np.ndarray, exprs: list[sp.Expr], max_k: int = 5) -> list[sp.Expr]:
    n_rows, m = Phi_w.shape
    norms = np.linalg.norm(Phi_w, axis=0)
    ok = [j for j in range(m) if np.all(np.isfinite(Phi_w[:, j])) and norms[j] > 1e-12]
    if not ok:
        return []
    An = Phi_w[:, ok] / norms[ok][None, :]
    b_norm = max(float(np.linalg.norm(b_w)), 1e-300)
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

    corrs = np.abs(An.T @ b_w) / b_norm
    for s0 in list(np.argsort(corrs)[::-1][:4]):
        supp = [int(s0)]
        for _ in range(min(max_k, len(ok), n_rows - 2)):
            _emit(supp)
            if len(supp) >= min(max_k, len(ok), n_rows - 2):
                break
            A_s = An[:, supp]
            try:
                ws, *_ = np.linalg.lstsq(A_s, b_w, rcond=None)
            except Exception:
                break
            scores = np.abs(An.T @ (b_w - A_s @ ws))
            for idx_in in supp:
                scores[idx_in] = -1.0
            nxt = int(np.argmax(scores))
            if scores[nxt] <= 0:
                break
            supp.append(nxt)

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
            try:
                ws, *_ = np.linalg.lstsq(An[:, cur], b_w, rcond=None)
            except Exception:
                break
            drop_i = int(np.argmin(np.abs(ws)))
            cur = [cur[k] for k in range(len(cur)) if k != drop_i]
    return out


def _select_bic_disjoint(scored: list[tuple[float, int, sp.Expr, str]], n_va_w: int) -> tuple[sp.Expr, str]:
    if not scored:
        return sp.S(0), "zero"
    best_v = min(s[0] for s in scored)
    if best_v < 1e-4:
        near = [s for s in scored if s[0] <= max(best_v * 3.0, 1e-4)]
        near.sort(key=lambda s: (s[1], s[0]))
        return near[0][2], near[0][3]
    floor_v = max(best_v * 0.25, 1e-5) ** 2

    def _bic(s_item):
        rv, comp, ec, _ = s_item
        nt = len(ec.args) if isinstance(ec, sp.Add) else 1
        return n_va_w * math.log(rv * rv + floor_v) + 1.2 * (nt + 0.15 * comp) * math.log(max(n_va_w, 3))

    scored.sort(key=_bic)
    return scored[0][2], scored[0][3]


def solve_ode_weak_qip(
    t: np.ndarray,
    X_obs: np.ndarray,
    *,
    time_limit: float = 8.0,
    seed: int = 42,
    matched_library: bool = False,
    use_qip_fallback: bool = True,
) -> dict:
    """Recover autonomous ODE dX/dt = f(X) with strictly train-only preprocessing & disjoint raw validation."""
    t0 = time.monotonic()
    m, d = X_obs.shape
    syms = [sp.Symbol(f"x{j}") for j in range(d)]
    exprs_out: list[sp.Expr] = [sp.S(0)] * d
    sources: list[str] = ["zero"] * d
    timed_out = False

    def _run():
        Wp_tr, Wd_tr, Wp_va, Wd_va, cut = build_disjoint_weak_matrices(t, train_frac=0.75)

        # Strictly TRAIN-ONLY noise estimation & preprocessing (ZERO validation observations touched!)
        X_tr_raw, X_va_raw = X_obs[:cut], X_obs[cut:]
        noise_est_tr = _estimate_noise_level(X_tr_raw)
        X_tr_sm, dX_tr_sm = _savgol_denoise_and_diff(t[:cut], X_tr_raw, noise_est_tr)
        X_tr_lib = X_tr_raw if noise_est_tr < 0.02 else X_tr_sm

        if matched_library:
            Phi_tr_raw, lib_exprs = _build_poly_fourier_matched_library(X_tr_lib, syms)
        else:
            Phi_tr_raw, lib_exprs = _build_frozen_ode_library(X_tr_lib, syms)
        Phi_w_tr = Wp_tr @ Phi_tr_raw

        poly3_idx = [
            j for j, e in enumerate(lib_exprs)
            if not e.atoms(sp.sin, sp.cos, sp.exp, sp.log, sp.tanh)
            and all(not isinstance(nd, sp.Pow) or (isinstance(nd.args[1], sp.Integer) and 1 <= int(nd.args[1]) <= 3) for nd in sp.preorder_traversal(e))
        ]

        # Inner train-only split for QIP-SR fallback so validation block X_va_raw NEVER enters fitting!
        pad_tr = max(3, int(0.08 * len(X_tr_sm)))
        X_p_all = X_tr_sm[pad_tr : len(X_tr_sm) - pad_tr]
        dX_p_all = dX_tr_sm[pad_tr : len(X_tr_sm) - pad_tr]
        in_cut = max(12, int(0.75 * len(X_p_all)))
        X_p_tr, dX_p_tr = X_p_all[:in_cut], dX_p_all[:in_cut]
        X_p_va, dX_p_va = X_p_all[in_cut:], dX_p_all[in_cut:]

        per_dim_budget = max(0.8, (time_limit - 0.5) / max(d, 1))

        for dim_i in range(d):
            b_tr = Wd_tr @ X_tr_raw[:, dim_i]
            b_va = Wd_va @ X_va_raw[:, dim_i]

            cands: list[tuple[sp.Expr, str]] = []
            if len(poly3_idx) >= 2:
                Phi_p3 = Phi_w_tr[:, poly3_idx]
                exprs_p3 = [lib_exprs[j] for j in poly3_idx]
                for e in _weak_k_sparse_pyramid(Phi_p3, b_tr, exprs_p3, max_k=5):
                    cands.append((e, "weak_poly3_pyr"))
                for _, e in sparse_linear_recover(Phi_p3, exprs_p3, b_tr, max_terms=5, sparse_solver="irl1", use_strong_lp=True):
                    cands.append((e, "weak_poly3_irl1"))

            for _, e in sparse_linear_recover(Phi_w_tr, lib_exprs, b_tr, max_terms=6, sparse_solver="irl1", use_strong_lp=True):
                cands.append((e, "weak_lib_irl1"))
            for e in _weak_k_sparse_pyramid(Phi_w_tr, b_tr, lib_exprs, max_k=5):
                cands.append((e, "weak_lib_pyr"))

            # Score EXCLUSIVELY on RAW validation states X_va_raw (identical to PySINDy!)
            def _score_raw_val(expr: sp.Expr) -> tuple[float, int]:
                ev = safe_sym_eval(expr, X_va_raw, d)
                if ev is None:
                    return math.inf, 999
                return calc_nrmse(b_va, Wp_va @ ev), expr_complexity(expr)

            scored = []
            seen = set()
            for e, src in cands:
                sk = str(e)
                if sk in seen:
                    continue
                seen.add(sk)
                rv, comp = _score_raw_val(e)
                if math.isfinite(rv):
                    scored.append((rv, comp, e, src))

            # Optional QIP-SR rational/quotient fallback (disabled in matched_library mode)
            # Triggered strictly from TRAIN weak residual (zero validation leakage!)
            best_tr_weak = min(
                (calc_nrmse(b_tr, Wp_tr @ ev) for e, _ in cands[:24] if (ev := safe_sym_eval(e, X_tr_lib, d)) is not None),
                default=math.inf,
            )
            thresh_b = 5e-4 if noise_est_tr < 1e-3 else (2e-2 if noise_est_tr < 0.025 else 6e-2)
            if (not matched_library) and use_qip_fallback and best_tr_weak > thresh_b and len(X_p_tr) >= 12 and len(X_p_va) >= 6:
                rem_t = time_limit - (time.monotonic() - t0) - 0.25
                if rem_t > 0.35:
                    res_q = solve_qip_sr(
                        X_p_tr, dX_p_tr[:, dim_i], X_p_va, dX_p_va[:, dim_i],
                        time_limit=min(per_dim_budget, rem_t),
                        seed=seed + dim_i,
                        enforce_hard_timeout=False,
                    )
                    eq = res_q["best_expr"]
                    if eq is not None:
                        rv, comp = _score_raw_val(eq)
                        if math.isfinite(rv):
                            scored.append((rv, comp, eq, f"qip:{res_q['source']}"))

            exprs_out[dim_i], sources[dim_i] = _select_bic_disjoint(scored, len(b_va))

    try:
        with _hard_time_limit(max(0.1, time_limit - 0.08)):
            _run()
    except _HardTimeout:
        timed_out = True

    return dict(exprs=exprs_out, sources=sources, timed_out=timed_out, elapsed=time.monotonic() - t0)


def _pysindy_feature_to_sympy(feat_name: str, d: int) -> sp.Expr:
    s = feat_name.strip().replace("^", "**")
    s = re.sub(r"\b1\s+(x\d+)\b", r"\1", s)
    s = re.sub(r"(x\d+(?:\*\*\d+)?)\s+(x\d+)", r"\1*\2", s)
    s = re.sub(r"(x\d+(?:\*\*\d+)?)\s+(x\d+)", r"\1*\2", s)
    local_d = {f"x{j}": sp.Symbol(f"x{j}") for j in range(d)}
    local_d.update({"sin": sp.sin, "cos": sp.cos})
    return sp.sympify(s, locals=local_d)


def solve_ode_pysindy(
    t: np.ndarray, X_obs: np.ndarray, mode: str = "fd", *, time_limit: float = 8.0, seed: int = 42
) -> dict:
    """Official PySINDy comparator with deterministic WeakPDELibrary seeding, disjoint raw validation BIC, and hard cap."""
    import pysindy as ps

    t0 = time.monotonic()
    m, d = X_obs.shape
    best_exprs: list[sp.Expr] = [sp.S(0)] * d
    timed_out = False

    def _run():
        np.random.seed(int(seed))
        dt = float(np.median(np.diff(t)))
        Wp_tr, Wd_tr, Wp_va, Wd_va, cut = build_disjoint_weak_matrices(t, train_frac=0.75)
        X_tr, t_tr = X_obs[:cut], t[:cut]
        X_va = X_obs[cut:]

        poly_lib = ps.PolynomialLibrary(degree=3, include_bias=True)
        fourier_lib = ps.FourierLibrary(n_frequencies=1)
        base_libs = [poly_lib, ps.ConcatLibrary([poly_lib, fourier_lib])] if d <= 3 else [poly_lib]

        scored_per_dim: list[list[tuple[float, int, sp.Expr, str]]] = [[] for _ in range(d)]
        seen_per_dim: list[set[str]] = [set() for _ in range(d)]

        for lib_i, blib in enumerate(base_libs):
            if mode == "weak":
                np.random.seed(int(seed) * 17 + lib_i)
                lib = ps.WeakPDELibrary(
                    function_library=blib,
                    spatiotemporal_grid=t_tr,
                    K=min(60, len(t_tr) - 4),
                    H_xt=max(4.0 * dt, 0.12 * float(t_tr[-1] - t_tr[0])),
                )
                diff_method = ps.FiniteDifference()
            elif mode == "smooth_fd":
                lib = blib
                win = min(cut if cut % 2 == 1 else cut - 1, 13)
                diff_method = ps.SmoothedFiniteDifference(smoother_kws={"window_length": max(5, win), "polyorder": 3})
            else:
                lib = blib
                diff_method = ps.FiniteDifference()

            for thr in (0.01, 0.05, 0.1, 0.2, 0.4, 0.8):
                for alpha in (1e-4, 1e-2):
                    try:
                        opt = ps.STLSQ(threshold=thr, alpha=alpha, normalize_columns=False)
                        model = ps.SINDy(feature_library=lib, differentiation_method=diff_method, optimizer=opt)
                        model.fit(X_tr, t=t_tr)
                        coef = np.asarray(model.coefficients(), dtype=float)
                        fnames = model.get_feature_names()
                        fexprs = [_pysindy_feature_to_sympy(fn, d) for fn in fnames]
                        for dim_i in range(d):
                            e = _safe_linear_comb(coef[dim_i], fexprs, thresh=1e-8)
                            if e is None:
                                continue
                            sk = str(e)
                            if sk in seen_per_dim[dim_i]:
                                continue
                            seen_per_dim[dim_i].add(sk)
                            ev = safe_sym_eval(e, X_va, d)
                            if ev is None:
                                continue
                            b_va = Wd_va @ X_va[:, dim_i]
                            rv = calc_nrmse(b_va, Wp_va @ ev)
                            if math.isfinite(rv):
                                scored_per_dim[dim_i].append((rv, expr_complexity(e), e, f"pysindy_{mode}"))
                    except Exception:
                        continue

        for dim_i in range(d):
            best_exprs[dim_i], _ = _select_bic_disjoint(scored_per_dim[dim_i], Wp_va.shape[0])

    try:
        with _hard_time_limit(max(0.1, time_limit - 0.08)):
            _run()
    except _HardTimeout:
        timed_out = True

    return dict(exprs=best_exprs, timed_out=timed_out, elapsed=time.monotonic() - t0)


def evaluate_ode_generalization(
    pred_exprs: list[sp.Expr],
    true_exprs: list[sp.Expr],
    t_future: np.ndarray,
    x0_future: np.ndarray,
    X_true_future: np.ndarray,
    t_ic2: np.ndarray | None = None,
    x0_ic2: np.ndarray | None = None,
    X_true_ic2: np.ndarray | None = None,
) -> dict:
    """Scale-invariant RK45 rollout evaluation on strictly UNSEEN future horizon [T, 1.5T] AND unseen 2nd IC init[1]."""
    d = len(true_exprs)
    syms = [sp.Symbol(f"x{j}") for j in range(d)]

    def _rollout_r2(t_ev: np.ndarray, x0_ev: np.ndarray, X_ref: np.ndarray) -> float:
        try:
            fns = [sp.lambdify(syms, e, "numpy") for e in pred_exprs]
            ref_scale = max(float(np.max(np.abs(X_ref))), 1e-300)
            x_bound = max(ref_scale * 25.0, 100.0)
            t_dead = time.monotonic() + 0.8
            cnt = [0]

            def rhs(_t, state):
                cnt[0] += 1
                if cnt[0] > 8000 or (cnt[0] % 256 == 0 and time.monotonic() > t_dead):
                    raise RuntimeError("ode_limit")
                if np.any(~np.isfinite(state)) or np.max(np.abs(state)) > x_bound:
                    raise RuntimeError("ode_blowup")
                with np.errstate(all="ignore"):
                    v = np.asarray([float(fn(*state)) for fn in fns], dtype=float)
                if not np.all(np.isfinite(v)) or np.max(np.abs(v)) > 1e6 * max(ref_scale, 1.0):
                    raise RuntimeError("ode_blowup")
                return v

            sol = solve_ivp(rhs, (float(t_ev[0]), float(t_ev[-1])), np.asarray(x0_ev, dtype=float), t_eval=t_ev, method="RK45", rtol=1e-5, atol=1e-7)
            if sol.success and sol.y.shape == (d, len(t_ev)) and np.all(np.isfinite(sol.y)):
                Xp = sol.y.T / ref_scale
                Xr = X_ref / ref_scale
                ss_res = float(np.sum((Xp - Xr) ** 2))
                ss_tot = float(np.sum((Xr - np.mean(Xr, axis=0, keepdims=True)) ** 2))
                if ss_tot <= 0.0:
                    return 1.0 if ss_res == 0.0 else -1.0
                return max(-1.0, min(1.0, 1.0 - ss_res / ss_tot))
        except Exception:
            pass
        return -1.0

    r2_fut = _rollout_r2(t_future, x0_future, X_true_future)
    r2_ic2 = _rollout_r2(t_ic2, x0_ic2, X_true_ic2) if (t_ic2 is not None and x0_ic2 is not None and X_true_ic2 is not None) else None
    return dict(
        future_r2=float(r2_fut),
        future_r2_90=bool(r2_fut > 0.90),
        future_r2_99=bool(r2_fut > 0.99),
        ic2_r2=float(r2_ic2) if r2_ic2 is not None else None,
        ic2_r2_90=bool(r2_ic2 > 0.90) if r2_ic2 is not None else None,
        ic2_r2_99=bool(r2_ic2 > 0.99) if r2_ic2 is not None else None,
    )
