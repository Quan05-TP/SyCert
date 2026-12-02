"""
lie_symmetry.py — Unified Lie-Group Differential Invariance & Exact Leave-One-Out
Power-Law Factorizer for EvoMINLP-DF v2 (strictly leak-free on (X_tr, y_tr)).
"""
import math
import numpy as np
import sympy as sp
from scipy.interpolate import RBFInterpolator
from scipy.stats import spearmanr


def _round_half_int(val, tol=0.04, max_abs=5.0):
    r2 = round(2.0 * val)
    if abs(2.0 * val - r2) <= 2.0 * tol and 0 < abs(r2) <= int(2 * max_abs):
        return sp.Rational(int(r2), 2)
    return None


def _round_int(val, tol=0.04, max_abs=5.0):
    ri = round(val)
    if abs(val - ri) <= tol and 0 < abs(ri) <= int(max_abs):
        return sp.Integer(int(ri))
    return None


def probe_exact_monomial(X_tr, y_tr, tol=1e-4):
    """
    Phase 0 (<2ms): Test if y = c * prod_j x_j^{p_j} directly in log-log space.
    Works cleanly across 50+ orders of magnitude where raw MSE collapses.
    """
    n, d = X_tr.shape
    abs_y = np.abs(y_tr)
    mask = np.all(np.abs(X_tr) > 1e-300, axis=1) & (abs_y > 1e-300)
    if np.sum(mask) < max(10, int(0.8 * n)):
        return None
    Xm, ym = X_tr[mask], y_tr[mask]
    L_X = np.log(np.abs(Xm))
    L_y = np.log(np.abs(ym))
    A = np.column_stack([np.ones(len(Xm)), L_X])
    coef, _, _, _ = np.linalg.lstsq(A, L_y, rcond=None)
    pred_ly = A @ coef
    ss_res = float(np.sum((L_y - pred_ly) ** 2))
    ss_tot = float(np.sum((L_y - np.mean(L_y)) ** 2)) + 1e-300
    if 1.0 - ss_res / ss_tot < 1.0 - tol:
        return None

    exps = []
    for j in range(d):
        a = float(coef[j + 1])
        if abs(a) < 0.03:
            exps.append(sp.Integer(0))
        else:
            has_neg = bool(np.any(Xm[:, j] < 0))
            r = _round_int(a, tol=0.03, max_abs=6.0) if has_neg else _round_half_int(a, tol=0.03, max_abs=6.0)
            if r is None:
                return None
            exps.append(r)

    if all(e == 0 for e in exps):
        return None

    with np.errstate(all="ignore"):
        prod = np.ones(len(Xm), dtype=float)
        for j, e in enumerate(exps):
            prod = prod * (Xm[:, j] ** float(e))
        if not np.all(np.isfinite(prod)) or np.any(np.abs(prod) < 1e-300):
            return None
        ratios = ym / prod
        c_val = float(np.median(ratios))
        if not math.isfinite(c_val) or abs(c_val) < 1e-300:
            return None
        rel_err = float(np.median(np.abs(ratios - c_val) / (np.abs(c_val) + 1e-300)))
        if rel_err > max(5e-3, tol):
            return None

    x_syms = [sp.Symbol(f"x{j}", real=True) for j in range(d)]
    expr = sp.Float(c_val)
    for j, e in enumerate(exps):
        if e != 0:
            expr = expr * (x_syms[j] ** e)
    return expr


def _build_rbf_features(X_sub, fit_idx):
    """Standardize features using log-coordinates for wide-span positive vars and asinh for wide-span signed vars."""
    cols = []
    for j in range(X_sub.shape[1]):
        col = X_sub[:, j]
        ab = np.abs(col)
        pos_ab = ab[ab > 1e-300]
        span = float(np.max(pos_ab) / (np.min(pos_ab) + 1e-300)) if len(pos_ab) > 0 else 1.0
        if np.all(col > 0) and span > 15.0:
            v = np.log(col)
        elif span > 30.0:
            med = float(np.median(pos_ab)) if len(pos_ab) > 0 else 1.0
            v = np.arcsinh(col / (med + 1e-300))
        else:
            v = col
        cols.append((v - float(np.mean(v[fit_idx]))) / (float(np.std(v[fit_idx])) + 1e-12))
    return np.column_stack(cols)


def _r2_rbf_predict(X_sub, phi, fit_idx, chk_idx):
    if X_sub.shape[1] == 0:
        mu = float(np.mean(phi[fit_idx]))
        ss_res = float(np.sum((phi[chk_idx] - mu) ** 2))
        ss_tot = float(np.sum((phi[chk_idx] - np.mean(phi[chk_idx])) ** 2)) + 1e-300
        return 1.0 - ss_res / ss_tot, float(np.median(np.abs(phi[chk_idx] - mu)))
    Z = _build_rbf_features(X_sub, fit_idx)
    best_r2, best_mae = -1e9, 1e9
    for smooth in (1e-8, 1e-4):
        try:
            rbf = RBFInterpolator(Z[fit_idx], phi[fit_idx], kernel="thin_plate_spline", degree=1, smoothing=smooth)
            p = rbf(Z[chk_idx])
            if not np.all(np.isfinite(p)):
                continue
            ss_res = float(np.sum((phi[chk_idx] - p) ** 2))
            ss_tot = float(np.sum((phi[chk_idx] - np.mean(phi[chk_idx])) ** 2)) + 1e-300
            r2 = 1.0 - ss_res / ss_tot
            mae = float(np.median(np.abs(phi[chk_idx] - p)))
            if r2 > best_r2:
                best_r2, best_mae = r2, mae
            if r2 > 0.999:
                break
        except Exception:
            continue
    return best_r2, best_mae


def discover_lie_reduction(X_tr, y_tr, var_units=None, seed=42):
    """
    Unified Exact Leave-One-Out Power-Law Factorizer + Lie-Group Differential Invariance Reducer.
    Operates strictly on (X_tr, y_tr). Zero leakage.
    Returns reduction plan dict or None.
    """
    n, d = X_tr.shape
    if d < 2 or d > 10 or n < max(40, 4 * d + 8):
        return None

    rng = np.random.default_rng(seed)
    y_med_all = float(np.median(np.abs(y_tr[np.abs(y_tr) > 1e-300]))) if np.any(np.abs(y_tr) > 1e-300) else 1.0
    mask = (np.abs(y_tr) > 1e-30 * y_med_all) & np.all(np.abs(X_tr) > 1e-30, axis=1)
    if np.sum(mask) < max(40, int(0.75 * n)):
        return None
    Xm, ym = X_tr[mask], y_tr[mask]
    nm = len(Xm)
    perm = rng.permutation(nm)
    n_fit = min(320, int(0.75 * nm))
    fit_idx = perm[:n_fit]
    chk_idx = perm[n_fit:min(nm, n_fit + 160)]
    if len(chk_idx) < 15:
        return None

    # ------------------------------------------------------------------
    # Stage A: Iterative Exact Leave-One-Out Power-Law Factorization
    #   Tests if y_cur = x_j^{p_j} * g(x_{-j}) by verifying that y_cur / x_j^{p_j}
    #   becomes strictly independent of x_j (both held-out RBF & Spearman rank!).
    # ------------------------------------------------------------------
    factored = {}
    y_cur = ym.copy()
    active = list(range(d))
    tags = []

    for _pass in range(min(d, 6)):
        if len(active) <= 1:
            break
        ly = np.log(np.abs(y_cur))
        lx = np.log(np.abs(Xm[:, active]))
        A = np.column_stack([np.ones(nm), lx])
        beta, _, _, _ = np.linalg.lstsq(A, ly, rcond=None)

        cands = []
        for idx_a, j in enumerate(active):
            b = float(beta[idx_a + 1])
            has_neg = bool(np.any(Xm[:, j] < 0))
            if has_neg:
                ri = round(b)
                err = abs(b - ri)
                if err < 0.16 and 0 < abs(ri) <= 5:
                    cands.append((err, j, sp.Integer(int(ri))))
            else:
                r2 = round(2 * b)
                err = abs(b - r2 / 2.0)
                if err < 0.16 and 0 < abs(r2) <= 10:
                    cands.append((err, j, sp.Rational(int(r2), 2)))
        cands.sort(key=lambda t: t[0])

        accepted_any = False
        for _, j, p_rat in cands:
            if j not in active or len(active) <= 1:
                continue
            with np.errstate(all="ignore"):
                y_div = y_cur / (Xm[:, j] ** float(p_rat))
            if not np.all(np.isfinite(y_div)) or np.any(np.abs(y_div) < 1e-300):
                continue

            # Trivial constant check (remaining function collapsed to constant!)
            med_d = float(np.median(y_div))
            if float(np.median(np.abs(y_div - med_d))) / (abs(med_d) + 1e-300) < 1e-3:
                factored[j] = p_rat
                y_cur = y_div
                active.remove(j)
                accepted_any = True
                continue

            phi_div = np.log(np.abs(y_div))
            phi_s = (phi_div - float(np.mean(phi_div[fit_idx]))) / (float(np.std(phi_div[fit_idx])) + 1e-12)
            others = [k for k in active if k != j]

            r2_with, mae_with = _r2_rbf_predict(Xm[:, active], phi_s, fit_idx, chk_idx)
            r2_wo, mae_wo = _r2_rbf_predict(Xm[:, others], phi_s, fit_idx, chk_idx)
            rho_after = abs(float(spearmanr(phi_div, np.log(np.abs(Xm[:, j]))).statistic))
            if not math.isfinite(rho_after):
                rho_after = 1.0

            # Acceptance: either ultra-high held-out R2 with non-degrading drop, OR strict R2/MAE improvement + zero Spearman!
            ok_high = (r2_wo >= r2_with - 0.003) and (mae_wo <= mae_with * 1.05) and (r2_wo > 0.90 or mae_wo < 0.03)
            ok_pole = (r2_wo >= r2_with + 0.008) and (mae_wo <= mae_with * 0.98) and (rho_after < 0.09) and (r2_wo > 0.65)
            if not (ok_high or ok_pole):
                continue

            # Verify sign independence when x_j can be negative (avoid factoring |x_j|^odd if sign doesn't cancel)
            if np.any(Xm[:, j] < 0):
                sgn_div = np.sign(y_div)
                if np.std(sgn_div) > 1e-6:
                    r2_sw, _ = _r2_rbf_predict(Xm[:, active], sgn_div, fit_idx, chk_idx)
                    r2_swo, _ = _r2_rbf_predict(Xm[:, others], sgn_div, fit_idx, chk_idx)
                    if r2_swo < r2_sw - 0.05:
                        continue

            factored[j] = p_rat
            y_cur = y_div
            active = others
            accepted_any = True
        if not accepted_any:
            break

    if factored:
        tags.append(f"pow({len(factored)})")

    x_syms = [sp.Symbol(f"x{j}", real=True) for j in range(d)]
    pref_sym = sp.Integer(1)
    for j, r in factored.items():
        pref_sym = pref_sym * (x_syms[j] ** r)

    # ------------------------------------------------------------------
    # Stage B: Continuous Lie-Group Differential Invariance on Active Vars
    #   Translation (x_i - x_j) -> Trans-Rotation ((x_i-x_j)^2 + ...) -> Direct Rotation (x_i^2 + x_j^2) -> Scale Ratio/Prod
    # ------------------------------------------------------------------
    used = set()
    reduced_exprs = []
    reduced_units = [] if var_units is not None else None
    best_surr_r2 = 0.0

    def _same_unit(i, j):
        if var_units is None:
            return True
        return bool(np.allclose(var_units[i], var_units[j], atol=1e-9))

    if len(active) >= 2:
        X_act = Xm[:, active]
        da = len(active)
        skew_c = float(np.max(np.abs(y_cur)) / (np.median(np.abs(y_cur)) + 1e-300))
        phi_cands = []
        if skew_c > 25.0:
            phi_cands.append(("log", np.log(np.abs(y_cur))))
        phi_cands.append(("raw", y_cur))
        # Also test y_cur^2 when y_cur >= 0 (smooths sqrt cusps like I.8.14: sqrt((x1-x0)^2 + (x3-x2)^2)!)
        if np.all(y_cur > 0) and skew_c <= 25.0:
            phi_cands.append(("sq", y_cur ** 2))

        x_med = np.median(X_act[fit_idx], axis=0)
        x_sc = np.std(X_act[fit_idx], axis=0) + 1e-12
        Za = (X_act - x_med) / x_sc

        best_rbf = None
        for _, ph in phi_cands:
            ph_s = float(np.std(ph[fit_idx]))
            if not math.isfinite(ph_s) or ph_s < 1e-12:
                continue
            ph_n = (ph - float(np.mean(ph[fit_idx]))) / ph_s
            for sm in (1e-8, 1e-5, 1e-3):
                try:
                    rbf = RBFInterpolator(Za[fit_idx], ph_n[fit_idx], kernel="thin_plate_spline", degree=2, smoothing=sm)
                    p = rbf(Za[chk_idx])
                    if not np.all(np.isfinite(p)):
                        continue
                    r2 = 1.0 - float(np.sum((ph_n[chk_idx] - p) ** 2)) / (float(np.sum((ph_n[chk_idx] - np.mean(ph_n[chk_idx])) ** 2)) + 1e-300)
                    if r2 > best_surr_r2:
                        best_surr_r2, best_rbf = r2, rbf
                    if r2 > 0.9995:
                        break
                except Exception:
                    continue
            if best_surr_r2 > 0.9995:
                break

        if best_rbf is not None and best_surr_r2 > 0.94:
            inv_tol = 0.055 if best_surr_r2 > 0.995 else 0.035
            Zev = Za[chk_idx[:64]]
            Xev = X_act[chk_idx[:64]]
            G = np.zeros((len(Zev), da))
            h = 1e-4
            for k in range(da):
                Zp, Zm = Zev.copy(), Zev.copy()
                Zp[:, k] += h
                Zm[:, k] -= h
                G[:, k] = (best_rbf(Zp) - best_rbf(Zm)) / (2.0 * h * x_sc[k])
            gn = [float(np.linalg.norm(G[:, k])) for k in range(da)]

            # 1) Translational symmetry: (d_a + d_b) f == 0 => x_i - x_j
            tpairs = []
            for a in range(da):
                if a in used or gn[a] < 1e-9:
                    continue
                best_b, best_s = None, inv_tol
                for b in range(a + 1, da):
                    if b in used or gn[b] < 1e-9 or not _same_unit(active[a], active[b]):
                        continue
                    sc = float(np.linalg.norm(G[:, a] + G[:, b])) / (gn[a] + gn[b] + 1e-300)
                    if sc < best_s:
                        best_s, best_b = sc, b
                if best_b is not None:
                    used.add(a)
                    used.add(best_b)
                    tpairs.append((a, best_b))

            # Check rotational invariance among translated differences: (x_i - x_j)^2 + (x_k - x_l)^2 (+ ...)
            if len(tpairs) >= 2:
                u_vals = [Xev[:, a] - Xev[:, b] for a, b in tpairs]
                u_grads = [0.5 * (G[:, a] - G[:, b]) for a, b in tpairs]
                rot_u_used = set()
                for ia in range(len(tpairs)):
                    if ia in rot_u_used:
                        continue
                    grp = [ia]
                    for ib in range(ia + 1, len(tpairs)):
                        if ib in rot_u_used or not _same_unit(active[tpairs[ia][0]], active[tpairs[ib][0]]):
                            continue
                        lhs = u_vals[ib] * u_grads[ia] - u_vals[ia] * u_grads[ib]
                        den = float(np.linalg.norm(u_vals[ib] * u_grads[ia]) + np.linalg.norm(u_vals[ia] * u_grads[ib])) + 1e-300
                        if float(np.linalg.norm(lhs)) / den < inv_tol * 1.4:
                            grp.append(ib)
                    if len(grp) >= 2:
                        for g in grp:
                            rot_u_used.add(g)
                        reduced_exprs.append(sum((x_syms[active[tpairs[g][0]]] - x_syms[active[tpairs[g][1]]]) ** 2 for g in grp))
                        if reduced_units is not None:
                            reduced_units.append(2.0 * np.asarray(var_units[active[tpairs[grp[0]][0]]], dtype=float))
                        tags.append(f"trans_rot({len(grp)}D)")
                    else:
                        rot_u_used.add(ia)
                        a, b = tpairs[ia]
                        reduced_exprs.append(x_syms[active[a]] - x_syms[active[b]])
                        if reduced_units is not None:
                            reduced_units.append(np.asarray(var_units[active[a]], dtype=float))
                        tags.append("trans")
            else:
                for a, b in tpairs:
                    reduced_exprs.append(x_syms[active[a]] - x_syms[active[b]])
                    if reduced_units is not None:
                        reduced_units.append(np.asarray(var_units[active[a]], dtype=float))
                    tags.append("trans")

            # 2) Direct rotational / Euclidean norm symmetry: x_i^2 + x_j^2 (+ x_k^2)
            for a in range(da):
                if a in used or gn[a] < 1e-9:
                    continue
                grp = [a]
                for b in range(a + 1, da):
                    if b in used or gn[b] < 1e-9 or not _same_unit(active[a], active[b]):
                        continue
                    lhs = Xev[:, b] * G[:, a] - Xev[:, a] * G[:, b]
                    den = float(np.linalg.norm(Xev[:, b] * G[:, a]) + np.linalg.norm(Xev[:, a] * G[:, b])) + 1e-300
                    if float(np.linalg.norm(lhs)) / den < inv_tol:
                        grp.append(b)
                if len(grp) >= 2:
                    for g in grp:
                        used.add(g)
                    reduced_exprs.append(sum(x_syms[active[g]] ** 2 for g in grp))
                    if reduced_units is not None:
                        reduced_units.append(2.0 * np.asarray(var_units[active[grp[0]]], dtype=float))
                    tags.append(f"rot({len(grp)}D)")

            # 3) Scale-ratio / product invariance (unitless mode only; Buckingham-Pi handles units!)
            if var_units is None:
                for a in range(da):
                    if a in used or gn[a] < 1e-9:
                        continue
                    best_b, best_kind, best_s = None, None, min(inv_tol, 0.04)
                    xa_ga = Xev[:, a] * G[:, a]
                    na = float(np.linalg.norm(xa_ga))
                    for b in range(a + 1, da):
                        if b in used or gn[b] < 1e-9:
                            continue
                        xb_gb = Xev[:, b] * G[:, b]
                        nb = float(np.linalg.norm(xb_gb))
                        den = na + nb + 1e-300
                        if np.all(np.abs(X_tr[:, active[b]]) > 1e-12):
                            sr = float(np.linalg.norm(xa_ga + xb_gb)) / den
                            if sr < best_s:
                                best_s, best_b, best_kind = sr, b, "ratio"
                        sp_ = float(np.linalg.norm(xa_ga - xb_gb)) / den
                        if sp_ < best_s:
                            best_s, best_b, best_kind = sp_, b, "prod"
                    if best_b is not None:
                        used.add(a)
                        used.add(best_b)
                        if best_kind == "ratio":
                            reduced_exprs.append(x_syms[active[a]] / x_syms[active[best_b]])
                        else:
                            reduced_exprs.append(x_syms[active[a]] * x_syms[active[best_b]])
                        tags.append(best_kind)

    # Append remaining untouched active variables
    for a, j in enumerate(active):
        if a not in used:
            reduced_exprs.append(x_syms[j])
            if reduced_units is not None:
                reduced_units.append(np.asarray(var_units[j], dtype=float))

    if len(reduced_exprs) >= d and pref_sym == 1:
        return None

    pref_fn = sp.lambdify(x_syms, pref_sym, modules=["numpy"])
    red_fns = [sp.lambdify(x_syms, re, modules=["numpy"]) for re in reduced_exprs]

    def transform(X, y=None):
        args = [X[:, j] for j in range(d)]
        with np.errstate(all="ignore"):
            P = np.asarray(pref_fn(*args), dtype=float)
            if P.ndim == 0:
                P = np.full(X.shape[0], float(P))
            if len(red_fns) > 0:
                Xr = np.column_stack([np.asarray(fn(*args), dtype=float) for fn in red_fns])
            else:
                Xr = np.zeros((X.shape[0], 0))
            yr = (y / P) if y is not None else None
        return Xr, yr, P

    def lift(expr_red):
        if expr_red is None:
            return None
        subs = {sp.Symbol(f"x{m}", real=True): reduced_exprs[m] for m in range(len(reduced_exprs))}
        return pref_sym * expr_red.xreplace(subs)

    Xr_tr, yr_tr, P_tr = transform(X_tr, y_tr)
    if not np.all(np.isfinite(P_tr)) or np.any(np.abs(P_tr) < 1e-300):
        return None
    if Xr_tr.shape[1] > 0 and not np.all(np.isfinite(Xr_tr)):
        return None
    if not np.all(np.isfinite(yr_tr)):
        return None

    pref_unit = None
    if var_units is not None:
        pref_unit = np.zeros(len(var_units[0]), dtype=float)
        for j, r in factored.items():
            pref_unit += float(r) * np.asarray(var_units[j], dtype=float)

    return {
        "pref_sym": pref_sym,
        "reduced_exprs": reduced_exprs,
        "num_red": len(reduced_exprs),
        "reduced_units": np.array(reduced_units) if (reduced_units is not None and len(reduced_units) > 0) else None,
        "pref_unit": pref_unit,
        "transform": transform,
        "lift": lift,
        "surr_r2": best_surr_r2,
        "desc": "+".join(tags),
    }
