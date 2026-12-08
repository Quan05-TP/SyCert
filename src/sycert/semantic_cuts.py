"""Exact joint-sample semantic cuts, MVT pair-difference propagation, and interval-ray bounds.

All verification primitives operate over exact rationals (Fraction) and 110-bit outward-rounded
mpmath intervals via loss_bounds.interval_op, so every returned lower bound and domain-conflict
certificate is solver-independent and replayable offline.
"""

from __future__ import annotations

from fractions import Fraction as F
import math

import numpy as np

if __package__:
    from . import loss_bounds as lb, typed_grammar as tg
else:
    import loss_bounds as lb
    import typed_grammar as tg

INF = lb.INF
_IV_CAP = F(1 << 512)
_Q64 = 1 << 64


def _widen_lo(v):
    """Exact sound outward lower rounding keeping numerator/denominator compact for JSON replay."""
    if v in (-INF, INF):
        return v
    if v < -_IV_CAP:
        return -INF
    if v > _IV_CAP:
        return _IV_CAP
    if v.denominator.bit_length() > 256 or v.numerator.bit_length() > 512:
        return F((v.numerator * _Q64) // v.denominator, _Q64)
    return v


def _widen_hi(v):
    """Exact sound outward upper rounding: -_widen_lo(-v) >= v."""
    return -_widen_lo(-v)


def _widen_iv(iv):
    return (_widen_lo(iv[0]), _widen_hi(iv[1]))


def _widen_box(box):
    if box is None:
        return None
    return lb.IntervalBox(
        tuple(_widen_lo(a) for a in box.lower),
        tuple(_widen_hi(b) for b in box.upper),
    )


# ------------------------------------------------------------------------------
# Exact Outward-Rounded Interval Primitives & Derivatives
# ------------------------------------------------------------------------------
def iv_hull(a, b):
    return (min(a[0], b[0]), max(a[1], b[1]))


def iv_inter(a, b):
    lo = max(a[0], b[0])
    hi = min(a[1], b[1])
    return None if lo > hi else (lo, hi)


def iv_abs_max(a):
    lo, hi = a
    if lo == -INF or hi == INF:
        return INF
    return max(abs(lo), abs(hi))


def iv_dist_zero(a):
    """Exact guaranteed lower bound on |x| for all x in [lo, hi]."""
    lo, hi = a
    if lo > 0:
        return lo
    if hi < 0:
        return -hi
    return F(0)


def iv_add(a, b):
    lo = -INF if (a[0] == -INF or b[0] == -INF) else a[0] + b[0]
    hi = INF if (a[1] == INF or b[1] == INF) else a[1] + b[1]
    return (lo, hi)


def iv_sub(a, b):
    return iv_add(a, (-b[1], -b[0]))


def iv_mul(a, b):
    """Exact interval product preserving zero annihilation and sign monotonicity."""
    if a == (0, 0) or b == (0, 0):
        return (F(0), F(0))
    al, ah = a
    bl, bh = b
    if -INF in (al, ah, bl, bh) or INF in (al, ah, bl, bh):
        if (al >= 0 and bl >= 0) or (ah <= 0 and bh <= 0):
            return (F(0), INF)
        if (al >= 0 and bh <= 0) or (ah <= 0 and bl >= 0):
            return (-INF, F(0))
        return (-INF, INF)
    vals = (al * bl, al * bh, ah * bl, ah * bh)
    return (min(vals), max(vals))


def iv_div(a, b):
    """Exact interval quotient; returns None only when b is identically 0."""
    bl, bh = b
    if bl == 0 and bh == 0:
        return None
    if bl <= 0 <= bh:
        return (-INF, INF)
    if a == (0, 0):
        return (F(0), F(0))
    al, ah = a
    if -INF in (al, ah, bl, bh) or INF in (al, ah, bl, bh):
        if (al >= 0 and bl > 0) or (ah <= 0 and bh < 0):
            return (F(0), INF)
        if (al >= 0 and bh < 0) or (ah <= 0 and bl > 0):
            return (-INF, F(0))
        return (-INF, INF)
    vals = (al / bl, al / bh, ah / bl, ah / bh)
    return (min(vals), max(vals))


def iv_unary_deriv(op, h):
    """Exact outward-rounded enclosure of phi'(xi) over xi in h intersect dom(phi).

    Returns None when h intersect dom(phi) is empty.
    """
    hl, hh = h
    if op == "sin":
        return lb.interval_op("cos", h)
    if op == "cos":
        s = lb.interval_op("sin", h)
        return (-s[1], -s[0])
    if op == "exp":
        return lb.interval_op("exp", h)
    if op == "log":
        if hh <= 0:
            return None
        lo = F(0) if hh == INF else F(1) / lb.rational(hh)
        hi = INF if hl <= 0 else F(1) / lb.rational(hl)
        return (lo, hi)
    if op == "sqrt":
        if hh < 0:
            return None
        if hh == 0:
            return (F(0), INF)
        lo = F(0) if hh == INF else F(1) / (2 * lb.interval_op("sqrt", (hh, hh))[1])
        hi = INF if hl <= 0 else F(1) / (2 * lb.interval_op("sqrt", (hl, hl))[0])
        return (lo, hi)
    if op == "sq":
        lo = -INF if hl == -INF else 2 * lb.rational(hl)
        hi = INF if hh == INF else 2 * lb.rational(hh)
        return (lo, hi)
    return (-INF, INF)


# ------------------------------------------------------------------------------
# 1. Joint-Sample Multi-Layer Interval Propagation, DAG Boxes, and MUS Extraction
# ------------------------------------------------------------------------------
def propagate_dag_boxes(dag, X_block, const_domain):
    """Bottom-up O(|E| * n_I) exact joint-sample interval propagation on H_{B,D}.

    Returns:
      state_boxes: dict {state: IntervalBox} (exact rational / 110-bit outward intervals)
      infeasible_edges: frozenset of hyperedge IDs provably domain-infeasible on X_block
    """
    X = np.asarray(X_block)
    n = len(X)
    cmin, cmax = lb.rational(const_domain[0]), lb.rational(const_domain[1])
    x_cols = [tuple(map(lb.rational, X[:, j])) for j in range(X.shape[1])]
    cst_box = lb.IntervalBox((cmin,) * n, (cmax,) * n)

    states = [s for s in dag.outgoing if s is not None]
    states.sort(key=lambda s: (s.size, s.depth, s.start))
    state_boxes = {}
    infeasible_edges = set()

    for s in states:
        s_lo, s_hi = None, None
        for eid in dag.outgoing[s]:
            e = dag.edges[eid]
            op = e.op
            if not e.children:
                box = cst_box if op == "cst" else lb.IntervalBox(x_cols[int(op[1:])], x_cols[int(op[1:])])
            else:
                if any(c not in state_boxes for c in e.children):
                    infeasible_edges.add(eid)
                    continue
                box = _widen_box(lb._box_op(op, [state_boxes[c] for c in e.children], strict=False))
                if box is None:
                    infeasible_edges.add(eid)
                    continue
            if s_lo is None:
                s_lo, s_hi = list(box.lower), list(box.upper)
            else:
                for i in range(n):
                    if box.lower[i] < s_lo[i]:
                        s_lo[i] = box.lower[i]
                    if box.upper[i] > s_hi[i]:
                        s_hi[i] = box.upper[i]
        if s_lo is not None:
            state_boxes[s] = lb.IntervalBox(tuple(s_lo), tuple(s_hi))

    r_lo, r_hi = None, None
    for eid in dag.outgoing[None]:
        c = dag.edges[eid].children[0]
        if c not in state_boxes:
            infeasible_edges.add(eid)
            continue
        box = state_boxes[c]
        if r_lo is None:
            r_lo, r_hi = list(box.lower), list(box.upper)
        else:
            for i in range(n):
                if box.lower[i] < r_lo[i]:
                    r_lo[i] = box.lower[i]
                if box.upper[i] > r_hi[i]:
                    r_hi[i] = box.upper[i]
    if r_lo is not None:
        state_boxes[None] = lb.IntervalBox(tuple(r_lo), tuple(r_hi))
    return state_boxes, frozenset(infeasible_edges)


def joint_tree_box(tree, X_block, const_domain, domains=None, state_boxes=None):
    """Exact joint-sample row-wise IntervalBox enclosing every completion of `tree` over const_domain.

    Returns IntervalBox or None if provably domain-infeasible on at least one row i in X_block.
    """
    X = np.asarray(X_block)
    n = len(X)
    cmin, cmax = lb.rational(const_domain[0]), lb.rational(const_domain[1])
    it = iter(domains) if domains is not None else None

    def visit(t):
        if isinstance(t, tg.Hole):
            if state_boxes is not None:
                return state_boxes.get(t.state)
            return lb.IntervalBox.full(n)
        op = t[0]
        if len(t) == 1:
            if op == "cst":
                lo, hi = next(it) if it is not None else (cmin, cmax)
                lo, hi = lb.rational(lo), lb.rational(hi)
                return lb.IntervalBox((lo,) * n, (hi,) * n)
            col = tuple(map(lb.rational, X[:, int(op[1:])]))
            return lb.IntervalBox(col, col)
        children = [visit(c) for c in t[1:]]
        if any(c is None for c in children):
            return None
        return _widen_box(lb._box_op(op, children, strict=False))

    return visit(tree)


def extract_mus_path(tree, X_block, const_domain, domains=None, state_boxes=None):
    """Identify the deepest minimal unsatisfiable subtree (MUS) causing a domain conflict.

    Returns (mus_path, conflict_row) if `tree` is provably domain-infeasible, else None.
    """
    X = np.asarray(X_block)
    n = len(X)
    cmin, cmax = lb.rational(const_domain[0]), lb.rational(const_domain[1])

    def visit(t, path):
        if isinstance(t, tg.Hole):
            box = state_boxes.get(t.state) if state_boxes is not None else lb.IntervalBox.full(n)
            if box is None:
                return None, (path, 0)
            return box, None
        op = t[0]
        if len(t) == 1:
            if op == "cst":
                return lb.IntervalBox((cmin,) * n, (cmax,) * n), None
            col = tuple(map(lb.rational, X[:, int(op[1:])]))
            return lb.IntervalBox(col, col), None
        cboxes = []
        for idx, ch in enumerate(t[1:], 1):
            cb, mus = visit(ch, path + (idx,))
            if mus is not None:
                return None, mus
            cboxes.append(cb)
        # Check row by row to locate exact witness row i
        rows = []
        for i in range(n):
            args = [(b.lower[i], b.upper[i]) for b in cboxes]
            r = lb.interval_op(op, *args, strict=False)
            if r is None:
                return None, (path, i)
            rows.append(r)
        lo, hi = zip(*rows)
        return lb.IntervalBox(lo, hi), None

    _, mus = visit(tree, ())
    return mus


# ------------------------------------------------------------------------------
# 2. Exact Mean-Value-Theorem (MVT) Pair-Difference Propagation
# ------------------------------------------------------------------------------
def mvt_pair_difference(tree, X_pair, const_domain, domains=None, state_boxes=None, pair_rows=None):
    """Simultaneously propagate exact (V_i, V_j, D_{i,j}) using Mean-Value-Theorem differentiation.

    Returns exact Fraction/INF interval (d_lo, d_hi) enclosing f_T(x_i; theta) - f_T(x_j; theta)
    for all domain-feasible completions, or None if provably domain-infeasible on row i or j.
    """
    if len(X_pair) != 2:
        raise ValueError("Expected two sample rows")
    xi = tuple(map(lb.rational, X_pair[0]))
    xj = tuple(map(lb.rational, X_pair[1]))
    cbox = (lb.rational(const_domain[0]), lb.rational(const_domain[1]))
    it = iter(domains) if domains is not None else None

    def visit(t):
        if isinstance(t, tg.Hole):
            if state_boxes is not None and pair_rows is not None:
                sb = state_boxes.get(t.state)
                if sb is None:
                    return None
                r0, r1 = pair_rows
                vi = (sb.lower[r0], sb.upper[r0])
                vj = (sb.lower[r1], sb.upper[r1])
                return vi, vj, iv_sub(vi, vj)
            return (-INF, INF), (-INF, INF), (-INF, INF)
        op = t[0]
        if len(t) == 1:
            if op == "cst":
                box = next(it) if it is not None else cbox
                box = (lb.rational(box[0]), lb.rational(box[1]))
                return box, box, (F(0), F(0))
            j_col = int(op[1:])
            vi, vj = xi[j_col], xj[j_col]
            d = vi - vj
            return (vi, vi), (vj, vj), (d, d)
        if len(t) == 2:
            r = visit(t[1])
            if r is None:
                return None
            vi, vj, d = r
            ovi = lb.interval_op(op, vi)
            ovj = lb.interval_op(op, vj)
            if ovi is None or ovj is None:
                return None
            ovi, ovj = _widen_iv(ovi), _widen_iv(ovj)
            d_dir = iv_sub(ovi, ovj)
            if d == (0, 0):
                return ovi, ovj, (F(0), F(0))
            h = iv_hull(vi, vj)
            if op in ("sqrt", "log"):
                h = (max(F(0), h[0]), h[1])
            deriv = iv_unary_deriv(op, h)
            if deriv is None:
                return None
            deriv = _widen_iv(deriv)
            d_mvt = iv_mul(deriv, d)
            d_tight = iv_inter(d_dir, d_mvt)
            if d_tight is None:
                return None
            return ovi, ovj, _widen_iv(d_tight)

        r1 = visit(t[1])
        r2 = visit(t[2])
        if r1 is None or r2 is None:
            return None
        vi1, vj1, d1 = r1
        vi2, vj2, d2 = r2
        if op == "+":
            return iv_add(vi1, vi2), iv_add(vj1, vj2), iv_add(d1, d2)
        if op == "-":
            return iv_sub(vi1, vi2), iv_sub(vj1, vj2), iv_sub(d1, d2)
        if op == "*":
            ovi, ovj = _widen_iv(iv_mul(vi1, vi2)), _widen_iv(iv_mul(vj1, vj2))
            d_dir = iv_sub(ovi, ovj)
            d_p1 = iv_add(iv_mul(vi1, d2), iv_mul(vj2, d1))
            d_p2 = iv_add(iv_mul(vj1, d2), iv_mul(vi2, d1))
            d_t = iv_inter(d_dir, d_p1)
            if d_t is not None:
                d_t = iv_inter(d_t, d_p2)
            if d_t is None:
                return None
            return ovi, ovj, _widen_iv(d_t)
        if op == "/":
            ovi, ovj = iv_div(vi1, vi2), iv_div(vj1, vj2)
            if ovi is None or ovj is None:
                return None
            ovi, ovj = _widen_iv(ovi), _widen_iv(ovj)
            d_dir = iv_sub(ovi, ovj)
            denom = iv_mul(vi2, vj2)
            d_t = d_dir
            if denom is not None and not (denom[0] <= 0 <= denom[1]):
                num1 = iv_sub(iv_mul(vj2, d1), iv_mul(vj1, d2))
                num2 = iv_sub(iv_mul(vi2, d1), iv_mul(vi1, d2))
                q1 = iv_div(num1, denom)
                q2 = iv_div(num2, denom)
                if q1 is not None:
                    d_t = iv_inter(d_t, q1)
                if d_t is not None and q2 is not None:
                    d_t = iv_inter(d_t, q2)
            if d_t is None:
                return None
            return ovi, ovj, _widen_iv(d_t)
        raise ValueError(f"Unknown operator {op}")

    res = visit(tree)
    if it is not None and next(it, None) is not None:
        raise ValueError("Too many parameter domains")
    return None if res is None else res[2]


_MVT_PAIR_CACHE = {}


def select_mvt_pairs(tree, X, y, max_pairs=20):
    """Deterministically select disjoint row pairs maximizing MVT / monotonicity violation on X."""
    n, d = X.shape
    if n < 2:
        return []
    vars_used = set()
    has_hole = False

    def scan(t):
        nonlocal has_hole
        if isinstance(t, tg.Hole):
            has_hole = True
            return
        if len(t) == 1:
            if t[0].startswith("x"):
                vars_used.add(int(t[0][1:]))
            return
        for c in t[1:]:
            scan(c)

    scan(tree)
    cache_key = (
        X.shape,
        float(X[0, 0]),
        float(y[0]),
        float(y[-1]),
        has_hole,
        tuple(sorted(vars_used)),
        int(max_pairs),
    )
    cached = _MVT_PAIR_CACHE.get(cache_key)
    if cached is not None:
        return cached
    m = min(n, 96)
    Xm, ym = X[:m], y[:m]

    if not has_hole and vars_used and len(vars_used) < d:
        cols = sorted(vars_used)
        Z = Xm[:, cols]
        Z_s = (Z - np.mean(Z, axis=0)) / (np.std(Z, axis=0) + 1e-12)
        dist_z = np.linalg.norm(Z_s[:, None, :] - Z_s[None, :, :], axis=2)
        diff_y = np.abs(ym[:, None] - ym[None, :])
        np.fill_diagonal(dist_z, 1e9)
        scores = diff_y / (dist_z + 0.03)
    elif d >= 2 and not has_hole and vars_used == {0, 1}:
        ratio = Xm[:, 0] / np.where(np.abs(Xm[:, 1]) > 1e-9, Xm[:, 1], 1.0)
        rs = (ratio - np.mean(ratio)) / (np.std(ratio) + 1e-12)
        dist_z = np.abs(rs[:, None] - rs[None, :])
        diff_y = np.abs(ym[:, None] - ym[None, :])
        np.fill_diagonal(dist_z, 1e9)
        scores = diff_y / (dist_z + 0.03)
    else:
        Z_s = (Xm - np.mean(Xm, axis=0)) / (np.std(Xm, axis=0) + 1e-12)
        dist_z = np.linalg.norm(Z_s[:, None, :] - Z_s[None, :, :], axis=2)
        diff_y = np.abs(ym[:, None] - ym[None, :])
        np.fill_diagonal(dist_z, 1e9)
        scores = diff_y / (dist_z + 0.05)

    order = np.argsort(scores.ravel())[::-1]
    used = set()
    pairs = []
    for fi in order:
        i, j = divmod(int(fi), m)
        if i < j and i not in used and j not in used:
            used.add(i)
            used.add(j)
            pairs.append([i, j])
            if len(pairs) >= max_pairs:
                break
    if len(_MVT_PAIR_CACHE) > 256:
        _MVT_PAIR_CACHE.clear()
    _MVT_PAIR_CACHE[cache_key] = pairs
    return pairs


def mvt_multi_pair_bound(tree, X, y, pairs, loss_type, const_domain, domains=None, huber_kappa=1):
    """Exact certified mean loss lower bound summing Theorem 2 Part 4 over disjoint MVT pairs."""
    if loss_type not in ("mse", "l1", "huber"):
        raise ValueError("MVT pair bound requires unscaled mse, l1, or huber loss")
    used = set()
    total = F(0)
    parts = []
    for pair in pairs:
        if len(pair) != 2 or type(pair[0]) is not int or type(pair[1]) is not int:
            raise ValueError("Invalid pair indices")
        i, j = pair
        if not (0 <= i < j < len(y)) or i in used or j in used:
            raise ValueError("Pairs must be strictly ordered and pairwise disjoint")
        used.add(i)
        used.add(j)
        diff = mvt_pair_difference(tree, X[[i, j]], const_domain, domains=domains)
        val = INF if diff is None else lb.pair_difference_bound(diff, y[i], y[j], loss_type, huber_kappa)
        parts.append(
            {
                "rows": [i, j],
                "difference": None if diff is None else list(map(str, diff)),
                "sum_loss": str(val),
            }
        )
        if val == INF:
            return INF, parts
        total += val
    return total / len(y), parts


# ------------------------------------------------------------------------------
# 3. Exact Interval-Ray & Interval-Affine 2- / 3-Point Projections
# ------------------------------------------------------------------------------
def _is_param_free(tree):
    if isinstance(tree, tg.Hole):
        return False
    if len(tree) == 1:
        return tree[0] != "cst"
    return all(_is_param_free(c) for c in tree[1:])


def _is_const_only(tree):
    """True iff `tree` is a complete subtree containing zero variable leaves (depends only on constants)."""
    if isinstance(tree, tg.Hole):
        return False
    if len(tree) == 1:
        return tree[0] == "cst"
    return all(_is_const_only(c) for c in tree[1:])


def decompose_interval_ray(tree):
    """Detect whether a complete AST has exact form:
      ("ray", g_tree)    representing alpha(theta) * g(x)   (alpha in R)
      ("affine", g_tree) representing alpha(theta) * g(x) + beta(theta)  (alpha, beta in R)
    where g_tree is completely parameter-free and alpha, beta are arbitrary constant-only subtrees.
    Returns None if not in either form.
    """
    if isinstance(tree, tg.Hole) or len(tree) == 1:
        return None
    op = tree[0]
    if op == "*" and len(tree) == 3:
        a, b = tree[1], tree[2]
        if _is_const_only(a) and _is_param_free(b):
            return ("ray", b)
        if _is_const_only(b) and _is_param_free(a):
            return ("ray", a)
    if op == "/" and len(tree) == 3:
        a, b = tree[1], tree[2]
        if _is_const_only(b) and _is_param_free(a):
            return ("ray", a)
        if _is_const_only(a) and _is_param_free(b):
            return ("ray", ("/", ("cst_one",), b))
    if op in ("+", "-") and len(tree) == 3:
        a, b = tree[1], tree[2]
        if _is_const_only(a):
            if _is_param_free(b):
                return ("affine", b)
            sub = decompose_interval_ray(b)
            if sub is not None and sub[0] == "ray":
                return ("affine", sub[1])
        if _is_const_only(b):
            if _is_param_free(a):
                return ("affine", a)
            sub = decompose_interval_ray(a)
            if sub is not None and sub[0] == "ray":
                return ("affine", sub[1])
    return None


def _eval_param_free_box(g_tree, X_sub):
    """Evaluate a parameter-free core g(x) (including special 1/h form) to 110-bit IntervalBox."""
    n = len(X_sub)
    if g_tree[0] == "/" and len(g_tree) == 3 and g_tree[1] == ("cst_one",):
        denom = lb.parameter_box(g_tree[2], X_sub, ())
        if denom is None:
            return None
        one = lb.IntervalBox((F(1),) * n, (F(1),) * n)
        return lb._box_op("/", [one, denom], strict=False)
    return lb.parameter_box(g_tree, X_sub, ())


def _dual_linear_comb_bound(gamma, max_coeffs, loss_type, huber_kappa):
    """Exact lower bound on sum_k ell(e_k) given |sum_k c_k e_k| >= gamma and |c_k| <= max_coeffs[k]."""
    if gamma <= 0:
        return F(0)
    s2 = sum(m * m for m in max_coeffs)
    m_inf = max(max_coeffs)
    if s2 == 0 or s2 == INF or m_inf == 0 or m_inf == INF:
        return F(0)
    if loss_type == "mse":
        return (gamma * gamma) / s2
    if loss_type == "l1":
        return gamma / m_inf
    if loss_type == "huber":
        k = lb.rational(huber_kappa)
        lam = min(gamma / s2, k / m_inf)
        val = lam * gamma - (lam * lam * s2) / 2
        return max(F(0), val)
    raise ValueError(f"Unsupported loss_type {loss_type} for interval_ray")


def interval_ray_bound(tree, X, y, groups, loss_type, huber_kappa=1):
    """Exact certified mean loss lower bound via 2-point ray or 3-point affine Cauchy-Schwarz/Holder.

    Valid over ALL real coefficients (alpha, beta) in R^2 without parameter bisection!
    """
    if loss_type not in ("mse", "l1", "huber"):
        raise ValueError("interval_ray requires unscaled mse, l1, or huber loss")
    decomp = decompose_interval_ray(tree)
    if decomp is None:
        raise ValueError("Tree is not an interval ray or affine form")
    kind, g_tree = decomp
    arity = 2 if kind == "ray" else 3
    used = set()
    total = F(0)
    parts = []
    for grp in groups:
        if len(grp) != arity or any(type(idx) is not int for idx in grp):
            raise ValueError("Invalid group arity for interval_ray")
        if any(not 0 <= idx < len(y) or idx in used for idx in grp) or list(grp) != sorted(grp):
            raise ValueError("Groups must be strictly ordered and pairwise disjoint")
        used.update(grp)
        gbox = _eval_param_free_box(g_tree, X[grp])
        if gbox is None:
            parts.append({"rows": list(grp), "sum_loss": "inf"})
            return INF, parts
        G = [(gbox.lower[k], gbox.upper[k]) for k in range(arity)]
        Y = [lb.rational(y[idx]) for idx in grp]
        if kind == "ray":
            # g_j * e_i - g_i * e_j = g_i * y_j - g_j * y_i
            rhs = iv_sub(iv_mul(G[0], (Y[1], Y[1])), iv_mul(G[1], (Y[0], Y[0])))
            gamma = iv_dist_zero(rhs)
            val = _dual_linear_comb_bound(gamma, (iv_abs_max(G[1]), iv_abs_max(G[0])), loss_type, huber_kappa)
        else:
            # (g_j - g_k) e_i + (g_k - g_i) e_j + (g_i - g_j) e_k = -((g_j-g_k)y_i + (g_k-g_i)y_j + (g_i-g_j)y_k)
            A = iv_sub(G[1], G[2])
            B = iv_sub(G[2], G[0])
            C = iv_sub(G[0], G[1])
            rhs = iv_add(iv_add(iv_mul(A, (Y[0], Y[0])), iv_mul(B, (Y[1], Y[1]))), iv_mul(C, (Y[2], Y[2])))
            gamma = iv_dist_zero(rhs)
            val = _dual_linear_comb_bound(
                gamma, (iv_abs_max(A), iv_abs_max(B), iv_abs_max(C)), loss_type, huber_kappa
            )
        total += val
        parts.append({"rows": list(grp), "sum_loss": str(val)})
    return total / len(y), parts


def select_interval_ray_groups(tree, X, y, max_groups=16):
    """Select disjoint 2-point (ray) or 3-point (affine) row groups for interval_ray_bound."""
    decomp = decompose_interval_ray(tree)
    if decomp is None:
        return []
    kind, _ = decomp
    arity = 2 if kind == "ray" else 3
    m = min(len(y), max_groups * arity)
    order = np.argsort(y[:m])
    # Pair extreme-y rows with opposite-y rows for large cross-determinant
    groups = []
    if arity == 2:
        half = m // 2
        for k in range(min(half, max_groups)):
            i, j = int(order[k]), int(order[m - 1 - k])
            groups.append(sorted([i, j]))
    else:
        third = m // 3
        for k in range(min(third, max_groups)):
            grp = sorted([int(order[k]), int(order[third + k]), int(order[m - 1 - k])])
            groups.append(grp)
    return groups


# ------------------------------------------------------------------------------
# 4. Pole-Free Clearing-Denominator Dual Projection for Rational Quotients N / D
# ------------------------------------------------------------------------------
def _eval_exact_rational_tree(tree, X_block):
    """Evaluate a parameter-free algebraic subtree (+,-,*,/,sq,x_j) exactly over Fraction, or None."""
    if isinstance(tree, tg.Hole) or not _is_param_free(tree):
        return None
    op = tree[0]
    if len(tree) == 1:
        return tuple(map(lb.rational, X_block[:, int(op[1:])]))
    if op == "sq":
        a = _eval_exact_rational_tree(tree[1], X_block)
        return None if a is None else tuple(v * v for v in a)
    if op in lb.ARITH:
        a = _eval_exact_rational_tree(tree[1], X_block)
        b = _eval_exact_rational_tree(tree[2], X_block)
        if a is None or b is None:
            return None
        if op == "/" and any(v == 0 for v in b):
            return "INFEASIBLE"
        return tuple(lb.ARITH[op](u, v) for u, v in zip(a, b))
    return None


def _affine_subspace_decomp(tree, X_block):
    """Exact affine decomposition f_T(x_I; theta) in n0 + span(U) for algebraic/const-scaled subtrees.

    Supports +, -, *, sq, parameter-free quotients (e.g. x0/x1), and division by constant-only
    subtrees (e.g. x2 / c -> span(x2)). Returns (fixed_vec, free_cols), 'INFEASIBLE', or None.
    """
    n = len(X_block)
    zero = (F(0),) * n
    if isinstance(tree, tg.Hole):
        return None
    if _is_const_only(tree):
        return zero, [(F(1),) * n]
    if _is_param_free(tree):
        exact = _eval_exact_rational_tree(tree, X_block)
        if exact == "INFEASIBLE":
            return "INFEASIBLE"
        if exact is not None:
            return exact, []
        return None
    op = tree[0]
    if len(tree) == 1:
        return tuple(map(lb.rational, X_block[:, int(op[1:])])), []
    if op == "/":
        # Handle A / const_only(B) -> span(A0, *A_cols) and const_only(A) / param_free(B) -> span(1/B)
        if _is_const_only(tree[2]):
            sub = _affine_subspace_decomp(tree[1], X_block)
            if sub in (None, "INFEASIBLE"):
                return sub
            f0, cols = sub
            all_cols = ([f0] if any(f0) else []) + list(cols)
            return zero, all_cols
        if _is_const_only(tree[1]) and _is_param_free(tree[2]):
            den = _eval_exact_rational_tree(tree[2], X_block)
            if den == "INFEASIBLE" or (den is not None and any(v == 0 for v in den)):
                return "INFEASIBLE"
            if den is not None:
                return zero, [tuple(F(1) / v for v in den)]
        return None
    if op == "sq":
        sub = _affine_subspace_decomp(tree[1], X_block)
        if sub in (None, "INFEASIBLE"):
            return sub
        f0, cols = sub
        n0 = tuple(x * x for x in f0)
        new_cols = []
        if any(f0):
            for u in cols:
                new_cols.append(tuple(x * y for x, y in zip(f0, u)))
        for idx_a in range(len(cols)):
            for idx_b in range(idx_a, len(cols)):
                new_cols.append(tuple(x * y for x, y in zip(cols[idx_a], cols[idx_b])))
        return n0, new_cols
    if op in ("+", "-", "*"):
        l = _affine_subspace_decomp(tree[1], X_block)
        r = _affine_subspace_decomp(tree[2], X_block)
        if l == "INFEASIBLE" or r == "INFEASIBLE":
            return "INFEASIBLE"
        if l is None or r is None:
            return None
        lf0, lcols = l
        rf0, rcols = r
        if op == "+":
            return tuple(a + b for a, b in zip(lf0, rf0)), lcols + rcols
        if op == "-":
            return tuple(a - b for a, b in zip(lf0, rf0)), lcols + rcols
        n0 = tuple(a * b for a, b in zip(lf0, rf0))
        new_cols = []
        if any(lf0):
            for u in rcols:
                new_cols.append(tuple(a * b for a, b in zip(lf0, u)))
        if any(rf0):
            for u in lcols:
                new_cols.append(tuple(a * b for a, b in zip(rf0, u)))
        for u in lcols:
            for v in rcols:
                new_cols.append(tuple(a * b for a, b in zip(u, v)))
        return n0, new_cols
    return None


def _tree_param_count(t):
    if isinstance(t, tg.Hole):
        return 0
    if len(t) == 1:
        return int(t[0] == "cst")
    return sum(_tree_param_count(c) for c in t[1:])


def rational_quotient_bound(
    tree, X_block, y_block, loss_type, const_domain, domains=None, huber_kappa=1, witness=None
):
    """Exact pole-free clearing-denominator dual lower bound for N(x; theta) / D(x; theta).

    Valid across denominator poles (0 in D) whenever |D(x_i; theta)| <= M_i is bounded over
    const_domain / domains! Returns (block_sum_lower_bound, witness_dict) or (F(0), {}) if N/A.
    """
    if (
        isinstance(tree, tg.Hole)
        or tree[0] != "/"
        or len(tree) != 3
        or loss_type not in ("mse", "l1", "huber")
    ):
        return F(0), {}
    num_t, den_t = tree[1], tree[2]
    dec_n = _affine_subspace_decomp(num_t, X_block)
    dec_d = _affine_subspace_decomp(den_t, X_block)
    if dec_n == "INFEASIBLE" or dec_d == "INFEASIBLE":
        return INF, {"empty": True}
    n_iv_box = None
    if dec_n is None:
        if _is_param_free(num_t):
            n_iv_box = _widen_box(lb.parameter_box(num_t, X_block, ()))
            if n_iv_box is None:
                return INF, {"empty": True}
            if any(a == -INF or b == INF for a, b in zip(n_iv_box.lower, n_iv_box.upper)):
                return F(0), {}
            n0 = tuple((a + b) / 2 for a, b in zip(n_iv_box.lower, n_iv_box.upper))
            n_cols = []
        else:
            return F(0), {}
    else:
        n0, n_cols = dec_n
    if dec_d is None:
        return F(0), {}
    d0, d_cols = dec_d
    n = len(y_block)
    y_rat = tuple(map(lb.rational, y_block))
    r0 = tuple(ni - yi * di for ni, yi, di in zip(n0, y_rat, d0))
    if not any(r0) and n_iv_box is None:
        return F(0), {}

    # Exact denominator magnitude bound M_i >= |D(x_i; theta)| across domains_D
    if domains is not None:
        kn = _tree_param_count(num_t)
        dom_d = domains[kn:]
    else:
        dom_d = None
    d_box = joint_tree_box(den_t, X_block, const_domain, domains=dom_d)
    if d_box is None:
        return INF, {"empty": True}
    M = tuple(iv_abs_max((lo, hi)) for lo, hi in zip(d_box.lower, d_box.upper))
    if any(m == INF or m == 0 for m in M):
        return F(0), {}

    # Orthogonal constraints: Q0 = [n_cols, y * d_cols]
    raw_cols = list(n_cols) + [tuple(yi * vi for yi, vi in zip(y_rat, col)) for col in d_cols]
    q_space = lb._space(raw_cols, n)
    cols = q_space.columns
    if len(cols) >= n:
        return F(0), {}

    if witness is None:
        # Propose optimal w minimizing sum (w_i M_i)^2 subject to Q0^T w = 0, maximizing (w^T r0)^2
        # Change of variable u_i = M_i w_i => project D_M^{-1} r0 onto col(D_M^{-1} Q0)^perp
        try:
            M_f = np.asarray([float(m) for m in M], dtype=float)
            r0_f = np.asarray([float(v) for v in r0], dtype=float)
            u_rhs = r0_f / M_f
            if cols:
                Q_f = np.asarray([[float(v) for v in c] for c in cols], dtype=float).T / M_f[:, None]
                Q_orth, _ = np.linalg.qr(Q_f)
                u_perp = u_rhs - Q_orth @ (Q_orth.T @ u_rhs)
            else:
                u_perp = u_rhs
            w_prop = u_perp / M_f
        except (ArithmeticError, ValueError, np.linalg.LinAlgError):
            w_prop = np.zeros(n)
        # Project w_prop strictly onto exact rational nullspace Q0^T w = 0!
        basis = lb._orthogonal(cols)
        w = lb._perpendicular(tuple(map(lb.rational, w_prop)), basis)
        if not any(w):
            return F(0), {}
        # Simplify rational denominators via 64-bit dyadic rounding before re-projecting?
        # Keep exact rational orthogonal projection (already exact!)
    else:
        if witness.get("empty"):
            return INF, {"empty": True}
        if "w" not in witness:
            return F(0), {}
        w = tuple(map(F, witness["w"]))
        if len(w) != n or any(lb.dot(c, w) != 0 for c in cols):
            raise ValueError("Invalid rational_quotient dual witness")

    if n_iv_box is None:
        gamma = abs(lb.dot(w, r0))
    else:
        # Exact outward interval dot product: sum_i w_i * ([n_lo_i, n_hi_i] - y_i * d0_i)
        acc = (F(0), F(0))
        for wi, nlo, nhi, yi, di in zip(w, n_iv_box.lower, n_iv_box.upper, y_rat, d0):
            term_iv = iv_sub((nlo, nhi), (yi * di, yi * di))
            acc = iv_add(acc, iv_mul((wi, wi), term_iv))
        gamma = iv_dist_zero(acc)
    if gamma == 0:
        return F(0), {}
    max_coeffs = tuple(abs(wi) * mi for wi, mi in zip(w, M))
    val = _dual_linear_comb_bound(gamma, max_coeffs, loss_type, huber_kappa)
    return val, {"w": list(map(str, w))}


# ------------------------------------------------------------------------------
# 5. Bidirectional FBBT Box Tightening (Sound Complete-Tree Domain Contraction)
# ------------------------------------------------------------------------------
def fbbt_check_infeasible(tree, X_block, y_block, domains, threshold, total_n=None):
    """Sound top-down/bottom-up FBBT check for unscaled MSE threshold tau on a single-constant tree.

    For every row i in X_block, any feasible solution with full-sample MSE < threshold must satisfy
    |f_T(x_i; theta) - y_i| <= sqrt(total_n * threshold). Back-propagating through invertible outer
    operators contracts theta's box; if empty, certifies full-sample MSE >= threshold across the cell.
    Returns tightened domains tuple, or None if provably >= threshold everywhere on domains.
    """
    if not domains or threshold is None or threshold < 0 or len(domains) != 1:
        return domains
    n_tot = len(X_block) if total_n is None else int(total_n)
    if n_tot < len(X_block):
        raise ValueError("total_n must be at least len(X_block)")
    rad = lb.rational(threshold) * n_tot
    delta = lb.interval_op("sqrt", (rad, rad))[1]
    c_lo, c_hi = lb.rational(domains[0][0]), lb.rational(domains[0][1])

    def has_cst(t):
        if len(t) == 1:
            return t[0] == "cst"
        return any(has_cst(c) for c in t[1:])

    def eval_const_free_row(t, row):
        op = t[0]
        if len(t) == 1:
            v = lb.rational(row[int(op[1:])])
            return (v, v)
        args = [eval_const_free_row(c, row) for c in t[1:]]
        if any(a is None for a in args):
            return None
        return lb.interval_op(op, *args)

    for i in range(len(X_block)):
        yi = lb.rational(y_block[i])
        iv = (yi - delta, yi + delta)
        cur = tree
        while True:
            if len(cur) == 1:
                if cur[0] == "cst":
                    inter = iv_inter((c_lo, c_hi), iv)
                    if inter is None:
                        return None
                    c_lo, c_hi = inter
                break
            op = cur[0]
            if len(cur) == 2:
                if op == "exp":
                    if iv[1] <= 0:
                        return None
                    if iv[0] <= 0:
                        iv = (-INF, lb.interval_op("log", (iv[1], iv[1]))[1])
                    else:
                        iv = lb.interval_op("log", iv)
                elif op == "log":
                    iv = lb.interval_op("exp", iv)
                elif op == "sqrt":
                    if iv[1] < 0:
                        return None
                    iv = lb.interval_op("sq", (max(F(0), iv[0]), iv[1]))
                elif op == "sq":
                    if iv[1] < 0:
                        return None
                    r_hi = lb.interval_op("sqrt", (max(F(0), iv[1]), max(F(0), iv[1])))[1]
                    iv = (-r_hi, r_hi)
                else:
                    break
                if iv is None:
                    return None
                cur = cur[1]
            else:
                left_c = has_cst(cur[1])
                fixed_branch = cur[2] if left_c else cur[1]
                next_branch = cur[1] if left_c else cur[2]
                fv = eval_const_free_row(fixed_branch, X_block[i])
                if fv is None:
                    return None
                if op == "+":
                    iv = iv_sub(iv, fv)
                elif op == "-":
                    iv = iv_add(iv, fv) if left_c else iv_sub(fv, iv)
                elif op == "*":
                    if fv[0] <= 0 <= fv[1]:
                        break
                    iv = iv_div(iv, fv)
                elif op == "/":
                    if left_c:
                        iv = iv_mul(iv, fv)
                    else:
                        if iv[0] <= 0 <= iv[1]:
                            break
                        iv = iv_div(fv, iv)
                else:
                    break
                if iv is None:
                    return None
                cur = next_branch
    return ((c_lo, c_hi),)
