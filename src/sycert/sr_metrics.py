"""Official symbolic regression evaluation metrics: Zhang-Shasha NED and SymPy equivalence.

Implements:
  - normalized_edit_distance(pred, true): exact Zhang-Shasha tree edit distance on
    canonicalized SymPy expression trees with floating constants collapsed to a single
    CONST symbol (Matsubara et al., DMLR / NeurIPS SRSD protocol).
  - symbolic_equivalence(pred, true, ...): conservative algebraic & skeleton symbolic
    equivalence verifier (zero numerical leniency) for LLM-SRBench SymAcc auditing.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import math
import re
import signal
from typing import Sequence

import numpy as np
import sympy as sp


@contextmanager
def _sympy_time_guard(seconds: int = 2):
    """Hard wall-clock guard around SymPy symbolic simplification on POSIX platforms."""
    if not hasattr(signal, "SIGALRM"):
        yield
        return

    def _handler(_signum, _frame):
        raise TimeoutError("sympy_simplify_timeout")

    prev = signal.signal(signal.SIGALRM, _handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev)


@dataclass
class _TreeNode:
    label: str
    children: list[_TreeNode] = field(default_factory=list)


def _canonicalize_expr(expr: sp.Expr) -> sp.Expr:
    """Canonicalize SymPy expression for structural tree comparison."""
    if not isinstance(expr, sp.Basic):
        return sp.Float(0.0)
    try:
        e = expr
        if sp.count_ops(e) <= 18 and len(str(e)) <= 120:
            try:
                with _sympy_time_guard(1):
                    e = sp.nsimplify(e, rational=False, tolerance=1e-6)
            except Exception:
                pass
        return e
    except Exception:
        return expr


def _is_const_atom(node: sp.Basic) -> bool:
    if isinstance(node, sp.Number):
        return True
    if node in (sp.pi, sp.E, sp.EulerGamma):
        return True
    return False


def _sympy_to_tree(node: sp.Basic, collapse_constants: bool = True) -> _TreeNode:
    """Convert a SymPy expression into a canonical ordered tree (Matsubara et al. convention)."""
    if not isinstance(node, sp.Basic):
        return _TreeNode("CONST")

    if collapse_constants and _is_const_atom(node):
        return _TreeNode("CONST")
    if isinstance(node, sp.Symbol):
        return _TreeNode(f"VAR:{node.name}")
    if isinstance(node, sp.Number):
        return _TreeNode("CONST")

    if isinstance(node, sp.Add):
        kids = []
        has_const = False
        for a in node.args:
            if collapse_constants and _is_const_atom(a):
                has_const = True
            else:
                kids.append(_sympy_to_tree(a, collapse_constants))
        if has_const:
            kids.append(_TreeNode("CONST"))
        kids.sort(key=lambda t: _tree_key(t))
        return _TreeNode("Add", kids)

    if isinstance(node, sp.Mul):
        kids = []
        has_const = False
        for a in node.args:
            if collapse_constants and _is_const_atom(a):
                has_const = True
            else:
                kids.append(_sympy_to_tree(a, collapse_constants))
        if has_const:
            kids.append(_TreeNode("CONST"))
        kids.sort(key=lambda t: _tree_key(t))
        return _TreeNode("Mul", kids)

    if isinstance(node, sp.Pow):
        base, exp = node.args
        # Preserve small integer/half powers explicitly (-1, 2, 3, 1/2, -1/2) as structural ops
        if exp == sp.S(-1):
            return _TreeNode("Inv", [_sympy_to_tree(base, collapse_constants)])
        if exp == sp.Rational(1, 2):
            return _TreeNode("Sqrt", [_sympy_to_tree(base, collapse_constants)])
        if exp == sp.Rational(-1, 2):
            return _TreeNode("Inv", [_TreeNode("Sqrt", [_sympy_to_tree(base, collapse_constants)])])
        if isinstance(exp, sp.Integer) and abs(int(exp)) <= 5:
            return _TreeNode(f"Pow{int(exp)}", [_sympy_to_tree(base, collapse_constants)])
        return _TreeNode(
            "Pow",
            [_sympy_to_tree(base, collapse_constants), _sympy_to_tree(exp, collapse_constants)],
        )

    op_name = type(node).__name__
    kids = [_sympy_to_tree(a, collapse_constants) for a in node.args]
    return _TreeNode(op_name, kids)


def _tree_key(t: _TreeNode) -> str:
    if not t.children:
        return t.label
    return f"{t.label}({','.join(_tree_key(c) for c in t.children)})"


def _tree_size(t: _TreeNode) -> int:
    return 1 + sum(_tree_size(c) for c in t.children)


def zhang_shasha_ted(t1: _TreeNode, t2: _TreeNode) -> int:
    """Exact Zhang-Shasha (1989) ordered tree edit distance (unit insert/delete/relabel cost)."""

    def postorder(root: _TreeNode):
        nodes: list[_TreeNode] = []
        lmost: list[int] = []

        def dfs(nd: _TreeNode) -> int:
            if not nd.children:
                idx = len(nodes)
                nodes.append(nd)
                lmost.append(idx)
                return idx
            first_l = -1
            for c in nd.children:
                cl = dfs(c)
                if first_l < 0:
                    first_l = cl
            idx = len(nodes)
            nodes.append(nd)
            lmost.append(first_l)
            return first_l

        dfs(root)
        # Keyroots: nodes that have a left sibling or are the root
        seen_l: dict[int, int] = {}
        for i, lm in enumerate(lmost):
            seen_l[lm] = i
        keyroots = sorted(seen_l.values())
        return nodes, lmost, keyroots

    n1, l1, kr1 = postorder(t1)
    n2, l2, kr2 = postorder(t2)
    m, k = len(n1), len(n2)
    td = [[0] * k for _ in range(m)]

    for i in kr1:
        for j in kr2:
            li, lj = l1[i], l2[j]
            rows = i - li + 2
            cols = j - lj + 2
            fd = [[0] * cols for _ in range(rows)]
            for di in range(1, rows):
                fd[di][0] = fd[di - 1][0] + 1
            for dj in range(1, cols):
                fd[0][dj] = fd[0][dj - 1] + 1

            for di in range(1, rows):
                ni = li + di - 1
                for dj in range(1, cols):
                    nj = lj + dj - 1
                    cost_del = fd[di - 1][dj] + 1
                    cost_ins = fd[di][dj - 1] + 1
                    if l1[ni] == li and l2[nj] == lj:
                        relabel = 0 if n1[ni].label == n2[nj].label else 1
                        cost_sub = fd[di - 1][dj - 1] + relabel
                        val = min(cost_del, cost_ins, cost_sub)
                        fd[di][dj] = val
                        td[ni][nj] = val
                    else:
                        pi = l1[ni] - li
                        pj = l2[nj] - lj
                        cost_tree = fd[pi][pj] + td[ni][nj]
                        fd[di][dj] = min(cost_del, cost_ins, cost_tree)
    return td[m - 1][k - 1]


def calc_official_nmse(y_true: np.ndarray, y_pred: np.ndarray | None) -> float:
    """Scale-invariant official LLM-SRBench variance-normalized MSE: MSE(y_pred, y_true) / Var(y_true)."""
    if y_pred is None:
        return 1e6
    yt_raw = np.asarray(y_true, dtype=float)
    yp_raw = np.asarray(y_pred, dtype=float)
    if yt_raw.shape != yp_raw.shape or not (np.all(np.isfinite(yt_raw)) and np.all(np.isfinite(yp_raw))):
        return 1e6
    s = float(np.max(np.abs(yt_raw)))
    if s == 0.0:
        return 0.0 if float(np.max(np.abs(yp_raw))) == 0.0 else 1e6
    yt = yt_raw / s
    yp = yp_raw / s
    yc = yt - float(np.mean(yt))
    var = float(np.mean(yc * yc))
    mse = float(np.mean((yp - yt) ** 2))
    if var <= 0.0:
        return 0.0 if mse == 0.0 else 1e6
    return float(min(mse / var, 1e6))


def calc_official_acc_tau(y_true: np.ndarray, y_pred: np.ndarray | None, tau: float = 0.1) -> float:
    """Official Shojaee et al. (ICML 2025) task-level all-points accuracy-to-tolerance:
        ACC_tau = 1[ max_i |y_pred_i - y_true_i| / |y_true_i| <= tau ].
    Scale-invariant across arbitrary physical magnitudes.
    """
    if y_pred is None:
        return 0.0
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.shape != yp.shape or not (np.all(np.isfinite(yt)) and np.all(np.isfinite(yp))):
        return 0.0
    nz = np.abs(yt) > 0.0
    if np.any(~nz):
        if np.any(np.abs(yp[~nz]) > 0.0):
            return 0.0
    if not np.any(nz):
        return 1.0
    rel = np.abs(yp[nz] - yt[nz]) / np.abs(yt[nz])
    return 1.0 if float(np.max(rel)) <= tau else 0.0


def calc_pointwise_coverage_tau(y_true: np.ndarray, y_pred: np.ndarray | None, tau: float = 0.1) -> float:
    """Scale-invariant pointwise fraction of test samples within relative error tau."""
    if y_pred is None:
        return 0.0
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.shape != yp.shape or not (np.all(np.isfinite(yt)) and np.all(np.isfinite(yp))):
        return 0.0
    passed = np.zeros(len(yt), dtype=bool)
    nz = np.abs(yt) > 0.0
    if np.any(nz):
        passed[nz] = (np.abs(yp[nz] - yt[nz]) / np.abs(yt[nz])) <= tau
    if np.any(~nz):
        passed[~nz] = np.abs(yp[~nz]) == 0.0
    return float(np.mean(passed))


def srsd_official_ned_detail(pred_expr: sp.Expr | None, true_expr: sp.Expr | None) -> tuple[float, str, str]:
    """Exact Matsubara et al. (srsd-benchmark/eq/eval.py) NED with backend & status accounting.

    Returns (ned, backend, status) where:
      - ned in [0.0, 1.0]: min(TED(T_pred, T_gt), |T_gt|) / |T_gt|
      - backend in {'zss', 'fallback', 'none'}
      - status in {'ok', 'too_large', 'invalid'}
    """
    if pred_expr is None or true_expr is None:
        return 1.0, "none", "invalid"
    try:
        from sympy.utilities.misc import func_name
        if sp.count_ops(pred_expr) > 120 or sp.count_ops(true_expr) > 120:
            return 1.0, "none", "too_large"
        with _sympy_time_guard(3):
            p_e = pred_expr.evalf()
            t_e = true_expr.evalf()
            if sp.count_ops(p_e) > 120 or sp.count_ops(t_e) > 120:
                return 1.0, "none", "too_large"

            def _build_local(nd: sp.Basic) -> _TreeNode:
                if nd.is_number:
                    lbl = "Const"
                elif isinstance(nd, sp.Symbol):
                    lbl = str(nd)
                else:
                    lbl = func_name(nd)
                return _TreeNode(lbl, [_build_local(c) for c in nd.args])

            try:
                from zss import Node as ZNode, simple_distance

                def _build_zss(nd: sp.Basic):
                    lbl = "Const" if nd.is_number else (str(nd) if isinstance(nd, sp.Symbol) else func_name(nd))
                    z = ZNode(lbl)
                    for c in nd.args:
                        z.addkid(_build_zss(c))
                    return z

                def _count_z(zn) -> int:
                    return 1 + sum(_count_z(c) for c in zn.children)

                zp, zt = _build_zss(p_e), _build_zss(t_e)
                n_gt = max(_count_z(zt), 1)
                dist = simple_distance(zp, zt)
                return float(min(dist, n_gt) / n_gt), "zss", "ok"
            except ImportError:
                tp, tt = _build_local(p_e), _build_local(t_e)
                n_gt = max(_tree_size(tt), 1)
                dist = zhang_shasha_ted(tp, tt)
                return float(min(dist, n_gt) / n_gt), "fallback", "ok"
    except Exception:
        return 1.0, "none", "invalid"


def srsd_official_ned(pred_expr: sp.Expr | None, true_expr: sp.Expr | None) -> float:
    """Exact Matsubara et al. Normalized Edit Distance (scalar convenience wrapper)."""
    ned, _, _ = srsd_official_ned_detail(pred_expr, true_expr)
    return ned


def normalized_edit_distance(pred_expr: sp.Expr | None, true_expr: sp.Expr | None) -> float:
    """Matsubara et al. Normalized Edit Distance: min(1.0, TED(T_pred, T_true) / max(|T_pred|, |T_true|))."""
    if pred_expr is None or true_expr is None:
        return 1.0
    try:
        t_pred = _sympy_to_tree(_canonicalize_expr(pred_expr), collapse_constants=True)
        t_true = _sympy_to_tree(_canonicalize_expr(true_expr), collapse_constants=True)
        sz_p, sz_t = _tree_size(t_pred), _tree_size(t_true)
        if max(sz_p, sz_t) == 0:
            return 0.0
        # Guard against pathological giant expressions
        if sz_p > 140 or sz_t > 140:
            return 1.0
        dist = zhang_shasha_ted(t_pred, t_true)
        return float(min(1.0, dist / max(sz_p, sz_t)))
    except Exception:
        return 1.0


def parse_llmsr_true_expr(expr_str: str, input_symbols: Sequence[str]) -> sp.Expr | None:
    """Parse an LLM-SRBench ground-truth expression string and map input variables to x0..x_{p-1}.

    Handles function calls like x(t), v(t), A(t), P(t) and indexed parameter names such as
    0.5475_s or c_0 cleanly into SymPy symbols.
    """
    s = str(expr_str).strip()
    if not s:
        return None
    # Replace time-indexed state calls e.g. v(t), x(t), A(t), P(t) -> v, x, A, P
    for sym_name in input_symbols:
        base = sym_name.strip()
        if base and base != "t":
            s = re.sub(rf"\b{re.escape(base)}\(t\)", base, s)
    # Replace malformed float-suffixed symbols used in LLM-SRBench Chem/Bio (e.g. 0.4465_s -> _k_s)
    s = re.sub(r"\b\d+(?:\.\d+)?_([A-Za-z0-9]+)\b", r"_k_\1", s)

    math_whitelist = {"Abs", "sin", "cos", "tan", "exp", "log", "sqrt", "pi", "E"}
    local_dict: dict[str, object] = {
        "Abs": sp.Abs,
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "exp": sp.exp,
        "log": sp.log,
        "sqrt": sp.sqrt,
        "pi": sp.pi,
        "E": sp.E,
    }
    # Pre-bind every unknown identifier (e.g. beta, gamma, I, N, S, C, Q, O) as a plain Symbol
    # so SymPy never resolves them to special functions like sympy.beta or sympy.gamma!
    for tok in set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", s)):
        if tok not in math_whitelist:
            local_dict[tok] = sp.Symbol(tok)
    for j, name in enumerate(input_symbols):
        nm = name.strip()
        if nm:
            local_dict[nm] = sp.Symbol(f"x{j}")
    try:
        return sp.sympify(s, locals=local_dict)
    except Exception:
        return None


def _drop_tiny_terms(expr: sp.Expr, rel_tol: float = 1e-4) -> sp.Expr:
    """Remove additive float noise terms whose magnitude is < rel_tol of the largest coefficient."""
    if not isinstance(expr, sp.Add):
        return expr
    coeffs = []
    for arg in expr.args:
        c, _ = arg.as_coeff_Mul()
        try:
            coeffs.append(abs(float(c.evalf())))
        except Exception:
            coeffs.append(1.0)
    cmax = max(coeffs) if coeffs else 1.0
    if cmax <= 0:
        return expr
    kept = [a for a, cv in zip(expr.args, coeffs) if cv >= rel_tol * cmax]
    return sp.Add(*kept) if kept else expr


def _round_floats(expr: sp.Expr, digits: int = 3) -> sp.Expr:
    def _walk(nd):
        if isinstance(nd, sp.Float):
            v = float(nd)
            if not math.isfinite(v) or abs(v) < 1e-12:
                return sp.S(0)
            return sp.Float(float(f"{v:.{digits}g}"))
        if not nd.args:
            return nd
        return nd.func(*(_walk(a) for a in nd.args))

    return _walk(expr)


def _strip_symbolic_params_to_const(expr: sp.Expr, n_vars: int) -> sp.Expr:
    """Replace all non-input symbols (unknown symbolic constants like beta, omega0) with CONST."""
    var_names = {f"x{j}" for j in range(n_vars)}
    const_sym = sp.Symbol("_C")
    subs = {}
    for s in expr.free_symbols:
        if s.name not in var_names:
            subs[s] = const_sym
    out = expr.subs(subs) if subs else expr

    def _replace_nums(nd):
        if isinstance(nd, sp.Pow):
            # Keep small exact integer/rational exponents intact
            b, ex = nd.args
            if isinstance(ex, (sp.Integer, sp.Rational)) and abs(float(ex)) <= 5:
                return sp.Pow(_replace_nums(b), ex)
            return sp.Pow(_replace_nums(b), const_sym)
        if isinstance(nd, sp.Float):
            return const_sym
        if not nd.args:
            return nd
        return nd.func(*(_replace_nums(a) for a in nd.args))

    return _replace_nums(out)


def _is_identically_zero_expr(expr: sp.Expr) -> bool:
    if expr is sp.S.Zero or expr == 0:
        return True
    if expr.is_number:
        try:
            v = complex(expr.evalf())
            return abs(v) == 0.0
        except Exception:
            return False
    return False


def symbolic_equivalence_check(
    pred_expr: sp.Expr | None,
    true_expr: sp.Expr | None,
    n_vars: int,
    *,
    id_nrmse: float | None = None,
    ood_nrmse: float | None = None,
) -> dict:
    """Zero-heuristic separated symbolic equivalence classifier.

    Eliminates ALL term-dropping, float-rounding, and absolute-epsilon shortcuts.
    Separates five explicit tiers:
      - exact_identity: True ONLY when true_expr has no uninstantiated symbolic parameters,
        active variable sets match, zero/nonzero parity matches, and unrounded SymPy proves
        exact algebraic identity sp.simplify(sp.together(pred - true)) == 0.
      - structure_exact: True ONLY when official Matsubara zss NED == 0.0 (status == 'ok'),
        active variable sets match identically, and zero/nonzero parity matches.
      - coeff_approx: True ONLY when structure_exact AND scale-invariant id_nrmse < 1e-4
        (and ood_nrmse < 1e-3 if present) — explicit symbolic-structure + coefficient match.
      - strict_num: True when scale-invariant id_nrmse < 1e-4 and (ood_nrmse is None or ood_nrmse < 1e-3).
      - unknown_reason: records 'symbolic_params' / 'too_large' / 'invalid' transparently.
    """
    if pred_expr is None or true_expr is None:
        return dict(
            exact_identity=False,
            structure_exact=False,
            coeff_approx=False,
            strict_num=False,
            ned=1.0,
            ned_backend="none",
            ned_status="invalid",
            unknown_reason="invalid",
        )

    ned, ned_backend, ned_status = srsd_official_ned_detail(pred_expr, true_expr)

    var_names = {f"x{j}" for j in range(n_vars)}
    p_vars = {s.name for s in pred_expr.free_symbols if s.name in var_names}
    t_vars = {s.name for s in true_expr.free_symbols if s.name in var_names}
    true_has_symbolic_params = any(s.name not in var_names for s in true_expr.free_symbols)

    p_zero = _is_identically_zero_expr(pred_expr)
    t_zero = _is_identically_zero_expr(true_expr)
    zero_consistent = (p_zero == t_zero)

    strict_num = (
        id_nrmse is not None
        and math.isfinite(id_nrmse)
        and id_nrmse < 1e-4
        and (ood_nrmse is None or (math.isfinite(ood_nrmse) and ood_nrmse < 1e-3))
    )
    structure_exact = bool(ned_status == "ok" and ned == 0.0 and p_vars == t_vars and zero_consistent)
    coeff_approx = bool(structure_exact and strict_num)

    # Strictly unrounded, zero-tolerance SymPy identity proof (only when all constants are concrete)
    exact_identity = False
    unknown_reason = "none"
    if true_has_symbolic_params:
        unknown_reason = "symbolic_params"
    elif ned_status != "ok":
        unknown_reason = ned_status
    elif p_vars == t_vars and zero_consistent and sp.count_ops(pred_expr) <= 35 and sp.count_ops(true_expr) <= 35:
        # Fast exact-probe pre-filter: if pred and true disagree numerically at clean probe points,
        # they cannot be algebraically identical (avoids pathological SymPy trigsimp/together hangs on floats).
        probe_may_match = True
        try:
            syms_p = [sp.Symbol(f"x{j}") for j in range(n_vars)]
            f_p = sp.lambdify(syms_p, pred_expr, "numpy")
            f_t = sp.lambdify(syms_p, true_expr, "numpy")
            Xp = np.asarray([[1.13 + 0.31 * k + 0.17 * j for j in range(n_vars)] for k in range(5)], dtype=float)
            vp = np.asarray(f_p(*[Xp[:, j] for j in range(n_vars)]), dtype=float)
            vt = np.asarray(f_t(*[Xp[:, j] for j in range(n_vars)]), dtype=float)
            if vp.shape == vt.shape and np.all(np.isfinite(vp)) and np.all(np.isfinite(vt)):
                if float(np.max(np.abs(vp - vt))) > 1e-5 * max(1.0, float(np.max(np.abs(vt)))):
                    probe_may_match = False
        except Exception:
            pass
        if probe_may_match:
            try:
                with _sympy_time_guard(2):
                    diff = sp.simplify(sp.together(pred_expr - true_expr))
                    if diff == 0:
                        exact_identity = True
            except Exception:
                unknown_reason = "sympy_timeout"

    return dict(
        exact_identity=exact_identity,
        structure_exact=structure_exact,
        coeff_approx=coeff_approx,
        strict_num=strict_num,
        ned=float(ned),
        ned_backend=ned_backend,
        ned_status=ned_status,
        unknown_reason=unknown_reason,
    )
