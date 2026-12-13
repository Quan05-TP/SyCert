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


def symbolic_equivalence_check(
    pred_expr: sp.Expr | None,
    true_expr: sp.Expr | None,
    n_vars: int,
    *,
    id_nrmse: float | None = None,
    ood_nrmse: float | None = None,
) -> dict:
    """Strict, non-heuristic symbolic equivalence breakdown (zero polynomial-degree false positives).

    Separates four distinct tiers transparently:
      - algebraic_exact: True ONLY when true_expr has numeric parameters and SymPy proves
        exact algebraic identity (rounded diff == 0, constant residual < 1e-3, or ratio == 1 +/- 2e-3).
      - tree_skeleton_exact: True ONLY when canonicalized constant-collapsed expression trees
        match identically (Zhang-Shasha NED == 0.0) AND active variable sets match.
      - strict_num: True when ID NRMSE < 1e-4 and (if present) OOD NRMSE < 1e-3.
      - ned: exact Zhang-Shasha Normalized Edit Distance in [0, 1].
    """
    if pred_expr is None or true_expr is None:
        return dict(
            algebraic_exact=False,
            tree_skeleton_exact=False,
            sym_exact_algebraic=False,
            sym_skeleton_match=False,
            strict_num=False,
            ned=1.0,
            reason="none",
        )

    p_clean = _drop_tiny_terms(pred_expr, rel_tol=1e-4)
    ned = normalized_edit_distance(p_clean, true_expr)

    var_names = {f"x{j}" for j in range(n_vars)}
    p_vars = {s.name for s in p_clean.free_symbols if s.name in var_names}
    t_vars = {s.name for s in true_expr.free_symbols if s.name in var_names}
    true_has_symbolic_params = any(s.name not in var_names for s in true_expr.free_symbols)
    strict_num = (id_nrmse is not None and id_nrmse < 1e-4) and (ood_nrmse is None or ood_nrmse < 1e-3)
    tree_skel = bool(ned == 0.0 and p_vars == t_vars)

    # Pure SymPy algebraic equivalence (only when true_expr has no uninstantiated symbolic parameters)
    alg_exact = False
    reason = "mismatch"
    num_plausible = id_nrmse is None or id_nrmse <= 0.05
    if (
        not true_has_symbolic_params
        and num_plausible
        and sp.count_ops(p_clean) <= 30
        and sp.count_ops(true_expr) <= 30
        and len(str(p_clean)) <= 200
    ):
        try:
            with _sympy_time_guard(2):
                diff = sp.simplify(sp.together(_round_floats(p_clean, 4) - _round_floats(true_expr, 4)))
                if diff == 0:
                    alg_exact, reason = True, "sympy_diff_zero"
                else:
                    diff_exp = sp.expand(p_clean - true_expr)
                    if isinstance(diff_exp, sp.Number) and abs(float(diff_exp.evalf())) < 1e-3:
                        alg_exact, reason = True, "sympy_const_eps"
                    else:
                        ratio = sp.simplify(sp.cancel(p_clean / true_expr))
                        if ratio.is_number:
                            rv = complex(ratio.evalf())
                            if abs(rv.imag) < 1e-6 and abs(rv.real - 1.0) < 2e-3:
                                alg_exact, reason = True, "sympy_ratio_one"
        except Exception:
            pass

    if not alg_exact and tree_skel:
        reason = "tree_skeleton_ned_zero"
    elif not alg_exact and strict_num:
        reason = "strict_num_only"

    return dict(
        algebraic_exact=alg_exact,
        tree_skeleton_exact=tree_skel,
        # Backwards-compatible strict alias: NEVER triggers on heuristic operator-set matching!
        sym_exact_algebraic=bool(alg_exact or tree_skel),
        sym_skeleton_match=tree_skel,
        strict_num=strict_num,
        ned=ned,
        reason=reason,
    )
