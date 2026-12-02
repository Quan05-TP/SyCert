"""Full-block prediction enclosures and verified MEAN losses.

All arithmetic columns use the exact rationals represented by the input data.
Transcendentals use a private outward-rounded mpmath interval context. Floating
optimizers only propose dual witnesses. Proof values are checked over Q.
"""

import math
import operator
import sys
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from itertools import product

import numpy as np
from mpmath.ctx_iv import MPIntervalContext
from scipy.optimize import linprog, minimize

if __package__:
    from .typed_grammar import BINARY, UNARY, GrammarDAG, Hole, UnitType, result_unit
else:
    from typed_grammar import BINARY, UNARY, GrammarDAG, Hole, UnitType, result_unit

iv = MPIntervalContext()
iv.prec = 110
INF = math.inf
ARITH = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}


def rational(x):
    if isinstance(x, np.integer):
        return F(int(x))
    return F(float(x)) if isinstance(x, np.floating) else F(x)


def dyadic_bound(value, upper=False):
    """Outward rounding with 160 significant bits, including subnormal risks."""
    if not isinstance(value, F) or not value:
        return value
    shift = max(0, 160 + value.denominator.bit_length() - value.numerator.bit_length())
    scaled = value.numerator << shift
    return F((scaled + (value.denominator - 1 if upper else 0)) // value.denominator, 1 << shift)


def _endpoint(t):
    sign, mantissa, exp, bits = t
    if bits < 0:
        if mantissa == 0 and bits == -1:
            raise ArithmeticError("Indeterminate interval endpoint")
        return -INF if sign else INF
    if abs(exp) > 100000:
        raise OverflowError("Interval endpoint exceeds arithmetic budget")
    return F(-mantissa if sign else mantissa) * F(2) ** exp


def _mp(x):
    if x in (-INF, INF):
        return iv.mpf(x)
    f = rational(x)
    return iv.mpf(f.numerator) / f.denominator


def interval_op(op, a, b=None, *, strict=False):
    """Real image hull over the valid part of an interval; None means empty.

    In strict mode reject any possible undefined row (incumbent verification).
    """
    l, h = a
    if op == "/" and b[0] <= 0 <= b[1]:
        return None if strict or b == (0, 0) else (-INF, INF)
    if op in ("sqrt", "log"):
        if h < 0 or (op == "log" and h == 0):
            return None
        if strict and (l < 0 or (op == "log" and l == 0)):
            return None
        l = max(0, l)
    if b is not None and all(v not in (-INF, INF) for v in (*a, *b)):
        values = [ARITH[op](rational(x), rational(y)) for x, y in product(a, b)]
        return min(values), max(values)
    if op == "sq" and l != -INF and h != INF:
        return (0 if l <= 0 <= h else min(l * l, h * h), max(l * l, h * h))
    try:
        u = iv.mpf([_mp(l).a, _mp(h).b])
        if b is not None:
            v = iv.mpf([_mp(b[0]).a, _mp(b[1]).b])
            out = ARITH[op](u, v)
        else:
            out = u**2 if op == "sq" else getattr(iv, op)(u)
        return tuple(_endpoint(t) for t in out._mpi_)
    except (ArithmeticError, ValueError):
        return -INF, INF


@dataclass(frozen=True)
class IntervalBox:
    lower: tuple
    upper: tuple

    @classmethod
    def full(cls, n):
        return cls((-INF,) * n, (INF,) * n)


@dataclass(frozen=True)
class _Fixed:
    values: tuple


@dataclass(frozen=True)
class LinearSubspace:
    columns: tuple
    n: int

    @property
    def Q(self):
        return np.array(self.columns, dtype=object).reshape(-1, self.n).T

    @property
    def coefficient_domain(self):
        return ((-INF, INF),) * len(self.columns)


@dataclass(frozen=True)
class UnionOfLinearSubspaces:
    spaces: tuple
    n: int


def dot(a, b):
    return sum((x * y for x, y in zip(a, b)), F(0))


def _orthogonal(columns):
    basis = []
    for col in columns:
        v = list(col)
        for u, norm in basis:
            c = dot(v, u) / norm
            if c:
                v = [x - c * y for x, y in zip(v, u)]
        norm = dot(v, v)
        if norm:
            basis.append((v, norm))
    return basis


def _space(columns, n):
    # Canonicalize proportional columns before rank reduction, including zero.
    lines = {}
    for col in columns:
        first = next((v for v in col if v), None)
        if first is not None:
            lines[tuple(F(v) / first for v in col)] = None
    if len(lines) <= 1:
        return LinearSubspace(tuple(lines), n)
    basis = _orthogonal(sorted(lines))
    return LinearSubspace(tuple(tuple(x / next(v for v in u if v) for x in u) for u, _ in basis), n)


def _columns(a):
    return (a.values,) if isinstance(a, _Fixed) else a.columns


def _box(a, n):
    if isinstance(a, IntervalBox):
        return a
    if isinstance(a, _Fixed):
        return IntervalBox(a.values, a.values)
    free = [any(col[i] for col in a.columns) for i in range(n)]
    return IntervalBox(tuple(-INF if f else 0 for f in free), tuple(INF if f else 0 for f in free))


def _box_op(op, boxes, strict=False):
    rows = []
    for args in zip(*(zip(b.lower, b.upper) for b in boxes)):
        r = interval_op(op, *args, strict=strict)
        if r is None:
            return None
        rows.append(r)
    lo, hi = zip(*rows)
    return IntervalBox(lo, hi)


def _combine(op, args, n):
    a = args[0]
    b = args[1] if len(args) == 2 else None
    if all(isinstance(x, _Fixed) for x in args):
        if op in ARITH:
            if op == "/" and 0 in b.values:
                return None
            return _Fixed(tuple(ARITH[op](x, y) for x, y in zip(a.values, b.values)))
        if op == "sq":
            return _Fixed(tuple(x * x for x in a.values))
    if not any(isinstance(x, IntervalBox) for x in args):
        A = _columns(a)
        B = _columns(b) if b is not None else ()
        if op in ("+", "-"):
            return _space((*A, *B), n)
        if op in ("*", "sq"):
            return _space(
                (tuple(x * y for x, y in zip(u, v)) for u, v in product(A, B if b else A)), n
            )
        if op == "/" and len(B) <= 1:
            if not B or 0 in B[0]:
                return None  # every member is undefined on at least one required row
            return _space((tuple(x / y for x, y in zip(u, B[0])) for u in A), n)
        if b is None and all(len(set(col)) <= 1 for col in A):
            return _space(((F(1),) * n,), n)
    return _box_op(op, [_box(x, n) for x in args])


def compute_envelope(partial_tree, X_block, var_units=None, max_subspaces=64):
    """Enclose every completion of every Hole. Units are carried by its DAG.

    Keep fixed rational predictions intact inside arithmetic expressions.
    Relax their scale only at the output. Exceeding the family limit widens
    that subproblem to a box, which is valid for all remaining productions.
    """
    X = np.asarray(X_block)
    if X.ndim != 2 or not len(X) or max_subspaces < 1:
        raise ValueError("Invalid sample block or subspace budget")
    n = len(X)
    one = _space(((F(1),) * n,), n)
    if isinstance(partial_tree, GrammarDAG):
        partial_tree = partial_tree.root

    def check_syntax(tree, units):
        if isinstance(tree, Hole):
            if len(tree.dag.var_units) != X.shape[1] or (
                units is not None and units != tree.dag.var_units
            ):
                raise ValueError("Slot declarations disagree with the sample columns")
            return tree.dag.target_unit if tree.state is None else tree.state.unit
        op, *children = tree
        child_units = [check_syntax(c, units) for c in children]
        if op in BINARY + UNARY:
            if len(children) != (2 if op in BINARY else 1):
                raise ValueError(f"Invalid arity for {op}")
            if units is not None:
                unit = result_unit(op, *child_units)
                if unit is None:
                    raise ValueError("Ill-typed partial expression")
                return unit
        elif children:
            raise ValueError(f"Unknown operator {op}")
        elif op == "cst":
            return tuple(0 for _ in units[0]) if units else ()
        elif op.startswith("x") and op[1:].isdigit() and int(op[1:]) < X.shape[1]:
            return units[int(op[1:])] if units else ()
        else:
            raise ValueError(f"Unknown leaf {op}")
        return ()

    units = None if var_units is None else tuple(UnitType(u) for u in var_units)
    if units is not None and (len(units) != X.shape[1] or len({len(u) for u in units}) != 1):
        raise ValueError("Invalid variable dimension declarations")
    check_syntax(partial_tree, units)

    @lru_cache(None)
    def visit(tree):
        if isinstance(tree, Hole):
            result = {}
            for _, alt in tree.dag.alternatives(tree):
                result.update(dict.fromkeys(visit(alt)))
                if len(result) > max_subspaces:
                    return (IntervalBox.full(n),)
            return tuple(result)
        op, *children = tree
        if not children:
            if op == "cst":
                return (one,)
            if not op.startswith("x") or not 0 <= int(op[1:]) < X.shape[1]:
                raise ValueError(f"Invalid variable {op}")
            return (_Fixed(tuple(map(rational, X[:, int(op[1:])]))),)
        result = {}
        for args in product(*(visit(c) for c in children)):
            v = _combine(op, args, n)
            if v is not None:
                result[v] = None
            if len(result) > max_subspaces:
                return (IntervalBox.full(n),)
        return tuple(result)

    pieces = visit(partial_tree)
    visit.cache_clear()
    if any(isinstance(x, IntervalBox) for x in pieces):
        boxes = [_box(x, n) for x in pieces]
        return IntervalBox(
            tuple(map(min, zip(*(b.lower for b in boxes)))),
            tuple(map(max, zip(*(b.upper for b in boxes)))),
        )
    spaces = dict.fromkeys(_space(_columns(x), n) for x in pieces)
    if len(spaces) > 1:
        spaces.pop(LinearSubspace((), n), None)  # zero belongs to every subspace
    return UnionOfLinearSubspaces(tuple(spaces), n)


def parameter_box(tree, X, domains, *, strict=False):
    """Interval evaluation with independent constant domains in preorder."""
    it = iter(domains)
    n = len(X)

    def visit(t):
        op = t[0]
        if op == "cst":
            lo, hi = next(it)
            if lo > hi:
                raise ValueError("Reversed constant box")
            return IntervalBox((lo,) * n, (hi,) * n)
        if len(t) == 1:
            v = tuple(map(rational, X[:, int(op[1:])]))
            return IntervalBox(v, v)
        children = [visit(s) for s in t[1:]]
        return None if None in children else _box_op(op, children, strict)

    result = visit(tree)
    if next(it, None) is not None:
        raise ValueError("Too many parameter domains")
    return result


def _loss(x, kind, k, quantile):
    if kind == "l1":
        return abs(x)
    if kind == "quantile":
        return max(quantile * x, (quantile - 1) * x)
    if kind == "huber":
        return x * x / 2 if abs(x) <= k else k * (abs(x) - k / 2)
    return x * x


def loss_spec(y, loss_type, scale_s=None, huber_kappa=1.0, tau_s=1e-6, quantile=0.5):
    y = tuple(map(rational, y))
    k, q = rational(huber_kappa), rational(quantile)
    if not y or k <= 0 or not 0 < q < 1:
        raise ValueError("Invalid loss parameters")
    kind = {"relative": "mse", "relative_l1": "l1", "log": "log"}.get(loss_type, loss_type)
    if kind not in ("mse", "l1", "quantile", "log", "huber"):
        raise ValueError(f"Unknown loss {loss_type}")
    if kind == "log" and min(y) <= 0:
        raise ValueError("Log loss requires positive responses")
    if scale_s is None:
        floor = rational(tau_s)
        if floor <= 0:
            raise ValueError("Relative scale floor must be positive")
        s = tuple(max(abs(v), floor) if loss_type.startswith("relative") else F(1) for v in y)
    else:
        s = tuple(map(rational, np.broadcast_to(scale_s, (len(y),))))
    if min(s) <= 0:
        raise ValueError("Scales must be positive")
    return y, kind, s, k, q


def box_risk(box, spec, *, upper=False, round_long_sums=False):
    y, kind, scales, k, q = spec
    if box is None:
        return INF
    if len(box.lower) != len(y) or len(box.upper) != len(y):
        raise ValueError("Wrong number of rows")
    total = F(0)
    for lo, hi, target, scale in zip(box.lower, box.upper, y, scales):
        lo = rational(lo) if lo not in (-INF, INF) else lo
        hi = rational(hi) if hi not in (-INF, INF) else hi
        if lo > hi:
            return INF
        if kind == "log":
            if hi <= 0 or (upper and lo <= 0):
                return INF
            log_pred = interval_op("log", (lo, hi))
            log_y = interval_op("log", (target, target))
            lo, hi = log_pred[0] - log_y[1], log_pred[1] - log_y[0]
        else:
            lo, hi = lo - target, hi - target
        lo, hi = lo / scale, hi / scale
        if upper and (lo == -INF or hi == INF):
            return INF
        # Residual convention for quantiles is prediction minus observation.
        if upper:
            term = max(_loss(lo, kind, k, q), _loss(hi, kind, k, q))
        else:
            term = _loss(max(lo, min(hi, F(0))), kind, k, q)
        # Unrelated rational denominators (ratios and relative loss) can make
        # a 10k-row exact sum enormous. Round each addend outwards on a dyadic
        # grid, retaining at least 160 significant bits, before summation.
        if round_long_sums and len(y) > 256 and isinstance(term, F) and term:
            total += dyadic_bound(term, upper)
        else:
            total += term
    return total / len(y)


def _perpendicular(vec, basis):
    v = tuple(map(rational, vec))
    for u, norm in basis:
        c = dot(v, u) / norm
        v = tuple(x - c * z for x, z in zip(v, u))
    return v


def _space_bound(space, spec, exact, witness=None):
    y, kind, scales, k, q = spec
    n = len(y)
    if space.n != n:
        raise ValueError("Wrong subspace dimension")
    if kind == "log":
        # A positive ray has log predictions log|h| + b. Interval-enclose
        # each log, then bound the variance by the pairwise identity.
        if len(space.columns) != 1:
            return box_risk(_box(space, n), spec), {}
        h = tuple(map(rational, space.columns[0]))
        if not (all(x > 0 for x in h) or all(x < 0 for x in h)):
            return INF, {}
        logs = [interval_op("log", (abs(v) / t, abs(v) / t)) for v, t in zip(h, y)]
        weights = [1 / s**2 for s in scales]
        value = sum(
            weights[i] * weights[j] * max(0, logs[i][0] - logs[j][1], logs[j][0] - logs[i][1]) ** 2
            for i in range(n)
            for j in range(i)
        )
        return value / (sum(weights) * n), {}
    cols = [tuple(rational(v) / s for v, s in zip(col, scales)) for col in space.columns]
    target = tuple(t / s for t, s in zip(y, scales))
    basis = _orthogonal(cols)
    if kind == "mse":
        # Exact projection, or a QR-generated residual certified by the dual
        # 2 y'r - r'r for r perpendicular to every scaled prediction column.
        if exact or not basis:
            r = _perpendicular(target, basis)
        else:
            try:
                A = np.asarray([u for u, _ in basis], float).T
                Q, _ = np.linalg.qr(A)
                t = np.asarray(target, float)
                r = _perpendicular(t - Q @ (Q.T @ t), basis)
            except (ArithmeticError, ValueError, np.linalg.LinAlgError):
                r = _perpendicular(target, basis)
        return max(F(0), 2 * dot(target, r) - dot(r, r)) / n, {}

    # Dual is written for target - prediction. Quantile slopes swap signs.
    low, high = (-q, 1 - q) if kind == "quantile" else (-1, 1)
    if kind == "huber":
        low, high = -k, k
    if witness is None:
        try:
            A = np.asarray([u for u, _ in basis], float).reshape(-1, n)
            t = np.asarray(target, float)
            bounds = [(float(low), float(high))] * n
            if kind == "huber":
                cons = (
                    [{"type": "eq", "fun": lambda v: A @ v, "jac": lambda v: A}] if len(A) else []
                )
                result = minimize(
                    lambda v: 0.5 * v @ v - t @ v,
                    np.zeros(n),
                    jac=lambda v: v - t,
                    constraints=cons,
                    bounds=bounds,
                    method="SLSQP",
                    options={"ftol": 1e-10, "maxiter": 200},
                )
            else:
                result = linprog(
                    -t,
                    A_eq=A if len(A) else None,
                    b_eq=np.zeros(len(A)) if len(A) else None,
                    bounds=bounds,
                    method="highs",
                )
            candidate = result.x if result.success and np.isfinite(result.x).all() else np.zeros(n)
        except (ArithmeticError, ValueError, np.linalg.LinAlgError):
            candidate = np.zeros(n)  # Always feasible when numerical proposal generation fails.
        nu = _perpendicular(candidate, basis)
        factor = max([F(1)] + [v / high if v > 0 else v / low for v in nu])
        nu = tuple(v / factor for v in nu)
    else:
        nu = tuple(map(F, witness["nu"]))
    if len(nu) != n or any(v < low or v > high for v in nu) or any(dot(c, nu) != 0 for c in cols):
        raise ValueError("Invalid dual witness")
    value = dot(target, nu) - (dot(nu, nu) / 2 if kind == "huber" else 0)
    return max(F(0), value) / n, {"nu": list(map(str, nu))}


def verified_envelope_lower_bound(
    envelope,
    y_block,
    loss_type,
    scale_s=None,
    huber_kappa=1.0,
    exact_rational=False,
    *,
    tau_s=1e-6,
    quantile=0.5,
    return_witness=False,
    witnesses=None,
):
    """Verified mean bound; exact mode returns Fraction (or +inf for emptiness)."""
    spec = loss_spec(y_block, loss_type, scale_s, huber_kappa, tau_s, quantile)
    proofs = []
    if isinstance(envelope, IntervalBox):
        value = box_risk(envelope, spec)
    else:
        if witnesses is not None and len(witnesses) != len(envelope.spaces):
            raise ValueError("Wrong number of subspace witnesses")
        values = []
        for i, s in enumerate(envelope.spaces):
            v, w = _space_bound(
                s, spec, exact_rational, None if witnesses is None else witnesses[i]
            )
            values.append(v)
            proofs.append(w)
        value = min(values, default=INF)
    if not exact_rational:
        value = lower_float(value)
    return (value, proofs) if return_witness else value


def lower_float(value):
    try:
        f = float(value)
    except OverflowError:
        return sys.float_info.max if value > 0 else -INF
    return math.nextafter(f, -INF) if math.isfinite(f) and F(f) > value else f


def upper_float(value):
    try:
        f = float(value)
    except OverflowError:
        return INF if value > 0 else -sys.float_info.max
    return math.nextafter(f, INF) if math.isfinite(f) and F(f) < value else f


def prediction_difference(tree, X_pair):
    """Enclose f(x_i)-f(x_j), preserving shared additive constants."""
    if len(X_pair) != 2:
        raise ValueError("Expected two sample rows")
    if not isinstance(tree, Hole):
        op = tree[0]
        if op == "cst":
            return F(0), F(0)
        if op in ("+", "-"):
            a, b = (prediction_difference(c, X_pair) for c in tree[1:])
            if a is None or b is None:
                return None
            return interval_op(op, a, b)
        if len(tree) == 1:
            i = int(op[1:])
            diff = rational(X_pair[0, i]) - rational(X_pair[1, i])
            return diff, diff
    env = compute_envelope(tree, X_pair)
    if isinstance(env, IntervalBox):
        return interval_op("-", (env.lower[0], env.upper[0]), (env.lower[1], env.upper[1]))
    if not env.spaces:
        return None
    if all(col[0] == col[1] for s in env.spaces for col in s.columns):
        return F(0), F(0)
    return -INF, INF


def pair_difference_bound(interval_diff, y_i, y_j, loss_type, huber_kappa=1.0):
    lo, hi = (rational(v) if v not in (-INF, INF) else v for v in interval_diff)
    d = rational(y_i) - rational(y_j)
    if lo > hi or loss_type not in ("l1", "mse", "huber") or huber_kappa <= 0:
        raise ValueError("Invalid pair bound")
    delta = max(F(0), lo - d, d - hi)
    return 2 * _loss(delta / 2, loss_type, rational(huber_kappa), None)


def compute_bic_mdl_bound(rss_by_k, n, variance_floor=0.0, *, mdl_by_k=None):
    """Map identifiable parameter counts to certified RSS lower bounds.

    With a positive variance floor include RSS/v in the profiled likelihood.
    For the ordinary unconstrained BIC omit the common additive n.
    Optional mdl_by_k supplies (tree_bits, parameter_bits, residual_bits), all
    verified lower bounds under the caller's declared discrete codebook.
    """
    if n < 1 or variance_floor < 0 or not rss_by_k:
        raise ValueError("Invalid BIC strata")
    by_k = {}
    log_n = interval_op("log", (n, n))[0]
    for k, rss in rss_by_k.items():
        if not isinstance(k, int) or k < 0 or rss < 0:
            raise ValueError("Invalid BIC stratum")
        if rss == INF:
            by_k[k] = INF
            continue
        r = rational(rss)
        v = max(r / n, rational(variance_floor))
        by_k[k] = (
            n * interval_op("log", (v, v))[0] + (r / v if variance_floor else 0) + k * log_n
            if v
            else -INF
        )
    out = {"bic_by_k": by_k, "bic_lower": min(by_k.values())}
    if mdl_by_k is not None:
        if set(mdl_by_k) != set(by_k) or any(len(v) != 3 or min(v) < 0 for v in mdl_by_k.values()):
            raise ValueError("Missing MDL code-length bounds")
        out["mdl_by_k"] = {k: sum(map(rational, v)) for k, v in mdl_by_k.items()}
        out["mdl_lower"] = min(out["mdl_by_k"].values())
    return out
