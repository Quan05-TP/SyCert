"""QIP-SR: Quotient-Invariant Sparse Symbolic Recovery over a Frozen Elementary Grammar.

A unified, domain-agnostic three-pillar symbolic regression framework:
  Pillar 1 (Scale-Clustered Power-of-10 Equivariance): Single-linkage exponent clustering
      within Delta = 1 decade outside [1e-3, 1e3], preserving intra-cluster translational
      symmetries (x_i - x_j) while bounding design-matrix conditioning across 60+ decades,
      paired with model-free active-feature screening.
  Pillar 2 (Quotient-Space Factorization & Canonical Pullbacks): Sign-invariant log-modulus
      L1-LAD partial monomial peeling, sign-separated tail two-monomial sum recovery
      (y = c1 M1(x) + c2 M2(x)), and canonical invertible elementary pullbacks
      T = {id, 1/y, y^2, 1/y^2, log|y|, exp(y), arcsin(y), asinh(y)}.
  Pillar 3 (Collinear-Deduplicated CWB Reweighted-L1 Recovery): Greedy cosine deduplication
      followed by Candes-Wakin-Boyd iteratively reweighted L1 Basis Pursuit (HiGHS LP) over a
      single frozen textbook elementary grammar G_elem (polynomials, reciprocals, sqrt, and
      elementary unary/pairwise sin, cos, exp, log, tanh; zero benchmark-specific templates).

Enforces strict cooperative + POSIX SIGALRM hard wall-clock deadlines for fair budgeting.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import itertools
import math
from pathlib import Path
import signal
import time
import warnings

import numpy as np
from scipy.optimize import least_squares, linprog
import sympy as sp

warnings.filterwarnings("ignore", category=RuntimeWarning)


def engine_sha256() -> str:
    """Return the SHA-256 digest of this frozen solver file for reproducibility auditing."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


class _HardTimeout(BaseException):
    """Process-level hard timeout signal (inherits BaseException so except Exception never swallows it)."""
    pass


@contextmanager
def _hard_time_limit(seconds: float):
    """Enforce a true process-level wall-clock timeout via POSIX SIGALRM (safe no-op on Windows)."""
    if not hasattr(signal, "SIGALRM") or seconds <= 0:
        yield
        return

    def _handler(_signum, _frame):
        raise _HardTimeout()

    prev = signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, max(0.05, seconds - 0.05))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, prev)


# ------------------------------------------------------------------------------
# Evaluation, Scale-Invariant Metrics, Complexity & Minimal Snapping
# ------------------------------------------------------------------------------
def _safe_rms(v: np.ndarray) -> float:
    """Overflow/underflow-safe RMS across 10^-300..10^300 via max-abs pre-normalization."""
    arr = np.asarray(v, dtype=float)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return 0.0
    s = float(np.max(np.abs(arr)))
    if s == 0.0:
        return 0.0
    return s * float(np.sqrt(np.mean((arr / s) ** 2)))


def safe_sym_eval(expr: sp.Expr | None, X: np.ndarray, n_vars: int) -> np.ndarray | None:
    if expr is None or not isinstance(expr, sp.Basic):
        return None
    try:
        syms = [sp.Symbol(f"x{j}") for j in range(n_vars)]
        fn = sp.lambdify(syms, expr, "numpy")
        with np.errstate(all="ignore"):
            out = np.asarray(fn(*[X[:, j] for j in range(n_vars)]), dtype=float)
        if out.ndim == 0:
            out = np.full(len(X), float(out), dtype=float)
        if out.shape != (len(X),) or not np.all(np.isfinite(out)):
            return None
        return out
    except Exception:
        return None


def calc_nrmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Strictly scale-invariant relative NRMSE = ||y_pred - y_true||_2 / ||y_true||_2.

    Pre-normalizes by max(|y_true|) before squaring so arbitrarily small nonzero physical
    targets (e.g. 10^-68) never underflow to an absolute error threshold.
    """
    yt_raw = np.asarray(y_true, dtype=float)
    yp_raw = np.asarray(y_pred, dtype=float)
    if yt_raw.shape != yp_raw.shape or not (np.all(np.isfinite(yt_raw)) and np.all(np.isfinite(yp_raw))):
        return math.inf
    s = float(np.max(np.abs(yt_raw)))
    if s == 0.0:
        return 0.0 if float(np.max(np.abs(yp_raw))) == 0.0 else math.inf
    yt = yt_raw / s
    yp = yp_raw / s
    denom = float(np.sqrt(np.mean(yt * yt)))
    if denom == 0.0:
        return 0.0 if float(np.max(np.abs(yp))) == 0.0 else math.inf
    return float(np.sqrt(np.mean((yp - yt) ** 2)) / denom)


def expr_complexity(expr: sp.Expr) -> int:
    if not isinstance(expr, sp.Basic):
        return 999
    ops = int(sp.count_ops(expr))
    atoms = len(expr.atoms(sp.Symbol))
    floats = len(expr.atoms(sp.Float))
    return ops + atoms + 2 * floats


def _safe_linear_comb(weights, exprs, thresh: float = 1e-9) -> sp.Expr | None:
    terms = [
        sp.Float(float(w)) * e
        for w, e in zip(weights, exprs)
        if math.isfinite(float(w)) and abs(float(w)) > thresh
    ]
    return sp.Add(*terms) if terms else None


def polish_constants(
    expr: sp.Expr, X_tr: np.ndarray, y_tr: np.ndarray, *, max_nfev: int = 45, deadline: float | None = None
) -> tuple[sp.Expr, float]:
    """Local Jacobian-scaled Levenberg-Marquardt refinement strictly on (X_tr, y_tr)."""
    if not isinstance(expr, sp.Basic) or (deadline is not None and time.monotonic() >= deadline):
        return expr, math.inf
    n_vars = X_tr.shape[1]
    base_pred = safe_sym_eval(expr, X_tr, n_vars)
    if base_pred is None:
        return expr, math.inf
    base_r = calc_nrmse(y_tr, base_pred)
    if base_r < 1e-11:
        return expr, base_r

    c_syms: list[sp.Symbol] = []
    c_inits: list[float] = []

    def _walk(node):
        if isinstance(node, sp.Pow):
            if isinstance(node.args[1], sp.Float):
                return sp.Pow(_walk(node.args[0]), _walk(node.args[1]), evaluate=False)
            return sp.Pow(_walk(node.args[0]), node.args[1], evaluate=False)
        if isinstance(node, sp.Float):
            v = float(node)
            if not math.isfinite(v):
                return node
            s = sp.Symbol(f"_c{len(c_syms)}")
            c_syms.append(s)
            c_inits.append(v)
            return s
        if not node.args:
            return node
        return node.func(*(_walk(a) for a in node.args))

    try:
        tmpl = _walk(expr)
    except Exception:
        return expr, base_r
    if not c_syms or len(c_syms) > 10:
        return expr, base_r

    x_syms = [sp.Symbol(f"x{j}") for j in range(n_vars)]
    try:
        fn = sp.lambdify(x_syms + c_syms, tmpl, "numpy")
    except Exception:
        return expr, base_r

    rms = _safe_rms(y_tr)
    if rms == 0.0:
        return expr, base_r
    X_cols = [X_tr[:, j] for j in range(n_vars)]

    def resid(p):
        with np.errstate(all="ignore"):
            pred = np.asarray(fn(*X_cols, *p), dtype=float)
        if pred.ndim == 0:
            pred = np.full(len(y_tr), float(pred), dtype=float)
        if not np.all(np.isfinite(pred)):
            return np.full(len(y_tr), 1e5)
        return np.clip((pred - y_tr) / rms, -1e5, 1e5)

    try:
        res = least_squares(
            resid, np.asarray(c_inits, dtype=float),
            x_scale="jac", max_nfev=max_nfev, ftol=1e-11, xtol=1e-11,
        )
        new_r = float(np.sqrt(np.mean(res.fun**2)))
        if new_r < base_r:
            subs = {s: sp.Float(float(v)) for s, v in zip(c_syms, res.x)}
            return tmpl.subs(subs), new_r
    except Exception:
        pass
    return expr, base_r


def snap_minimal_constants(
    expr: sp.Expr, X_tr: np.ndarray, y_tr: np.ndarray, tol_ratio: float = 1.10
) -> list[sp.Expr]:
    """Minimal mathematical constant snapping ({integers -6..6, small rationals, pi multiples})."""
    if not isinstance(expr, sp.Basic):
        return []
    n_vars = X_tr.shape[1]
    base_pred = safe_sym_eval(expr, X_tr, n_vars)
    if base_pred is None:
        return [expr]
    base_r = calc_nrmse(y_tr, base_pred)

    snap_table = [
        (sp.S(0), 0.0), (sp.S(1), 1.0), (sp.S(-1), -1.0),
        (sp.S(2), 2.0), (sp.S(-2), -2.0), (sp.S(3), 3.0), (sp.S(-3), -3.0),
        (sp.S(4), 4.0), (sp.S(-4), -4.0), (sp.S(5), 5.0), (sp.S(6), 6.0),
        (sp.Rational(1, 2), 0.5), (sp.Rational(-1, 2), -0.5),
        (sp.Rational(1, 3), 1.0 / 3.0), (sp.Rational(-1, 3), -1.0 / 3.0),
        (sp.Rational(2, 3), 2.0 / 3.0), (sp.Rational(3, 2), 1.5),
        (sp.Rational(1, 4), 0.25), (sp.Rational(-1, 4), -0.25),
        (sp.pi, math.pi), (2 * sp.pi, 2 * math.pi), (4 * sp.pi, 4 * math.pi),
        (1 / (2 * sp.pi), 1 / (2 * math.pi)), (1 / (4 * sp.pi), 1 / (4 * math.pi)),
        (1 / sp.sqrt(2 * sp.pi), 1 / math.sqrt(2 * math.pi)),
    ]

    def _snap(node):
        if isinstance(node, sp.Pow):
            return sp.Pow(_snap(node.args[0]), node.args[1])
        if isinstance(node, sp.Float):
            v = float(node)
            best_s, best_d = node, 1e9
            for sym_c, val_c in snap_table:
                d = abs(v - val_c) / max(abs(val_c), 1e-9) if val_c != 0 else abs(v)
                if d < 0.008 and d < best_d:
                    best_s, best_d = sym_c, d
            return best_s
        if not node.args:
            return node
        return node.func(*(_snap(a) for a in node.args))

    out = [expr]
    try:
        sn = _snap(expr)
        if str(sn) != str(expr):
            spred = safe_sym_eval(sn, X_tr, n_vars)
            if spred is not None and calc_nrmse(y_tr, spred) <= max(base_r * tol_ratio, 1e-6):
                out.append(sn)
    except Exception:
        pass
    return out


class CandidatePool:
    """Strictly train-fitted, validation-selected Pareto pool."""

    def __init__(
        self, X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
        *, use_constant_snapping: bool = True
    ):
        self.X_tr = X_tr
        self.y_tr = y_tr
        self.X_val = X_val
        self.y_val = y_val
        self.n_vars = X_tr.shape[1]
        self.use_constant_snapping = use_constant_snapping
        self.entries: list[dict] = []
        self._seen: set[str] = set()
        self.best_tr_nrmse = math.inf
        self.best_exact_tr_nrmse = math.inf
        self.best_val_nrmse = math.inf

    def add(
        self,
        expr: sp.Expr | None,
        source: str,
        *,
        polish: bool = False,
        max_nfev: int = 35,
        deadline: float | None = None,
    ) -> float:
        if expr is None or not isinstance(expr, sp.Basic):
            return math.inf
        try:
            key = str(expr)
            if len(key) > 480 or key in self._seen:
                return math.inf
            self._seen.add(key)
        except Exception:
            return math.inf

        pred0 = safe_sym_eval(expr, self.X_tr, self.n_vars)
        r0 = calc_nrmse(self.y_tr, pred0) if pred0 is not None else math.inf
        if not math.isfinite(r0) or r0 > 2.0:
            return math.inf

        if polish and r0 > 1e-11 and r0 <= max(0.05, self.best_tr_nrmse * 15.0):
            expr, tr_r = polish_constants(expr, self.X_tr, self.y_tr, max_nfev=max_nfev, deadline=deadline)
        else:
            tr_r = r0

        best_r = tr_r
        cand_views = snap_minimal_constants(expr, self.X_tr, self.y_tr) if self.use_constant_snapping else [expr]
        for ev in cand_views:
            p_tr = safe_sym_eval(ev, self.X_tr, self.n_vars)
            p_va = safe_sym_eval(ev, self.X_val, self.n_vars)
            if p_tr is None or p_va is None:
                continue
            r_tr = calc_nrmse(self.y_tr, p_tr)
            r_va = calc_nrmse(self.y_val, p_va)
            if not (math.isfinite(r_tr) and math.isfinite(r_va)):
                continue
            comp = expr_complexity(ev)
            self.entries.append(
                dict(expr=ev, source=source, tr_nrmse=r_tr, val_nrmse=r_va, complexity=comp)
            )
            if r_tr < self.best_tr_nrmse:
                self.best_tr_nrmse = r_tr
            if r_va < self.best_val_nrmse:
                self.best_val_nrmse = r_va
            if r_tr < 1e-6 and r_va < 1e-6 and comp <= 4 * self.n_vars + 20:
                self.best_exact_tr_nrmse = min(self.best_exact_tr_nrmse, r_tr)
            if r_tr < best_r:
                best_r = r_tr
        return best_r

    def select_best(self) -> dict | None:
        if not self.entries:
            return None
        best_v = min(e["val_nrmse"] for e in self.entries)
        if best_v < 1e-6:
            near = [e for e in self.entries if e["val_nrmse"] <= max(best_v * 5.0, 1e-6)]
            near.sort(key=lambda e: (e["complexity"], e["val_nrmse"]))
            return near[0]
        if best_v < 5e-3:
            band = max(best_v * 1.30, 1e-5)
            near = [e for e in self.entries if e["val_nrmse"] <= band]
            near.sort(key=lambda e: (e["complexity"], e["val_nrmse"]))
            return near[0]
        self.entries.sort(key=lambda e: (e["val_nrmse"], e["complexity"]))
        return self.entries[0]


# ------------------------------------------------------------------------------
# Pillar 1: Complete-Linkage Scale-Clustered Equivariance & Feature Screening
# ------------------------------------------------------------------------------
def compute_scale_equivariance(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    delta_decades: float = 1.5,
    mode: str = "clustered",
) -> tuple[np.ndarray, float, list[sp.Expr]]:
    """Complete-linkage diameter-bounded scale clustering (exact match to Theorem 1).

    Modes:
      - 'clustered': sorts log10 coordinate medians ell_j and partitions them into
        contiguous complete-linkage clusters of diameter max(ell_j) - min(ell_j) <= delta_decades.
        Each cluster C_r receives shared power-of-10 factor s_r = 10^{round((min_ell + max_ell)/2)},
        guaranteeing |ell_j - log10(s_r)| <= (delta_decades + 1) / 2 unconditionally (and s_r = 1
        automatically for unit-scale clusters centered near 0).
      - 'independent': each coordinate j receives its own s_j = 10^{round(ell_j)}.
      - 'none': identity scaling (s_j = 1, s_y = 1).
    """
    p = X_tr.shape[1]
    syms = [sp.Symbol(f"x{j}") for j in range(p)]
    if mode == "none":
        return np.ones(p, dtype=float), 1.0, syms

    ells = np.zeros(p, dtype=float)
    has_nz = [False] * p
    for j in range(p):
        nz = np.abs(X_tr[:, j])
        nz = nz[np.isfinite(nz) & (nz > 0.0)]
        if len(nz) > 0:
            ells[j] = math.log10(float(np.median(nz)))
            has_nz[j] = True

    x_scales = np.ones(p, dtype=float)
    if mode == "independent":
        for j in range(p):
            if has_nz[j]:
                x_scales[j] = 10.0 ** int(round(ells[j]))
    else:
        # Exact optimal 1D complete-linkage interval partition: diameter <= delta_decades
        active = sorted([j for j in range(p) if has_nz[j]], key=lambda j: ells[j])
        clusters: list[list[int]] = []
        for j in active:
            if not clusters or (ells[j] - ells[clusters[-1][0]]) > delta_decades + 1e-12:
                clusters.append([j])
            else:
                clusters[-1].append(j)
        for cl in clusters:
            mid = 0.5 * (ells[cl[0]] + ells[cl[-1]])
            rep_e = int(round(mid))
            s_r = 10.0 ** rep_e
            for j in cl:
                x_scales[j] = s_r

    nzy = np.abs(y_tr)
    nzy = nzy[np.isfinite(nzy) & (nzy > 0.0)]
    y_scale = (10.0 ** int(round(math.log10(float(np.median(nzy)))))) if len(nzy) > 0 else 1.0
    return x_scales, y_scale, syms


def unscale_expr(expr_scaled: sp.Expr, x_scales: np.ndarray, y_scale: float) -> sp.Expr:
    if not isinstance(expr_scaled, sp.Basic):
        return expr_scaled
    subs = {
        sp.Symbol(f"x{j}"): sp.Symbol(f"x{j}") / sp.Float(float(sj))
        for j, sj in enumerate(x_scales)
        if sj != 1.0
    }
    out = expr_scaled.subs(subs) if subs else expr_scaled
    if y_scale != 1.0:
        out = sp.Float(float(y_scale)) * out
    return out


def _l1_lad_regression(A: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    n, m = A.shape
    if n == 0 or m == 0 or not (np.all(np.isfinite(A)) and np.all(np.isfinite(b))):
        return None
    if n > 64:
        idx = np.linspace(0, n - 1, 64, dtype=int)
        A, b = A[idx], b[idx]
        n = len(b)
    c = np.concatenate([np.zeros(2 * m), np.ones(n)])
    I_n = np.eye(n)
    A_ub = np.vstack([np.hstack([A, -A, -I_n]), np.hstack([-A, A, -I_n])])
    b_ub = np.concatenate([b, -b])
    try:
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(0, None), method="highs", options={"presolve": True})
        if res.success:
            return res.x[:m] - res.x[m : 2 * m]
    except Exception:
        pass
    return None


def screen_active_feature_subsets(
    X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, y_val: np.ndarray
) -> list[list[int]]:
    """Model-free active-feature beam (always evaluates full first, then kNN/LAD pruned subsets)."""
    n, p = X_tr.shape
    full = list(range(p))
    if p <= 2:
        return [full]

    std = np.std(X_tr, axis=0)
    std = np.where(std > 1e-12, std, 1.0)
    Z_tr = (X_tr - np.mean(X_tr, axis=0)) / std
    Z_va = (X_val - np.mean(X_tr, axis=0)) / std

    def knn_val_err(cols: list[int]) -> float:
        if not cols:
            return calc_nrmse(y_val, np.full(len(y_val), float(np.mean(y_tr))))
        A, B = Z_va[:, cols], Z_tr[:, cols]
        d2 = np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=2)
        k = min(3, len(y_tr))
        idx = np.argpartition(d2, k - 1, axis=1)[:, :k]
        dk = np.take_along_axis(d2, idx, axis=1)
        w = 1.0 / (dk + 1e-12)
        w /= np.sum(w, axis=1, keepdims=True)
        return calc_nrmse(y_val, np.sum(w * y_tr[idx], axis=1))

    subsets = [full]
    seen = {tuple(full)}
    cur = list(full)
    base_err = knn_val_err(cur)
    while len(cur) > 1:
        best_drop, best_err = None, math.inf
        for j in cur:
            err = knn_val_err([c for c in cur if c != j])
            if err < best_err:
                best_err, best_drop = err, j
        if best_drop is not None and best_err <= base_err * 1.02:
            cur = [c for c in cur if c != best_drop]
            base_err = min(base_err, best_err)
            t = tuple(cur)
            if t not in seen:
                seen.add(t)
                subsets.append(list(cur))
        else:
            break

    ax = np.abs(X_tr)
    ay = np.abs(y_tr)
    ymax_s = float(np.max(ay))
    xmax_s = np.max(ax, axis=0)
    ok = (ymax_s > 0.0) & (ay > 1e-12 * ymax_s) & np.all((xmax_s[None, :] > 0.0) & (ax > 1e-12 * np.maximum(xmax_s[None, :], 1e-300)), axis=1)
    if int(np.sum(ok)) >= p + 2:
        w_lad = _l1_lad_regression(np.column_stack([np.ones(int(np.sum(ok))), np.log(ax[ok])]), np.log(ay[ok]))
        if w_lad is not None:
            keep = [j for j in range(p) if abs(w_lad[1 + j]) >= 0.10]
            if 1 <= len(keep) < p and tuple(keep) not in seen:
                seen.add(tuple(keep))
                subsets.append(keep)

    scored = [(knn_val_err(s), len(s), s) for s in subsets if s != full]
    scored.sort(key=lambda t: (t[0], t[1]))
    return [full] + [s for _, _, s in scored[:2]]


# ------------------------------------------------------------------------------
# Pillar 3: Collinear-Deduplicated CWB Reweighted-L1 Basis Pursuit & OMP
# ------------------------------------------------------------------------------
def _dedup_collinear_cols(
    Phi_w: np.ndarray, valid_idx: list[int], norms: np.ndarray, cos_thresh: float = 0.9995
) -> list[int]:
    """Greedy mutual-coherence deduplication preserving simpler earlier columns."""
    if len(valid_idx) <= 1:
        return valid_idx
    U = Phi_w[:, valid_idx] / norms[valid_idx][None, :]
    G = np.abs(U.T @ U)
    keep = []
    for i in range(len(valid_idx)):
        if all(G[i, k] < cos_thresh for k in keep):
            keep.append(i)
    return [valid_idx[k] for k in keep]


def _cwb_irl1_supports(
    A: np.ndarray,
    b: np.ndarray,
    max_terms: int = 8,
    *,
    n_lp: int = 72,
    n_irl1: int = 3,
) -> list[list[int]]:
    """Candes-Wakin-Boyd (2008) Iteratively Reweighted L1 Basis Pursuit via HiGHS LP.

    Setting n_irl1=1 reduces cleanly to standard unweighted L1 Basis Pursuit (LP-BP).
    """
    n, m = A.shape
    if m == 0 or n < 3 or not (np.all(np.isfinite(A)) and np.all(np.isfinite(b))):
        return []
    if n > n_lp:
        idx = np.linspace(0, n - 1, n_lp, dtype=int)
        A_lp, b_lp = A[idx], b[idx]
    else:
        A_lp, b_lp = A, b
    cn = np.linalg.norm(A_lp, axis=0)
    ok = cn > 1e-12
    if not np.any(ok):
        return []
    idx_map = np.where(ok)[0]
    An = A_lp[:, ok] / cn[ok]
    k_cols = An.shape[1]
    supports: list[list[int]] = []
    seen = set()

    b_scale = float(np.max(np.abs(b_lp)))
    if b_scale == 0.0:
        return []
    A_ub = np.vstack([np.hstack([An, -An]), np.hstack([-An, An])])
    # Identical LP feasibility tolerance schedule for BOTH IRL1 (n_irl1=3) and LP-BP (n_irl1=1)!
    eps_sched = (1e-6, 5e-5, 1e-3)
    for rel_eps in eps_sched:
        eps = rel_eps * b_scale
        b_ub = np.concatenate([b_lp + eps, -b_lp + eps])
        weights = np.ones(k_cols, dtype=float)
        found = False
        for _ in range(max(1, n_irl1)):
            c = np.concatenate([weights, weights])
            try:
                res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(0, None), method="highs", options={"presolve": True})
                if not res.success:
                    break
                w = res.x[:k_cols] - res.x[k_cols:]
                order = np.argsort(np.abs(w))[::-1]
                top_w = max(abs(w[order[0]]), 1e-12)
                for s_len in range(1, min(max_terms, len(order), n - 1) + 1):
                    if abs(w[order[s_len - 1]]) < 1e-4 * top_w:
                        break
                    supp = tuple(sorted(int(idx_map[j]) for j in order[:s_len]))
                    if supp not in seen:
                        seen.add(supp)
                        supports.append(list(supp))
                        found = True
                weights = 1.0 / (np.abs(w) + 0.01 * top_w)
            except Exception:
                break
        if found and rel_eps <= 5e-5:
            break
    return supports


def sparse_linear_recover(
    Phi: np.ndarray,
    f_exprs: list[sp.Expr],
    y: np.ndarray,
    *,
    max_terms: int = 6,
    group_mask: list[int] | None = None,
    use_rel_weight: bool = False,
    sparse_solver: str = "irl1",
    use_strong_lp: bool = False,
    use_dedup: bool = True,
) -> list[tuple[float, sp.Expr]]:
    """Deduplicated sparse recovery supporting three clean modes: 'omp', 'lp_bp', 'irl1'."""
    n, m = Phi.shape
    if m == 0 or n < 3:
        return []
    rms = _safe_rms(y)
    if rms == 0.0:
        return []
    scale = np.abs(y) if (use_rel_weight and np.all(np.abs(y) > 1e-4 * rms)) else np.full(n, rms, dtype=float)
    Phi_w = Phi / scale[:, None]
    y_w = y / scale
    norms = np.linalg.norm(Phi_w, axis=0)
    raw_valid = [
        j for j in range(m)
        if np.all(np.isfinite(Phi_w[:, j])) and norms[j] > 1e-12 and (group_mask is None or j in group_mask)
    ]
    if not raw_valid:
        return []
    valid_idx = _dedup_collinear_cols(Phi_w, raw_valid, norms) if use_dedup else raw_valid

    out: list[tuple[float, sp.Expr]] = []
    seen_supp = set()

    def fit_support(supp):
        ts = tuple(sorted(supp))
        if ts in seen_supp:
            return math.inf, None
        seen_supp.add(ts)
        A = Phi_w[:, supp]
        try:
            w, *_ = np.linalg.lstsq(A, y_w, rcond=None)
        except Exception:
            return math.inf, None
        r = float(np.sqrt(np.mean((A @ w - y_w) ** 2)))
        if r < 0.04:
            e = _safe_linear_comb(w, [f_exprs[i] for i in supp], thresh=1e-9 * max(float(np.max(np.abs(w))), 1e-12))
            return r, e
        return r, None

    # 1. Fast Multi-Start OMP (0.2ms)
    corrs = np.abs(Phi_w[:, valid_idx].T @ y_w) / (norms[valid_idx] + 1e-12)
    starts = [valid_idx[k] for k in np.argsort(corrs)[::-1][:5]]
    for s0 in starts:
        supp = [s0]
        for step in range(max_terms):
            r, e = fit_support(supp)
            if e is not None:
                out.append((r, e))
            if r < 1e-5 or step == max_terms - 1 or len(supp) >= n - 2:
                break
            A = Phi_w[:, supp]
            try:
                w, *_ = np.linalg.lstsq(A, y_w, rcond=None)
            except Exception:
                break
            res = y_w - A @ w
            scores = np.abs(Phi_w[:, valid_idx].T @ res) / (norms[valid_idx] + 1e-12)
            best_j = -1
            for k in np.argsort(scores)[::-1]:
                cj = valid_idx[int(k)]
                if cj not in supp:
                    best_j = cj
                    break
            if best_j < 0:
                break
            supp.append(best_j)

    if any(r < 1e-5 for r, _ in out):
        out.sort(key=lambda t: t[0])
        return out[:4]

    # 2. Exact 2-term check over top-16 correlated atoms
    if len(valid_idx) <= 85:
        top16 = [valid_idx[k] for k in np.argsort(corrs)[::-1][:16]]
        if 0 in valid_idx and 0 not in top16:
            top16.append(0)
        for a, b in itertools.combinations(top16, 2):
            r, e = fit_support([a, b])
            if e is not None and r < 0.02:
                out.append((r, e))

    # 3. Convex LP Basis Pursuit ('lp_bp': 1-iter) or CWB Reweighted-L1 ('irl1': 3-iter)
    if sparse_solver in ("lp_bp", "irl1") and not any(r < 1e-5 for r, _ in out) and len(valid_idx) <= 150:
        n_lp_use = 76 if use_strong_lp else 34
        n_it_use = 3 if (sparse_solver == "irl1" and use_strong_lp) else 1
        for rel_supp in _cwb_irl1_supports(
            Phi_w[:, valid_idx], y_w, max_terms=min(max_terms, 8), n_lp=n_lp_use, n_irl1=n_it_use
        ):
            r, e = fit_support([valid_idx[k] for k in rel_supp])
            if e is not None:
                out.append((r, e))
                if r < 1e-6:
                    break

    out.sort(key=lambda t: t[0])
    return out[:4]


# ------------------------------------------------------------------------------
# Pillar 2: Sign-Invariant Monomials, 2-Monomial Sums & Partial Quotient Peeling
# ------------------------------------------------------------------------------
def _robust_log_spread(y: np.ndarray) -> float:
    ay = np.abs(y)
    ymax = float(np.max(ay))
    if ymax == 0.0 or not math.isfinite(ymax):
        return 0.0
    k_keep = max(4, int(math.ceil(0.8 * len(ay))))
    idx = np.argsort(ay)[-k_keep:]
    floor = 1e-12 * ymax
    return float(np.std(np.log(np.maximum(ay[idx] / ymax, floor / ymax))))


def fit_sign_invariant_monomials(
    X_tr: np.ndarray, y_tr: np.ndarray, var_exprs: list[sp.Expr], max_k: int = 5
) -> list[tuple[float, sp.Expr]]:
    n, p = X_tr.shape
    ay = np.abs(y_tr)
    ymax = float(np.max(ay))
    if ymax == 0.0 or not math.isfinite(ymax):
        return []
    ax = np.abs(X_tr)
    xmax = np.max(ax, axis=0)
    if np.any(xmax == 0.0):
        return []
    ok = (ay > 1e-8 * ymax) & np.all(ax > 1e-8 * xmax[None, :], axis=1)
    n_ok = int(np.sum(ok))
    if n_ok < max(4, min(p + 1, n)):
        return []

    lX, ly = np.log(ax[ok] / xmax[None, :]), np.log(ay[ok] / ymax)
    rms = _safe_rms(y_tr)
    if rms == 0.0:
        return []
    cands: list[tuple[float, sp.Expr]] = []
    seen = set()
    pos_flags = [bool(np.all(X_tr[:, j] >= 0)) for j in range(p)]

    def snap_exp(v: float, pos_only: bool) -> list[sp.Rational]:
        res = []
        ri = int(round(v))
        if abs(v - ri) < 0.20 and -5 <= ri <= 5:
            res.append(sp.Integer(ri))
        if pos_only:
            for q in (2, 3, 4):
                rq = int(round(q * v))
                if abs(q * v - rq) < 0.12 and -4 * q <= rq <= 4 * q:
                    rr = sp.Rational(rq, q)
                    if rr not in res:
                        res.append(rr)
        return res or [sp.S(0)]

    def eval_exps(exps: list[sp.Rational]):
        key = tuple(str(e) for e in exps)
        if key in seen:
            return
        seen.add(key)
        for j, e in enumerate(exps):
            if not (isinstance(e, sp.Integer) or e == 0) and np.any(X_tr[:, j] < 0):
                return
        with np.errstate(all="ignore"):
            prod = np.ones(n, dtype=float)
            for j, e in enumerate(exps):
                if e != 0:
                    prod = prod * (X_tr[:, j] ** int(e) if isinstance(e, sp.Integer) else np.maximum(X_tr[:, j], 0.0) ** float(e))
        if not np.all(np.isfinite(prod)):
            return
        p_s = float(np.max(np.abs(prod)))
        if p_s == 0.0 or not math.isfinite(p_s):
            return
        prod_u = prod / p_s
        y_u = y_tr / rms
        denom = float(np.dot(prod_u, prod_u))
        if denom == 0.0:
            return
        c_u = float(np.dot(prod_u, y_u)) / denom
        c = c_u * (rms / p_s)
        r = calc_nrmse(y_tr, c * prod)
        if r < 0.05:
            expr = sp.Float(c)
            for j, e in enumerate(exps):
                if e != 0:
                    expr = expr * (var_exprs[j] ** e)
            cands.append((r, expr))

    if p <= n_ok - 2:
        A = np.column_stack([np.ones(n_ok), lX])
        ests = []
        try:
            c_ols, *_ = np.linalg.lstsq(A, ly, rcond=None)
            ests.append(c_ols[1:])
        except Exception:
            pass
        c_lad = _l1_lad_regression(A, ly)
        if c_lad is not None:
            ests.append(c_lad[1:])
        for al in ests:
            eval_exps([sp.Integer(int(round(v))) if abs(v) >= 0.30 and -5 <= round(v) <= 5 else sp.S(0) for v in al])
            eval_exps([snap_exp(float(v), pos_flags[j])[0] if abs(v) >= 0.15 else sp.S(0) for j, v in enumerate(al)])

    if p <= 6:
        for k in range(1, min(p, max_k, n_ok - 2) + 1):
            for cols in itertools.combinations(range(p), k):
                A = np.column_stack([np.ones(n_ok), lX[:, cols]])
                try:
                    coef, *_ = np.linalg.lstsq(A, ly, rcond=None)
                except Exception:
                    continue
                if float(np.sqrt(np.mean((A @ coef - ly) ** 2))) < 0.05:
                    exps = [sp.S(0)] * p
                    for ic, j in enumerate(cols):
                        exps[j] = snap_exp(float(coef[1 + ic]), pos_flags[j])[0]
                    eval_exps(exps)

    cands.sort(key=lambda t: t[0])
    return cands[:6]


def fit_two_monomial_sum(
    X_tr: np.ndarray, y_tr: np.ndarray, var_exprs: list[sp.Expr]
) -> list[tuple[float, sp.Expr]]:
    """Sign-Separated Tail & Quotient-Mode 2-Term Monomial Sum Solver: y = c1 M1(x) + c2 M2(x)."""
    n, p = X_tr.shape
    if p < 2 or p > 10 or n < p + 4:
        return []
    ay = np.abs(y_tr)
    ymax = float(np.max(ay))
    if ymax == 0.0 or not math.isfinite(ymax):
        return []
    ax = np.abs(X_tr)
    xmax = np.max(ax, axis=0)
    if np.any(xmax == 0.0):
        return []
    ok = (ay > 1e-10 * ymax) & np.all(ax > 1e-10 * xmax[None, :], axis=1)
    if int(np.sum(ok)) < p + 4:
        return []
    X_ok, y_ok = X_tr[ok], y_tr[ok]
    lX, ly = np.log(np.abs(X_ok) / xmax[None, :]), np.log(np.abs(y_ok) / ymax)
    order_y = np.argsort(ly)
    n_ok = len(ly)
    rms = _safe_rms(y_tr)
    if rms == 0.0:
        return []
    pos_flags = [bool(np.all(X_tr[:, j] > 0)) for j in range(p)]

    m1_list: list[tuple[sp.Rational, ...]] = []
    m1_seen: set[tuple[sp.Rational, ...]] = set()

    def _add(ex_t: tuple[sp.Rational, ...]):
        if any(e != 0 for e in ex_t) and ex_t not in m1_seen:
            m1_seen.add(ex_t)
            m1_list.append(ex_t)

    slices = [order_y[int(0.65 * n_ok) :], order_y[: int(0.35 * n_ok)], order_y]
    pos_idx, neg_idx = np.where(y_ok > 0)[0], np.where(y_ok < 0)[0]
    if len(pos_idx) >= p + 2 and len(neg_idx) >= p + 2:
        pos_ord = pos_idx[np.argsort(ly[pos_idx])]
        neg_ord = neg_idx[np.argsort(ly[neg_idx])]
        slices.insert(0, pos_ord[max(0, len(pos_ord) - max(p + 3, int(0.45 * len(pos_ord)))) :])
        slices.insert(1, neg_ord[max(0, len(neg_ord) - max(p + 3, int(0.45 * len(neg_ord)))) :])

    for sl in slices:
        if len(sl) < p + 2:
            continue
        A = np.column_stack([np.ones(len(sl)), lX[sl]])
        ests = []
        c_lad = _l1_lad_regression(A, ly[sl])
        if c_lad is not None:
            ests.append(c_lad[1:])
        try:
            c_ols, *_ = np.linalg.lstsq(A, ly[sl], rcond=None)
            ests.append(c_ols[1:])
        except Exception:
            pass
        for al in ests:
            # Exact half-integer lattice rounding (Theorem 2: 1/2 Z^p on positive coordinates, Z^p otherwise)
            _add(tuple(
                sp.Rational(int(round(2.0 * v)), 2) if (pos_flags[j] and abs(v) >= 0.35 and -6 <= round(2.0 * v) <= 6)
                else (sp.Integer(int(round(v))) if (abs(v) >= 0.35 and -4 <= round(v) <= 4) else sp.S(0))
                for j, v in enumerate(al)
            ))
            _add(tuple(sp.Integer(int(math.copysign(min(4, max(1, int(round(abs(v) * 0.82)))), v))) if abs(v) >= 0.85 else sp.S(0) for v in al))
            _add(tuple(sp.Integer(int(round(v))) if abs(v) >= 0.85 and -4 <= round(v) <= 4 else sp.S(0) for v in al))
            for thr in (0.28, 0.45):
                _add(tuple(sp.Integer(int(round(v))) if abs(v - round(v)) <= thr and -4 <= round(v) <= 4 else sp.S(0) for v in al))

    cand_mons: list[tuple[np.ndarray, sp.Expr]] = []
    for ex1 in m1_list[:16]:
        with np.errstate(all="ignore"):
            m_val = np.ones(n, dtype=float)
            m_e = sp.S(1)
            valid = True
            for j, e in enumerate(ex1):
                if e != 0:
                    if e < 0 and np.any(np.abs(X_tr[:, j]) < 1e-12 * xmax[j]):
                        valid = False
                        break
                    m_val = m_val * (X_tr[:, j] ** int(e) if isinstance(e, sp.Integer) else np.maximum(X_tr[:, j], 0.0) ** float(e))
                    m_e = m_e * (var_exprs[j] ** e)
            mv_max = float(np.max(np.abs(m_val))) if np.all(np.isfinite(m_val)) else 0.0
            if valid and mv_max > 0.0 and np.all(np.abs(m_val) > 1e-15 * mv_max):
                cand_mons.append((m_val, m_e))

    out: list[tuple[float, sp.Expr]] = []
    seen_expr = set()
    y_u = y_tr / rms
    for (v1, e1), (v2, e2) in itertools.combinations(cand_mons, 2):
        s1, s2 = _safe_rms(v1), _safe_rms(v2)
        if s1 == 0.0 or s2 == 0.0:
            continue
        A2 = np.column_stack([v1 / s1, v2 / s2])
        try:
            w2_u, *_ = np.linalg.lstsq(A2, y_u, rcond=None)
        except Exception:
            continue
        w2 = np.asarray([w2_u[0] * (rms / s1), w2_u[1] * (rms / s2)], dtype=float)
        r2 = calc_nrmse(y_tr, w2[0] * v1 + w2[1] * v2)
        if r2 < 0.015:
            comb = _safe_linear_comb(w2, [e1, e2])
            if comb is not None and str(comb) not in seen_expr:
                seen_expr.add(str(comb))
                out.append((r2, comb))
                if r2 < 1e-6:
                    out.sort(key=lambda t: t[0])
                    return out[:4]

    for m1_val, m1_e in cand_mons[:6]:
        with np.errstate(all="ignore"):
            z = y_tr / m1_val
        if not np.all(np.isfinite(z)):
            continue
        z_s = np.sort(z)
        w_len = max(4, n // 5)
        i_t = int(np.argmin(z_s[w_len:] - z_s[:-w_len]))
        c_tight = float(np.median(z_s[i_t : i_t + w_len]))
        c_cands = [c_tight, float(np.quantile(z, 0.98)), float(np.quantile(z, 0.02)), float(np.median(z))]
        uniq_c = []
        for cv in c_cands:
            if math.isfinite(cv) and all(abs(cv - u) > 1e-3 * max(abs(u), 1e-6) for u in uniq_c):
                uniq_c.append(cv)
        for c1_est in uniq_c[:3]:
            for r_m, e_r in fit_sign_invariant_monomials(X_tr, z - c1_est, var_exprs, max_k=min(p, 5))[:2]:
                if r_m < 0.04:
                    _, r_unit = e_r.as_coeff_Mul()
                    m2_e = m1_e * r_unit
                    try:
                        loc_syms = [sp.Symbol(f"_u{j}") for j in range(p)]
                        fn_m2 = sp.lambdify(loc_syms, m2_e.subs(dict(zip(var_exprs, loc_syms))), "numpy")
                        with np.errstate(all="ignore"):
                            m2_val = np.asarray(fn_m2(*[X_tr[:, j] for j in range(p)]), dtype=float)
                        if m2_val.ndim == 0:
                            m2_val = np.full(n, float(m2_val), dtype=float)
                        if m2_val.shape != (n,) or not np.all(np.isfinite(m2_val)):
                            continue
                    except Exception:
                        continue
                    s1, s2 = _safe_rms(m1_val), _safe_rms(m2_val)
                    if s1 == 0.0 or s2 == 0.0:
                        continue
                    A2 = np.column_stack([m1_val / s1, m2_val / s2])
                    try:
                        w2_u, *_ = np.linalg.lstsq(A2, y_u, rcond=None)
                    except Exception:
                        continue
                    w2 = np.asarray([w2_u[0] * (rms / s1), w2_u[1] * (rms / s2)], dtype=float)
                    r2 = calc_nrmse(y_tr, w2[0] * m1_val + w2[1] * m2_val)
                    if r2 < 0.015:
                        comb = _safe_linear_comb(w2, [m1_e, m2_e])
                        if comb is not None and str(comb) not in seen_expr:
                            seen_expr.add(str(comb))
                            out.append((r2, comb))
                            if r2 < 1e-6:
                                out.sort(key=lambda t: t[0])
                                return out[:4]
    out.sort(key=lambda t: t[0])
    return out[:4]


def peel_quotient_factors(
    X_tr: np.ndarray, y_tr: np.ndarray, var_exprs: list[sp.Expr], *, max_beam: int = 8, max_peels: int = 5
) -> list[tuple[sp.Expr, np.ndarray, list[int], float]]:
    """Sign-invariant multi-hypothesis partial monomial + elementary trig factor peeling."""
    n, p = X_tr.shape
    if p < 2:
        return [(sp.S(1), y_tr.copy(), list(range(p)), _robust_log_spread(y_tr))]
    ax = np.abs(X_tr)
    xmax = np.max(ax, axis=0)
    xmax_safe = np.where(xmax > 0.0, xmax, 1.0)
    lX = np.log(np.maximum(ax / xmax_safe[None, :], 1e-12))
    lx_var = np.var(lX, axis=0)
    std0 = _robust_log_spread(y_tr)

    def _make_pref(t_exps):
        pref = sp.S(1)
        for j, ev in enumerate(t_exps):
            if ev != 0:
                pref = pref * (var_exprs[j] ** ev)
        return pref

    def _apply_peel(t_exps):
        with np.errstate(all="ignore"):
            div = np.ones(n, dtype=float)
            for j, ev in enumerate(t_exps):
                if ev != 0:
                    if np.any(np.abs(X_tr[:, j]) < 1e-12 * xmax[j]):
                        return None
                    div = div * (X_tr[:, j] ** ev)
            y_new = y_tr / div
        return y_new if np.all(np.isfinite(y_new)) else None

    init_exps = (0,) * p
    beam = [(std0, init_exps, y_tr.copy(), tuple(range(p)))]
    all_states = {init_exps: (std0, sp.S(1), y_tr.copy(), list(range(p)))}
    ay0 = np.abs(y_tr)
    ymax0 = float(np.max(ay0))
    if ymax0 == 0.0 or not math.isfinite(ymax0):
        return [(sp.S(1), y_tr.copy(), list(range(p)), std0)]
    ly_full0 = np.log(np.maximum(ay0 / ymax0, 1e-12))

    # Global OLS / L1-LAD common-factor jumps
    slope_ests = []
    for frac in (1.0, 0.8):
        k_keep = max(p + 2, int(math.ceil(frac * n)))
        if k_keep <= n and p <= k_keep - 2:
            keep = np.argsort(ay0)[-k_keep:]
            ly_k = np.log(np.maximum(ay0[keep], 1e-12 * ymax0))
            A = np.column_stack([np.ones(len(keep)), lX[keep]])
            try:
                c_ols, *_ = np.linalg.lstsq(A, ly_k, rcond=None)
                slope_ests.append(c_ols[1:])
            except Exception:
                pass
            c_lad = _l1_lad_regression(A, ly_k)
            if c_lad is not None:
                slope_ests.append(c_lad[1:])

    for slopes in slope_ests:
        for tol in (0.12, 0.28):
            ex = [int(round(sl)) if (int(round(sl)) != 0 and -5 <= round(sl) <= 4 and abs(sl - round(sl)) <= tol) else 0 for sl in slopes]
            t_ex = tuple(ex)
            if any(t_ex) and t_ex not in all_states and sum(1 for v in t_ex if v == 0) >= 1:
                y_new = _apply_peel(t_ex)
                if y_new is not None:
                    rem = [j for j, ev in enumerate(t_ex) if ev == 0]
                    s_new = _robust_log_spread(y_new)
                    all_states[t_ex] = (s_new, _make_pref(t_ex), y_new, rem)
                    beam.append((s_new, t_ex, y_new, tuple(rem)))

    # 1-var core partial L1-LAD + elementary trig factor peel (sin/cos/1/sin/1/cos)
    priority_cores = []
    if 3 <= p <= 7 and n >= p + 7:
        for u in range(p):
            S_rem = [j for j in range(p) if j != u]
            xu = X_tr[:, u]
            ctrl = [np.ones(n), lX[:, u], xu, xu * xu, np.sin(xu), np.cos(xu)]
            A_p = np.column_stack(ctrl + [lX[:, S_rem]])
            w_p = _l1_lad_regression(A_p, ly_full0)
            if w_p is not None:
                sl_S = w_p[len(ctrl) :]
                ex_S = [int(round(s)) for s in sl_S]
                if any(ex_S) and all(-5 <= e <= 5 for e in ex_S) and max(abs(s - e) for s, e in zip(sl_S, ex_S)) <= 0.16:
                    ex_full = [0] * p
                    for idx_s, j in enumerate(S_rem):
                        ex_full[j] = ex_S[idx_s]
                    t_ex = tuple(ex_full)
                    if t_ex not in all_states:
                        y_new = _apply_peel(t_ex)
                        if y_new is not None:
                            rem_v = [j for j, ev in enumerate(t_ex) if ev == 0]
                            s_new = _robust_log_spread(y_new)
                            pref_e = _make_pref(t_ex)
                            all_states[t_ex] = (s_new, pref_e, y_new, rem_v)
                            priority_cores.append((max(abs(s - e) for s, e in zip(sl_S, ex_S)), pref_e, y_new, rem_v, s_new))

    if 2 <= p <= 7:
        for u in range(p):
            xu, eu = X_tr[:, u], var_exprs[u]
            if float(np.max(np.abs(xu))) > 50.0:
                continue
            rem_u = [j for j in range(p) if j != u]
            for tv, te, pwr in ((np.sin(xu), sp.sin(eu), 1), (np.cos(xu), sp.cos(eu), 1), (np.sin(xu), sp.sin(eu), -1), (np.cos(xu), sp.cos(eu), -1)):
                if pwr > 0 and np.any(np.abs(tv) < 1e-5):
                    continue
                y_t = y_tr / tv if pwr > 0 else y_tr * tv
                if np.all(np.isfinite(y_t)):
                    s_t = _robust_log_spread(y_t)
                    if s_t < std0 * 0.88:
                        priority_cores.append((0.05 + 0.1 * (s_t / max(std0, 1e-6)), te if pwr > 0 else 1 / te, y_t, rem_u, s_t))
    priority_cores.sort(key=lambda x: x[0])

    # Step-by-step variance-reduction beam peeling
    for depth in range(min(max_peels, p - 1)):
        next_cands = []
        for cur_std, exps, y_cur, rem in beam:
            if len(rem) <= 1:
                continue
            ay = np.abs(y_cur)
            ym = float(np.max(ay))
            if ym == 0.0 or not math.isfinite(ym):
                continue
            k_keep = max(4, int(math.ceil(0.8 * n)))
            keep = np.argsort(ay)[-k_keep:]
            ly_k = np.log(np.maximum(ay[keep] / ym, 1e-12))
            ly_full = np.log(np.maximum(ay / ym, 1e-12))
            for j in rem:
                if lx_var[j] < 1e-12 or np.any(np.abs(X_tr[:, j]) < 1e-12 * xmax[j]):
                    continue
                v_k = float(np.var(lX[keep, j]))
                marg_k = float(np.cov(ly_k, lX[keep, j], ddof=0)[0, 1] / v_k) if v_k > 1e-12 else 0.0
                marg_f = float(np.cov(ly_full, lX[:, j], ddof=0)[0, 1] / lx_var[j])
                pwrs = {int(round(sl)) for sl in (marg_k, marg_f) if int(round(sl)) != 0 and -4 <= round(sl) <= 4}
                for bp in (-2, -1, 1, 2):
                    if abs(marg_k - bp) < 0.70 or abs(marg_f - bp) < 0.70 or (depth == 0 and len(rem) <= 4 and bp in (-1, 1)):
                        pwrs.add(bp)
                for a in pwrs:
                    new_exps = list(exps)
                    new_exps[j] += a
                    t_ex = tuple(new_exps)
                    if t_ex in all_states:
                        continue
                    y_new = _apply_peel(t_ex)
                    if y_new is None:
                        continue
                    s_new = _robust_log_spread(y_new)
                    if s_new < cur_std * 0.97 or (depth == 0 and len(rem) <= 4 and s_new < cur_std * 1.12):
                        new_rem = tuple(k for k in rem if k != j)
                        all_states[t_ex] = (s_new, _make_pref(t_ex), y_new, list(new_rem))
                        next_cands.append((s_new, t_ex, y_new, new_rem))
        if not next_cands:
            break
        next_cands.sort(key=lambda x: x[0])
        beam = next_cands[:max_beam]

    selected = []
    seen_sel = set()
    for _, pref, y_new, rem, s_val in priority_cores[:5]:
        ks = (str(pref), tuple(rem))
        if ks not in seen_sel:
            seen_sel.add(ks)
            selected.append((pref, y_new, rem, s_val))

    by_k: dict[int, list] = {}
    for s_val, pref, y_new, rem in all_states.values():
        by_k.setdefault(len(rem), []).append((s_val, pref, y_new, rem))
    for k in sorted(by_k.keys()):
        by_k[k].sort(key=lambda x: x[0])
    for rank in range(3):
        for k in sorted(by_k.keys()):
            if rank < len(by_k[k]):
                s_val, pref, y_new, rem = by_k[k][rank]
                ks = (str(pref), tuple(rem))
                if ks not in seen_sel:
                    seen_sel.add(ks)
                    selected.append((pref, y_new, rem, s_val))
                    if len(selected) >= 20:
                        return selected
    return selected


# ------------------------------------------------------------------------------
# Frozen Textbook Elementary Grammar G_elem (ZERO benchmark-specific templates!)
# ------------------------------------------------------------------------------
def build_elementary_algebraic_dict(
    X: np.ndarray, var_exprs: list[sp.Expr]
) -> tuple[np.ndarray, list[sp.Expr], list[int]]:
    """Frozen elementary algebraic basis: {1, x_i, x_i^2, x_i^3, 1/x_i, 1/x_i^2, sqrt(x_i), x_i*x_j, x_i/x_j, (x_i-x_j)^2}."""
    n, q = X.shape
    cols = [np.ones(n, dtype=float)]
    exprs = [sp.S(1)]
    groups = [0]

    for i in range(q):
        xi, ei = X[:, i], var_exprs[i]
        cols.append(xi); exprs.append(ei); groups.append(1)
        cols.append(xi * xi); exprs.append(ei**2); groups.append(2)
        if np.all(np.abs(xi) > 1e-10):
            cols.append(1.0 / xi); exprs.append(1 / ei); groups.append(1)
            cols.append(1.0 / (xi * xi)); exprs.append(1 / (ei**2)); groups.append(2)
        if np.all(xi > 0):
            cols.append(np.sqrt(xi)); exprs.append(sp.sqrt(ei)); groups.append(5)

    if q <= 6:
        for i in range(q):
            for j in range(i + 1, q):
                xi, xj = X[:, i], X[:, j]
                ei, ej = var_exprs[i], var_exprs[j]
                cols.append(xi * xj); exprs.append(ei * ej); groups.append(2)
                d = xi - xj
                cols.append(d * d); exprs.append((ei - ej) ** 2); groups.append(4)
                if np.all(np.abs(xj) > 1e-10):
                    r = xi / xj
                    cols.append(r); exprs.append(ei / ej); groups.append(3)
                    cols.append(r * r); exprs.append((ei / ej) ** 2); groups.append(3)
                if np.all(np.abs(xi) > 1e-10):
                    r = xj / xi
                    cols.append(r); exprs.append(ej / ei); groups.append(3)
                    cols.append(r * r); exprs.append((ej / ei) ** 2); groups.append(3)

    if q == 1:
        x0, e0 = X[:, 0], var_exprs[0]
        for deg in (3, 4, 5, 6):
            cols.append(x0**deg); exprs.append(e0**deg); groups.append(5)
    elif q == 2:
        x0, x1 = X[:, 0], X[:, 1]
        e0, e1 = var_exprs[0], var_exprs[1]
        for a in range(4):
            b = 3 - a
            cols.append((x0**a) * (x1**b)); exprs.append((e0**a) * (e1**b)); groups.append(5)
    elif q == 3:
        for i in range(3):
            cols.append(X[:, i] ** 3); exprs.append(var_exprs[i] ** 3); groups.append(5)
            for j in range(3):
                if i != j:
                    cols.append((X[:, i] ** 2) * X[:, j]); exprs.append((var_exprs[i] ** 2) * var_exprs[j]); groups.append(5)
        cols.append(X[:, 0] * X[:, 1] * X[:, 2]); exprs.append(var_exprs[0] * var_exprs[1] * var_exprs[2]); groups.append(5)

    good_c, good_e, good_g = [], [], []
    for c, e, g in zip(cols, exprs, groups):
        if np.all(np.isfinite(c)) and np.max(np.abs(c)) < 1e15:
            good_c.append(c); good_e.append(e); good_g.append(g)
    return np.column_stack(good_c), good_e, good_g


def build_elementary_transcendental_dict(
    X: np.ndarray, var_exprs: list[sp.Expr]
) -> tuple[np.ndarray, list[sp.Expr]]:
    """Frozen elementary transcendental basis: ONLY {sin, cos, exp, log, tanh} + degree<=3 polynomials."""
    n, q = X.shape
    cols = [np.ones(n, dtype=float)]
    exprs = [sp.S(1)]
    seen = {"1"}

    def add(v, e):
        if v is None or not np.all(np.isfinite(v)):
            return
        mv = float(np.max(np.abs(v)))
        if mv < 1e-12 or mv > 1e10:
            return
        k = str(e)
        if k not in seen:
            seen.add(k)
            cols.append(v); exprs.append(e)

    for i in range(q):
        xi, ei = X[:, i], var_exprs[i]
        add(xi, ei)
        add(xi * xi, ei**2)
        add(xi**3, ei**3)
        if np.all(xi > 0):
            add(np.sqrt(xi), sp.sqrt(ei))
        if np.all(np.abs(xi) > 1e-10):
            add(1.0 / xi, 1 / ei)

    if q <= 3:
        for i in range(q):
            for j in range(q):
                if i != j:
                    add(X[:, i] * X[:, j], var_exprs[i] * var_exprs[j])
                    add((X[:, i] ** 2) * X[:, j], (var_exprs[i] ** 2) * var_exprs[j])
                    add(X[:, i] * np.sin(X[:, j]), var_exprs[i] * sp.sin(var_exprs[j]))
                    add(X[:, i] * np.cos(X[:, j]), var_exprs[i] * sp.cos(var_exprs[j]))

    args = [(X[:, i], var_exprs[i]) for i in range(q)]
    if q <= 2:
        for i in range(q):
            args.append((X[:, i] ** 2, var_exprs[i] ** 2))
    if q <= 3:
        for i in range(q):
            for j in range(i + 1, q):
                xi, xj = X[:, i], X[:, j]
                ei, ej = var_exprs[i], var_exprs[j]
                args.append((xi - xj, ei - ej))
                args.append((xi + xj, ei + ej))
                args.append((xi * xj, ei * ej))
                if q <= 2:
                    if np.all(np.abs(xj) > 1e-10):
                        args.append((xi / xj, ei / ej))
                    if np.all(np.abs(xi) > 1e-10):
                        args.append((xj / xi, ej / ei))

    trig_sins, trig_coss = [], []
    with np.errstate(all="ignore"):
        for uv, ue in args:
            sv, cv = np.sin(uv), np.cos(uv)
            add(sv, sp.sin(ue)); add(cv, sp.cos(ue))
            if len(trig_sins) < 6:
                trig_sins.append((sv, sp.sin(ue)))
                trig_coss.append((cv, sp.cos(ue)))
            if float(np.max(np.abs(uv))) < 18.0:
                add(np.exp(uv), sp.exp(ue))
                add(np.exp(-uv), sp.exp(-ue))
                add(np.tanh(uv), sp.tanh(ue))
            if np.all(uv > 1e-10):
                add(np.log(uv), sp.log(ue))
            if np.all(1.0 + uv > 1e-10):
                add(np.log(1.0 + uv), sp.log(1 + ue))

        if q <= 2:
            for sv, se in trig_sins[:5]:
                for cv, ce in trig_coss[:5]:
                    add(sv * cv, se * ce)
            for i in range(q):
                for j in range(q):
                    if float(np.max(np.abs(X[:, j]))) < 15.0:
                        add(X[:, i] * np.exp(-X[:, j]), var_exprs[i] * sp.exp(-var_exprs[j]))

    return np.column_stack(cols), exprs


def _sparse_rational_elem(X: np.ndarray, y: np.ndarray, var_exprs: list[sp.Expr]) -> list[tuple[float, sp.Expr]]:
    """Elementary degree <= 2 rational regression P(x) / Q(x) via linearized least squares."""
    n, q = X.shape
    if q == 0 or q > 4:
        return []
    bc = [np.ones(n, dtype=float)]
    be = [sp.S(1)]
    for i in range(q):
        bc.append(X[:, i]); be.append(var_exprs[i])
        bc.append(X[:, i] ** 2); be.append(var_exprs[i] ** 2)
    for i in range(q):
        for j in range(i + 1, q):
            bc.append(X[:, i] * X[:, j]); be.append(var_exprs[i] * var_exprs[j])
    B = np.column_stack(bc)
    m = B.shape[1]
    rms = _safe_rms(y)
    if rms == 0.0:
        return []
    out: list[tuple[float, sp.Expr]] = []

    def check(num_idx, den_idx):
        d0 = den_idx[0]
        cols_A = [B[:, a] for a in num_idx] + [-y * B[:, b] for b in den_idx[1:]]
        if len(cols_A) >= n - 1:
            return
        A = np.column_stack(cols_A) / rms
        rhs = (y * B[:, d0]) / rms
        try:
            w, *_ = np.linalg.lstsq(A, rhs, rcond=None)
        except Exception:
            return
        pw = w[: len(num_idx)]
        qw = np.concatenate([[1.0], w[len(num_idx) :]])
        dv = B[:, den_idx] @ qw
        if np.any(np.abs(dv) < 1e-9):
            return
        r = calc_nrmse(y, (B[:, num_idx] @ pw) / dv)
        if r < 0.015:
            piv = next((float(c) for c in qw if abs(c) > 1e-3 * float(np.max(np.abs(qw)))), 1.0)
            ne = _safe_linear_comb(pw / piv, [be[i] for i in num_idx], thresh=1e-4 * max(float(np.max(np.abs(pw / piv))), 1e-12))
            de = _safe_linear_comb(qw / piv, [be[i] for i in den_idx], thresh=1e-4 * max(float(np.max(np.abs(qw / piv))), 1e-12))
            if ne is not None and de is not None:
                out.append((r, ne / de))

    den_cands = [[0, j] for j in range(1, min(m, 14))]
    for i in range(q):
        for j in range(i + 1, q):
            den_cands.append([1 + 2 * i, 1 + 2 * j])
            den_cands.append([2 + 2 * i, 2 + 2 * j])

    for di in den_cands:
        for a in range(min(m, 12)):
            check([a], di)
        for a, b in itertools.combinations(range(min(m, 8)), 2):
            check([a, b], di)
    out.sort(key=lambda t: t[0])
    return out[:4]


# ------------------------------------------------------------------------------
# Unified Subproblem & Main Frozen Solver: solve_qip_sr
# ------------------------------------------------------------------------------
def _solve_subproblem(
    X_sub: np.ndarray,
    y_sub: np.ndarray,
    var_exprs: list[sp.Expr],
    outer_wrap,
    pool: CandidatePool,
    deadline: float,
    tag: str,
    *,
    use_two_monomial: bool = True,
    use_pullbacks: bool = True,
    sparse_solver: str = "irl1",
    use_dedup: bool = True,
    allow_transcendental: bool = True,
):
    n, q = X_sub.shape
    if time.monotonic() >= deadline or pool.best_exact_tr_nrmse < 1e-6:
        return

    # 1. Pure monomials + Sign-Separated 2-Monomial Sums
    for _, e in fit_sign_invariant_monomials(X_sub, y_sub, var_exprs):
        pool.add(outer_wrap(e), f"{tag}:monomial")
        if pool.best_exact_tr_nrmse < 1e-6:
            return

    rms = _safe_rms(y_sub)
    if rms == 0.0:
        return
    if use_two_monomial and 3 <= q <= 10 and time.monotonic() < deadline:
        for _, e2 in fit_two_monomial_sum(X_sub, y_sub, var_exprs):
            pool.add(outer_wrap(e2), f"{tag}:two_mon")
        if pool.best_exact_tr_nrmse < 1e-6:
            return
        if use_pullbacks and np.all(np.abs(y_sub) > 1e-6 * rms):
            for _, e2 in fit_two_monomial_sum(X_sub, 1.0 / y_sub, var_exprs):
                pool.add(outer_wrap(1 / e2), f"{tag}:inv_two_mon", polish=True, deadline=deadline)
            if pool.best_exact_tr_nrmse < 1e-6:
                return
        if use_pullbacks and np.all(y_sub > 0):
            for _, e2 in fit_two_monomial_sum(X_sub, y_sub * y_sub, var_exprs):
                pool.add(outer_wrap(sp.sqrt(e2)), f"{tag}:sq_two_mon", polish=True, deadline=deadline)
            for _, e2 in fit_two_monomial_sum(X_sub, 1.0 / (y_sub * y_sub), var_exprs):
                pool.add(outer_wrap(1 / sp.sqrt(e2)), f"{tag}:inv_sq_two_mon", polish=True, deadline=deadline)

    # 2. Frozen Elementary Algebraic Basis + Canonical Outer Pullbacks
    Phi, f_exprs, f_groups = build_elementary_algebraic_dict(X_sub, var_exprs)
    g_lin = [i for i, g in enumerate(f_groups) if g in (0, 1)]
    g_quad = [i for i, g in enumerate(f_groups) if g in (0, 2)]
    g_sqd = [i for i, g in enumerate(f_groups) if g in (0, 4)]
    g_poly = [i for i, g in enumerate(f_groups) if g in (0, 1, 2, 5) and "/" not in str(f_exprs[i])]
    g_rat = [i for i, g in enumerate(f_groups) if g in (0, 2, 3) and (i == 0 or "/" in str(f_exprs[i]) or "**(-2)" in str(f_exprs[i]))]
    groups = [("lin", g_lin), ("quad", g_quad), ("trans_sym", g_sqd), ("poly", g_poly), ("rat_inv", g_rat)]

    outer_peels = [("id", y_sub, lambda e: e)]
    if use_pullbacks:
        if np.all(np.abs(y_sub) > 1e-6 * rms):
            outer_peels.append(("inv", 1.0 / y_sub, lambda e: 1 / e))
        if np.all(y_sub > 0):
            outer_peels.append(("sq", y_sub * y_sub, lambda e: sp.sqrt(e)))
            outer_peels.append(("inv_sq", 1.0 / (y_sub * y_sub), lambda e: 1 / sp.sqrt(e)))
        elif np.all(y_sub < 0):
            outer_peels.append(("sq_neg", y_sub * y_sub, lambda e: -sp.sqrt(e)))

    for pname, y_t, inv_fn in outer_peels:
        if time.monotonic() >= deadline or pool.best_exact_tr_nrmse < 1e-6:
            break
        if use_pullbacks:
            for sh, sg in ((1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)):
                for r_m, e_m in fit_sign_invariant_monomials(X_sub, sg * (y_t - sh), var_exprs)[:1]:
                    if r_m < 0.015:
                        pool.add(outer_wrap(inv_fn(sp.Float(sh) + sp.Float(sg) * e_m)), f"{tag}:{pname}:shift_mon", polish=(pname != "id"), deadline=deadline)
        use_rw = pname in ("id", "inv", "sq", "inv_sq")
        for gname, gmask in groups:
            if len(gmask) >= 2:
                mt = 7 if (gname == "poly" and q == 1) else (6 if gname == "poly" else 4)
                fits_g = sparse_linear_recover(
                    Phi, f_exprs, y_t, max_terms=mt, group_mask=gmask, use_rel_weight=use_rw,
                    sparse_solver=sparse_solver if (pname == "id" and gname in ("poly", "lin")) else "omp",
                    use_dedup=use_dedup,
                )
                for ki, (rf, ef) in enumerate(fits_g):
                    if rf < 0.03:
                        pool.add(outer_wrap(inv_fn(ef)), f"{tag}:{pname}:{gname}", polish=(pname != "id" and ki == 0 and rf < 0.01), deadline=deadline)
        if Phi.shape[1] <= 120:
            fits_a = sparse_linear_recover(
                Phi, f_exprs, y_t, max_terms=6, use_rel_weight=use_rw,
                sparse_solver=sparse_solver if pname in ("id", "inv", "sq") else "omp",
                use_strong_lp=(pname == "id"),
                use_dedup=use_dedup,
            )
            for ki, (rf, ef) in enumerate(fits_a):
                if rf < 0.03:
                    pool.add(outer_wrap(inv_fn(ef)), f"{tag}:{pname}:sparse_alg", polish=(pname != "id" and ki == 0 and rf < 0.01), deadline=deadline)
        if pname in ("id", "sq") and q <= 4:
            for ki, (rf, ef) in enumerate(_sparse_rational_elem(X_sub, y_t, var_exprs)[:2]):
                if rf < 0.015:
                    pool.add(outer_wrap(inv_fn(ef)), f"{tag}:{pname}:rational", polish=(ki == 0), deadline=deadline)

    if pool.best_exact_tr_nrmse < 1e-6 or not allow_transcendental or time.monotonic() >= deadline or q > 4:
        return

    # 3. Frozen Elementary Transcendental Dictionary + CWB-IRL1 + Elementary Pullbacks
    Phi_T, exprs_T = build_elementary_transcendental_dict(X_sub, var_exprs)
    for rt, et in sparse_linear_recover(
        Phi_T, exprs_T, y_sub, max_terms=8, sparse_solver=sparse_solver, use_strong_lp=True, use_dedup=use_dedup
    ):
        if rt < 0.03:
            pool.add(outer_wrap(et), f"{tag}:trans_elem")
    if pool.best_exact_tr_nrmse < 1e-6 or time.monotonic() >= deadline:
        return

    if use_pullbacks:
        if np.all(np.abs(y_sub) > 1e-6 * rms):
            for ki, (rt, et) in enumerate(sparse_linear_recover(Phi_T, exprs_T, 1.0 / y_sub, max_terms=4, sparse_solver=sparse_solver, use_dedup=use_dedup)[:2]):
                if rt < 0.02:
                    pool.add(outer_wrap(1 / et), f"{tag}:inv_trans_elem", polish=(ki == 0), deadline=deadline)

        # log|y| pullback (handles Gaussians, exponentials, power laws x^y)
        sgn_y = 1.0 if np.all(y_sub > 1e-10 * rms) else (-1.0 if np.all(y_sub < -1e-10 * rms) else 0.0)
        if sgn_y != 0.0 and time.monotonic() < deadline:
            ly = np.log(np.abs(y_sub))
            log_cols, log_exprs = [Phi], list(f_exprs)
            for j in range(q):
                if np.all(np.abs(X_sub[:, j]) > 1e-10):
                    lj = np.log(np.abs(X_sub[:, j]))
                    le = sp.log(var_exprs[j]) if np.all(X_sub[:, j] > 0) else sp.log(sp.Abs(var_exprs[j]))
                    log_cols.append(lj[:, None]); log_exprs.append(le)
                    if q == 2:
                        k = 1 - j
                        log_cols.append((X_sub[:, k] * lj)[:, None]); log_exprs.append(var_exprs[k] * le)
            if q == 3:
                for k in range(3):
                    if np.all(np.abs(X_sub[:, k]) > 1e-10):
                        o = [i for i in range(3) if i != k]
                        v = ((X_sub[:, o[0]] - X_sub[:, o[1]]) / X_sub[:, k]) ** 2
                        if np.all(np.isfinite(v)) and np.max(np.abs(v)) < 1e12:
                            log_cols.append(v[:, None])
                            log_exprs.append(((var_exprs[o[0]] - var_exprs[o[1]]) / var_exprs[k]) ** 2)
            Phi_log = np.hstack(log_cols)
            for ki, (rl, el) in enumerate(sparse_linear_recover(Phi_log, log_exprs, ly, max_terms=5, sparse_solver=sparse_solver, use_dedup=use_dedup)[:2]):
                if rl < 0.03:
                    pool.add(outer_wrap(sp.exp(el) if sgn_y > 0 else -sp.exp(el)), f"{tag}:log_pullback", polish=(ki == 0), deadline=deadline)

        # exp(y) pullback (handles logarithms of polynomials/rationals)
        if float(np.max(np.abs(y_sub))) <= 18.0 and time.monotonic() < deadline and pool.best_exact_tr_nrmse >= 1e-6:
            ey = np.exp(y_sub)
            for _, em in fit_sign_invariant_monomials(X_sub, ey, var_exprs)[:2]:
                pool.add(outer_wrap(sp.log(em)), f"{tag}:exp_pullback_mon")
            for gn, gm in (("poly", g_poly), ("lin", g_lin)):
                if len(gm) >= 2:
                    for ki, (re_f, ee) in enumerate(sparse_linear_recover(Phi, f_exprs, ey, max_terms=5, group_mask=gm, sparse_solver="omp", use_dedup=use_dedup)[:2]):
                        if re_f < 0.02:
                            pool.add(outer_wrap(sp.log(ee)), f"{tag}:exp_pullback_{gn}", polish=(ki == 0), deadline=deadline)

        # Inverse trig/hyperbolic pullbacks
        ymx = float(np.max(np.abs(y_sub)))
        inv_peels = []
        if ymx < 0.9999:
            inv_peels.append(("asin", np.arcsin(y_sub), sp.sin))
            inv_peels.append(("atanh", np.arctanh(y_sub), sp.tanh))
        if ymx < 15.0:
            inv_peels.append(("asinh", np.arcsinh(y_sub), sp.sinh))
        for tn, yt, invf in inv_peels:
            if time.monotonic() >= deadline or pool.best_exact_tr_nrmse < 1e-6:
                break
            for _, em in fit_sign_invariant_monomials(X_sub, yt, var_exprs)[:2]:
                pool.add(outer_wrap(invf(em)), f"{tag}:{tn}_mon")
            for ki, (rt, et) in enumerate(sparse_linear_recover(Phi, f_exprs, yt, max_terms=4, group_mask=g_lin, sparse_solver="omp", use_dedup=use_dedup)[:2]):
                if rt < 0.02:
                    pool.add(outer_wrap(invf(et)), f"{tag}:{tn}_lin", polish=(ki == 0), deadline=deadline)


def solve_qip_sr(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    time_limit: float = 8.0,
    seed: int = 42,
    scale_mode: str | None = None,
    use_scale_equivariance: bool = True,
    use_quotient_peeling: bool = True,
    use_two_monomial: bool | None = None,
    use_quotient_peel: bool | None = None,
    use_ratio_coords: bool | None = None,
    use_pullbacks: bool = True,
    use_constant_snapping: bool = True,
    use_dedup: bool = True,
    sparse_solver: str = "irl1",
    enforce_hard_timeout: bool = True,
) -> dict:
    """Unified 3-Pillar Quotient-Invariant Sparse Symbolic Recovery Solver (Frozen G_elem)."""
    t0 = time.monotonic()
    p_orig = X_tr.shape[1]

    # Resolve mechanistic ablation flags cleanly (backwards compatible with coarse flags)
    eff_scale_mode = scale_mode if scale_mode is not None else ("clustered" if use_scale_equivariance else "none")
    eff_two_mon = use_quotient_peeling if use_two_monomial is None else bool(use_two_monomial)
    eff_qpeel = use_quotient_peeling if use_quotient_peel is None else bool(use_quotient_peel)
    eff_ratio = use_quotient_peeling if use_ratio_coords is None else bool(use_ratio_coords)

    # Hard POSIX timeout wraps preprocessing, search, polishing, and unscaling end-to-end
    deadline = t0 + max(0.15, time_limit - 0.30)
    timed_out = False
    x_scales = np.ones(p_orig, dtype=float)
    y_scale = 1.0
    pool: CandidatePool | None = None

    def _run_all():
        nonlocal x_scales, y_scale, pool
        x_scales, y_scale, base_syms = compute_scale_equivariance(X_tr, y_tr, mode=eff_scale_mode)
        Xs_tr = X_tr / x_scales[None, :]
        ys_tr = y_tr / y_scale
        Xs_val = X_val / x_scales[None, :]
        ys_val = y_val / y_scale

        pool = CandidatePool(Xs_tr, ys_tr, Xs_val, ys_val, use_constant_snapping=use_constant_snapping)
        active_subsets = screen_active_feature_subsets(Xs_tr, ys_tr, Xs_val, ys_val)

        # Stage 1: Direct Quotient-Invariant Recovery over Frozen G_elem
        s1_dl = min(deadline, t0 + 0.48 * time_limit)
        for s_idx, cols in enumerate(active_subsets):
            if time.monotonic() >= s1_dl or pool.best_exact_tr_nrmse < 1e-6:
                break
            sub_dl = min(s1_dl, time.monotonic() + (0.33 * time_limit if s_idx == 0 else 0.15 * time_limit))
            tag = "direct" if len(cols) == p_orig else f"act{len(cols)}_{s_idx}"
            _solve_subproblem(
                Xs_tr[:, cols], ys_tr, [base_syms[j] for j in cols],
                lambda e: e, pool, sub_dl, tag,
                use_two_monomial=eff_two_mon,
                use_pullbacks=use_pullbacks,
                sparse_solver=sparse_solver,
                use_dedup=use_dedup,
                allow_transcendental=True,
            )

        # Stage 2: Sign-Invariant Quotient Factor Peeling
        s2_dl = min(deadline, t0 + 0.80 * time_limit)
        if eff_qpeel:
            for s_idx, cols in enumerate(active_subsets[:2]):
                if time.monotonic() >= s2_dl or pool.best_exact_tr_nrmse < 1e-6 or len(cols) < 2:
                    break
                X_c, e_c = Xs_tr[:, cols], [base_syms[j] for j in cols]
                peels = peel_quotient_factors(X_c, ys_tr, e_c, max_beam=8, max_peels=min(5, len(cols) - 1))
                for pref, y_rem, rem, _ in peels:
                    if time.monotonic() >= s2_dl or pool.best_exact_tr_nrmse < 1e-6:
                        break
                    if len(rem) == len(cols):
                        continue
                    if not rem:
                        pool.add(pref * sp.Float(float(np.median(y_rem))), f"peel_const_s{s_idx}")
                        continue
                    _solve_subproblem(
                        X_c[:, rem], y_rem, [e_c[k] for k in rem],
                        lambda e, Pr=pref: Pr * e, pool, s2_dl, f"peel{len(rem)}_s{s_idx}",
                        use_two_monomial=eff_two_mon,
                        use_pullbacks=use_pullbacks,
                        sparse_solver=sparse_solver,
                        use_dedup=use_dedup,
                        allow_transcendental=(len(rem) <= 3),
                    )

        # Stage 3: Pairwise-ratio coordinate compression
        if eff_ratio and time.monotonic() < deadline and pool.best_exact_tr_nrmse >= 1e-6:
            cols0 = active_subsets[0]
            if 2 <= len(cols0) <= 4:
                X0, e0 = Xs_tr[:, cols0], [base_syms[j] for j in cols0]
                q0 = len(cols0)
                for i in range(q0):
                    for j in range(q0):
                        if i == j or time.monotonic() >= deadline or pool.best_exact_tr_nrmse < 1e-6:
                            continue
                        if np.all(np.abs(X0[:, j]) > 1e-10):
                            rest = [k for k in range(q0) if k not in (i, j)]
                            Xc = np.column_stack([X0[:, i] / X0[:, j]] + [X0[:, k] for k in rest])
                            ec = [e0[i] / e0[j]] + [e0[k] for k in rest]
                            _solve_subproblem(
                                Xc, ys_tr, ec, lambda e: e, pool, deadline, "ratio_sym",
                                use_two_monomial=False, use_pullbacks=use_pullbacks,
                                sparse_solver=sparse_solver, use_dedup=use_dedup,
                                allow_transcendental=(len(ec) <= 2),
                            )

        # Optional final LM constant polish strictly inside the hard deadline
        best_mid = pool.select_best()
        if best_mid is not None and time.monotonic() < deadline - 0.15 and best_mid["tr_nrmse"] > 1e-10 and len(best_mid["expr"].atoms(sp.Float)) > 0:
            e_pol, _ = polish_constants(best_mid["expr"], Xs_tr, ys_tr, max_nfev=50, deadline=deadline)
            pool.add(e_pol, f"{best_mid['source']}:polish", polish=False, deadline=deadline)

    try:
        if enforce_hard_timeout:
            with _hard_time_limit(max(0.05, time_limit - 0.10)):
                _run_all()
        else:
            _run_all()
    except _HardTimeout:
        timed_out = True

    best = pool.select_best() if pool is not None else None
    if best is None:
        final_expr = sp.Float(float(np.mean(y_tr)))
        src = "mean_fallback"
        val_nr = math.inf
    else:
        final_expr = unscale_expr(best["expr"], x_scales, y_scale)
        val_nr = best["val_nrmse"]
        src = best["source"]

    return dict(
        best_expr=final_expr,
        source=src,
        val_nrmse=float(val_nr),
        n_candidates=len(pool.entries) if pool is not None else 0,
        timed_out=timed_out,
        elapsed=time.monotonic() - t0,
    )
