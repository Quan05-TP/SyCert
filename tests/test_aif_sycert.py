"""Unit tests for AIF-SyCert decomposition, dimensional reduction, and subproblem solvers."""

from __future__ import annotations

import numpy as np
import sympy as sp

from sycert.aif_sycert import (
    _l1_basis_pursuit_supports,
    _peel_partial_monomials,
    _snap_constants_train,
    _sym_eval,
    buckingham_pi_reduce,
    solve_aif_bruteforce,
    solve_aif_sycert,
    solve_sycert_direct,
)


def _sample_split(fn, bounds, seed: int, rel_noise: float = 1e-4):
    rng = np.random.default_rng(seed)
    X_tr = np.column_stack([rng.uniform(a, b, size=10) for a, b in bounds])
    X_val = np.column_stack([rng.uniform(a, b, size=10) for a, b in bounds])
    X_tst = np.column_stack([rng.uniform(a * 1.15, b * 1.35, size=200) for a, b in bounds])
    y_tr = fn(X_tr) * (1.0 + rng.normal(0.0, rel_noise, size=10))
    y_val = fn(X_val)
    y_tst = fn(X_tst)
    return X_tr, y_tr, X_val, y_val, X_tst, y_tst


def test_buckingham_pi_reduction_exact():
    rng = np.random.default_rng(7)
    X = rng.uniform(1.0, 5.0, size=(10, 3))
    # m_0 [M], v [L/T], c [L/T] -> target m [M]
    var_units = [[1, 0, 0, 0, 0], [0, 1, -1, 0, 0], [0, 1, -1, 0, 0]]
    target_unit = [1, 0, 0, 0, 0]
    bases = buckingham_pi_reduce(X, var_units, target_unit)
    assert len(bases) >= 1
    P_expr, P_val, pi_exprs, X_pi = bases[0]
    assert P_expr == sp.Symbol("x0")
    assert len(pi_exprs) == 1
    assert X_pi.shape == (10, 1)


def test_projective_gauge_rational_snapping():
    rng = np.random.default_rng(11)
    X = np.column_stack([rng.uniform(3.0, 5.0, size=10), rng.uniform(1.0, 2.0, size=10)])
    y = (X[:, 0] + X[:, 1]) / (X[:, 0] - X[:, 1])
    x0, x1 = sp.Symbol("x0"), sp.Symbol("x1")
    unnorm = (3.252 * x0 + 3.249 * x1) / (3.251 * x0 - 3.253 * x1)
    snapped = _snap_constants_train(unnorm, X, y)
    assert any(sp.simplify(e - (x0 + x1) / (x0 - x1)) == 0 for e in snapped)


def test_l1_basis_pursuit_recovers_sparse_bilinear_sum():
    rng = np.random.default_rng(19)
    X = rng.uniform(1.0, 5.0, size=(10, 6))
    y = X[:, 0] * X[:, 3] + X[:, 1] * X[:, 4] + X[:, 2] * X[:, 5]
    cols = [X[:, i] * X[:, j] for i in range(6) for j in range(i + 1, 6)]
    A = np.column_stack(cols)
    supps = _l1_basis_pursuit_supports(A / np.abs(y)[:, None], np.ones(10), max_terms=4)
    # True indices of (0,3), (1,4), (2,5) in upper-triangular pair order
    pairs = [(i, j) for i in range(6) for j in range(i + 1, 6)]
    true_supp = sorted([pairs.index((0, 3)), pairs.index((1, 4)), pairs.index((2, 5))])
    assert true_supp in supps


def test_aif_sycert_recovers_deep_multivariable_laws_without_units():
    # 1. Depth-5 Lorentz-denominator law: (x0 - x1*x3) / sqrt(1 - (x1/x2)^2)
    X_tr, y_tr, X_val, y_val, X_tst, y_tst = _sample_split(
        lambda X: (X[:, 0] - X[:, 1] * X[:, 3]) / np.sqrt(1.0 - (X[:, 1] / X[:, 2]) ** 2),
        [(5.0, 10.0), (1.0, 2.0), (5.0, 10.0), (1.0, 2.0)],
        seed=101,
    )
    res = solve_aif_sycert(X_tr, y_tr, X_val, y_val, time_limit=8.0)
    pred_ood = _sym_eval(res["best_expr"], X_tst, 4)
    assert pred_ood is not None
    ood_nrmse = float(np.sqrt(np.mean((pred_ood - y_tst) ** 2)) / np.sqrt(np.mean(y_tst**2)))
    assert ood_nrmse < 1e-3

    # 2. Near-singular 2-var core with 3-var monomial prefactor: x0*x1/(x2*(x3^2 - x4^2))
    X_tr2, y_tr2, X_val2, y_val2, X_tst2, y_tst2 = _sample_split(
        lambda X: X[:, 0] * X[:, 1] / (X[:, 2] * (X[:, 3] ** 2 - X[:, 4] ** 2)),
        [(1.0, 5.0), (1.0, 5.0), (1.0, 5.0), (3.0, 5.0), (1.0, 2.0)],
        seed=202,
    )
    res2 = solve_aif_sycert(X_tr2, y_tr2, X_val2, y_val2, time_limit=8.0)
    pred_ood2 = _sym_eval(res2["best_expr"], X_tst2, 5)
    assert pred_ood2 is not None
    ood_nrmse2 = float(np.sqrt(np.mean((pred_ood2 - y_tst2) ** 2)) / np.sqrt(np.mean(y_tst2**2)))
    assert ood_nrmse2 < 1e-3


def test_aif_sycert_with_units_and_control_baselines():
    # Relativistic momentum: m0*v / sqrt(1 - v^2/c^2)
    X_tr, y_tr, X_val, y_val, X_tst, y_tst = _sample_split(
        lambda X: X[:, 0] * X[:, 1] / np.sqrt(1.0 - (X[:, 1] / X[:, 2]) ** 2),
        [(1.0, 5.0), (1.0, 2.0), (3.0, 10.0)],
        seed=303,
    )
    vu = [[1, 0, 0, 0, 0], [0, 1, -1, 0, 0], [0, 1, -1, 0, 0]]
    tu = [1, 1, -1, 0, 0]
    res_u = solve_aif_sycert(X_tr, y_tr, X_val, y_val, var_units=vu, target_unit=tu, time_limit=6.0)
    pred_u = _sym_eval(res_u["best_expr"], X_tst, 3)
    assert pred_u is not None
    assert float(np.sqrt(np.mean((pred_u - y_tst) ** 2)) / np.sqrt(np.mean(y_tst**2))) < 1e-3

    # Verify control baselines execute cleanly and return valid expressions
    res_bf = solve_aif_bruteforce(X_tr, y_tr, X_val, y_val, time_limit=2.0)
    assert res_bf["best_expr"] is not None
    res_sd = solve_sycert_direct(X_tr, y_tr, X_val, y_val, time_limit=2.0)
    assert res_sd["best_expr"] is not None
