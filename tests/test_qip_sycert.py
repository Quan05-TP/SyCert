"""Unit tests for QIP-SyCert, Zhang-Shasha NED, symbolic equivalence, and Weak-SINDy ODE recovery."""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
import sympy as sp

from sycert.qip_sycert import calc_nrmse, safe_sym_eval, solve_qip_sycert
from sycert.sr_metrics import (
    normalized_edit_distance,
    parse_llmsr_true_expr,
    symbolic_equivalence_check,
)
from sycert.weak_sindy import (
    evaluate_ode_trajectory_r2,
    solve_ode_trajectory_weak_qip,
)


def test_qip_scale_equivariance_real_physics():
    rng = np.random.default_rng(7)
    x0 = 10.0 ** rng.uniform(-12, -10, size=180)
    x1 = 10.0 ** rng.uniform(22, 24, size=180)
    x2 = 10.0 ** rng.uniform(5, 7, size=180)
    X = np.column_stack([x0, x1, x2])
    y = 6.6743e-11 * x0 * x1 / (x2 ** 2)
    res = solve_qip_sycert(X[:60], y[:60], X[60:120], y[60:120], time_limit=6.0)
    pred = safe_sym_eval(res["best_expr"], X[120:], 3)
    assert pred is not None
    assert calc_nrmse(y[120:], pred) < 1e-6


def test_qip_two_monomial_sum_high_dim():
    rng = np.random.default_rng(11)
    X = rng.uniform(0.6, 3.0, size=(200, 5))
    # y = (x0^2 * x1) / x2 - (x0^2 * x3) / x4
    y = (X[:, 0] ** 2) * X[:, 1] / X[:, 2] - (X[:, 0] ** 2) * X[:, 3] / X[:, 4]
    res = solve_qip_sycert(X[:80], y[:80], X[80:140], y[80:140], time_limit=6.0)
    pred = safe_sym_eval(res["best_expr"], X[140:], 5)
    assert pred is not None
    assert calc_nrmse(y[140:], pred) < 1e-5


def test_qip_cwb_irl1_oscillator():
    rng = np.random.default_rng(19)
    X = np.column_stack([rng.uniform(-1.5, 1.5, 320), rng.uniform(0.0, 20.0, 320), rng.uniform(-1.5, 1.5, 320)])
    y = 0.8 * np.sin(X[:, 1]) - 0.5 * np.sin(X[:, 2]) - 1.2 * (X[:, 0] ** 3) - 0.6 * np.log(np.abs(X[:, 2]) + 1.0)
    res = solve_qip_sycert(X[:180], y[:180], X[180:250], y[180:250], time_limit=6.0)
    pred = safe_sym_eval(res["best_expr"], X[250:], 3)
    assert pred is not None
    assert calc_nrmse(y[250:], pred) < 1e-4


def test_qip_varpro_continuous_freq_and_power():
    rng = np.random.default_rng(23)
    X = np.column_stack([rng.uniform(0.1, 2.0, 240), rng.uniform(0.0, 5.0, 240)])
    y = 3.5 * X[:, 0] ** 0.35 + 1.2 * X[:, 0] * np.exp(-0.42 * X[:, 1])
    res = solve_qip_sycert(X[:100], y[:100], X[100:170], y[100:170], time_limit=6.0)
    pred = safe_sym_eval(res["best_expr"], X[170:], 2)
    assert pred is not None
    assert calc_nrmse(y[170:], pred) < 5e-3


def test_zhang_shasha_ned_and_sym_equiv():
    x0, x1, x2 = sp.symbols("x0 x1 x2")
    e_true = 2 * sp.pi * x0 / (x1 * x2)
    e_pred = sp.Float(6.2831853) * x0 / (x1 * x2)
    assert normalized_edit_distance(e_pred, e_true) == 0.0
    chk = symbolic_equivalence_check(e_pred, e_true, 3, id_nrmse=1e-7)
    assert chk["sym_exact_algebraic"] is True

    e_diff = sp.sin(x0) + x1 ** 3
    assert normalized_edit_distance(e_diff, e_true) > 0.5

    parsed = parse_llmsr_true_expr("-alpha*v(t)**3 - beta*log(Abs(v(t)) + 1)", ["x", "t", "v"])
    assert parsed is not None
    assert sp.Symbol("x2") in parsed.free_symbols

    # Negative regression test (Codex AC counterexample): c*x0 vs x0**2 must NEVER pass symbolic equivalence!
    c_sym = sp.Symbol("c")
    neg_chk = symbolic_equivalence_check(x0 ** 2, c_sym * x0, 1, id_nrmse=5.79e-5, ood_nrmse=5.79e-4)
    assert neg_chk["algebraic_exact"] is False
    assert neg_chk["tree_skeleton_exact"] is False
    assert neg_chk["sym_exact_algebraic"] is False


def test_weak_sindy_noisy_lotka_volterra():
    # 2D Lotka-Volterra trajectory with 1% additive Gaussian noise (NO true derivatives supplied!)
    def lv(_t, s):
        return [1.2 * s[0] - 0.6 * s[0] * s[1], -0.8 * s[1] + 0.4 * s[0] * s[1]]

    t_eval = np.linspace(0.0, 12.0, 300)
    sol = solve_ivp(lv, (0.0, 12.0), [1.5, 1.0], t_eval=t_eval, rtol=1e-9, atol=1e-11)
    X_clean = sol.y.T
    rng = np.random.default_rng(101)
    sig = 0.01 * np.std(X_clean, axis=0, keepdims=True)
    X_noisy = X_clean + rng.normal(0.0, sig, size=X_clean.shape)

    out = solve_ode_trajectory_weak_qip(t_eval, X_noisy, time_limit_per_dim=4.0, seed=42)
    x0, x1 = sp.symbols("x0 x1")
    true_exprs = [1.2 * x0 - 0.6 * x0 * x1, -0.8 * x1 + 0.4 * x0 * x1]
    ev = evaluate_ode_trajectory_r2(out["exprs"], true_exprs, t_eval, np.array([1.5, 1.0]), X_clean)
    assert ev["traj_r2"] > 0.99
    assert ev["mean_rhs_nrmse"] < 0.05
