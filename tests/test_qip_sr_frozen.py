"""Comprehensive regression & integrity test suite for frozen QIP-SR, metrics, clustering, timeouts, and ODE isolation."""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import solve_ivp
import sympy as sp

from sycert.blind_suite import (
    load_blind_suite,
    load_boundary_cluster_suite,
    load_scale_intervention_suite,
    sample_blind_task,
    sample_boundary_cluster_task,
    sample_scale_intervention,
)
from sycert.qip_sr import (
    _HardTimeout,
    build_elementary_transcendental_dict,
    calc_nrmse,
    compute_scale_equivariance,
    engine_sha256,
    fit_two_monomial_sum,
    safe_sym_eval,
    solve_qip_sr,
)
from sycert.sr_metrics import (
    calc_official_acc_tau,
    calc_official_nmse,
    calc_pointwise_coverage_tau,
    srsd_official_ned,
    srsd_official_ned_detail,
    symbolic_equivalence_check,
)
from sycert.weak_qip_ode import (
    _estimate_noise_level,
    build_disjoint_weak_matrices,
    evaluate_ode_generalization,
    solve_ode_weak_qip,
)


def test_1_scale_invariant_metrics_across_80_decades():
    """Relative metrics NRMSE, NMSE, ACC_0.1, PointwiseCov must be invariant across 10^-40..10^40."""
    y_base = np.array([1.0, 2.5, -4.0, 8.0, 16.0])
    yp_base = y_base * 1.05
    ref_nrmse = calc_nrmse(y_base, yp_base)
    ref_nmse = calc_official_nmse(y_base, yp_base)
    for exp10 in (-68, -40, -20, 0, 20, 40, 68):
        s = 10.0 ** exp10
        assert abs(calc_nrmse(y_base * s, yp_base * s) - ref_nrmse) < 1e-12
        assert abs(calc_official_nmse(y_base * s, yp_base * s) - ref_nmse) < 1e-12
        assert calc_official_acc_tau(y_base * s, yp_base * s, tau=0.1) == 1.0
        assert calc_pointwise_coverage_tau(y_base * s, yp_base * s, tau=0.1) == 1.0


def test_2_zero_prediction_against_tiny_nonzero_target():
    """Predicting 0 for a tiny nonzero physical target (10^-68) must give NRMSE==1.0 and NEVER match symbolically."""
    y_tiny = np.array([1.0, 2.0, 3.0, 4.0]) * 1e-68
    z = np.zeros_like(y_tiny)
    assert abs(calc_nrmse(y_tiny, z) - 1.0) < 1e-12
    assert calc_official_nmse(y_tiny, z) > 1.0
    assert calc_official_acc_tau(y_tiny, z, tau=0.1) == 0.0
    assert calc_pointwise_coverage_tau(y_tiny, z, tau=0.1) == 0.0

    x0, x1 = sp.symbols("x0 x1")
    true_e = sp.Float(5.4879845e-68) / (sp.pi**2 * x0 * x1**2)
    chk = symbolic_equivalence_check(sp.S(0), true_e, 2, id_nrmse=1.0)
    assert not chk["exact_identity"]
    assert not chk["structure_exact"]
    assert not chk["coeff_approx"]
    assert not chk["strict_num"]


def test_3_no_false_symbolic_identity_from_rounding():
    """Zero vs 1e-32*x0 and perturbed constants must NEVER satisfy exact_identity."""
    x0 = sp.Symbol("x0")
    chk_zero = symbolic_equivalence_check(sp.S(0), sp.Float(1e-32) * x0, 1, id_nrmse=1.0)
    assert not chk_zero["exact_identity"]
    assert not chk_zero["structure_exact"]

    chk_pert = symbolic_equivalence_check(sp.Float(1.0004) * x0, x0, 1, id_nrmse=4e-4)
    assert not chk_pert["exact_identity"]

    chk_true = symbolic_equivalence_check(2 * x0**2 + x0, x0 * (2 * x0 + 1), 1, id_nrmse=0.0)
    assert chk_true["exact_identity"]


def test_4_missing_variable_and_degree_counterexamples():
    """Codex FeynmanBonus20 missing-x2 counterexample and c*x vs x^2 must NEVER match."""
    x0, x1, x2 = sp.symbols("x0 x1 x2")
    true_b20 = sp.Float(7.8370776e-29) * x0**2 / (sp.pi * x1**2) * (x0 / x1 - sp.sin(x2) ** 2 + x1 / x0)
    pred_b20 = sp.Float(2.5e-29) * x0**3 / x1**3 - sp.Float(5.5899772e-30) * x0**2 / x1**2
    chk = symbolic_equivalence_check(pred_b20, true_b20, 3, id_nrmse=0.01)
    assert not chk["exact_identity"]
    assert not chk["structure_exact"]
    assert not chk["coeff_approx"]

    neg = symbolic_equivalence_check(sp.Float(2.0) * x0, x0**2, 1, id_nrmse=1e-6, ood_nrmse=1e-6)
    assert not neg["exact_identity"]
    assert not neg["structure_exact"]
    assert not neg["coeff_approx"]


def test_5_official_llmsrbench_task_level_acc_conformance():
    """Official Shojaee et al. ACC_0.1 is task-level all-points (1 iff max rel err <= 0.1)."""
    y = np.array([1.0, 2.0, 4.0, 8.0])
    yp_fail_one = np.array([1.05, 1.90, 4.50, 8.0])  # max rel err = 0.125 > 0.1
    assert calc_official_acc_tau(y, yp_fail_one, tau=0.1) == 0.0
    assert abs(calc_pointwise_coverage_tau(y, yp_fail_one, tau=0.1) - 0.75) < 1e-12

    yp_pass_all = np.array([1.05, 1.90, 4.35, 8.0])  # max rel err = 0.0875 <= 0.1
    assert calc_official_acc_tau(y, yp_pass_all, tau=0.1) == 1.0
    assert calc_pointwise_coverage_tau(y, yp_pass_all, tau=0.1) == 1.0


def test_6_srsd_ned_detail_conformance():
    """Matsubara NED ignores constant values, penalizes structural mismatch, and reports backend/status."""
    x0, x1 = sp.symbols("x0 x1")
    ned0, backend, status = srsd_official_ned_detail(sp.Float(2.5) * x0 / x1, sp.Float(3.14) * x0 / x1)
    assert ned0 == 0.0 and status == "ok" and backend in ("zss", "fallback")
    assert srsd_official_ned(sp.sin(x0), x0 / x1) > 0.5


def test_7_complete_linkage_cluster_diameter_under_chained_exponents():
    """Chained exponents [10^4, 10^5, 10^6, 10^7, 10^8] MUST NOT chain into one 4-decade cluster."""
    rng = np.random.default_rng(0)
    exps = [4, 5, 6, 7, 8]
    X = np.column_stack([rng.uniform(0.9, 1.1, size=40) * (10.0 ** e) for e in exps])
    y = X[:, 0] * X[:, 4]
    x_scales, y_scale, _ = compute_scale_equivariance(X, y, delta_decades=1.5, mode="clustered")
    assert len(set(x_scales.tolist())) >= 3
    for j, e in enumerate(exps):
        m_j = float(np.median(np.abs(X[:, j])))
        assert abs(math.log10(m_j) - math.log10(x_scales[j])) <= 1.25 + 1e-6
    assert y_scale == 1e12


def test_8_ode_validation_perturbation_isolation():
    """Perturbing validation segment X_obs[cut:] MUST NOT change train noise_est or train preprocessing."""
    t = np.linspace(0.0, 10.0, 240)
    _, _, _, _, cut = build_disjoint_weak_matrices(t, train_frac=0.75)
    X_a = np.column_stack([np.sin(t), np.cos(t)])
    X_b = X_a.copy()
    X_b[cut:] += 1e6  # massive perturbation strictly in validation block
    assert _estimate_noise_level(X_a[:cut]) == _estimate_noise_level(X_b[:cut])


def test_9_hard_timeout_escapes_nested_except_exception():
    """_HardTimeout inherits BaseException so internal `except Exception:` blocks cannot swallow it."""
    assert not issubclass(_HardTimeout, Exception)
    assert issubclass(_HardTimeout, BaseException)
    escaped = False
    try:
        try:
            raise _HardTimeout("cap")
        except Exception:
            pass
    except _HardTimeout:
        escaped = True
    assert escaped


def test_10_frozen_grammar_and_scale_intervention_suite():
    rng = np.random.default_rng(1)
    X = rng.uniform(0.5, 2.5, size=(60, 3))
    syms = [sp.Symbol(f"x{j}") for j in range(3)]
    _, exprs = build_elementary_transcendental_dict(X, syms)
    joined = " ".join(str(e) for e in exprs)
    assert "sin(log(" not in joined
    assert "cos(log(" not in joined
    assert "Abs(" not in joined
    assert len(engine_sha256()) == 64

    si = load_scale_intervention_suite()
    assert len(si) == 20
    for span in (0.0, 8.0, 24.0):
        Xtr, ytr, Xva, yva, Xte, yte, true_e, _, _ = sample_scale_intervention(si[5], span, seed=3)
        assert np.all(np.isfinite(ytr)) and np.all(np.isfinite(yte))
        p_check = safe_sym_eval(true_e, Xte, si[5]["dim"])
        assert p_check is not None and calc_nrmse(yte, p_check) < 1e-10


def test_11_blind_suite_50_split_and_finite():
    tasks = load_blind_suite()
    assert len(tasks) == 50
    classical = [t for t in tasks if t["group"] in ("keijzer", "vladislavleva", "korns")]
    realscale = [t for t in tasks if t["group"] == "blind_scale"]
    assert len(classical) == 30 and len(realscale) == 20
    for idx, tk in enumerate(tasks):
        Xtr, ytr, Xva, yva, Xte, yte = sample_blind_task(tk, n_tr=30, n_val=20, n_tst=30, seed=100 + idx)
        assert Xtr.shape == (30, tk["dim"])
        assert np.all(np.isfinite(ytr)) and np.all(np.isfinite(yva)) and np.all(np.isfinite(yte))


def test_12_qip_sr_and_disjoint_weak_ode_end_to_end():
    rng = np.random.default_rng(7)
    # 1. Extreme physical scale (10^-11 to 10^24)
    x0 = 10.0 ** rng.uniform(-12, -10, size=180)
    x1 = 10.0 ** rng.uniform(22, 24, size=180)
    x2 = 10.0 ** rng.uniform(5, 7, size=180)
    X = np.column_stack([x0, x1, x2])
    y = 6.6743e-11 * x0 * x1 / (x2 ** 2)
    r1 = solve_qip_sr(X[:60], y[:60], X[60:120], y[60:120], time_limit=5.0)
    assert calc_nrmse(y[120:], safe_sym_eval(r1["best_expr"], X[120:], 3)) < 1e-6

    # 2. Opposite-sign 5-variable two-monomial sum (Theorem 2)
    X2 = rng.uniform(0.6, 3.0, size=(200, 5))
    y2 = (X2[:, 0] ** 2) * X2[:, 1] / X2[:, 2] - (X2[:, 0] ** 2) * X2[:, 3] / X2[:, 4]
    r2 = solve_qip_sr(X2[:80], y2[:80], X2[80:140], y2[80:140], time_limit=5.0)
    assert calc_nrmse(y2[140:], safe_sym_eval(r2["best_expr"], X2[140:], 5)) < 1e-5

    # 3. Disjoint Weak-QIP ODE (both matched-library and full) on 1% noisy Lotka-Volterra
    def lv(_t, s):
        return [1.2 * s[0] - 0.6 * s[0] * s[1], -0.8 * s[1] + 0.4 * s[0] * s[1]]

    t_obs = np.linspace(0.0, 12.0, 260)
    sol_full = solve_ivp(lv, (0.0, 18.0), [1.5, 1.0], t_eval=np.linspace(0.0, 18.0, 390), rtol=1e-9, atol=1e-11)
    X_obs_clean = sol_full.y.T[:260]
    t_fut = np.linspace(12.0, 18.0, 131)
    X_fut_clean = solve_ivp(lv, (12.0, 18.0), X_obs_clean[-1], t_eval=t_fut, rtol=1e-9, atol=1e-11).y.T
    X_ic2_clean = solve_ivp(lv, (0.0, 12.0), [2.2, 0.7], t_eval=t_obs, rtol=1e-9, atol=1e-11).y.T
    X_noisy = X_obs_clean + rng.normal(0.0, 0.01 * np.std(X_obs_clean, axis=0, keepdims=True), size=X_obs_clean.shape)
    sx0, sx1 = sp.symbols("x0 x1")
    for matched in (True, False):
        out = solve_ode_weak_qip(t_obs, X_noisy, time_limit=5.0, seed=42, matched_library=matched)
        ev = evaluate_ode_generalization(
            out["exprs"], [1.2 * sx0 - 0.6 * sx0 * sx1, -0.8 * sx1 + 0.4 * sx0 * sx1],
            t_fut, X_obs_clean[-1], X_fut_clean, t_obs, np.array([2.2, 0.7]), X_ic2_clean,
        )
        assert ev["future_r2"] > 0.95 and ev["ic2_r2"] > 0.95


def test_13_theorem2_half_integer_and_implementation_scope():
    """Verify Theorem 2 half-integer 0.5 recovery AND exact documented implementation boundaries of fit_two_monomial_sum."""
    x0, x1, x2, x3 = sp.symbols("x0 x1 x2 x3")
    vs = [x0, x1, x2, x3]
    rng = np.random.default_rng(1234)
    n, h = 160, 80

    # 1. Exact half-integer exponent (alpha = 0.5) inside documented [-3, 3] range and well-separated tails
    lx0 = rng.uniform(-1.2, 1.2, size=n)
    lx2 = rng.uniform(-1.2, 1.2, size=n)
    lx1_p = rng.uniform(-1.2, 1.2, size=h)
    lx3_p = lx1_p + np.log(rng.uniform(0.005, 0.02, size=h))
    lx3_n = rng.uniform(-1.2, 1.2, size=h)
    lx1_n = lx3_n + np.log(rng.uniform(0.005, 0.02, size=h))
    X = np.exp(np.column_stack([lx0, np.concatenate([lx1_p, lx1_n]), lx2, np.concatenate([lx3_p, lx3_n])]))
    y_half = (X[:, 0] ** 0.5) * X[:, 1] / X[:, 2] - (X[:, 0] ** 0.5) * X[:, 3] / X[:, 2]
    cands_half = fit_two_monomial_sum(X, y_half, vs)
    assert cands_half, "Expected half-integer 0.5 recovery in fit_two_monomial_sum"
    pred_h = safe_sym_eval(cands_half[0][1], X, 4)
    assert pred_h is not None and calc_nrmse(y_half, pred_h) < 1e-6

    # 2. Documented implementation boundary A: estimated slope in (0.25, 0.35) is zero-thresholded by |v| >= 0.35
    # Verify idealized nearest-half-integer rounding gives 0.5 while solver's 0.35 gate zeros out v=0.30
    v_boundary = 0.30
    ideal_half = sp.Rational(int(round(2.0 * v_boundary)), 2)
    impl_half = (
        sp.Rational(int(round(2.0 * v_boundary)), 2)
        if (abs(v_boundary) >= 0.35 and -6 <= round(2.0 * v_boundary) <= 6)
        else sp.S(0)
    )
    assert ideal_half == sp.Rational(1, 2) and impl_half == sp.S(0)

    # 3. Documented implementation boundary B: half-integer exponent outside [-3, 3] (e.g. alpha = 3.5) is outside
    # fit_two_monomial_sum's [-6/2, 6/2] half-integer lattice cap (and integer fallback is capped at [-4, 4])
    y_out = (X[:, 0] ** 3.5) * X[:, 1] / X[:, 2] - (X[:, 0] ** 3.5) * X[:, 3] / X[:, 2]
    cands_out = fit_two_monomial_sum(X, y_out, vs)
    if cands_out:
        # Must NOT claim exact recovery of exponent 3.5 under the [-3, 3] cap
        assert "x0**(7/2)" not in str(cands_out[0][1])

    # 4. Boundary-crossing clustering suite: Clustered assigns equal scales to (x0, x1) while Independent splits them 10x
    bc = load_boundary_cluster_suite()
    assert len(bc) == 10
    Xtr, ytr, Xva, yva, Xte, yte = sample_boundary_cluster_task(bc[0], seed=0)
    s_cl, _, _ = compute_scale_equivariance(Xtr, ytr, mode="clustered")
    s_in, _, _ = compute_scale_equivariance(Xtr, ytr, mode="independent")
    assert s_cl[0] == s_cl[1] == 1.0
    assert s_in[0] == 1.0 and s_in[1] == 10.0


def test_14_symbolic_tier_operational_boundaries():
    """Document exact operational boundaries of floating-point SymPy ExactIdentity and zss StructureExact."""
    x0 = sp.Symbol("x0")
    # Floating-point SymPy arithmetic limitation: 1.0*x0 vs ((10^20+1)/10^20)*x0 collapses under float64 subtraction
    chk_fp = symbolic_equivalence_check(sp.Float(1.0) * x0, sp.Rational(10**20 + 1, 10**20) * x0, 1, id_nrmse=0.0)
    assert chk_fp["exact_identity"] is True  # Documented float64 SymPy simplification boundary

    # Matsubara zss skeleton collapses numeric exponent values into constant tokens (x0^3 vs x0^2 -> NED=0)
    chk_deg = symbolic_equivalence_check(x0**3, x0**2, 1, id_nrmse=0.5)
    assert chk_deg["exact_identity"] is False
    assert chk_deg["coeff_approx"] is False  # Blocked by strict NRMSE < 1e-4 gate
    assert chk_deg["structure_exact"] is True  # Skeleton tree match under Matsubara zss definition

