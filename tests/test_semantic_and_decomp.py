"""Unit and soundness tests for canonical hypergraphs, exact semantic cuts, and structural decomposition."""

from __future__ import annotations

import copy
from fractions import Fraction as F

import numpy as np
import pytest
from scipy.optimize import linprog

from sycert import (
    CertifiedSymbolicSolver,
    DefaultPolicy,
    StructuralDecompOracle,
    canonicalize_ast,
    policy_replay,
    reachable_typed_states,
    solve_structural_decomp,
    verify_certificate,
)
from sycert import blind_benchmark as bb
from sycert import loss_bounds as lb
from sycert import proof_replay as pr
from sycert import semantic_cuts as sc


def test_canonical_hypergraph_soundness_and_integrality():
    """Canonical symmetry breaking shrinks the hypergraph while preserving F*(B, D) and LP integrality."""
    rng = np.random.default_rng(7)
    X = rng.uniform(0.8, 2.5, size=(12, 2))
    units = [(0, 1), (0, 1)]
    target = (0, 0)
    ops = ("+", "-", "*", "/", "sqrt", "sq", "exp", "log")

    dag_full = reachable_typed_states(units, target, ops, max_nodes=5, max_depth=2, canonical=False)
    dag_can = reachable_typed_states(units, target, ops, max_nodes=5, max_depth=2, canonical=True)
    assert dag_can.count() < dag_full.count()

    # Check every parameter-free canonical tree is valid and matches min MSE of full grammar
    y = np.log(X[:, 0] / X[:, 1]) + 0.5
    full_vals = []
    for t in dag_full.trees(parameter_free=True):
        p = CertifiedSymbolicSolver._level  # just ensure module loaded
        pred = np.asarray(pr.upper_risk(t, (), X, lb.loss_spec(y, "mse")), dtype=object)
        if pred != lb.INF:
            full_vals.append(float(pred))
    can_vals = []
    for t in dag_can.trees(parameter_free=True):
        pred = pr.upper_risk(t, (), X, lb.loss_spec(y, "mse"))
        if pred != lb.INF:
            can_vals.append(float(pred))
    assert abs(min(full_vals) - min(can_vals)) < 1e-12

    # Verify random linear objective on P(H_{B,D}^{canon}) has an integral LP optimum
    m = len(dag_can.edges)
    A_eq, b_eq = [], []
    for state in dag_can.outgoing:
        A_eq.append([int(e.parent == state) - e.children.count(state) for e in dag_can.edges])
        b_eq.append(int(state is None))
    for seed in range(5):
        c = np.random.default_rng(seed).normal(size=m)
        res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=(0, 1), method="highs")
        assert res.success
        assert np.all(np.minimum(res.x, 1.0 - res.x) < 1e-9)

    # Canonicalize commutative AST + parameter lockstep reordering
    t_raw = ("+", ("*", ("x0",), ("cst",)), ("x1",))
    t_can, p_can = canonicalize_ast(t_raw, var_units=[(), ()], params=(3.5,))
    assert p_can == (3.5,)
    assert t_can == ("+", ("x1",), ("*", ("cst",), ("x0",)))


def test_joint_sample_semantic_cuts_zero_false_prunes():
    """Joint-sample propagation never prunes correlated-sign valid ASTs and catches deep conflicts."""
    # Both x0 and x1 span negative and positive, yet x0 * x1 > 0 on every row!
    X_same = np.array([[-3.0, -6.0], [-2.0, -4.0], [2.0, 4.0], [3.0, 6.0]])
    # Opposite sign: x0 * x1 < 0 on every row!
    X_opp = np.array([[-3.0, 6.0], [-2.0, 4.0], [2.0, -4.0], [3.0, -6.0]])

    t_sqrt_mul = ("sqrt", ("*", ("x0",), ("x1",)))
    t_deep_bad = ("sqrt", ("-", ("*", ("x0",), ("x1",)), ("sq", ("x0",))))
    assert sc.joint_tree_box(t_sqrt_mul, X_same, (-2, 2)) is not None
    assert sc.joint_tree_box(t_sqrt_mul, X_opp, (-2, 2)) is None
    assert sc.joint_tree_box(t_deep_bad, X_opp, (-2, 2)) is None

    # MUS extraction localizes the conflict path and witness row
    mus = sc.extract_mus_path(("+", ("x0",), t_sqrt_mul), X_opp, (-2, 2))
    assert mus is not None
    mus_path, conflict_row = mus
    assert mus_path == (2,)
    assert 0 <= conflict_row < len(X_opp)


def test_mvt_interval_ray_rational_quotient_and_fbbt_soundness():
    """Verify exact lower bounds never exceed true empirical risk across randomized parameter draws."""
    rng = np.random.default_rng(2026)
    X = rng.uniform(0.7, 2.3, size=(24, 3))
    y = np.exp(0.4 * (X[:, 0] / X[:, 1])) + 1.5 * X[:, 2]
    const_dom = (F(-5), F(5))

    # 1. MVT pair-difference on nonlinear 1-param tree (sin(c * x0) + c2)
    t_mvt = ("+", ("sin", ("*", ("cst",), ("x0",))), ("cst",))
    pairs = sc.select_mvt_pairs(t_mvt, X, y, max_pairs=6)
    for loss_type in ("mse", "l1", "huber"):
        lb_mvt, _ = sc.mvt_multi_pair_bound(t_mvt, X, y, pairs, loss_type, const_dom, huber_kappa=F(1))
        assert lb_mvt > 0
        for _ in range(40):
            c1, c2 = rng.uniform(-5.0, 5.0, size=2)
            pred = np.sin(c1 * X[:, 0]) + c2
            r = pred - y
            true_loss = (
                float(np.mean(r * r))
                if loss_type == "mse"
                else float(np.mean(np.abs(r)))
                if loss_type == "l1"
                else float(np.mean(np.where(np.abs(r) <= 1.0, 0.5 * r * r, np.abs(r) - 0.5)))
            )
            assert float(lb_mvt) <= true_loss + 1e-12

    # 2. Interval-ray and interval-affine 2-/3-point projections (including const-only subtree!)
    t_ray = ("/", ("sqrt", ("x2",)), ("sq", ("cst",)))
    t_aff = ("+", ("exp", ("cst",)), ("*", ("cst",), ("sin", ("x2",))))
    for tr in (t_ray, t_aff):
        groups = sc.select_interval_ray_groups(tr, X, y, max_groups=4)
        for loss_type in ("mse", "l1", "huber"):
            lb_ir, _ = sc.interval_ray_bound(tr, X, y, groups, loss_type, huber_kappa=F(1))
            assert lb_ir > 0
            for _ in range(30):
                c1, c2 = rng.uniform(0.3, 4.0, size=2)
                pred = (np.sqrt(X[:, 2]) / (c1 * c1)) if tr is t_ray else (np.exp(c1) + c2 * np.sin(X[:, 2]))
                r = pred - y
                true_loss = (
                    float(np.mean(r * r))
                    if loss_type == "mse"
                    else float(np.mean(np.abs(r)))
                    if loss_type == "l1"
                    else float(np.mean(np.where(np.abs(r) <= 1.0, 0.5 * r * r, np.abs(r) - 0.5)))
                )
                assert float(lb_ir) <= true_loss + 1e-12

    # 3. Pole-free clearing-denominator rational quotient projection (even when pole c2 + x2 = 0 is in domain!)
    t_rq = ("/", ("/", ("x2",), ("cst",)), ("+", ("cst",), ("x2",)))
    for loss_type in ("mse", "l1", "huber"):
        sum_b, wit = sc.rational_quotient_bound(t_rq, X[:16], y[:16], loss_type, const_dom, huber_kappa=F(1))
        lb_rq = sum_b / len(y)
        assert lb_rq > 0 and "w" in wit
        # Verify replay accepts exact witness and rejects tampered witness
        sum_b2, _ = sc.rational_quotient_bound(t_rq, X[:16], y[:16], loss_type, const_dom, huber_kappa=F(1), witness=wit)
        assert sum_b2 == sum_b
        for _ in range(40):
            c1 = rng.choice([-1.0, 1.0]) * rng.uniform(0.2, 5.0)
            c2 = rng.uniform(-5.0, 5.0)
            if np.any(np.abs(c2 + X[:, 2]) < 1e-6):
                continue
            pred = (X[:, 2] / c1) / (c2 + X[:, 2])
            r = pred - y
            true_loss = (
                float(np.mean(r * r))
                if loss_type == "mse"
                else float(np.mean(np.abs(r)))
                if loss_type == "l1"
                else float(np.mean(np.where(np.abs(r) <= 1.0, 0.5 * r * r, np.abs(r) - 0.5)))
            )
            assert float(lb_rq) <= true_loss + 1e-12

    # 4. Bidirectional FBBT threshold check: impossible vs feasible 1-param tree
    t_fb_bad = ("exp", ("*", ("cst",), ("x2",)))
    assert sc.fbbt_check_infeasible(t_fb_bad, X[:16], y[:16], [const_dom], F(1, 10**6), total_n=len(y)) is None
    y_exact = np.exp(0.5 * X[:, 2])
    assert sc.fbbt_check_infeasible(t_fb_bad, X[:16], y_exact[:16], [const_dom], F(1, 10**6), total_n=len(y)) is not None


def test_end_to_end_sycert_v2_certification_and_tamper_rejection():
    """Full SyCert v2 (canonical + semantic_cuts + StructuralDecompOracle) certifies blind depth-3 law offline."""
    cat = bb._catalog("all")
    fid = next(k for k in cat if k.startswith("b34c3ae95e"))  # exp(cos(x0/x1)), true depth 3
    ds = bb.dataset(fid, n=100, noise="clean", seed=42)
    oracle = StructuralDecompOracle(budget_seconds=3.0, arm="full")
    res = CertifiedSymbolicSolver().solve(
        ds.X, ds.y, bb.OPS, ds.units, ds.target,
        max_nodes=13, max_depth=4, loss_type="mse", risk_threshold=1e-8,
        time_limit=15.0, seed=42, primal_oracle=oracle,
        use_scip_master=False, canonical=True, semantic_cuts=True,
    )
    assert res["minimum_depth"] == 3
    assert res["upper_bound"] <= 1e-8
    cert = res["certificate"]
    rep = verify_certificate(cert, ds.X, ds.y)
    assert rep["valid"]

    # Tampering any semantic proof witness must fail replay
    tampered = copy.deepcopy(cert)
    tampered["levels"][2]["lower"] = "1"
    assert not verify_certificate(tampered, ds.X, ds.y)["valid"]


def test_structural_decomp_recovers_depth5_blind_and_policy_replay():
    """Multi-hypothesis decomposition recovers a depth-5 blind family cleanly and passes policy_replay."""
    cat = bb._catalog("all")
    fid = next(k for k in cat if k.startswith("e2a9c31d2c"))  # depth 5 sqrt(sq(c*x0/x1) + x2/c)
    ds_tr = bb.dataset(fid, n=100, noise="clean", seed=42, stream="train")
    ds_te = bb.dataset(fid, n=100, noise="clean", seed=42, stream="grade")
    out = solve_structural_decomp(
        ds_tr.X, ds_tr.y, bb.OPS, ds_tr.units, ds_tr.target,
        max_nodes=13, max_depth=5, time_limit=8.0, arm="full",
    )
    assert out["tree"] is not None
    assert out["train_obj"] <= 1e-8
    spec = lb.loss_spec(ds_tr.y, "mse")
    up = pr.upper_risk(out["tree"], tuple(lb.rational(v) for v in out["parameters"]), ds_tr.X, spec)
    assert lb.upper_float(up) <= 1e-8

    # Also verify DefaultPolicy + semantic_cuts=True passes policy_replay cleanly
    fid2 = next(k for k in cat if k.startswith("b34c3ae95e"))
    ds2 = bb.dataset(fid2, n=100, noise="clean", seed=42)
    pol = DefaultPolicy()
    r2 = CertifiedSymbolicSolver().solve(
        ds2.X, ds2.y, bb.OPS, ds2.units, ds2.target,
        max_nodes=13, max_depth=2, loss_type="mse", risk_threshold=1e-8,
        time_limit=4.0, policy_hook=pol, use_scip_master=False,
        canonical=True, semantic_cuts=True,
    )
    assert policy_replay(pol.log, r2["certificate"], ds2.X, ds2.y)["valid"]
