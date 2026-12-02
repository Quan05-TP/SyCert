"""Unit and integration tests for typed hypergraphs, multi-loss bounds, and proof replay."""

from __future__ import annotations

import copy
import json
import math
import sys
from fractions import Fraction as F
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import sympy as sp
from scipy.optimize import linprog

from sycert import evo_minlp_ext as route
from sycert import loss_bounds as lb
from sycert import minlp_core as core
from sycert import proof_replay as pr
from sycert import typed_grammar as tg
from sycert.certified_search import CertifiedSymbolicSolver
from sycert.sym_eval import check_symbolic_equivalence
from sycert.transcendental_benchmark import build_trans_benchmark

HAS_SCIP = find_spec("pyscipopt") is not None


def _witness_lp(dag, plus):
    """Project the continuous flow onto root=log, two volume leaves, and +/- weights."""
    m = len(dag.edges)
    A, b = [], []
    for state in dag.outgoing:
        A.append([int(e.parent == state) - e.children.count(state) for e in dag.edges])
        b.append(int(state is None))
    for pos, op, rhs in [
        (0, "log", 1),
        (1, "+", plus),
        (1, "/", 1 - plus),
        (2, "x0", 1),
        (3, "x1", 1),
    ]:
        A.append(
            [int(e.parent is not None and e.parent.start == pos and e.op == op) for e in dag.edges]
        )
        b.append(rhs)
    return linprog(np.zeros(m), A_eq=A, b_eq=b, bounds=(0, 1), method="highs").status


def _reference_values(t, X):
    op = t[0]
    if len(t) == 1:
        return X[:, int(op[1:])]
    a = _reference_values(t[1], X)
    if op == "sq":
        return a * a
    b = _reference_values(t[2], X)
    return {"+": np.add, "-": np.subtract, "*": np.multiply, "/": np.divide}[op](a, b)


def _affine_families(tree, X):
    n = len(X)
    zeros = np.asarray([F(0)] * n, object)
    ones = zeros + 1
    if pr.parameters(tree) == 0:
        return [(zeros, _reference_values(tree, X), F(0), F(0))]
    op, left, right = tree
    left_const = left == ("cst",)
    x = _reference_values(right if left_const else left, X)
    lo, hi = F(-10), F(10)
    if op == "+":
        return [(ones, x, lo, hi)]
    if op == "-":
        return [(ones, -x, lo, hi)] if left_const else [(-ones, x, lo, hi)]
    if op == "*":
        return [(x, zeros, lo, hi)]
    if left_const:
        return [(ones / x, zeros, lo, hi)]
    return [(x, zeros, None, F(-1, 10)), (x, zeros, F(1, 10), None)]


def _best_scalar(a, b, lo, hi, kind):
    if not any(a):
        lo = hi = F(0)

    def value(c):
        residual = a * c + b
        if kind == "l1":
            costs = abs(residual)
        elif kind == "huber":
            costs = [r * r / 2 if abs(r) <= 1 else abs(r) - F(1, 2) for r in residual]
        else:
            costs = residual**2
        return sum(costs, F(0)) / len(a)

    if lo == hi:
        return value(lo)
    if kind in ("mse", "relative"):
        c = -sum(a * b) / sum(a * a)
        if lo is not None:
            c = max(lo, c)
        if hi is not None:
            c = min(hi, c)
        return value(c)
    levels = (-1, 1) if kind == "huber" else (0,)
    kinks = {(u - bi) / ai for ai, bi in zip(a, b) if ai for u in levels}
    radius = 1 + max(map(abs, kinks | {F(10)}))
    lo = -radius if lo is None else lo
    hi = radius if hi is None else hi
    knots = sorted({lo, hi} | {v for v in kinks if lo < v < hi})
    candidates = set(knots)
    if kind == "huber":
        for l, h in zip(knots, knots[1:]):
            mid = (l + h) / 2
            r = a * mid + b
            slope = sum(ai * ai for ai, ri in zip(a, r) if abs(ri) < 1)
            deriv = sum(ai * max(-1, min(1, ri)) for ai, ri in zip(a, r))
            if slope:
                c = mid - deriv / slope
                if l <= c <= h:
                    candidates.add(c)
    return min(value(c) for c in candidates)


def test_symbolic_and_ood_metrics():
    x = sp.Symbol("x0", real=True)
    X = np.array([[-1.0], [1.0]])

    def score(a, b, ood=2 * X, **kwargs):
        return check_symbolic_equivalence(a, b, 1, X, ood, **kwargs)

    r = score(1.004 * x, x)
    assert not r["exact_identity"] and not r["exact_sympy"] and r["struct_tol_1e2"]
    assert (
        not r["ood_lt_1e4_pure"]
        and not r["exact_ood_1e4"]
        and abs(r["ood_nrmse_raw"] - 0.004) < 1e-12
    )
    assert score(x, x, None)["exact_identity"] and not score(x, x, None)["exact_ood_1e4"]
    assert not score(sp.sqrt(x * x), x, np.abs(X))["exact_identity"]
    assert score(sp.sqrt(x * x), x, positive_vars=[0])["exact_identity"]
    assert not score((x * x - 1) / (x - 1), x + 1)["exact_identity"]
    assert not score((1 + 1e-12) * x, x)["exact_identity"]
    assert not score("x0/x0", "1")["exact_identity"]
    assert not score(x + sp.I, x)["ood_lt_1e4_pure"]
    assert score(x + (x * x - 4), x)["ood_lt_1e4_pure"]
    assert score(sp.sin(x) ** 2 + sp.cos(x) ** 2, sp.Integer(1))["exact_identity"]
    assert not score(x + 2, x + 3)["struct_tol_1e2"]


def test_typed_hypergraph_and_t08_witness():
    for units, target, ops, B, D, dc, rv in [
        ([(), ()], (), ("+", "/", "sin"), 4, 3, False, True),
        ([(1,), (2,)], (1,), ("+", "*", "/", "sqrt", "sq"), 5, 2, False, True),
        ([(F(1, 2),)], (1,), ("sq", "sqrt", "*"), 4, 3, True, False),
        ([(1,)], (3,), ("+",), 3, 1, False, True),
        ([(1,)], (0,), ("exp", "log"), 3, 2, False, False),
    ]:
        g = tg.reachable_typed_states(units, target, ops, B, D, dc, rv)
        res = tg.verify_hull_against_enumeration(g)
        assert res["valid"], res
    g = tg.reachable_typed_states([(3,), (3,)], (0,), ("log", "+", "/"), 4, 2)
    assert _witness_lp(g, 0) == 0 and _witness_lp(g, 0.5) == 2


def test_random_grammar_multiloss_bounds():
    rng = np.random.default_rng(20261202)
    positive = 0
    for it in range(100):
        d = int(rng.integers(1, 4))
        n = int(rng.integers(4, 8))
        X = rng.integers(1, 18, (n, d)) / 8.0
        y = rng.integers(-12, 16, n) / 8.0
        if it % 3 == 0:
            units = [(1,)] * d
            target = (1,)
            allowed = ("+", "-", "sq")
            B, D = int(rng.integers(3, 6)), 2
        else:
            units = [()] * d
            target = ()
            allowed = ("+", "-", "*", "/", "sq")
            B, D = 3, 1
        ops = tuple(op for op in allowed if rng.integers(0, 3)) or (allowed[0],)
        dag = tg.reachable_typed_states(units, target, ops, B, D)
        exprs = tg.independent_enumeration(dag)
        assert set(dag.trees()) == exprs
        x_exact = np.vectorize(F, otypes=[object])(X)
        y_exact = np.array(list(map(F, y)), object)
        families = [fam for t in exprs for fam in _affine_families(t, x_exact)]
        env = lb.compute_envelope(dag, X)
        for kind in ("mse", "l1", "huber", "relative"):
            scales = np.array(
                [max(abs(v), F(1, 4)) if kind == "relative" else F(1) for v in y_exact], object
            )
            truth = min(
                _best_scalar(a / scales, (b - y_exact) / scales, lo, hi, kind)
                for a, b, lo, hi in families
            )
            lower = lb.verified_envelope_lower_bound(env, y, kind, tau_s=0.25, exact_rational=True)
            positive += int(lower > 0)
            assert lower <= truth, (it, kind, lower, truth)
    assert positive >= 100


def test_loss_dual_edges_and_bic():
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.array([2.0, -1.0, 4.0, 1.0])
    tree = ("+", ("x0",), ("cst",))
    env = lb.compute_envelope(tree, X)
    for loss in ("mse", "l1", "huber", "quantile", "relative_l1"):
        v, duals = lb.verified_envelope_lower_bound(
            env, y, loss, quantile=0.2, return_witness=True, exact_rational=True
        )
        assert v > 0
        w = lb.verified_envelope_lower_bound(
            env, y, loss, quantile=0.2, exact_rational=True, witnesses=duals
        )
        assert v == w
        if duals[0]:
            bad = copy.deepcopy(duals)
            bad[0]["nu"][0] = "2"
            with pytest.raises(ValueError):
                lb.verified_envelope_lower_bound(
                    env, y, loss, quantile=0.2, exact_rational=True, witnesses=bad
                )
    floating = lb.verified_envelope_lower_bound(env, y, "mse", scale_s=[1, 2, 3, 4])
    exact = lb.verified_envelope_lower_bound(
        env, y, "mse", scale_s=[1, 2, 3, 4], exact_rational=True
    )
    assert 0 < F(floating) <= exact and float(exact) - floating < 1e-12
    diff = lb.prediction_difference(tree, X[:2])
    assert diff == (-1, -1)
    assert lb.pair_difference_bound(diff, y[0], y[1], "l1") == 4
    env = lb.compute_envelope(("x0",), X)
    v = lb.verified_envelope_lower_bound(env, [2, 4, 6, 9], "log", exact_rational=True)
    assert 0 < v < F(1, 100)
    assert lb.verified_envelope_lower_bound(env, [2, 4, 6, 8], "log", exact_rational=True) == 0
    for op, box, expected in [
        ("/", ((-1, 1), (-1, 1)), (-math.inf, math.inf)),
        ("sqrt", ((-4, -1),), None),
        ("log", ((-1, 1),), (-math.inf, 0)),
    ]:
        assert lb.interval_op(op, *box) == expected
    for loss, truth in [("mse", 8), ("l1", 4), ("huber", 3)]:
        assert lb.pair_difference_bound((0, 0), 4, 0, loss) == truth
    strata = lb.compute_bic_mdl_bound(
        {1: 0, 2: 4}, 4, variance_floor=1, mdl_by_k={1: (2, 1, 3), 2: (3, 2, 2)}
    )
    assert strata["mdl_lower"] == 6 and abs(float(strata["bic_lower"]) - math.log(4)) < 1e-14
    classical = lb.compute_bic_mdl_bound({1: 12}, 4)["bic_lower"]
    assert abs(float(classical) - (4 * math.log(3) + math.log(4))) < 1e-13


def test_branch_and_certify_replay_and_tamper():
    X = np.arange(1, 5, dtype=float)[:, None]
    y = np.array([1.0, 3.0, 6.0, 9.0])

    class Policy:
        def select_node(self, ctx, choices):
            return choices[0]

        def select_branch(self, ctx, choices):
            return choices[-1]

        def select_proof_action(self, ctx, choices):
            return "blocks" if "span" in choices and choices[0] != "parameter_box" else choices[0]

    def oracle(**kwargs):
        return {"tree": ["x7"], "parameters": []}

    solver = CertifiedSymbolicSolver()
    res = solver.solve(
        X,
        y,
        ("+",),
        None,
        None,
        3,
        1,
        "l1",
        time_limit=3,
        policy_hook=Policy(),
        primal_oracle=oracle,
        constant_domain=(0, 1),
        absolute_gap=0.02,
        use_scip_master=False,
    )
    cert = json.loads(json.dumps(res["certificate"]))
    r = pr.verify_certificate(cert, X, y)
    assert r["valid"] and r["nodes"] > 1, r
    methods = {a["method"] for a in cert["levels"][0]["policy"]}
    assert methods == {"select_node", "select_proof_action", "select_branch"}
    truth = min(sum(abs(v - y)) / 4 for v in (X[:, 0], 2 * X[:, 0], X[:, 0] + 1))
    assert res["lower_bound"] <= truth <= res["upper_bound"]

    bad = copy.deepcopy(cert)
    split = next(
        n["split"] for n in bad["levels"][0]["nodes"] if n.get("split", {}).get("kind") == "grammar"
    )
    split["children"].pop()
    assert not pr.verify_certificate(bad, X, y)["valid"]

    bad = copy.deepcopy(cert)
    bad["levels"][0]["upper"] = "0"
    assert not pr.verify_certificate(bad, X, y)["valid"]

    alternating = X[:, 0] + np.array([0.25, -0.25, 0.25, -0.25])
    boxed = solver.solve(
        X,
        alternating,
        ("+",),
        None,
        None,
        3,
        1,
        constant_domain=(-1, 1),
        absolute_gap=0.002,
        time_limit=5,
        use_scip_master=False,
    )
    saved = json.loads(json.dumps(boxed["certificate"]))
    nodes = saved["levels"][0]["nodes"]
    splits = [n["split"] for n in nodes if n.get("split", {}).get("kind") == "parameter"]
    assert splits and boxed["lower_bound"] <= 0.0625 <= boxed["upper_bound"]
    assert pr.verify_certificate(saved, X, alternating)["valid"]
    splits[0]["children"].reverse()
    assert not pr.verify_certificate(saved, X, alternating)["valid"]

    timeout = solver.solve(X, y, ("+",), None, None, 511, 8, time_limit=0)
    assert (
        timeout["lower_bound"] == 0 and pr.verify_certificate(timeout["certificate"], X, y)["valid"]
    )


def test_t08_and_t13_minimum_depth_certification(tmp_path):
    for name, d, fn, X, vu, tu, ops in build_trans_benchmark():
        if not name.startswith(("T08", "T13")):
            continue
        path = tmp_path / (name + ".json")
        result = CertifiedSymbolicSolver().solve(
            X,
            fn(X),
            ops,
            vu,
            tu,
            2 ** (d + 1) - 1,
            d,
            risk_threshold=1e-10,
            time_limit=60,
            use_scip_master=HAS_SCIP,
            certificate_path=path,
        )
        assert result["minimum_depth"] == d
        cert = json.loads(path.read_text(encoding="utf-8"))
        audit = pr.verify_certificate(cert, X, fn(X))
        assert audit["valid"], audit
        shallow = cert["levels"][-2]
        lower = F(shallow["lower"])
        dirs = len(shallow["nodes"][0]["proof"]["parts"][0]["envelope"]["columns"])
        if d == 3:
            assert dirs <= 11 and F("0.243168699") < lower < F("0.243168700")
        assert lower > F(1, 10**10) and result["upper_bound"] <= 1e-10
        bad = copy.deepcopy(cert)
        bad["levels"][-2]["nodes"][0]["proof"]["value"] = "42"
        assert not pr.verify_certificate(bad, X, fn(X))["valid"]
        assert not pr.verify_certificate(cert, X[::-1], fn(X))["valid"]


def test_optional_backend_regressions():
    model = MagicMock()
    model.getStatus.return_value = "timelimit"
    model.getSols.return_value = []
    model.getNSols.return_value = 0
    model.getDualbound.return_value = 2.5
    model.getDualboundRoot.return_value = 0.25
    model.getNLPIterations.return_value = 19
    model.isInfinity.return_value = False
    with patch.object(core, "build_sr_minlp", return_value=(model, {})):
        result = core.solve_single_minlp([[1.0]], [2.0])
    assert (
        result["dual_bound"] == 2.5
        and result["root_dual_bound"] == 0.25
        and result["n_lp_iters"] == 19
    )

    pysr = MagicMock()
    pysr.return_value.equations_ = None
    ops = ("+", "-", "*", "/", "sin", "cos")
    with patch.dict(sys.modules, {"pysr": SimpleNamespace(PySRRegressor=pysr)}):
        for d, extra, has_square in [(2, (), False), (3, (), True), (2, ("sqrt",), True)]:
            route._run_pysr_v2(np.ones((4, d)), np.ones(4), operators=ops + extra)
            assert ("square" in pysr.call_args.kwargs["unary_operators"]) == has_square
    X = np.arange(1, 17, dtype=float).reshape(-1, 2)
    y = np.array([2.0, -1.0, 2.0, -1.0, 2.0, -1.0, 2.0, -1.0])
    with patch.object(route, "probe_exact_monomial", return_value=None), patch.object(
        route, "_run_pysr_v2", return_value=[]
    ) as pysr_run, patch.object(route, "solve_single_minlp") as minlp, patch.object(
        route.time, "perf_counter", return_value=1.0
    ):
        route.run_evo_minlp_v2(X, y, X, y, operators=ops, total_time_budget=20, enable_lie=False)
        assert abs(pysr_run.call_args.kwargs["time_budget"] - 18.4) < 1e-12
        minlp.assert_not_called()


@pytest.mark.skipif(not HAS_SCIP, reason="PySCIPOpt not installed")
def test_scip_master_and_pinned_minlp(tmp_path):
    from pyscipopt import quicksum

    g = tg.reachable_typed_states([()], (), ("+", "sq"), 3, 1)
    assert tg.verify_hull_against_enumeration(g, scip=True)["valid"]
    master = tg.build_span_master(g, [(0,), (1,)])
    master.add_loss_cut({}, [0, 1], F(3, 2))
    assert master.propose(10) is not None
    assert abs(master.model.getObjVal() - 1.5) < 1e-7
    master.add_loss_cut({}, [0], 2)
    master.model.optimize()
    assert abs(master.model.getObjVal() - 2) < 1e-7
    root0, root1 = g.outgoing[None][:2]
    master.add_loss_cut({root0: 1, root1: 0}, [0, 1], 5)
    master.model.optimize()
    assert abs(master.model.getObjVal() - 2) < 1e-7
    master.model.freeTransform()
    master.model.addCons(master.z[root0] == 1)
    master.model.optimize()
    assert abs(master.model.getObjVal() - 5) < 1e-7

    X = np.array([[0.5], [2.0], [3.0]])
    for op, func in [("sin", np.sin), ("cos", np.cos), ("exp", np.exp), ("log", np.log)]:
        y = func(X[:, 0])
        r = core.solve_single_minlp(
            X,
            y,
            max_depth=1,
            operators=("exp", "log", "sin", "cos"),
            warm_y={1: op, 3: "x0"},
            fixed_nodes=[1, 2, 3],
            time_limit=10,
        )
        assert r["status"] == "optimal" and r["best_obj"] < 1e-7
    r = core.solve_single_minlp(X, X[:, 0], time_limit=0)
    assert r["status"] != "infeasible" and math.isfinite(r["dual_bound"])

    g = tg.reachable_typed_states([(3,), (3,)], (0,), ("log", "+", "/"), 4, 2)
    m = tg.build_span_master(g, [], relax=True)
    for pos, op, rhs in [(0, "log", 1), (1, "+", 0.5), (1, "/", 0.5), (2, "x0", 1), (3, "x1", 1)]:
        m.model.addCons(
            quicksum(
                m.z[i]
                for i, e in enumerate(g.edges)
                if e.parent is not None and e.parent.start == pos and e.op == op
            )
            == rhs
        )
    m.model.optimize()
    assert m.model.getStatus() == "infeasible"
