"""Unit and integration tests for frozen blind benchmarks, search policies, and policy replay."""

from __future__ import annotations

import copy
import json
from fractions import Fraction as F

import numpy as np
import pytest

from sycert import blind_benchmark as bench
from sycert import certified_search as search
from sycert import experiments as run
from sycert import proof_replay as replay
from sycert import scip_policy as pol
from sycert import sga_comparator as sga
from sycert import typed_grammar as tg


def _solve(control, X, y, loss="mse", threshold=1e-10, depth=2, steps=16):
    return search.CertifiedSymbolicSolver().solve(
        X,
        y,
        ("+", "sq"),
        [()],
        (),
        3,
        depth,
        policy_hook=control,
        loss_type=loss,
        risk_threshold=threshold,
        use_scip_master=False,
        primal_sweep=0,
        time_limit=10,
        decision_limit=steps,
    )["certificate"]


def test_frozen_blind_benchmark_determinism(tmp_path):
    folder = tmp_path / "bank"
    dev, blind = map(bench.family_ids, ("dev", "blind"))
    assert len(dev) == 12 and len(blind) == 24 and not (set(dev) & set(blind))
    bank = bench._catalog()
    assert len({bench._signature(e[1]) for e in bank.values()}) == 36
    depths = [bench._depth(e[1]) for e in bank.values()]
    assert set(depths) == {2, 3, 4, 5} and sum(d >= 3 for d in depths) >= 12
    public = bench.manifest(folder)
    assert public["sha256"] == bench.digest(public["datasets"])
    logical = bench.manifest()
    assert len(public["datasets"]) == 432
    for saved, row in zip(public["datasets"], logical["datasets"]):
        file = (
            folder
            / saved["split"]
            / saved["family"]
            / f"{saved['n']}-{saved['noise']}-{saved['seed']}.npz"
        )
        assert run.file_hash(file) == saved["file_sha256"] and row["sha256"] == saved["sha256"]
        with np.load(file, allow_pickle=False) as disk:
            cols = [k for k in disk if k.startswith("x")]
            assert cols == [f"x{i}" for i in range(len(cols))]
            assert set(disk) == {*cols, "y", "units", "target"}
            restored = bench.Dataset(
                np.column_stack([disk[k] for k in cols]),
                disk["y"],
                tuple(map(tuple, disk["units"].tolist())),
                tuple(disk["target"].tolist()),
            )
            assert restored.sha256 == row["sha256"]
    for split in ("blind", "dev"):
        fid = bench.family_ids(split)[0]
        assert bench.load_frozen(folder, fid, 100, "clean", 42).sha256 == bench.dataset(fid).sha256


def test_dev_only_counterfactual_and_six_policies():
    with pytest.raises(ValueError):
        pol.collect_dev_counterfactuals(bench.family_ids("blind")[:1])
    labels = pol.collect_dev_counterfactuals(steps=3)
    assert {r["family"] for r in labels} == set(bench.family_ids("dev"))
    assert {"proof", "frontier", "production"} <= {r["kind"] for r in labels}
    assert any(r["gain_per_second"] > 0 for r in labels)
    gbdt = pol.GBDTProofPolicy().fit(labels)

    X = (np.arange(1, 17, dtype=float) / 10)[:, None]
    y = X[:, 0] ** 2 + 0.037 * X[:, 0]
    controls = [
        pol.DefaultPolicy(),
        pol.HeuristicTypePolicy(),
        gbdt,
        pol.ShuffledPlaceboPolicy(),
        pol.LLMBranchOnlyPolicy(pol.MockBackend()),
        pol.LLMJointProofController(pol.MockBackend()),
    ]
    initial = set()
    cert = None
    for c in controls:
        cert = _solve(c, X, y)
        cert, log = json.loads(json.dumps([cert, c.log]))
        assert replay.verify_certificate(cert, X, y)["valid"]
        result = pol.policy_replay(log, cert, X, y)
        assert result["valid"], result
        assert {"select_node", "select_proof_action"} <= {e["method"] for e in log}
        assert not pol.policy_replay(log[1:], cert, X, y)["valid"]
        initial.add(cert["levels"][0]["initial_upper"])
        if isinstance(c, pol.LLMJointProofController):
            events = [e for e in log if e["method"] == "reflect"]
            assert events and "correlations" in events[0]["context"]["reflection"]
            assert any(l.get("reflected_candidates_checked", 0) > 0 for l in cert["levels"])
            assert c.inferences and all(
                e["seconds"] >= 0 and "prompt_tokens" in e for e in c.inferences
            )
        split_run = search.CertifiedSymbolicSolver().solve(
            X,
            y,
            ("+", "-", "*", "/", "sq"),
            [()],
            (),
            5,
            2,
            policy_hook=c,
            primal_sweep=0,
            decision_limit=1,
            time_limit=5,
            use_scip_master=False,
        )
        assert {"select_node", "select_branch", "select_proof_action"} <= {
            e["method"] for e in c.log
        }
        if isinstance(c, pol.LLMBranchOnlyPolicy):
            assert c.inferences and all(
                e["seconds"] >= 0 and "prompt_tokens" in e for e in c.inferences
            )
        assert pol.policy_replay(c.log, split_run["certificate"], X, y)["valid"]

    assert len(initial) == 1
    bad = copy.deepcopy(cert)
    bad["levels"][0]["lower"] = "9999"
    assert not replay.verify_certificate(bad, X, y)["valid"]
    tampered = X.copy()
    tampered[-1] += 0.01
    assert not replay.verify_certificate(cert, tampered, y)["valid"]
    assert not pol.ProofActionValidator().ranking([0, 0], 2)

    class BrokenBackend:
        def complete(self, payload):
            return '{"index":false,"index":0}', dict(prompt_tokens=1, completion_tokens=1)

    c = pol.LLMJointProofController(BrokenBackend())
    cert = _solve(c, X, y)
    assert c.validator.invalid_action_count == c.validator.rejected_count > 0
    assert pol.policy_replay(c.log, cert, X, y)["valid"]


def test_six_losses_and_large_n_lower_witness():
    X = np.arange(1, 13).reshape(-1, 1) / 8
    y = X[:, 0] ** 2 + 0.01
    for loss in run.LOSSES:
        c = pol.DefaultPolicy()
        cert = _solve(c, X, y, loss, None, depth=1)
        assert pol.policy_replay(c.log, cert, X, y)["valid"]
        inc = cert["levels"][0]["incumbent"]
        pred = search._predict(inc["tree"], X, [float(F(v)) for v in inc["parameters"]])
        m = float(np.mean((pred - y) ** 2))
        if loss == "bic":
            n, k = len(y), len(inc["parameters"])
            floor = float(F(cert["problem"]["variance_floor"]))
            v = max(m, floor)
            expected = n * (np.log(v / floor) + m / v) + k * np.log(n)
            assert np.isclose(expected, float(F(cert["conclusion"]["risk_upper"])))
        assert cert["problem"]["loss"] == loss

    X = np.linspace(0.6, 1.4, 10000).reshape(-1, 1)
    y = X[:, 0] + 0.23
    cert = _solve(pol.DefaultPolicy(), X, y, depth=0, steps=1, threshold=None)
    assert replay.verify_certificate(cert, X, y)["valid"]
    part = cert["levels"][0]["nodes"][0]["proof"]
    assert sum(len(v["rows"]) for v in part["parts"]) == len(X)
    assert F(part["value"]) > 0

    small = np.arange(1, 5, dtype=float)[:, None]
    chosen = []
    for loss in ("mse", "bic"):
        r = search.CertifiedSymbolicSolver().solve(
            small,
            small[:, 0] + 0.01,
            ("+",),
            [()],
            (),
            3,
            1,
            loss_type=loss,
            variance_floor=1,
            time_limit=4,
            policy_hook=pol.DefaultPolicy(),
            use_scip_master=False,
            primal_sweep=0,
            decision_limit=32,
        )
        assert replay.verify_certificate(r["certificate"], small, small[:, 0] + 0.01)["valid"]
        chosen.append(len(r["incumbent"]["parameters"]))
    assert chosen == [1, 0], chosen


def test_experiment_runner_and_bootstrap(tmp_path):
    assert [len(run.describe_tasks(s)) for s in list(run.SUITES)[:4]] == [192, 360, 576, 144]
    for t in run.describe_tasks("certified_depth"):
        if t["family"].startswith("T") and t["method"] == run.DEPTH_ARMS[0]:
            data, _ = run.observations(t)
            assert len(data.y) == t["n"] and len(np.unique(data.X, axis=0)) == t["n"]
    args = [
        "--suite",
        "multiloss_robust",
        "--limit",
        "2",
        "--python-only",
        "--workers",
        "2",
        "--max-depth",
        "1",
        "--max-nodes",
        "3",
        "--seconds",
        "3",
        "--steps",
        "3",
        "--output",
        str(tmp_path / "runs"),
    ]
    out = run.main(args)
    files = list((out / "rows").glob("*.json"))
    assert len(files) == 2 and all(run.read(p)["replay"]["valid"] for p in files)
    before = {f: f.stat().st_mtime_ns for f in files}
    assert run.main(args) == out and all(f.stat().st_mtime_ns == v for f, v in before.items())

    rows = [
        dict(
            family=f,
            method=m,
            par2=i,
            normalized_dual_gap_integral=i,
            effective_cuts=i,
            rejection_rate=0,
        )
        for i, f in enumerate(bench.family_ids("blind"))
        for m in run.ARMS
    ]
    ci = run.bootstrap(rows)
    assert ci["paired_families"] == 24 and ci[run.ARMS[-1]]["par2"]["paired_delta_ci95"] == [
        0.0,
        0.0,
    ]


def test_safe_llm_expression_parser():
    X = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]])
    y = X[:, 0] + 0.5 * X[:, 1]
    assert sga.safe_parse_expression("x0 + c0 * x1", n_vars=2) is not None
    assert sga.eval_candidate("x0 + c0 * x1", X, y) is not None
    for bad in ("x0 + c3", "foo(x0)", "__import__('os').system('echo')", "x0.real", "x2 + 1", "lambda x: x"):
        assert sga.safe_parse_expression(bad, n_vars=2) is None, bad
        assert sga.eval_candidate(bad, X, y) is None, bad


@pytest.mark.skipif(pol.SCIP_RESULT is None, reason="PySCIPOpt not installed")
def test_live_scip_branchrule_callback():
    from pyscipopt import Model, SCIP_PARAMSETTING, quicksum

    dag = tg.reachable_typed_states(2, (), ("+", "sq"), 3, 2)
    model = Model()
    model.hideOutput()
    model.setPresolve(SCIP_PARAMSETTING.OFF)
    model.setHeuristics(SCIP_PARAMSETTING.OFF)
    model.setSeparating(SCIP_PARAMSETTING.OFF)
    variables = [model.addVar(name=f"z_{i}", vtype="B") for i in range(10)]
    for start in (0, 5):
        for i in range(5):
            model.addCons(variables[start + i] + variables[start + (i + 1) % 5] <= 1)
    model.setObjective(quicksum(variables), "maximize")
    control = pol.LLMJointProofController(pol.MockBackend())
    rule = pol.SCIPTypedBranchrule(dag, control)
    model.includeBranchrule(rule, "typed_test", "typed callback test", 10000000, -1, 1.0)
    model.optimize()
    assert model.getStatus() == "optimal" and model.getObjVal() == 4 and rule.branches > 0
    model.freeProb()
    t = run.describe_tasks("study0t_audit")[0]
    data, ops = run.observations(t)
    result, _ = run.scip_run(data, ops, "Typed-Hull-SCIP", 2, 7, 4, 42)
    assert result["status"] != "infeasible"
