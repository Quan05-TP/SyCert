"""Full-data typed branch-and-certify solver and JSON proof producer.

Policy methods select_node, select_proof_action, select_branch each receive
(context, choices) and return one member of choices. Branch choices are hole
paths or constant indices. Every eighth decision uses deterministic best bound.
The search budget is checked between indivisible proof/oracle calls.
"""

from importlib.util import find_spec
import inspect
import json
import math
import time
from fractions import Fraction as F
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

if __package__:
    from . import proof_replay as proof, loss_bounds as lb, semantic_cuts as sc, typed_grammar as tg
    from . import scip_policy as spolicy
else:
    import proof_replay as proof
    import loss_bounds as lb
    import semantic_cuts as sc
    import typed_grammar as tg
    import scip_policy as spolicy


def _choose(policy, name, context, choices, log, force=False):
    choice = choices[0]
    method = getattr(policy, name, None)
    if getattr(policy, "typed_actions", False):
        choice = policy.decide(name, context, choices, force)
        log.append(policy.log[-1])
        return choice
    if method is not None and not force:
        proposed = method(dict(context), tuple(choices))
        if proposed not in choices:
            raise ValueError(f"{name} returned an unavailable action")
        choice = proposed
    if method is not None:
        log.append({"method": name, "context": dict(context), "choice": choice, "forced": force})
    return choice


def _oracle_candidate(oracle, X, y, dag, seed, seconds, *, prev_lower=None, prev_excluded=False, prev_reflection=None):
    """Accept a protocol callback or run_evo_minlp_v2 directly, using training rows only."""
    args = {
        "X_tr": X.copy(),
        "y_tr": y.copy(),
        "X_val": X.copy(),
        "y_val": y.copy(),
        "operators": dag.operators,
        "var_units": dag.var_units if len(dag.target_unit) else None,
        "target_unit": dag.target_unit or None,
        "max_nodes": dag.max_nodes,
        "max_depth": dag.max_depth,
        "seed": seed,
        "total_time_budget": seconds,
        "dag": dag,
        "prev_lower": prev_lower,
        "prev_excluded": prev_excluded,
        "prev_reflection": prev_reflection,
    }
    sig = inspect.signature(oracle)
    accepts_kwargs = any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values())
    result = oracle(**{k: v for k, v in args.items() if k in sig.parameters or accepts_kwargs})
    if result is None:
        return None
    if isinstance(result, dict) and "tree" in result:
        return proof.ast_tuple(result["tree"]), tuple(
            map(lb.rational, result.get("parameters", ()))
        )
    if isinstance(result, dict):
        result = result.get("best_expr")
    if result is None:
        return None
    if __package__:
        from .minlp_core import sympy_to_tree_dict
    else:
        from minlp_core import sympy_to_tree_dict
    ops, constants = sympy_to_tree_dict(result, dag.max_depth, dag.operators)
    if not ops:
        return None
    values = []

    def decode(i):
        op = ops[i]
        if op == "cst":
            values.append(lb.rational(constants[i]))
        children = (2 * i, 2 * i + 1) if op in tg.BINARY else (2 * i + 1,) if op in tg.UNARY else ()
        return (op, *(decode(j) for j in children))

    tree = decode(1)
    return tree, tuple(values)


def _predict(tree, X, values):
    it = iter(values)

    def visit(t):
        op = t[0]
        if op == "cst":
            return next(it)
        if len(t) == 1:
            return X[:, int(op[1:])]
        args = [visit(c) for c in t[1:]]
        return (
            lb.ARITH[op](*args)
            if op in lb.ARITH
            else getattr(np, "square" if op == "sq" else op)(*args)
        )

    with np.errstate(all="ignore"):
        return np.broadcast_to(visit(tree), (len(X),))


def _numerical_risk(pred, y, p):
    if not np.isfinite(pred).all():
        return math.inf
    s = p["scale_s"]
    if s is None:
        s = np.maximum(np.abs(y), float(F(p["tau_s"]))) if p["loss"].startswith("relative") else 1.0
    else:
        s = np.asarray([float(F(x)) for x in s])
    with np.errstate(all="ignore"):
        if p["loss"] == "log":
            if min(pred) <= 0:
                return math.inf
            r = (np.log(pred) - np.log(y)) / s
        else:
            r = (pred - y) / s
        if p["loss"] in ("l1", "relative_l1"):
            loss = abs(r)
        elif p["loss"] == "quantile":
            q = float(F(p["quantile"]))
            loss = np.maximum(q * r, (q - 1) * r)
        elif p["loss"] == "huber":
            k = float(F(p["kappa"]))
            loss = np.where(abs(r) <= k, 0.5 * r * r, k * (abs(r) - 0.5 * k))
        else:
            loss = r * r
        return float(np.mean(loss))


class CertifiedSymbolicSolver:
    def solve(
        self,
        X_tr,
        y_tr,
        operators,
        var_units,
        target_unit,
        max_nodes,
        max_depth,
        loss_type="mse",
        risk_threshold=None,
        time_limit=60.0,
        primal_oracle=None,
        policy_hook=None,
        seed=42,
        *,
        constant_domain=(-10, 10),
        scale_s=None,
        tau_s=1e-6,
        huber_kappa=1.0,
        quantile=0.5,
        absolute_gap=1e-12,
        use_scip_master=None,
        certificate_path=None,
        decision_limit=None,
        primal_sweep=256,
        variance_floor=1e-12,
        hull_only=False,
        canonical=False,
        semantic_cuts=False,
    ):
        """Return checked-scope risk interval, minimum depth if proved, and JSON certificate.

        Each cst is a separate real in constant_domain. Arithmetic uses the
        natural real domain on every supplied row. Relative defaults to MSE;
        relative_l1, quantile and log (squared log residual) are also available.
        """
        start = time.monotonic()
        if getattr(policy_hook, "typed_actions", False):
            policy_hook.begin_solve()
        if use_scip_master is None:
            use_scip_master = find_spec("pyscipopt") is not None
        X, y, digest = proof.sample_data(X_tr, y_tr)
        units = [()] * X.shape[1] if var_units is None else var_units
        target = () if target_unit is None else target_unit
        if (
            len(units) != X.shape[1]
            or len(constant_domain) != 2
            or constant_domain[0] > constant_domain[1]
        ):
            raise ValueError("Invalid variable units or parameter domain")
        if not math.isfinite(time_limit) or time_limit < 0 or absolute_gap < 0:
            raise ValueError("Invalid time budget or absolute gap")
        if (
            not isinstance(max_nodes, (int, np.integer))
            or not isinstance(max_depth, (int, np.integer))
            or max_nodes < 1
            or max_depth < 0
        ):
            raise ValueError("Invalid node or depth budget")
        p = {
            "semantics": dict(proof.SEMANTICS),
            "round_long_sums": True,
            "data_sha256": digest,
            "operators": list(dict.fromkeys(operators)),
            "units": [list(map(str, u)) for u in units],
            "target": list(map(str, target)),
            "max_nodes": int(max_nodes),
            "max_depth": int(max_depth),
            "loss": loss_type,
            "constant_domain": list(map(str, map(lb.rational, constant_domain))),
            "absolute_gap": str(lb.rational(absolute_gap)),
            "kappa": str(lb.rational(huber_kappa)),
            "quantile": str(lb.rational(quantile)),
            "tau_s": str(lb.rational(tau_s)),
            "seed": int(seed),
            "threshold": None if risk_threshold is None else str(lb.rational(risk_threshold)),
            "scale_s": (
                None
                if scale_s is None
                else list(map(str, map(lb.rational, np.broadcast_to(scale_s, y.shape))))
            ),
        }
        if canonical:
            p["canonical"] = True
        if loss_type == "bic":
            if variance_floor <= 0 or scale_s is not None:
                raise ValueError("BIC requires a positive variance floor and unscaled observations")
            p["variance_floor"] = str(lb.rational(variance_floor))
            p["semantics"]["risk"] = proof.BIC_RISK
        spec = proof.spec_for(p, y)
        cert = {"version": 1, "problem": p, "levels": []}
        deadline = start + time_limit
        depths = [max_depth] if risk_threshold is None else range(max_depth + 1)
        previous = None
        for d in depths:
            # Share time across nested decisions, leaving time to find a deeper incumbent.
            now = time.monotonic()
            rem = max(0.0, deadline - now)
            if risk_threshold is None:
                end = deadline
            elif semantic_cuts and d < max_depth:
                # Front-load active frontier depths (e.g. d=2) with 55% of remaining budget
                # rather than starving d=2 when a cached primal oracle handles deeper witnesses fast.
                share = max(rem / (max_depth - d + 1), rem * 0.55) if d >= 2 else max(rem / (max_depth - d + 1), min(rem, 5.5))
                end = now + min(rem, share)
            else:
                end = now + rem / (max_depth - d + 1)
            level = self._level(
                p,
                X,
                y,
                spec,
                int(d),
                end,
                absolute_gap,
                previous,
                primal_oracle,
                policy_hook,
                use_scip_master,
                decision_limit,
                primal_sweep,
                hull_only,
                cert["levels"][-1] if cert["levels"] else None,
                semantic_cuts,
            )
            inherited = {0: F(0)}
            for i, node in enumerate(level["nodes"]):
                bound = max(
                    inherited[i],
                    proof.number(node.get("objective_lower", node["proof"]["value"])),
                    (
                        proof.number(node.get("parameter_proof", {"value": "0"})["value"])
                        if loss_type != "bic"
                        else F(0)
                    ),
                    (
                        proof.number(node.get("semantic_proof", {"value": "0"})["value"])
                        if loss_type != "bic"
                        else F(0)
                    ),
                )
                if "split" in node:
                    split = node["split"]
                    kids = split["children"]
                    if split["kind"] == "grammar":
                        kids = [child for _, child in kids]
                    inherited.update(dict.fromkeys(kids, bound))
                else:
                    node["disposition"] = proof.leaf_disposition(
                        bound, proof.number(level["upper"]), p
                    )
            cert["levels"].append(level)
            previous = level["incumbent"] or previous
            if (
                proof.summary(cert["levels"], p)["minimum_depth"] is not None
                or time.monotonic() >= deadline
            ):
                break
        conclusion = proof.summary(cert["levels"], p)
        cert["conclusion"] = conclusion
        if getattr(policy_hook, "typed_actions", False):
            import hashlib

            cert["action_log_sha256"] = hashlib.sha256(
                spolicy.packed(policy_hook.log).encode()
            ).hexdigest()
        if certificate_path is not None:
            Path(certificate_path).write_text(
                json.dumps(cert, indent=2, allow_nan=False), encoding="utf8"
            )
        upper = proof.number(conclusion["risk_upper"])
        return {
            "lower_bound": lb.lower_float(proof.number(conclusion["risk_lower"])),
            "upper_bound": lb.upper_float(upper),
            "minimum_depth": conclusion["minimum_depth"],
            "certificate": cert,
            "incumbent": min(cert["levels"], key=lambda l: proof.number(l["upper"]))["incumbent"],
        }

    def _level(
        self,
        p,
        X,
        y,
        spec,
        d,
        end,
        gap,
        previous,
        oracle,
        policy,
        use_master,
        decision_limit,
        primal_sweep,
        hull_only,
        last_level,
        semantic_cuts=False,
    ):
        started = time.monotonic()
        typed = getattr(policy, "typed_actions", False)
        zero = lambda: {"action": "nonnegative", "value": "0", "parts": []}
        nodes = [{"proof": zero()}]
        level = {
            "depth": d,
            "nodes": nodes,
            "lower": "0",
            "upper": "inf",
            "incumbent": None,
            "policy": [],
            "trace": [[0.0, 1.0]],
            "effective_cuts": 0,
            "cuts_added": 0,
        }
        if semantic_cuts:
            level["semantic_stats"] = {
                "domain_conflicts": 0,
                "joint_box_prunes": 0,
                "interval_ray_prunes": 0,
                "rational_quot_prunes": 0,
                "mvt_pair_prunes": 0,
                "fbbt_prunes": 0,
            }
        tau = None if p["threshold"] is None else F(p["threshold"])
        try:
            dag = proof.grammar(p, d, deadline=end)
        except TimeoutError:
            level["elapsed"] = time.monotonic() - started
            return level
        cmin, cmax = map(F, p["constant_domain"])
        upper = lb.INF

        def accept(tree, values):
            nonlocal upper
            if getattr(dag, "canonical", False) and len(values) == proof.parameters(tree):
                tree, values = tg.canonicalize_ast(tree, dag.var_units, values)
            if (
                not dag.accepts(tree)
                or len(values) != proof.parameters(tree)
                or any(not cmin <= v <= cmax for v in values)
            ):
                return
            risk = proof.objective(
                p,
                tree,
                proof.upper_risk(
                    tree, values, X, spec, round_long_sums=p.get("round_long_sums", False)
                ),
                len(y),
                upper=True,
            )
            if risk < upper:
                upper = risk
                level.update(
                    upper=str(upper), incumbent={"tree": tree, "parameters": list(map(str, values))}
                )

        def try_primal(tree, values):
            # Cheap screen only affects incumbent discovery. Every improvement is
            # subsequently verified with exact rationals or interval arithmetic.
            try:
                approx = _numerical_risk(_predict(tree, X, map(float, values)), y, p)
            except (ArithmeticError, ValueError):
                return
            if math.isfinite(approx) and (p["loss"] == "bic" or approx <= lb.upper_float(upper)):
                accept(tree, values)

        if previous is not None:
            accept(proof.ast_tuple(previous["tree"]), tuple(map(F, previous["parameters"])))
        if oracle is not None and time.monotonic() < end:
            prev_low = proof.number(last_level["lower"]) if last_level is not None else None
            prev_excl = bool(
                last_level is not None and tau is not None and prev_low is not None and prev_low > tau
            )
            wants_refl = "prev_reflection" in inspect.signature(oracle).parameters
            prev_refl = (
                spolicy.residual_statistics(proof.grammar(p, d - 1).root, X, y)
                if wants_refl and prev_excl and d > 0
                else None
            )
            prop = _oracle_candidate(
                oracle,
                X,
                y,
                dag,
                p["seed"],
                max(0.0, end - time.monotonic()),
                prev_lower=prev_low,
                prev_excluded=prev_excl,
                prev_reflection=prev_refl,
            )
            if prop is not None:
                accept(*prop)
        # A deterministic constant-free primal sweep, ordered by active size.
        if primal_sweep == 0:
            for j in range(X.shape[1]):
                try_primal((f"x{j}",), ())
        elif time.monotonic() < end:
            for it, t in enumerate(dag.trees(parameter_free=True)):
                if (
                    it >= primal_sweep
                    or time.monotonic() >= end
                    or (tau is not None and upper <= tau)
                ):
                    break
                try_primal(t, ())
        level["initial_upper"] = str(upper)
        hint = None
        if (
            hasattr(policy, "reflect")
            and last_level is not None
            and tau is not None
            and proof.number(last_level["lower"]) > tau
            and time.monotonic() < end
        ):
            ops = sorted(
                {
                    e.op
                    for e in dag.edges
                    if e.parent is not None and e.parent.start == 0 and e.op in tg.BINARY + tg.UNARY
                }
            )
            if ops:
                outer = proof.grammar(p, d - 1).root
                stats = spolicy.residual_statistics(outer, X, y)
                hint = policy.reflect(
                    dict(
                        depth=d,
                        kind="excluded_depth",
                        reflection=stats,
                        lower=spolicy.finite(proof.number(last_level["lower"])),
                    ),
                    ops,
                )
                level["policy"].append(policy.log[-1])
                level["reflection"] = hint
                bases = [(f"x{j}",) for j in range(X.shape[1])]
                if previous:
                    bases.insert(0, proof.ast_tuple(previous["tree"]))
                op = hint["operator"]
                attempted = 0
                for base in bases:
                    candidates = (
                        [(op, base)]
                        if op in tg.UNARY
                        else [(op, base, side) for side in [("cst",), *bases]]
                    )
                    for candidate in candidates:
                        if time.monotonic() >= end or not dag.accepts(candidate):
                            continue
                        params = (min(cmax, max(cmin, F(1))),) * proof.parameters(candidate)
                        accept(candidate, params)
                        attempted += 1
                        if params and cmin < cmax and time.monotonic() < end:
                            try:
                                fit = least_squares(
                                    lambda v: _predict(candidate, X, v) - y,
                                    list(map(float, params)),
                                    bounds=(float(cmin), float(cmax)),
                                    loss="linear" if hint["fit"] == "mse" else hint["fit"],
                                    f_scale=float(F(p["kappa"])),
                                    max_nfev=12,
                                )
                                accept(candidate, tuple(map(lb.rational, fit.x)))
                                attempted += 1
                            except (ArithmeticError, ValueError):
                                pass
                level["reflected_candidates_checked"] = attempted
        blocks = proof.atom_blocks(len(y))
        master = None
        master_dirty, preferred = True, set()
        master_value = None
        level["master_solves"] = 0
        # pending entries: tree, continuous box, inherited lower bound, edge literals
        pending = {0: (dag.root, None, F(0), ())}
        terminal = []
        decisions = 0
        seen_cuts = set()
        gains = {}
        # Precompute which DAG states can reach non-subspace nonlinear operators (sin/cos/exp/log/sqrt)
        _nl_ops = {"sin", "cos", "exp", "log", "sqrt"}
        _state_has_nl = {}
        if semantic_cuts and not typed:
            def _has_nl(state):
                if state in _state_has_nl:
                    return _state_has_nl[state]
                res = False
                for eid in dag.outgoing.get(state, ()):
                    e = dag.edges[eid]
                    if e.op in _nl_ops or any(_has_nl(c) for c in e.children):
                        res = True
                        break
                _state_has_nl[state] = res
                return res
            for st in list(dag.outgoing):
                _has_nl(st)

        while (
            pending
            and time.monotonic() < end
            and (decision_limit is None or decisions < decision_limit)
        ):
            frontier = min([v[2] for v in pending.values()] + terminal)
            relative_gap = (
                min(1.0, float(max(F(0), upper - frontier) / max(abs(upper), F("1e-12"))))
                if upper != lb.INF
                else float(frontier != lb.INF)
            )
            level["trace"].append([time.monotonic() - started, relative_gap])
            if upper != lb.INF and (
                upper - frontier <= lb.rational(gap) or (tau is not None and upper <= tau)
            ):
                break
            if tau is not None and frontier > tau:
                break
            ctx = {
                "depth": d,
                "step": decisions,
                "seed": p["seed"],
                "risk_lower": str(frontier),
                "risk_upper": str(upper),
                "frontier_size": len(pending),
            }
            if use_master and master_dirty:
                if master is None:
                    master = tg.build_span_master(dag, blocks)
                    master.model.setParam("randomization/randomseedshift", p["seed"])
                    if typed:
                        rule = spolicy.install_branchrule(master, policy)
                proposal = master.propose(min(0.25, max(0.0, end - time.monotonic())))
                level["master_solves"] += 1
                master_value = None
                if proposal is not None:
                    preferred, candidate = proposal
                    master_value = master.model.getSolObjVal(master.model.getBestSol())
                    try_primal(
                        candidate, (min(cmax, max(cmin, F(1))),) * proof.parameters(candidate)
                    )
                master_dirty = False

            def priority(i):
                tr_i, _, lower, selected = pending[i]
                mismatch = bool(preferred and not preferred.issuperset(selected))
                if semantic_cuts and not typed:
                    # Among tied lower bounds, resolve branches with fewer holes first (avoids BFS memory/time stall)
                    n_holes = sum(1 for _ in tg.holes(tr_i))
                    return (lower, mismatch if decisions % 8 != 7 else False, n_holes, i)
                return (lower, mismatch if decisions % 8 != 7 else False, i)

            ids = sorted(pending, key=priority)
            if typed:
                ctx = dict(
                    depth=d,
                    step=decisions,
                    frontier_size=len(pending),
                    reflection=hint,
                    lower=spolicy.finite(frontier),
                    upper=spolicy.finite(upper),
                    kind="frontier",
                )
                ctx["features"] = [
                    dict(
                        spolicy.tree_features(*pending[i][:3]),
                        op=dag.edges[pending[i][3][-1]].op if pending[i][3] else "root",
                    )
                    for i in ids
                ]
                if hasattr(policy, "observe_nodes"):
                    policy.observe_nodes(ctx, ids, pending, p, X, y)
            idx = _choose(policy, "select_node", ctx, ids, level["policy"], decisions % 8 == 7)
            ctx["node"] = idx
            tree, domains, inherited, literals = pending.pop(idx)
            slots = dict(tg.holes(tree))
            if not slots and domains is None:
                domains = proof.initial_domains(tree, p)
            if policy is not None and not typed:
                ctx["slots"] = tuple(
                    (
                        path,
                        h.state.size if h.state else None,
                        tuple(map(str, h.state.unit)) if h.state else tuple(p["target"]),
                    )
                    for path, h in slots.items()
                )
                ctx["edge_literals"] = literals
                ctx["parameter_box"] = tuple((str(lo), str(hi)) for lo, hi in (domains or ()))
            def _has_transcendental_above_hole(t):
                if isinstance(t, tg.Hole):
                    return False
                if len(t) == 1:
                    return False
                if t[0] in ("sin", "cos", "exp", "log", "sqrt") and any(tg.holes(t)):
                    return True
                return any(_has_transcendental_above_hole(c) for c in t[1:])

            if slots:
                # Very large unresolved families can be split before any costly enclosure.
                # Keep wide algebraic holes (<=512) eligible for 1-shot Theorem 2 subspace pruning!
                hole_cap = 512 if (semantic_cuts and not typed) else (256 if typed else 4096)
                big = any(dag.count(h.state) > hole_cap for h in slots.values())
                if semantic_cuts and not typed:
                    # Only skip compute_envelope on big nonlinear holes (>16 completions) or transcendental-above-hole
                    has_big_nl_hole = any(
                        _state_has_nl.get(h.state, False) and dag.count(h.state) > 16
                        for h in slots.values()
                    )
                    if big or has_big_nl_hole or _has_transcendental_above_hole(tree):
                        choices = ["nonnegative"]
                    else:
                        blk_act = {"template": "project_span", "block": [0, min(16, len(y))]}
                        choices = [blk_act, "nonnegative"]
                else:
                    choices = (
                        ["nonnegative", "blocks", "span"] if big else ["span", "blocks", "nonnegative"]
                    )
            else:
                if semantic_cuts and not typed:
                    choices = [{"template": "project_span", "block": [0, min(16, len(y))]}, "parameter_box"]
                else:
                    choices = ["parameter_box", "span", "blocks"]
            if p["loss"] in ("mse", "l1", "huber") and p["scale_s"] is None and len(y) >= 2:
                choices.append("pairs")
            if typed:
                if hull_only:
                    choices, feats = [{"template": "refine_block", "defer": True}], [{}]
                else:
                    choices, feats = spolicy.proof_menu(tree, domains, p, X, y, bool(slots) and big)
                base = spolicy.tree_features(tree, domains, inherited)
                ctx = dict(ctx, kind="proof", features=[{**base, **f} for f in feats])
                if hasattr(policy, "observe_proofs"):
                    policy.observe_proofs(ctx, choices, tree, domains, inherited, p, X, y)
            def _run_semantic_cuts(cur_bound):
                """Try verified nonlinear semantic cuts in speed order; return (best_bound, best_witness)."""
                best_b, best_w = cur_bound, None
                pruned = lambda b: b >= upper or (tau is not None and b > tau)
                blk_hi = min(4 if (not slots and not domains) else 8, len(y))
                # 1. Fast joint-sample bounded-Theta box + multi-layer domain conflict check
                jb_act = {"template": "joint_box", "block": [0, blk_hi]}
                jb_w = proof.bound_proof(jb_act, tree, domains, p, X, y, deadline=end)
                jb_b = proof.objective(p, tree, proof.number(jb_w["value"]), len(y))
                if jb_b > best_b:
                    best_b, best_w = jb_b, jb_w
                    if jb_b == lb.INF:
                        level["semantic_stats"]["domain_conflicts"] += 1
                    elif pruned(jb_b):
                        level["semantic_stats"]["joint_box_prunes"] += 1
                if pruned(best_b):
                    return best_b, best_w
                # 2. Complete-tree cross-sample nonlinear cuts (interval_ray, rational_quotient, mvt_pairs, fbbt_threshold)
                loss_ok = p["loss"] in ("mse", "l1", "huber", "bic") and p["scale_s"] is None
                if not slots and loss_ok and len(y) >= 2:
                    if sc.decompose_interval_ray(tree) is not None:
                        groups = sc.select_interval_ray_groups(tree, X, y, max_groups=3)
                        if groups:
                            ir_act = {"template": "interval_ray", "groups": groups}
                            ir_w = proof.bound_proof(ir_act, tree, domains, p, X, y, deadline=end)
                            ir_b = proof.objective(p, tree, proof.number(ir_w["value"]), len(y))
                            if ir_b > best_b:
                                best_b, best_w = ir_b, ir_w
                                if pruned(ir_b):
                                    level["semantic_stats"]["interval_ray_prunes"] += 1
                            if pruned(best_b):
                                return best_b, best_w
                    if tree[0] == "/":
                        rq_act = {"template": "rational_quotient", "block": [0, min(16, len(y))]}
                        rq_w = proof.bound_proof(rq_act, tree, domains, p, X, y, deadline=end)
                        rq_b = proof.objective(p, tree, proof.number(rq_w["value"]), len(y))
                        if rq_b > best_b:
                            best_b, best_w = rq_b, rq_w
                            if pruned(rq_b):
                                level["semantic_stats"]["rational_quot_prunes"] += 1
                        if pruned(best_b):
                            return best_b, best_w
                    pairs = sc.select_mvt_pairs(tree, X, y, max_pairs=4)
                    if pairs:
                        mv_act = {"template": "mvt_pairs", "pairs": pairs}
                        mv_w = proof.bound_proof(mv_act, tree, domains, p, X, y, deadline=end)
                        mv_b = proof.objective(p, tree, proof.number(mv_w["value"]), len(y))
                        if mv_b > best_b:
                            best_b, best_w = mv_b, mv_w
                            if pruned(mv_b):
                                level["semantic_stats"]["mvt_pair_prunes"] += 1
                        if pruned(best_b):
                            return best_b, best_w
                    if (
                        domains
                        and len(domains) == 1
                        and tau is not None
                        and p["loss"] in ("mse", "bic")
                    ):
                        tau_plus = tau * F(1001, 1000) + F(1, 10**15)
                        fb_act = {
                            "template": "fbbt_threshold",
                            "block": [0, min(16, len(y))],
                            "tau": str(tau_plus),
                        }
                        fb_w = proof.bound_proof(fb_act, tree, domains, p, X, y, deadline=end)
                        fb_b = proof.objective(p, tree, proof.number(fb_w["value"]), len(y))
                        if fb_b > best_b:
                            best_b, best_w = fb_b, fb_w
                            if pruned(fb_b):
                                level["semantic_stats"]["fbbt_prunes"] += 1
                return best_b, best_w

            action = _choose(policy, "select_proof_action", ctx, choices, level["policy"])
            if semantic_cuts and not typed:
                # For algebraic partial trees, run 1-shot subspace projection FIRST; for transcendental/complete trees, run semantic cuts FIRST!
                if slots and action != "nonnegative":
                    witness = proof.bound_proof(action, tree, domains, p, X, y, deadline=end)
                    nodes[idx]["proof"] = witness
                    bound = max(
                        inherited, proof.objective(p, tree, proof.number(witness["value"]), len(y))
                    )
                    if not (bound >= upper or (tau is not None and bound > tau)):
                        sem_b, sem_w = _run_semantic_cuts(bound)
                        if sem_w is not None and sem_b > bound:
                            nodes[idx]["semantic_proof"] = sem_w
                            bound = sem_b
                else:
                    sem_b, sem_w = _run_semantic_cuts(inherited)
                    if sem_w is not None and (sem_b >= upper or (tau is not None and sem_b > tau)):
                        witness = sem_w
                        nodes[idx]["proof"] = witness
                        bound = sem_b
                    else:
                        witness = proof.bound_proof(action, tree, domains, p, X, y, deadline=end)
                        nodes[idx]["proof"] = witness
                        bound = max(
                            inherited, proof.objective(p, tree, proof.number(witness["value"]), len(y))
                        )
                        if sem_w is not None and sem_b > bound:
                            nodes[idx]["semantic_proof"] = sem_w
                            bound = sem_b
            else:
                witness = proof.bound_proof(action, tree, domains, p, X, y, deadline=end)
                nodes[idx]["proof"] = witness
                bound = max(
                    inherited, proof.objective(p, tree, proof.number(witness["value"]), len(y))
                )
                if semantic_cuts and not (bound >= upper or (tau is not None and bound > tau)):
                    sem_b, sem_w = _run_semantic_cuts(bound)
                    if sem_w is not None and sem_b > bound:
                        nodes[idx]["semantic_proof"] = sem_w
                        bound = sem_b
            if (
                not slots
                and not semantic_cuts
                and not (bound >= upper or (tau is not None and bound > tau))
                and action != "parameter_box"
                and not (isinstance(action, dict) and action["template"] == "split_sign")
            ):
                extra = proof.bound_proof("parameter_box", tree, domains, p, X, y)
                nodes[idx]["parameter_proof"] = extra
                bound = max(bound, proof.objective(p, tree, proof.number(extra["value"]), len(y)))
            nodes[idx]["objective_lower"] = str(bound)
            if literals:
                gains[literals[-1]] = spolicy.finite(bound - inherited) if bound != lb.INF else 1e12
            whole_domain = bool(slots) or domains == proof.initial_domains(tree, p)
            if master is not None and whole_domain and action != "nonnegative" and not hull_only:
                if typed or action == "pairs":
                    mean = proof.number(witness["value"])
                    key = (literals, mean)
                    if 0 < mean < lb.INF and key not in seen_cuts:
                        master.add_loss_cut(
                            dict.fromkeys(literals, 1), range(len(blocks)), mean * len(y)
                        )
                        seen_cuts.add(key)
                        level["cuts_added"] += 1
                        if (
                            master_value is not None
                            and preferred.issuperset(literals)
                            and master.model.isFeasLT(master_value, lb.lower_float(mean * len(y)))
                        ):
                            level["effective_cuts"] += 1
                        master_dirty = True
                for part in witness["parts"] if not typed and action != "pairs" else ():
                    mean = proof.number(part["mean"])
                    if mean != lb.INF:
                        atom_ids = [i for i, b in enumerate(blocks) if set(b) <= set(part["rows"])]
                        master.add_loss_cut(
                            dict.fromkeys(literals, 1), atom_ids, mean * len(part["rows"])
                        )
                        master_dirty = True
            decisions += 1
            if bound >= upper or (tau is not None and bound > tau):
                terminal.append(bound)
                continue
            if slots:
                paths = sorted(slots)
                if typed:
                    ctx = dict(
                        ctx, kind="slot", features=[spolicy.slot_features(slots[s]) for s in paths]
                    )
                path = _choose(policy, "select_branch", ctx, paths, level["policy"])
                children = []
                alts = list(dag.alternatives(slots[path]))
                if typed and alts:
                    if hint:
                        alts.sort(key=lambda pair: dag.edges[pair[0]].op != hint["operator"])
                    eids = [eid for eid, _ in alts]
                    edge_ctx = dict(
                        ctx,
                        kind="production",
                        features=[
                            dict(
                                spolicy.slot_features(slots[path]),
                                op=dag.edges[e].op,
                                dual_gain=gains.get(e, 0),
                            )
                            for e in eids
                        ],
                    )
                    if hasattr(policy, "observe_edges"):
                        policy.observe_edges(edge_ctx, alts, tree, path, bound, p, X, y)
                    preferred_eid = _choose(
                        policy, "select_branch", edge_ctx, eids, level["policy"]
                    )
                    alts.sort(key=lambda pair: pair[0] != preferred_eid)
                for eid, alt in alts:
                    child = len(nodes)
                    children.append([eid, child])
                    nodes.append({"proof": zero()})
                    pending[child] = (tg.replace(tree, path, alt), None, bound, (*literals, eid))
                nodes[idx]["split"] = {"kind": "grammar", "path": list(path), "children": children}
                continue

            mid = tuple((a + b) / 2 for a, b in domains)
            try_primal(tree, mid)
            run_lsq = (not semantic_cuts) or whole_domain or upper == lb.INF
            if run_lsq and domains and all(a < b for a, b in domains):
                # Local fit proposes a point only. The interval branch still covers
                # every real parameter value, including both endpoints.
                try:
                    loss_name = p["loss"]
                    s_arr = (
                        np.maximum(np.abs(y), float(F(p["tau_s"])))
                        if loss_name.startswith("relative") and p["scale_s"] is None
                        else (
                            np.asarray([float(F(x)) for x in p["scale_s"]])
                            if p["scale_s"] is not None
                            else 1.0
                        )
                    )

                    def residual(v):
                        pred = _predict(tree, X, v)
                        if loss_name == "log":
                            if np.any(pred <= 0):
                                return np.full_like(y, 1e6)
                            return (np.log(pred) - np.log(y)) / s_arr
                        return (pred - y) / s_arr

                    if hint:
                        lsq_loss = {"soft_l1": "soft_l1", "huber": "huber", "mse": "linear"}[hint["fit"]]
                        f_sc = float(F(p["kappa"])) if lsq_loss != "linear" else 1.0
                    elif loss_name == "huber":
                        lsq_loss, f_sc = "huber", float(F(p["kappa"]))
                    elif loss_name in ("l1", "relative_l1", "quantile"):
                        lsq_loss, f_sc = "soft_l1", 1e-3
                    else:
                        lsq_loss, f_sc = "linear", 1.0

                    fit = least_squares(
                        residual,
                        list(map(float, mid)),
                        max_nfev=24,
                        bounds=tuple(np.array(v, float) for v in zip(*domains)),
                        loss=lsq_loss,
                        f_scale=f_sc,
                    )
                    try_primal(tree, tuple(map(lb.rational, fit.x)))
                except (ArithmeticError, ValueError, TypeError):
                    pass
            if not domains or bound >= upper or upper - bound <= lb.rational(gap):
                terminal.append(bound)
                continue
            movable = sorted(
                (j for j, (a, b) in enumerate(domains) if a < b),
                key=lambda j: domains[j][0] - domains[j][1],
            )
            if not movable:
                terminal.append(bound)
                continue
            sign = isinstance(action, dict) and action["template"] == "split_sign"
            if typed:
                if sign:
                    movable = [action["index"]]
                ctx = dict(
                    ctx,
                    kind="parameter",
                    features=[dict(span=float(domains[j][1] - domains[j][0])) for j in movable],
                )
            j = _choose(policy, "select_branch", ctx, movable, level["policy"], decisions % 8 == 0)
            if semantic_cuts and not sign and domains[j][0] < 0 < domains[j][1]:
                sign = True
            children = []
            for box in proof.bisect(domains, j, sign):
                child = len(nodes)
                children.append(child)
                nodes.append({"proof": zero()})
                pending[child] = (tree, box, bound, literals)
            nodes[idx]["split"] = {"kind": "parameter", "index": j, "children": children}
            if sign:
                nodes[idx]["split"]["sign"] = True
        level["lower"] = str(min(terminal + [v[2] for v in pending.values()], default=lb.INF))
        if master is not None:
            if typed:
                level["scip_branches"] = rule.branches
            master.model.freeProb()
        level["elapsed"] = time.monotonic() - started
        level["decisions"] = decisions
        return level
