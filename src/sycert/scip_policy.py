"""Anonymous action menus for the exact solver and the optional SCIP master.

Models select a menu index. They never supply cuts, bounds or expressions.
Only the collector imports the benchmark, and only for the frozen Dev split.
"""

import hashlib
import json
import math
import time
from collections import defaultdict
from fractions import Fraction

import numpy as np

if __package__:
    from . import proof_replay as proof, loss_bounds as lb, typed_grammar as tg
else:
    import proof_replay as proof
    import loss_bounds as lb
    import typed_grammar as tg

try:
    from pyscipopt import Branchrule, SCIP_RESULT
except ImportError:
    Branchrule, SCIP_RESULT = object, None

TEMPLATES = ("project_span", "pair_difference", "refine_block", "split_sign", "primal_reflect")
FIELDS = (
    "reach",
    "depth_left",
    "span",
    "fractionality",
    "pseudocost",
    "dual_gain",
    "dimension",
    "violation",
    "weight",
    "lower",
    "holes",
)
METHODS = ("select_node", "select_branch", "select_proof_action", "reflect")


def packed(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def finite(x):
    try:
        return float(np.clip(float(x), -1e12, 1e12))
    except (OverflowError, ValueError):
        return 1e12


def strict_load(s):
    def unique(items):
        out = dict(items)
        if len(out) != len(items):
            raise ValueError("Duplicate JSON keys")
        return out

    return json.loads(
        s,
        object_pairs_hook=unique,
        parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Nonfinite JSON")),
    )


class ProofActionValidator:
    def __init__(self):
        self.invalid_action_count = self.rejected_count = self.checked_count = 0

    def select(self, method, choices, proposed):
        self.checked_count += 1
        try:
            if method not in METHODS or not choices:
                raise ValueError("Unknown decision")
            if method == "select_node" and (type(proposed) is not int or proposed < 0):
                raise ValueError("Invalid frontier ID")
            if method in ("reflect", "select_proof_action"):
                if not isinstance(proposed, dict):
                    raise ValueError("Expected proof template")
                op = proposed.get("template")
                keys = set(proposed) - {"template"}
                if op == "primal_reflect" and method == "reflect":
                    valid = (
                        keys == {"operator", "fit"}
                        and proposed["operator"] in tg.BINARY + tg.UNARY
                        and proposed["fit"] in ("mse", "soft_l1", "huber")
                    )
                elif method != "select_proof_action":
                    valid = False
                elif op in ("project_span", "refine_block") and "block" in keys:
                    a, b = proposed["block"]
                    valid = (
                        type(a) is int
                        and type(b) is int
                        and 0 <= a < b
                        and (
                            keys == {"block"}
                            or (
                                keys == {"block", "chunk"}
                                and op == "refine_block"
                                and type(proposed["chunk"]) is int
                                and proposed["chunk"] > 0
                            )
                        )
                    )
                elif op == "pair_difference" and keys == {"pair"}:
                    a, b = proposed["pair"]
                    valid = type(a) is int and type(b) is int and 0 <= a < b
                elif op == "split_sign" and keys == {"index"}:
                    valid = type(proposed["index"]) is int and proposed["index"] >= 0
                else:
                    valid = op == "refine_block" and keys == {"defer"} and proposed["defer"] is True
                if not valid:
                    raise ValueError("Invalid proof arguments")
            key = packed(proposed)
            for choice in choices:
                if packed(choice) == key:
                    return choice
        except (KeyError, TypeError, ValueError, OverflowError):
            pass
        self.rejected_count += 1
        self.invalid_action_count += 1
        return None

    def ranking(self, order, n):
        if (
            type(order) is list
            and all(type(i) is int for i in order)
            and sorted(order) == list(range(n))
        ):
            return order
        self.select("invalid_ranking", (), None)
        return None


def slot_features(h):
    state = h.state
    return dict(
        reach=len(h.dag.reachable_units(state)),
        depth_left=state.depth if state else h.dag.max_depth,
        span=state.size if state else h.dag.max_nodes,
    )


def tree_features(tree, domains, inherited):
    slots = [slot_features(h) for _, h in tg.holes(tree)]
    best = min(slots, key=lambda s: s["reach"]) if slots else {"reach": 0, "depth_left": 0}
    width = max((finite(b - a) for a, b in domains or ()), default=best.get("span", 0))
    return dict(best, span=width, lower=finite(inherited), holes=len(slots))


def proof_menu(tree, domains, p, X, y, big=False):
    n = len(y)
    width = min(n, 32)
    starts = sorted({0, (n - width) // 2, n - width})
    block = lambda t, a, b: {"template": t, "block": [a, b]}
    choices = [{"template": "refine_block", "defer": True}] if big else []
    if not big and n <= 256:
        choices.append(block("project_span", 0, n))
    elif not big:
        choices.append(dict(template="refine_block", block=[0, n], chunk=32))
    if not big:
        choices += [block(t, s, s + width) for t in TEMPLATES[:3:2] for s in starts]
    if p["loss"] in ("mse", "l1", "huber") and p["scale_s"] is None and n >= 2:
        pairs = {(0, 1), tuple(sorted([int(np.argmin(y)), int(np.argmax(y))]))}
        choices += [
            {"template": "pair_difference", "pair": list(pair)}
            for pair in sorted(pairs)
            if pair[0] < pair[1]
        ]
    choices += [
        {"template": "split_sign", "index": j}
        for j, (a, b) in enumerate(domains or ())
        if a < 0 < b
    ]
    choices = list({packed(c): c for c in choices}.values())
    features = []
    for c in choices:
        f = {}
        if "block" in c:
            a, b = c["block"]
            # Low-cost feature on a publicly fixed sketch of the candidate block.
            sample = np.linspace(a, b - 1, min(4, b - a), dtype=int)
            env = lb.compute_envelope(tree, X[sample])
            f.update(
                dimension=(
                    max((len(s.columns) for s in env.spaces), default=0)
                    if isinstance(env, lb.UnionOfLinearSubspaces)
                    else len(sample)
                ),
                span=finite(np.ptp(y[a:b])),
                weight=(b - a) / n,
            )
        elif "pair" in c:
            i, j = c["pair"]
            diff = lb.prediction_difference(tree, X[[i, j]])
            delta = float(y[i] - y[j])
            f.update(
                violation=(
                    1e12 if diff is None else finite(max(0, diff[0] - delta, delta - diff[1]))
                ),
                weight=2 / n,
            )
        features.append(f)
    return choices, features


def vector(method, ctx, choice, f):
    template = choice.get("template") if isinstance(choice, dict) else None
    op = f.get("op", "")
    if op.startswith("x"):
        op = "variable"
    return (
        [float(method == m) for m in METHODS]
        + [float(template == t) for t in TEMPLATES]
        + [float(op == o) for o in (*tg.BINARY, *tg.UNARY, "variable", "cst", "root")]
        + [finite(f.get(k, 0)) for k in FIELDS]
        + [
            ctx.get("depth", 0),
            ctx.get("frontier_size", 0),
            ctx.get("lower", 0),
            ctx.get("upper", 0),
        ]
    )


class DefaultPolicy:
    typed_actions = True

    def __init__(self, seed=42):
        self.seed = seed
        self.begin_solve()

    def begin_solve(self):
        self.validator = ProofActionValidator()
        self.log = []
        self.rng = np.random.default_rng(self.seed)
        if hasattr(self, "cache"):
            self.cache.clear()
            self.inferences.clear()

    def propose(self, method, ctx, choices):
        return choices[0]

    def decide(self, method, ctx, choices, force=False):
        proposed = choices[0] if force else self.propose(method, ctx, choices)
        valid = self.validator.select(method, choices, proposed)
        selected = choices[0] if valid is None else valid
        event = dict(
            method=method,
            context=ctx.copy(),
            choices=list(choices),
            proposed=proposed,
            choice=selected,
            rejected=valid is None,
            forced=force,
        )
        if method == "select_branch":
            first = choices.index(selected)
            event["ranking"] = self.validator.ranking(
                [first] + [i for i in range(len(choices)) if i != first], len(choices)
            )
        self.log.append(event)
        return selected

    def select_node(self, ctx, choices):
        return self.decide("select_node", ctx, choices)

    def select_proof_action(self, ctx, choices):
        return self.decide("select_proof_action", ctx, choices)

    def select_branch(self, ctx, choices):
        return self.decide("select_branch", ctx, choices)


class HeuristicTypePolicy(DefaultPolicy):
    def propose(self, method, ctx, choices):
        def priority(i):
            f = ctx["features"][i]
            return (
                -f.get("violation", 0),
                f.get("reach", 0),
                f.get("dimension", 0),
                -f.get("dual_gain", 0),
                -f.get("pseudocost", 0),
                -f.get("weight", 0),
                i,
            )

        return choices[min(range(len(choices)), key=priority)]


class ShuffledPlaceboPolicy(HeuristicTypePolicy):
    def propose(self, method, ctx, choices):
        order = self.rng.permutation(len(choices))
        return super().propose(
            method, dict(ctx, features=[ctx["features"][i] for i in order]), choices
        )


class GBDTProofPolicy(DefaultPolicy):
    def __init__(self, model=None, seed=42):
        super().__init__(seed)
        self.model = model

    def fit(self, records):
        if __package__:
            from .blind_benchmark import family_ids
        else:
            from blind_benchmark import family_ids
        if {r["family"] for r in records} != set(family_ids("dev")):
            raise ValueError("Training requires the 12 committed Dev families only")
        try:
            from lightgbm import LGBMRegressor

            self.model = LGBMRegressor(
                n_estimators=50,
                min_child_samples=4,
                n_jobs=1,
                deterministic=True,
                force_col_wise=True,
                random_state=42,
                verbosity=-1,
            )
        except ImportError:
            from sklearn.ensemble import HistGradientBoostingRegressor

            self.model = HistGradientBoostingRegressor(
                max_iter=50, min_samples_leaf=4, random_state=42
            )
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            self.model.fit(
                [r["features"] for r in records], [r["gain_per_second"] for r in records]
            )
        return self

    def propose(self, method, ctx, choices):
        if self.model is None:
            raise ValueError("Missing Dev model")
        from threadpoolctl import threadpool_limits

        rows = [vector(method, ctx, c, f) for c, f in zip(choices, ctx["features"])]
        with threadpool_limits(1):
            return choices[int(np.argmax(self.model.predict(rows)))]


class MockBackend:
    def complete(self, payload):
        # Exercise non-default choices and JSON decoding without a model file.
        i = int(hashlib.sha256(payload.encode()).hexdigest()[:8], 16) % len(
            json.loads(payload)["menu"]
        )
        return packed({"index": i}), {"prompt_tokens": 0, "completion_tokens": 0}


class LlamaBackend:
    def __init__(self, path, gpu_layers=-1):
        from llama_cpp import Llama

        self.model = Llama(
            model_path=str(path),
            n_gpu_layers=gpu_layers,
            seed=42,
            n_ctx=4096,
            n_threads=4,
            verbose=False,
        )

    def complete(self, payload):
        reply = self.model.create_chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": "Choose one legal 0-based menu index (0 <= index < len(menu)) to close the certified risk gap per second. Prefer tight reachability, positive pair violations, low subspace dimension, and high dual gain. For primal_reflect use residual correlations and tails to choose an operator and robust fit. Return ONLY a JSON object {\"index\": k} where k is an integer.",
                },
                {"role": "user", "content": payload},
            ],
            temperature=0,
            max_tokens=16,
            response_format={"type": "json_object"},
        )
        return reply["choices"][0]["message"]["content"], reply["usage"]


class LLMBranchOnlyPolicy(DefaultPolicy):
    max_calls_per_level = 4

    def __init__(self, backend, seed=42):
        self.backend, self.cache, self.inferences = backend, {}, []
        self.level_calls = defaultdict(int)
        super().__init__(seed)

    def begin_solve(self):
        super().begin_solve()
        if hasattr(self, "level_calls"):
            self.level_calls.clear()

    def propose(self, method, ctx, choices):
        if method == "select_proof_action":
            return choices[0]
        return self.infer(method, ctx, choices)

    def infer(self, method, ctx, choices):
        if len(choices) <= 1:
            return choices[0]
        depth_key = ctx.get("depth", -1)
        if method != "reflect" and self.level_calls[depth_key] >= self.max_calls_per_level:
            return choices[0]
        self.level_calls[depth_key] += 1
        # Fixed-size, deterministic views keep the context within model capacity.
        # All options outside the view remain in the exact search frontier.
        indices = (
            list(range(len(choices)))
            if len(choices) <= 24
            else np.linspace(0, len(choices) - 1, 24, dtype=int).tolist()
        )
        menu = []
        for rank, i in enumerate(indices):
            f = ctx["features"][i]
            menu.append(
                dict(
                    index=rank,
                    action=choices[i],
                    features={k: round(v, 6) if isinstance(v, float) else v for k, v in f.items()},
                )
            )
        payload = packed(
            dict(
                method=method,
                menu_size=len(menu),
                menu=menu,
                depth=ctx.get("depth"),
                kind=ctx.get("kind"),
                reflection=ctx.get("reflection"),
                lower=ctx.get("lower"),
                upper=ctx.get("upper"),
            )
        )
        started = time.perf_counter()
        hit = payload in self.cache
        usage = {"prompt_tokens": 0, "completion_tokens": 0}
        error = None
        if hit:
            raw = self.cache[payload]
        else:
            try:
                raw, usage = self.backend.complete(payload)
                self.cache[payload] = raw
            except (RuntimeError, ValueError, OSError) as exc:
                error = f"{type(exc).__name__}: {exc}"
                raw = ""
        self.inferences.append(
            dict(
                seconds=time.perf_counter() - started,
                cache_hit=hit,
                raw=raw,
                error=error,
                prompt_sha256=hashlib.sha256(payload.encode()).hexdigest(),
                **usage,
            )
        )
        try:
            ans = strict_load(raw)
            i = ans["index"]
            if set(ans) == {"index"} and type(i) is int and 0 <= i < len(indices):
                return choices[indices[i]]
        except (KeyError, ValueError, TypeError):
            pass
        return None


class LLMJointProofController(LLMBranchOnlyPolicy):
    max_calls_per_level = 6

    def propose(self, method, ctx, choices):
        return self.infer(method, ctx, choices)

    def reflect(self, ctx, operators):
        choices = [
            dict(template="primal_reflect", operator=op, fit=fit)
            for op in operators
            for fit in ("mse", "huber", "soft_l1")
        ]
        return self.decide("reflect", dict(ctx, features=[{} for _ in choices]), choices)


def residual_statistics(tree, X, y):
    """Least-squares residual of the best member of the depth-root outer union.

    Box projections are componentwise. Statistics are floating search hints.
    """
    env = lb.compute_envelope(tree, X)
    if isinstance(env, lb.IntervalBox):
        pred = np.clip(y, np.asarray(env.lower, float), np.asarray(env.upper, float))
    elif env.spaces:
        pred, best = None, math.inf
        for s in env.spaces:
            A = np.asarray(s.Q, float)
            v = A @ np.linalg.lstsq(A, y, rcond=None)[0] if A.shape[1] else np.zeros_like(y)
            score = float(np.linalg.norm(v - y))
            if score < best:
                pred, best = v, score
    else:
        return {"empty": True}
    r = y - pred
    z = (r - r.mean()) / (r.std() or 1)
    bases = {f"sin(x{i})": np.sin(x) for i, x in enumerate(X.T)}
    bases.update({f"sq(x{i})": x * x for i, x in enumerate(X.T)})
    for i in range(X.shape[1]):
        for j in range(i):
            with np.errstate(all="ignore"):
                v = np.log(X[:, i] / X[:, j])
            if np.isfinite(v).all():
                bases[f"log(x{i}/x{j})"] = v
    return dict(
        skew=finite(np.mean(z**3)),
        excess_kurtosis=finite(np.mean(z**4) - 3),
        correlations={
            k: finite(np.mean(z * (v - v.mean())) / (v.std() or 1)) for k, v in bases.items()
        },
    )


class SCIPTypedBranchrule(Branchrule):
    def __init__(self, dag, policy):
        self.dag, self.policy = dag, policy
        self.history, self.parents = defaultdict(float), {}
        self.branches = 0

    def branchexeclp(self, allowaddcons):
        m = self.model
        vs, vals, fracs, _, count, _ = m.getLPBranchCands()
        current = m.getCurrentNode()
        parent = current.getParent()
        if parent and parent.getNumber() in self.parents:
            eid, before = self.parents[parent.getNumber()]
            self.history[eid] = max(0.0, m.getLPObjVal() - before)
        edges, features, lookup = [], [], {}
        for i in range(count):
            name = vs[i].name.removeprefix("t_")
            if not name.startswith("z_") or not name[2:].isdigit():
                continue
            eid = int(name[2:])
            if not 0 <= eid < len(self.dag.edges):
                continue
            edge = self.dag.edges[eid]
            units = set().union(*(self.dag.reachable_units(s) for s in edge.children))
            features.append(
                dict(
                    op=edge.op,
                    reach=max(1, len(units)),
                    depth_left=edge.parent.depth if edge.parent else self.dag.max_depth,
                    span=vs[i].getUbLocal() - vs[i].getLbLocal(),
                    lp_value=float(vals[i]),
                    local_lower=float(vs[i].getLbLocal()),
                    local_upper=float(vs[i].getUbLocal()),
                    fractionality=finite(fracs[i]),
                    pseudocost=finite(m.getVarPseudocostScore(vs[i], vals[i])),
                    dual_gain=self.history[eid],
                )
            )
            edges.append(eid)
            lookup[eid] = i
        if not edges:
            return {"result": SCIP_RESULT.DIDNOTRUN}
        ctx = dict(
            kind="scip", depth=current.getDepth(), node=current.getNumber(), features=features
        )
        try:
            choice = self.policy.select_branch(ctx, edges)
        except (TypeError, IndexError, ValueError, RuntimeError):
            return {"result": SCIP_RESULT.DIDNOTRUN}
        if (
            type(choice) is not int
            or choice not in lookup
            or (getattr(self.policy, "log", None) and self.policy.log[-1]["rejected"])
        ):
            return {"result": SCIP_RESULT.DIDNOTRUN}
        i = lookup[choice]
        self.parents[current.getNumber()] = (choice, m.getLPObjVal())
        m.branchVarVal(vs[i], vals[i])
        self.branches += 1
        return {"result": SCIP_RESULT.BRANCHED}


def install_branchrule(master, policy):
    rule = SCIPTypedBranchrule(master.dag, policy)
    master.model.includeBranchrule(
        rule, "typed_policy", "Anonymous production-edge priority", 10000000, -1, 1.0
    )
    return rule


class _Collector(DefaultPolicy):
    """Fork a real frontier in memory. Trials never mutate the live search."""

    def __init__(self, fid):
        super().__init__()
        self.fid, self.records = fid, []

    def measure(self, ctx, method, choice, features, tree, domains, inherited, action, p, X, y):
        t = time.perf_counter()
        witness = proof.bound_proof(action, tree, domains, p, X, y)
        seconds = max(time.perf_counter() - t, 1e-9)
        after = proof.number(witness["value"])
        cap = ctx["upper"]
        gain = max(0.0, min(finite(after), cap) - min(finite(inherited), cap))
        self.records.append(
            dict(
                family=self.fid,
                depth=ctx["depth"],
                step=ctx["step"],
                kind=ctx["kind"],
                action=choice,
                before=str(inherited),
                after=str(after),
                snapshot=ctx,
                method=method,
                data_sha256=p["data_sha256"],
                trial=action,
                seconds=seconds,
                gain_per_second=gain / seconds,
                features=vector(method, ctx, choice, features),
            )
        )

    def observe_proofs(self, ctx, choices, tree, domains, inherited, p, X, y):
        ctx = dict(ctx, menu=list(choices))
        for c, f in zip(choices, ctx["features"]):
            self.measure(ctx, "select_proof_action", c, f, tree, domains, inherited, c, p, X, y)

    def observe_nodes(self, ctx, ids, pending, p, X, y):
        ctx = dict(ctx, menu=list(ids))
        action = {"template": "project_span", "block": [0, min(16, len(y))]}
        for i, f in zip(ids[:8], ctx["features"]):
            tree, domains, bound, _ = pending[i]
            self.measure(ctx, "select_node", i, f, tree, domains, bound, action, p, X, y)

    def observe_edges(self, ctx, alts, tree, path, bound, p, X, y):
        ctx = dict(ctx, menu=[eid for eid, _ in alts])
        action = {"template": "project_span", "block": [0, min(16, len(y))]}
        for (eid, alt), f in zip(alts[:8], ctx["features"]):
            self.measure(
                ctx,
                "select_branch",
                eid,
                f,
                tg.replace(tree, path, alt),
                None,
                bound,
                action,
                p,
                X,
                y,
            )


def collect_dev_counterfactuals(families=None, *, steps=5, n=100, seed=42, seconds=20, bank=None):
    if __package__:
        from . import blind_benchmark as bench
        from .certified_search import CertifiedSymbolicSolver
    else:
        import blind_benchmark as bench
        from certified_search import CertifiedSymbolicSolver
    dev = bench.family_ids("dev")
    families = dev if families is None else tuple(families)
    if set(families) - set(dev):
        raise ValueError("Blind family rejected before accessing observations")
    records = []
    for fid in families:
        data = (
            bench.load_frozen(bank, fid, n, "clean", seed)
            if bank
            else bench.dataset(fid, n, "clean", seed)
        )
        policy = _Collector(fid)
        result = CertifiedSymbolicSolver().solve(
            data.X,
            data.y,
            bench.OPS,
            data.units,
            data.target,
            3,
            1,
            time_limit=seconds,
            policy_hook=policy,
            decision_limit=steps,
            primal_sweep=0,
            use_scip_master=False,
        )
        if not proof.verify_certificate(result["certificate"], data.X, data.y)["valid"]:
            raise ArithmeticError("Invalid Dev frontier")
        records.extend(policy.records)
    return records


def policy_replay(log, certificate, X, y):
    """Replay recorded decisions against the certified branching tree, without model inference."""
    cert_check = proof.verify_certificate(certificate, X, y)
    if not cert_check["valid"]:
        return cert_check
    validator = ProofActionValidator()

    def require(condition, why):
        if not condition:
            raise ValueError(why)

    try:
        require(
            hashlib.sha256(packed(log).encode()).hexdigest() == certificate["action_log_sha256"],
            "Complete action transcript digest mismatch",
        )
        for event in log:
            method, choices, ctx = event["method"], event["choices"], event["context"]
            require(len(choices) == len(ctx["features"]) and len(choices) > 0, "Malformed menu")
            valid = validator.select(method, choices, event["proposed"])
            require((valid is None) == event["rejected"], "Rejection mismatch")
            require(
                packed(event["choice"]) == packed(choices[0] if valid is None else valid),
                "Selection mismatch",
            )
            if method == "select_branch":
                ranking = validator.ranking(event["ranking"], len(choices))
                require(
                    ranking is not None and packed(choices[ranking[0]]) == packed(event["choice"]),
                    "Invalid ranking",
                )
                if ctx["kind"] == "scip" and valid is not None:
                    candidate = ctx["features"][ranking[0]]
                    value = candidate["lp_value"]
                    require(
                        candidate["local_lower"] < value < candidate["local_upper"]
                        and math.floor(value) != value,
                        "Invalid fractional SCIP split",
                    )
            if event["forced"]:
                require(packed(event["choice"]) == packed(choices[0]), "Invalid forced action")
        python_log = [e for e in log if e["context"]["kind"] != "scip"]
        require(
            packed(python_log) == packed([e for l in certificate["levels"] for e in l["policy"]]),
            "Incomplete action log",
        )
        for level in certificate["levels"]:
            frontier, visited = {0}, set()
            current, chosen_proof = None, False
            for event in level["policy"]:
                c, ctx = event["choice"], event["context"]
                kind = ctx["kind"]
                if kind == "excluded_depth":
                    require(
                        c == level["reflection"]
                        and level["depth"] > 0
                        and proof.number(certificate["levels"][level["depth"] - 1]["lower"])
                        > Fraction(certificate["problem"]["threshold"]),
                        "Uncertified reflection",
                    )
                elif kind == "frontier":
                    require(current is None or chosen_proof, "Missing proof action")
                    require(set(event["choices"]) == frontier and c in frontier, "Wrong frontier")
                    frontier.remove(c)
                    current, chosen_proof = c, False
                    visited.add(c)
                    node = level["nodes"][c]
                    split = node.get("split", {})
                    children = split.get("children", [])
                    frontier.update((v[1] if split["kind"] == "grammar" else v) for v in children)
                else:
                    require(current == ctx["node"], "Wrong selected node")
                    if kind == "proof":
                        require(
                            not chosen_proof and packed(c) == packed(node["proof"]["action"]),
                            "Wrong proof",
                        )
                        chosen_proof = True
                    elif kind == "slot":
                        require(packed(c) == packed(split["path"]), "Wrong slot")
                    elif kind == "parameter":
                        require(c == split["index"], "Wrong parameter")
                    elif kind == "production":
                        require(
                            c == children[0][0]
                            and set(event["choices"]) == {e for e, _ in children},
                            "Wrong production order",
                        )
                    else:
                        raise ValueError("Unknown action kind")
            require(
                len(visited) == level.get("decisions", 0) and (current is None or chosen_proof),
                "Incomplete trajectory",
            )
        return dict(cert_check, actions=len(log), rejected=validator.rejected_count)
    except (KeyError, IndexError, ValueError, TypeError) as exc:
        return dict(valid=False, error=str(exc))
