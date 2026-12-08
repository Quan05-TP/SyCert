"""Independent checker for typed full-sample branch certificates (no SCIP or search).

Exact values are JSON strings. 'inf' represents infeasibility or the absence
of an incumbent. Rebuild grammar transitions, parameter partitions, every
sample block, dual feasibility, and upper risks from the supplied binary64 data.
"""

import hashlib
import time
from fractions import Fraction as F

import numpy as np

if __package__:
    from . import loss_bounds as lb, semantic_cuts as sc, typed_grammar as tg
else:
    import loss_bounds as lb
    import semantic_cuts as sc
    import typed_grammar as tg


SEMANTICS = {
    "depth": "edges from root to deepest active leaf",
    "size": "active ordered AST nodes",
    "require_variable": True,
    "constant_units": "dimensionless",
    "parameters": "independent real per constant leaf, shared across all rows",
    "domain": "finite real on every row, nonzero denominator, log argument > 0, sqrt argument >= 0",
    "risk": "arithmetic mean over all supplied rows",
    "arithmetic": "exact binary64 input rationals; 110-bit outward interval transcendental functions",
}

BIC_RISK = (
    "n*log(v/variance_floor) + RSS/v + k*log(n); v=max(RSS/n,variance_floor); k=free scalar leaves"
)


def number(x):
    return lb.INF if x == "inf" else F(x)


def ast_tuple(tree):
    if not isinstance(tree, (tuple, list)) or not tree or not isinstance(tree[0], str):
        raise ValueError("Malformed AST")
    return (tree[0], *(ast_tuple(c) for c in tree[1:]))


def parameters(tree):
    return int(tree[0] == "cst") + sum(parameters(c) for c in tree[1:])


def sample_data(X, y):
    X, y = (np.ascontiguousarray(v, dtype="<f8") for v in (X, y))
    if X.ndim != 2 or y.shape != (len(X),) or not len(X) or not X.shape[1]:
        raise ValueError("Expected X[N,d] and y[N]")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Every training observation must be finite")
    digest = hashlib.sha256(str(X.shape).encode() + X.tobytes() + y.tobytes()).hexdigest()
    return X, y, digest


def grammar(p, d, deadline=None):
    return tg.reachable_typed_states(
        p["units"],
        p["target"],
        p["operators"],
        p["max_nodes"],
        d,
        deadline=deadline,
        canonical=bool(p.get("canonical", False)),
    )


def spec_for(p, y, rows=None):
    scales = p["scale_s"]
    if rows is not None and scales is not None:
        scales = [scales[i] for i in rows]
    return lb.loss_spec(
        y, "mse" if p["loss"] == "bic" else p["loss"], scales, p["kappa"], p["tau_s"], p["quantile"]
    )


def objective(p, tree, mean, n, upper=False):
    """Shifted profiled Gaussian BIC, k = free scalar leaves (nominal dimension).

    Omit the common n log(variance_floor) so zero remains a universal floor.
    On a partial tree each already fixed scalar leaf is unavoidable.
    """
    if p["loss"] != "bic" or mean == lb.INF:
        return mean
    floor = F(p["variance_floor"])
    if floor <= 0 or p["scale_s"] is not None:
        raise ValueError("BIC requires positive variance floor and unscaled RSS")

    def count(t):
        return 0 if isinstance(t, tg.Hole) else int(t[0] == "cst") + sum(count(c) for c in t[1:])

    v = max(mean, floor)
    j = int(upper)
    return (
        n * (lb.interval_op("log", (v / floor, v / floor))[j] + mean / v)
        + count(tree) * lb.interval_op("log", (n, n))[j]
    )


def atom_blocks(n):
    mid = (n + 1) // 2
    return [list(range(mid))] + ([list(range(mid, n))] if mid < n else [])


def initial_domains(tree, p):
    return (tuple(map(F, p["constant_domain"])),) * parameters(tree)


def bisect(domains, index, sign=False):
    lo, hi = domains[index]
    if lo >= hi:
        raise ValueError("Cannot bisect a point")
    if sign and not lo < 0 < hi:
        raise ValueError("Invalid sign split")
    mid = F(0) if sign else (lo + hi) / 2
    return [domains[:index] + (part,) + domains[index + 1 :] for part in ((lo, mid), (mid, hi))]


def upper_risk(tree, values, X, spec, *, round_long_sums=False):
    if len(values) != parameters(tree):
        raise ValueError("Incorrect parameter count")
    risk = lb.box_risk(
        lb.parameter_box(tree, X, [(v, v) for v in values], strict=True),
        spec,
        upper=True,
        round_long_sums=round_long_sums,
    )
    return (
        lb.dyadic_bound(risk, True)
        if round_long_sums and isinstance(risk, F) and risk.denominator.bit_length() > 2048
        else risk
    )


def bound_proof(action, tree, domains, p, X, y, record=None, deadline=None):
    """Proof primitive shared by producer and verifier; never trusts an optimizer value."""
    parts, total = [], F(0)
    selection = action if isinstance(action, dict) else None
    if selection is not None:
        template = selection.get("template")
        if template == "pair_difference" and set(selection) == {"template", "pair"}:
            pair = selection["pair"]
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or any(type(i) is not int for i in pair)
                or not 0 <= pair[0] < pair[1] < len(y)
            ):
                raise ValueError("Invalid selected pair")
            action = "pairs"
        elif template in ("refine_block", "project_span") and (
            set(selection) == {"template", "block"}
            or (
                template == "refine_block"
                and set(selection) == {"template", "block", "chunk"}
                and type(selection["chunk"]) is int
                and selection["chunk"] > 0
            )
        ):
            block = selection["block"]
            if (
                not isinstance(block, list)
                or len(block) != 2
                or any(type(i) is not int for i in block)
                or not 0 <= block[0] < block[1] <= len(y)
            ):
                raise ValueError("Invalid selected block")
            action = "blocks" if template == "refine_block" else "span"
        elif template == "split_sign" and set(selection) == {"template", "index"}:
            j = selection["index"]
            if (
                domains is None
                or type(j) is not int
                or not 0 <= j < len(domains)
                or not domains[j][0] < 0 < domains[j][1]
            ):
                raise ValueError("Sign split unavailable")
            action = "parameter_box"
        elif (
            set(selection) == {"template", "defer"}
            and template == "refine_block"
            and selection["defer"] is True
        ):
            return {"action": selection, "value": "0", "parts": []}
        elif template == "joint_box" and set(selection) == {"template", "block"}:
            block = selection["block"]
            if (
                not isinstance(block, list)
                or len(block) != 2
                or any(type(i) is not int for i in block)
                or not 0 <= block[0] < block[1] <= len(y)
            ):
                raise ValueError("Invalid joint_box block")
            lo, hi = block
            rows = list(range(lo, hi))
            box = sc.joint_tree_box(tree, X[rows], p["constant_domain"], domains=domains)
            if box is None:
                val, desc = lb.INF, {"empty": True}
            else:
                desc = {"intervals": [[str(a), str(b)] for a, b in zip(box.lower, box.upper)]}
                val = lb.box_risk(
                    box, spec_for(p, y[rows], rows), round_long_sums=p.get("round_long_sums", False)
                )
            if (
                p.get("round_long_sums")
                and isinstance(val, F)
                and (len(y) > 256 or val.denominator.bit_length() > 2048)
            ):
                val = lb.dyadic_bound(val)
            total = lb.INF if val == lb.INF else val * len(rows) / len(y)
            return {
                "action": selection,
                "value": str(total),
                "parts": [{"rows": rows, "envelope": desc, "duals": [], "mean": str(val)}],
            }
        elif template == "mvt_pairs" and set(selection) == {"template", "pairs"}:
            loss_kind = "mse" if p["loss"] == "bic" else p["loss"]
            if loss_kind not in ("mse", "l1", "huber") or p["scale_s"] is not None:
                raise ValueError("mvt_pairs requires unscaled mse, l1, or huber loss")
            val, parts = sc.mvt_multi_pair_bound(
                tree, X, y, selection["pairs"], loss_kind, p["constant_domain"],
                domains=domains, huber_kappa=F(p["kappa"]),
            )
            if (
                p.get("round_long_sums")
                and isinstance(val, F)
                and (len(y) > 256 or val.denominator.bit_length() > 2048)
            ):
                val = lb.dyadic_bound(val)
            return {"action": selection, "value": str(val), "parts": parts}
        elif template == "interval_ray" and set(selection) == {"template", "groups"}:
            loss_kind = "mse" if p["loss"] == "bic" else p["loss"]
            if loss_kind not in ("mse", "l1", "huber") or p["scale_s"] is not None:
                raise ValueError("interval_ray requires unscaled mse, l1, or huber loss")
            val, parts = sc.interval_ray_bound(
                tree, X, y, selection["groups"], loss_kind, huber_kappa=F(p["kappa"]),
            )
            if (
                p.get("round_long_sums")
                and isinstance(val, F)
                and (len(y) > 256 or val.denominator.bit_length() > 2048)
            ):
                val = lb.dyadic_bound(val)
            return {"action": selection, "value": str(val), "parts": parts}
        elif template == "rational_quotient" and set(selection) == {"template", "block"}:
            loss_kind = "mse" if p["loss"] == "bic" else p["loss"]
            if loss_kind not in ("mse", "l1", "huber") or p["scale_s"] is not None:
                raise ValueError("rational_quotient requires unscaled mse, l1, or huber loss")
            block = selection["block"]
            if (
                not isinstance(block, list)
                or len(block) != 2
                or any(type(i) is not int for i in block)
                or not 0 <= block[0] < block[1] <= len(y)
            ):
                raise ValueError("Invalid rational_quotient block")
            lo, hi = block
            wit_in = None if record is None else record["parts"][0]["witness"]
            sum_val, wit_out = sc.rational_quotient_bound(
                tree, X[lo:hi], y[lo:hi], loss_kind, p["constant_domain"],
                domains=domains, huber_kappa=F(p["kappa"]), witness=wit_in,
            )
            mean_val = lb.INF if sum_val == lb.INF else sum_val / len(y)
            if (
                p.get("round_long_sums")
                and isinstance(mean_val, F)
                and (len(y) > 256 or mean_val.denominator.bit_length() > 2048)
            ):
                mean_val = lb.dyadic_bound(mean_val)
            return {
                "action": selection,
                "value": str(mean_val),
                "parts": [{"rows": [lo, hi], "witness": wit_out, "sum_loss": str(sum_val)}],
            }
        elif template == "fbbt_threshold" and set(selection) == {"template", "block", "tau"}:
            if p["loss"] not in ("mse", "bic") or p["scale_s"] is not None:
                raise ValueError("fbbt_threshold requires unscaled mse or bic loss")
            if domains is None or list(tg.holes(tree)) or len(domains) != 1:
                raise ValueError("fbbt_threshold requires a completed 1-parameter AST")
            block = selection["block"]
            if (
                not isinstance(block, list)
                or len(block) != 2
                or any(type(i) is not int for i in block)
                or not 0 <= block[0] < block[1] <= len(y)
            ):
                raise ValueError("Invalid fbbt_threshold block")
            tau_val = F(selection["tau"])
            if tau_val < 0:
                raise ValueError("Invalid fbbt_threshold tau")
            lo, hi = block
            tightened = sc.fbbt_check_infeasible(
                tree, X[lo:hi], y[lo:hi], domains, tau_val, total_n=len(y)
            )
            cert_val = tau_val if tightened is None else F(0)
            return {
                "action": selection,
                "value": str(cert_val),
                "parts": [{"rows": [lo, hi], "infeasible": tightened is None}],
            }
        else:
            raise ValueError("Unknown proof selection")
    if action not in ("nonnegative", "span", "blocks", "parameter_box", "pairs"):
        raise ValueError("Unknown proof action")
    if action == "nonnegative":
        return {"action": action, "value": "0", "parts": []}
    if action == "pairs":
        if p["loss"] not in ("mse", "l1", "huber") or p["scale_s"] is not None:
            raise ValueError("Pair template requires equal unscaled observations")
        pairs = [pair] if selection else ([i, i + 1] for i in range(0, len(y) - 1, 2))
        for rows in pairs:
            i, j = rows
            diff = lb.prediction_difference(tree, X[rows])
            value = (
                lb.INF
                if diff is None
                else lb.pair_difference_bound(diff, y[i], y[j], p["loss"], F(p["kappa"]))
            )
            total += value / len(y)
            parts.append(
                {
                    "rows": rows,
                    "difference": None if diff is None else list(map(str, diff)),
                    "sum_loss": str(value),
                }
            )
        return {"action": selection or action, "value": str(total), "parts": parts}
    blocks = atom_blocks(len(y)) if action == "blocks" else [list(range(len(y)))]
    if selection and "block" in selection:
        lo, hi = selection["block"]
        blocks = [list(range(lo, hi))]
        if "chunk" in selection:
            chunk = selection["chunk"]
            blocks = [list(range(i, min(hi, i + chunk))) for i in range(lo, hi, chunk)]
            if record is not None:
                blocks = blocks[: len(record["parts"])]
        elif action == "blocks" and hi - lo > 1:
            mid = (lo + hi + 1) // 2
            blocks = [list(range(lo, mid)), list(range(mid, hi))]
    for j, rows in enumerate(blocks):
        if (
            deadline is not None
            and selection
            and "chunk" in selection
            and time.monotonic() >= deadline
        ):
            break
        if action == "parameter_box":
            if domains is None or list(tg.holes(tree)):
                raise ValueError("Parameter bounds require a completed AST")
            env = lb.parameter_box(tree, X[rows], domains)
        else:
            env = lb.compute_envelope(tree, X[rows])
        if env is None:
            value, descriptor, duals = lb.INF, {"empty": True}, []
        elif isinstance(env, lb.IntervalBox):
            descriptor = {"intervals": [[str(a), str(b)] for a, b in zip(env.lower, env.upper)]}
            value = lb.box_risk(
                env, spec_for(p, y[rows], rows), round_long_sums=p.get("round_long_sums", False)
            )
            duals = []
        else:
            descriptor = {"columns": [[list(map(str, c)) for c in s.columns] for s in env.spaces]}
            scales = None if p["scale_s"] is None else [p["scale_s"][i] for i in rows]
            value, duals = lb.verified_envelope_lower_bound(
                env,
                y[rows],
                "mse" if p["loss"] == "bic" else p["loss"],
                scales,
                p["kappa"],
                True,
                tau_s=p["tau_s"],
                quantile=p["quantile"],
                return_witness=True,
                witnesses=None if record is None else record["parts"][j]["duals"],
            )
        if (
            p.get("round_long_sums")
            and isinstance(value, F)
            and (len(y) > 256 or value.denominator.bit_length() > 2048)
        ):
            value = lb.dyadic_bound(value)
        total += value * len(rows) / len(y)
        parts.append({"rows": rows, "envelope": descriptor, "duals": duals, "mean": str(value)})
    return {"action": selection or action, "value": str(total), "parts": parts}


def leaf_disposition(bound, upper, p):
    if bound == lb.INF:
        return "infeasible"
    if p["threshold"] is not None and bound > F(p["threshold"]):
        return "excluded_by_threshold"
    if upper != lb.INF and upper - bound <= F(p["absolute_gap"]):
        return "within_risk_gap"
    return "open"


def summary(levels, p):
    """Combine nested depth classes. An unvisited larger class retains floor 0."""
    D, tau = p["max_depth"], p["threshold"]
    L = number(levels[-1]["lower"]) if levels and levels[-1]["depth"] == D else F(0)
    U = min((number(row["upper"]) for row in levels), default=lb.INF)
    minimum = None
    if tau is not None:
        tau = F(tau)
        for i, row in enumerate(levels):
            if number(row["upper"]) <= tau and (
                row["depth"] == 0
                or (
                    i > 0
                    and levels[i - 1]["depth"] == row["depth"] - 1
                    and number(levels[i - 1]["lower"]) > tau
                )
            ):
                minimum = row["depth"]
                break
    if L > U:
        raise ValueError("Inconsistent risk bounds")
    return {"risk_lower": str(L), "risk_upper": str(U), "minimum_depth": minimum}


def verify_certificate(cert, X_tr, y_tr):
    report = {"valid": False, "nodes": 0, "leaves": 0, "depths": []}
    try:
        X, y, digest = sample_data(X_tr, y_tr)
        p = cert["problem"]
        if (
            cert["version"] != 1
            or p["semantics"]
            != (dict(SEMANTICS, risk=BIC_RISK) if p["loss"] == "bic" else SEMANTICS)
            or p["data_sha256"] != digest
            or len(p["units"]) != X.shape[1]
        ):
            raise ValueError("Data or schema mismatch")
        spec = spec_for(p, y)
        cmin, cmax = map(F, p["constant_domain"])
        if cmin > cmax or len(p["constant_domain"]) != 2:
            raise ValueError("Invalid constant domain")
        levels = cert["levels"]
        D = p["max_depth"]
        if D < 0 or p["max_nodes"] < 1 or F(p["absolute_gap"]) < 0:
            raise ValueError("Invalid search bounds")
        depths = [l["depth"] for l in levels]
        if p["threshold"] is None:
            if depths != [D]:
                raise ValueError("Missing fixed-depth root")
        elif depths != list(range(len(levels))) or not depths or depths[-1] > D:
            raise ValueError("Invalid nesting of depth classes")
        for level in levels:
            d = level["depth"]
            records = level["nodes"]
            # A never-expanded root with only nonnegativity requires no production
            # materialization. Still validate the declaration via its leaf grammar.
            trivial = (
                len(records) == 1
                and "split" not in records[0]
                and records[0]["proof"] == {"action": "nonnegative", "value": "0", "parts": []}
                and level["incumbent"] is None
            )
            dag = grammar(p, 0 if trivial else d)
            pending = [(0, dag.root, None, F(0))]
            seen, leaves = set(), []
            while pending:
                idx, tree, domains, parent_bound = pending.pop()
                if type(idx) is not int or idx in seen or not 0 <= idx < len(records):
                    raise ValueError("Invalid or duplicated branch node")
                seen.add(idx)
                node = records[idx]
                slots = dict(tg.holes(tree))
                if not slots and domains is None:
                    domains = initial_domains(tree, p)
                proof = node["proof"]
                expected = bound_proof(proof["action"], tree, domains, p, X, y, proof)
                if expected != proof:
                    raise ValueError("Invalid loss witness or sample partition")
                local = (
                    F(0)
                    if expected["action"] == "nonnegative"
                    else objective(p, tree, number(expected["value"]), len(y))
                )
                bound = max(parent_bound, local)
                if "parameter_proof" in node:
                    extra = node["parameter_proof"]
                    checked = bound_proof("parameter_box", tree, domains, p, X, y, extra)
                    if extra != checked:
                        raise ValueError("Invalid parameter enclosure")
                    bound = max(bound, objective(p, tree, number(checked["value"]), len(y)))
                if "semantic_proof" in node:
                    sem = node["semantic_proof"]
                    checked_s = bound_proof(sem["action"], tree, domains, p, X, y, sem)
                    if sem != checked_s:
                        raise ValueError("Invalid semantic cut witness")
                    bound = max(bound, objective(p, tree, number(checked_s["value"]), len(y)))
                if "objective_lower" in node and number(node["objective_lower"]) != bound:
                    raise ValueError("Invalid objective transform")
                branch = node.get("split")
                if branch is None:
                    if node["disposition"] != leaf_disposition(bound, number(level["upper"]), p):
                        raise ValueError("Invalid leaf disposition")
                    leaves.append(bound)
                elif branch["kind"] == "grammar":
                    path = tuple(branch["path"])
                    if path not in slots:
                        raise ValueError("Branch does not select a reachable slot")
                    alternatives = dict(dag.alternatives(slots[path]))
                    children = branch["children"]
                    if len(children) != len(alternatives) or {eid for eid, _ in children} != set(
                        alternatives
                    ):
                        raise ValueError("Incomplete production coverage")
                    for eid, child in children:
                        pending.append(
                            (child, tg.replace(tree, path, alternatives[eid]), None, bound)
                        )
                elif branch["kind"] == "parameter":
                    j = branch["index"]
                    if slots or not 0 <= j < len(domains) or len(branch["children"]) != 2:
                        raise ValueError("Invalid parameter partition")
                    for child, box in zip(
                        branch["children"], bisect(domains, j, branch.get("sign", False))
                    ):
                        pending.append((child, tree, box, bound))
                else:
                    raise ValueError("Unknown branch type")
            if len(seen) != len(records) or number(level["lower"]) != min(leaves, default=lb.INF):
                raise ValueError("Invalid frontier or aggregate lower bound")
            incumbent = level["incumbent"]
            U = lb.INF
            if incumbent is not None:
                t = ast_tuple(incumbent["tree"])
                values = tuple(map(F, incumbent["parameters"]))
                if not dag.accepts(t) or any(not cmin <= v <= cmax for v in values):
                    raise ValueError("Upper witness outside grammar or declared domain")
                U = objective(
                    p,
                    t,
                    upper_risk(t, values, X, spec, round_long_sums=p.get("round_long_sums", False)),
                    len(y),
                    upper=True,
                )
                if U == lb.INF:
                    raise ValueError("Infeasible incumbent")
            if U != number(level["upper"]) or number(level["lower"]) > U:
                raise ValueError("Invalid full-data upper or lower bound")
            report["nodes"] += len(seen)
            report["leaves"] += len(leaves)
            report["depths"].append(d)
        if summary(levels, p) != cert["conclusion"]:
            raise ValueError("Invalid depth or risk conclusion")
        report["valid"] = True
    except (
        KeyError,
        IndexError,
        ValueError,
        TypeError,
        ArithmeticError,
        StopIteration,
        RecursionError,
    ) as exc:
        report["error"] = str(exc)
    return report
