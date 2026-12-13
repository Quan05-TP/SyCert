"""
minlp_core.py — Rigorous PySCIPOpt (SCIP 10.0) implementation of:
  1. Cozad & Sahinidis (2018) Coz-F baseline
  2. Kim, Leyffer & Balaprakash (2023, INFORMS JoC) Imp-FI & STreCH (with bug fixes from MINLP.jl)
  3. Kim et al. (2023, p.30) Pairwise Unit-Mismatch Cuts (Imp-FI-PU)
  4. OUR NEW EXTENSION (Theorem 1): Full-Tree Dimensional Flow Linear Cuts (Imp-FI-DF)
  5. Warm-Start Extension (EvoMINLP-DF): Warm-Start Local-Branching & Subtree/Residual MINLP Refiner
"""
import math
import time
import numpy as np
import sympy as sp

BINARY_OPS_ALL = ("+", "-", "*", "/")
UNARY_OPS_ALL = ("sqrt", "sq", "exp", "log", "sin", "cos")


def _get_tree_sets(max_depth):
    nodes = list(range(1, 2 ** (max_depth + 1)))
    leaves = [n for n in nodes if 2 * n not in nodes]
    nleaves = [n for n in nodes if 2 * n in nodes]
    perfect = list(nleaves)  # full balanced binary tree => every non-leaf roots a perfect subtree
    grandparents = [n for n in nleaves if 4 * n + 3 in nodes]
    return nodes, leaves, nleaves, perfect, grandparents


def _compute_bounds(X, z, c_lb=-10.0, c_ub=10.0):
    obs_min = float(min(np.min(X), np.min(z)))
    obs_max = float(max(np.max(X), np.max(z)))
    mag = max(abs(obs_min), abs(obs_max), 1.0)
    # Tight value bounds following Kim et al. (2023) Sec. 4.1.1 (v_up = 2*max|obs|; use 3*mag for safety on intermediate products)
    v_mag = min(max(3.0 * mag, 10.0), 500.0)
    v_lb, v_ub = -v_mag, v_mag
    c_lo = max(c_lb, v_lb)
    c_up = min(c_ub, v_ub)
    return {
        "v_lb": v_lb, "v_ub": v_ub,
        "c_lb": c_lo, "c_ub": c_up,
        "eps": 1e-2,
    }


def build_sr_minlp(
    X, z,
    max_depth=2,
    operators=("+", "-", "*", "/", "sqrt"),
    formulation="Imp-FI",          # Coz-F | Imp-N | Imp-R | Imp-S | Imp-F | Imp-FI | Imp-FI-PU | Imp-FI-DF
    var_units=None,                # shape (d, K) array of SI exponents, optional
    target_unit=None,              # shape (K,) array of SI exponents, optional
    c_lb=-10.0, c_ub=10.0,
    int_constants=False,
    max_constants=None,
    reg_lambda=0.0,
    time_limit=60.0,
    node_limit=-1,
    abs_gap=0.0,
    warm_y=None,                   # dict {node: op_key}
    warm_c=None,                   # dict {node: float}
    lb_min_dist=None,
    lb_max_dist=None,
    fixed_nodes=None,
    unused_nodes=None,
    allow_dim_constants=False,
    scip_threads=1,
    fast_primal=False,
    seed=42,
    max_nodes=None,
    build_deadline=None,
):
    """
    Build the symbolic regression MINLP in SCIP 10.0.
    op_key encoding:
      - binary ops: '+', '-', '*', '/'
      - unary ops:  'sqrt', 'sq', 'exp', 'log'
      - operands:   'x0', 'x1', ..., f'x{d-1}', 'cst'
    """
    from pyscipopt import Model, quicksum, exp as scip_exp, log as scip_log, sin as scip_sin, cos as scip_cos, SCIP_PARAMEMPHASIS

    X = np.asarray(X, dtype=float)
    z = np.asarray(z, dtype=float)
    n_data, d = X.shape
    def sample_rows():
        for i in range(n_data):
            if build_deadline is not None and time.monotonic() >= build_deadline:
                raise TimeoutError("Full-sample MINLP construction exhausted the wall budget")
            yield i
    nodes, leaves, nleaves, perfect, grandparents = _get_tree_sets(max_depth)
    leaves_set = set(leaves)
    nleaves_set = set(nleaves)

    operB = [o for o in operators if o in BINARY_OPS_ALL]
    operU = [o for o in operators if o in UNARY_OPS_ALL]
    operBU = operB + operU
    indvars = [f"x{j}" for j in range(d)]
    operL = indvars + ["cst"]
    operA = operBU + operL

    # Valid (node, op) pairs
    y_keys = []
    node_ops = {}
    for n in nodes:
        ops_n = operA if n in nleaves_set else operL
        node_ops[n] = ops_n
        for o in ops_n:
            y_keys.append((n, o))

    bounds = _compute_bounds(X, z, c_lb=c_lb, c_ub=c_ub)
    v_lb, v_ub = bounds["v_lb"], bounds["v_ub"]
    c_lo, c_up = bounds["c_lb"], bounds["c_ub"]
    eps = bounds["eps"]

    model = Model("SR_MINLP")
    model.hideOutput(True)
    model.setParam("limits/time", float(time_limit))
    if node_limit is not None and node_limit > 0:
        model.setParam("limits/nodes", int(node_limit))
    if abs_gap > 0:
        model.setParam("limits/absgap", float(abs_gap))
    model.setParam("randomization/randomseedshift", int(seed))
    # Prevent numerical issues on nonconvex quadratic constraints
    model.setParam("numerics/feastol", 1e-6)
    if fast_primal:
        try:
            model.setEmphasis(SCIP_PARAMEMPHASIS.FEASIBILITY)
            model.setParam("separating/maxroundsroot", 3)
            model.setParam("heuristics/subnlp/freq", 1)
        except Exception:
            pass

    # Decision variables
    y = {}
    for (n, o) in y_keys:
        y[n, o] = model.addVar(vtype="B", name=f"y_{n}_{o}")

    c = {}
    ctype = "I" if int_constants else "C"
    for n in nodes:
        c[n] = model.addVar(vtype=ctype, lb=c_lo, ub=c_up, name=f"c_{n}")

    v = {}
    for i in sample_rows():
        for n in nodes:
            v[i, n] = model.addVar(vtype="C", lb=v_lb, ub=v_ub, name=f"v_{i}_{n}")

    e = {}
    e_bound = max(abs(v_ub - float(np.min(z))), abs(v_lb - float(np.max(z)))) + 10.0
    for i in sample_rows():
        e[i] = model.addVar(vtype="C", lb=-e_bound, ub=e_bound, name=f"e_{i}")
        model.addCons(e[i] == v[i, 1] - float(z[i]), name=f"edef_{i}")

    mse_var = model.addVar(vtype="C", lb=0.0, ub=None, name="mse")
    model.addCons(mse_var >= (1.0 / n_data) * quicksum(e[i] * e[i] for i in range(n_data)), name="mse_epi")
    if reg_lambda > 0:
        model.setObjective(mse_var + reg_lambda * quicksum(y[n, o] for (n, o) in y_keys), "minimize")
    else:
        model.setObjective(mse_var, "minimize")

    if max_constants is not None:
        model.addCons(quicksum(y[n, "cst"] for n in nodes) <= int(max_constants), name="max_cst")
    if max_nodes is not None:
        model.addCons(quicksum(y.values()) <= int(max_nodes), name="active_size")
    if formulation == "Typed-Hull-SCIP":
        if __package__:
            from .typed_grammar import reachable_typed_states, link_heap_hull
        else:
            from typed_grammar import reachable_typed_states, link_heap_hull
        dag = reachable_typed_states(var_units if var_units is not None else d, target_unit, operators,
                                     max_nodes or len(nodes), max_depth, deadline=build_deadline)
        link_heap_hull(model, y, dag)

    is_coz = formulation.startswith("Coz")
    use_redun = any(tok in formulation for tok in ("-R", "-F"))
    use_sym = any(tok in formulation for tok in ("-S", "-F"))
    use_imp_cuts = "FI" in formulation
    use_pu_cuts = "PU" in formulation
    use_df_cuts = "DF" in formulation

    # 1. Tree-defining constraints (5)-(6) or (CS.1a)-(CS.1d)
    for n in nodes:
        model.addCons(quicksum(y[n, o] for o in node_ops[n]) <= 1, name=f"atmost_{n}")
    model.addCons(quicksum(y[n, xj] for n in nodes for xj in indvars) >= 1, name="has_indvar")

    for n in nleaves:
        lch_sum = quicksum(y[2 * n, o] for o in node_ops[2 * n])
        rch_sum = quicksum(y[2 * n + 1, o] for o in node_ops[2 * n + 1])
        b_sum = quicksum(y[n, o] for o in operB)
        bu_sum = quicksum(y[n, o] for o in operBU)
        u_sum = quicksum(y[n, o] for o in operU)
        l_sum = quicksum(y[n, o] for o in operL)
        if is_coz:
            model.addCons(bu_sum <= rch_sum, name=f"cs1a_{n}")
            model.addCons(b_sum <= lch_sum, name=f"cs1b_{n}")
            model.addCons(u_sum + l_sum <= 1 - lch_sum, name=f"cs1c_{n}")
            model.addCons(l_sum <= 1 - rch_sum, name=f"cs1d_{n}")
        else:
            model.addCons(bu_sum == rch_sum, name=f"t6a_{n}")
            model.addCons(b_sum == lch_sum, name=f"t6b_{n}")

    # 2. Value-defining constraints (7)-(8) or (CS.2)-(CS.3)+(8)
    for i in sample_rows():
        for n in nodes:
            if is_coz:
                act_n = quicksum(y[n, o] for o in node_ops[n])
                model.addCons(v[i, n] <= v_ub * act_n, name=f"cs2a_{i}_{n}")
                model.addCons(v[i, n] >= v_lb * act_n, name=f"cs2b_{i}_{n}")
                for j, xj in enumerate(indvars):
                    xij = float(X[i, j])
                    model.addCons(v[i, n] <= xij * y[n, xj] + v_ub * (1 - y[n, xj]), name=f"cs3a_{i}_{n}_{j}")
                    model.addCons(v[i, n] >= xij * y[n, xj] + v_lb * (1 - y[n, xj]), name=f"cs3b_{i}_{n}_{j}")
            else:
                # Tighter merged Lemma-3/4 formulation (7a)-(7b) with unary range tightening
                x_term = quicksum(float(X[i, j]) * y[n, indvars[j]] for j in range(d))
                ub_rest = c_up * y[n, "cst"]
                lb_rest = c_lo * y[n, "cst"]
                if n in nleaves_set:
                    ub_rest = ub_rest + v_ub * quicksum(y[n, o] for o in operB)
                    lb_rest = lb_rest + v_lb * quicksum(y[n, o] for o in operB)
                    if "sqrt" in operU:
                        ub_rest = ub_rest + min(v_ub, math.sqrt(v_ub)) * y[n, "sqrt"]
                        lb_rest = lb_rest + math.sqrt(eps) * y[n, "sqrt"]
                    if "sq" in operU:
                        ub_rest = ub_rest + v_ub * y[n, "sq"]
                        lb_rest = lb_rest + 0.0 * y[n, "sq"]
                    if "exp" in operU:
                        ub_rest = ub_rest + v_ub * y[n, "exp"]
                        lb_rest = lb_rest + 0.0 * y[n, "exp"]
                    if "log" in operU:
                        ub_rest = ub_rest + min(v_ub, math.nextafter(math.log(v_ub), math.inf)) * y[n, "log"]
                        lb_rest = lb_rest + max(v_lb, math.nextafter(math.log(eps), -math.inf)) * y[n, "log"]
                    if "sin" in operU:
                        ub_rest = ub_rest + 1.0 * y[n, "sin"]
                        lb_rest = lb_rest - 1.0 * y[n, "sin"]
                    if "cos" in operU:
                        ub_rest = ub_rest + 1.0 * y[n, "cos"]
                        lb_rest = lb_rest - 1.0 * y[n, "cos"]
                model.addCons(v[i, n] <= x_term + ub_rest, name=f"v7a_{i}_{n}")
                model.addCons(v[i, n] >= x_term + lb_rest, name=f"v7b_{i}_{n}")

            # Constant node (8a)-(8b)
            model.addCons(v[i, n] - c[n] <= (v_ub - c_lo) * (1 - y[n, "cst"]), name=f"v8a_{i}_{n}")
            model.addCons(v[i, n] - c[n] >= (v_lb - c_up) * (1 - y[n, "cst"]), name=f"v8b_{i}_{n}")

    v2_max = max(v_lb ** 2, v_ub ** 2)
    v2_min = min(v_lb ** 2, v_lb * v_ub, v_ub ** 2)

    transcendental = {
        op: spec for op, spec in {
            "exp": (v_lb, math.nextafter(math.log(v_ub), math.inf), 0., 1., scip_exp),
            "log": (eps, v_ub, 1., 0., scip_log),
            "sin": (v_lb, v_ub, 0., 0., scip_sin),
            "cos": (v_lb, v_ub, 0., 1., scip_cos),
        }.items() if op in operU
    }

    for i in sample_rows():
        for n in nleaves:
            vl, vr, vn = v[i, 2 * n], v[i, 2 * n + 1], v[i, n]
            if "+" in operB:
                model.addCons(vn - (vl + vr) <= (v_ub - 2 * v_lb) * (1 - y[n, "+"]))
                model.addCons(vn - (vl + vr) >= (v_lb - 2 * v_ub) * (1 - y[n, "+"]))
            if "-" in operB:
                model.addCons(vn - (vl - vr) <= (2 * v_ub - v_lb) * (1 - y[n, "-"]))
                model.addCons(vn - (vl - vr) >= (2 * v_lb - v_ub) * (1 - y[n, "-"]))
            if "*" in operB:
                model.addCons(vn - vl * vr <= (v_ub - v2_min) * (1 - y[n, "*"]))
                model.addCons(vn - vl * vr >= (v_lb - v2_max) * (1 - y[n, "*"]))
            if "/" in operB:
                model.addCons(vn * vr - vl <= (v2_max - v_lb) * (1 - y[n, "/"]))
                model.addCons(vn * vr - vl >= (v2_min - v_ub) * (1 - y[n, "/"]))
                model.addCons(eps * y[n, "/"] <= vr * vr)
            if "sqrt" in operU:
                model.addCons(vn * vn - vr <= (v2_max - v_lb) * (1 - y[n, "sqrt"]))
                model.addCons(vn * vn - vr >= (-v_ub) * (1 - y[n, "sqrt"]))
                model.addCons(eps - vr <= (eps - v_lb) * (1 - y[n, "sqrt"]))
                model.addCons(vn >= v_lb * (1 - y[n, "sqrt"]))  # non-negative principal root
            if "sq" in operU:
                model.addCons(vn - vr * vr <= (v_ub - 0.0) * (1 - y[n, "sq"]))
                model.addCons(vn - vr * vr >= (v_lb - v2_max) * (1 - y[n, "sq"]))
            # The local argument is the child on the active disjunct and the
            # anchor on the inactive disjunct. Both linking inequalities use
            # the full declared child range, including at inactive AST slots.
            for op in transcendental:
                lo, hi, anchor, at_anchor, function = transcendental[op]
                active = y[n, op]
                arg = model.addVar(lb=lo, ub=hi, name=f"arg_{i}_{n}_{op}")
                model.addCons(arg >= anchor + (lo - anchor) * active)
                model.addCons(arg <= anchor + (hi - anchor) * active)
                model.addCons(arg - vr >= (anchor - v_ub) * (1 - active))
                model.addCons(arg - vr <= (anchor - v_lb) * (1 - active))
                diff = vn - function(arg)
                model.addCons(diff >= (v_lb - at_anchor) * (1 - active))
                model.addCons(diff <= (v_ub - at_anchor) * (1 - active))

    # 3. Redundancy-eliminating constraints (12)-(13)
    if use_redun:
        for n in nleaves:
            if not int_constants:
                model.addCons(y[2 * n, "cst"] + y[2 * n + 1, "cst"] <= 1, name=f"r12a_{n}")
                if is_coz:
                    if operU:
                        model.addCons(y[2 * n + 1, "cst"] + quicksum(y[n, o] for o in operU) <= 1)
                    if "-" in operB:
                        model.addCons(y[2 * n + 1, "cst"] + y[n, "-"] <= 1)
                    if "/" in operB:
                        model.addCons(y[2 * n + 1, "cst"] + y[n, "/"] <= 1)
                else:
                    # Tighter merged (13c)
                    pm = [o for o in ("+", "*") if o in operB]
                    model.addCons(y[2 * n + 1, "cst"] <= quicksum(y[n, o] for o in pm), name=f"r13c_{n}")
            if 2 * n + 1 in nleaves_set:
                if "exp" in operU and "log" in operU:
                    model.addCons(y[n, "exp"] + y[2 * n + 1, "log"] <= 1)
                    model.addCons(y[n, "log"] + y[2 * n + 1, "exp"] <= 1)
                if "sqrt" in operU and "sq" in operU:
                    model.addCons(y[n, "sqrt"] + y[2 * n + 1, "sq"] <= 1)
                    model.addCons(y[n, "sq"] + y[2 * n + 1, "sqrt"] <= 1)
        if not is_coz:
            # Associativity elimination (13a)-(13b) on perfect grandparents
            for n in grandparents:
                if "+" in operB and "-" in operB:
                    model.addCons(y[n, "+"] + y[2 * n + 1, "-"] <= 1, name=f"r13a_{n}")
                if "*" in operB and "/" in operB:
                    model.addCons(y[n, "*"] + y[2 * n + 1, "/"] <= 1, name=f"r13b_{n}")

    # 4. Implication cuts (17)-(18)
    if use_imp_cuts:
        x_zero = [j for j in range(d) if np.any(np.abs(X[:, j]) < eps)]
        x_nega = [j for j in range(d) if np.any(X[:, j] < 0)]
        x_nonpos = sorted(set(x_zero) | set(x_nega))
        for n in nleaves:
            if "/" in operB:
                for j in x_zero:
                    model.addCons(y[n, "/"] + y[2 * n + 1, indvars[j]] <= 1, name=f"imp17a_{n}_{j}")
            if "sqrt" in operU:
                for j in x_nega:
                    model.addCons(y[n, "sqrt"] + y[2 * n + 1, indvars[j]] <= 1, name=f"imp17b_{n}_{j}")
            if "log" in operU:
                for j in x_nonpos:
                    model.addCons(y[n, "log"] + y[2 * n + 1, indvars[j]] <= 1, name=f"imp17c_{n}_{j}")
        # Depth-2 implication cuts (18): sqrt(x_j * x_k) invalid whenever exists i with x_{i,j}*x_{i,k} < 0
        if "sqrt" in operU and "*" in operB:
            bad_pairs = []
            for j in range(d):
                for k in range(d):
                    if np.any(X[:, j] * X[:, k] < -1e-12):
                        bad_pairs.append((j, k))
            for n in grandparents:
                for (j, k) in bad_pairs:
                    model.addCons(
                        y[n, "sqrt"] + y[2 * n + 1, "*"] + y[4 * n + 2, indvars[j]] + y[4 * n + 3, indvars[k]] <= 3,
                        name=f"imp18_{n}_{j}_{k}"
                    )

    # 5. Symmetry-breaking constraints (19)
    if use_sym:
        sym_ops = [o for o in ("+", "*") if o in operB]
        if sym_ops:
            for n in perfect:
                model.addCons(
                    v[0, 2 * n] - v[0, 2 * n + 1] >= (v_lb - v_ub) * (1 - quicksum(y[n, o] for o in sym_ops)),
                    name=f"sym19_{n}"
                )

    # 6. Physical Dimensional Constraints: Pairwise Unit Cuts (Kim et al. p.30) and/or Full-Tree Dimensional Flow (OURS)
    if var_units is not None and target_unit is not None and (use_pu_cuts or use_df_cuts):
        vu = np.asarray(var_units, dtype=float)
        tu = np.asarray(target_unit, dtype=float)
        K = vu.shape[1]
        add_ops = [o for o in ("+", "-") if o in operB]

        # Pairwise unit-mismatch cuts (Kim et al. p.30) — included in both PU and DF (strict tightening in 0-1 space)
        if add_ops:
            for n in nleaves:
                add_sum = quicksum(y[n, o] for o in add_ops)
                for j in range(d):
                    for k in range(d):
                        if not np.allclose(vu[j], vu[k], atol=1e-9):
                            model.addCons(add_sum + y[2 * n, indvars[j]] + y[2 * n + 1, indvars[k]] <= 2)
                    if not allow_dim_constants and not np.allclose(vu[j], 0.0, atol=1e-9):
                        model.addCons(add_sum + y[2 * n, indvars[j]] + y[2 * n + 1, "cst"] <= 2)
                        model.addCons(add_sum + y[2 * n, "cst"] + y[2 * n + 1, indvars[j]] <= 2)

        # Full-Tree Dimensional Flow Linear Formulation (OUR THEOREM 1)
        if use_df_cuts:
            max_u_abs = max(float(np.max(np.abs(vu))), float(np.max(np.abs(tu))), 1.0)
            U_max = min(max_u_abs * (2 ** max_depth), 32.0)
            u = {}
            for n in nodes:
                for k in range(K):
                    u[n, k] = model.addVar(vtype="C", lb=-U_max, ub=U_max, name=f"u_{n}_{k}")

            # Lemma-3 merged leaf dimension constraints
            for n in nodes:
                op_bu_sum = quicksum(y[n, o] for o in operBU) if n in nleaves_set else 0
                cst_slack = (U_max * y[n, "cst"]) if allow_dim_constants else 0
                for k in range(K):
                    leaf_dim = quicksum(float(vu[j, k]) * y[n, indvars[j]] for j in range(d))
                    model.addCons(u[n, k] <= leaf_dim + U_max * op_bu_sum + cst_slack, name=f"df_leaf_ub_{n}_{k}")
                    model.addCons(u[n, k] >= leaf_dim - U_max * op_bu_sum - cst_slack, name=f"df_leaf_lb_{n}_{k}")

            # Linear big-M propagation across all internal nodes
            for n in nleaves:
                for k in range(K):
                    un, ul, ur = u[n, k], u[2 * n, k], u[2 * n + 1, k]
                    if add_ops:
                        y_add = quicksum(y[n, o] for o in add_ops)
                        M2 = 2.0 * U_max
                        model.addCons(un - ul <= M2 * (1 - y_add))
                        model.addCons(un - ul >= -M2 * (1 - y_add))
                        model.addCons(un - ur <= M2 * (1 - y_add))
                        model.addCons(un - ur >= -M2 * (1 - y_add))
                        model.addCons(ul - ur <= M2 * (1 - y_add))
                        model.addCons(ul - ur >= -M2 * (1 - y_add))
                    if "*" in operB:
                        M3 = 3.0 * U_max
                        model.addCons(un - (ul + ur) <= M3 * (1 - y[n, "*"]))
                        model.addCons(un - (ul + ur) >= -M3 * (1 - y[n, "*"]))
                    if "/" in operB:
                        M3 = 3.0 * U_max
                        model.addCons(un - (ul - ur) <= M3 * (1 - y[n, "/"]))
                        model.addCons(un - (ul - ur) >= -M3 * (1 - y[n, "/"]))
                    if "sqrt" in operU:
                        M3 = 3.0 * U_max
                        model.addCons(2.0 * un - ur <= M3 * (1 - y[n, "sqrt"]))
                        model.addCons(2.0 * un - ur >= -M3 * (1 - y[n, "sqrt"]))
                    if "sq" in operU:
                        M3 = 3.0 * U_max
                        model.addCons(un - 2.0 * ur <= M3 * (1 - y[n, "sq"]))
                        model.addCons(un - 2.0 * ur >= -M3 * (1 - y[n, "sq"]))
                    trans_ops = [o for o in ("exp", "log", "sin", "cos") if o in operU]
                    if trans_ops:
                        y_tr = quicksum(y[n, o] for o in trans_ops)
                        model.addCons(ur <= U_max * (1 - y_tr))
                        model.addCons(ur >= -U_max * (1 - y_tr))
                        model.addCons(un <= U_max * (1 - y_tr))
                        model.addCons(un >= -U_max * (1 - y_tr))

            # Direct 0-1 Transcendental Leaf-Unit & Root-Unit Incompatibility Cuts (Theorem 2 tightening)
            trans_ops_all = [o for o in ("exp", "log", "sin", "cos") if o in operU]
            if trans_ops_all:
                for n in nleaves:
                    y_tr_n = quicksum(y[n, o] for o in trans_ops_all)
                    for j in range(d):
                        if not np.allclose(vu[j], 0.0, atol=1e-9):
                            model.addCons(y_tr_n + y[2 * n + 1, indvars[j]] <= 1, name=f"df_trans_leaf_{n}_{j}")
                if 1 in nleaves_set and not np.allclose(tu, 0.0, atol=1e-9):
                    for o in trans_ops_all:
                        model.chgVarUb(y[1, o], 0.0)

            # Root target dimensional equality
            for k in range(K):
                model.addCons(u[1, k] == float(tu[k]), name=f"df_root_{k}")

    # 7. Restricted MINLP constraints (Local Branching, fixed nodes, unused nodes)
    if unused_nodes:
        for n in unused_nodes:
            if n in node_ops:
                for o in node_ops[n]:
                    model.chgVarUb(y[n, o], 0.0)

    if fixed_nodes and warm_y is not None:
        for n in fixed_nodes:
            if n in node_ops:
                assigned = warm_y.get(n, None)
                for o in node_ops[n]:
                    val = 1.0 if o == assigned else 0.0
                    model.chgVarLb(y[n, o], val)
                    model.chgVarUb(y[n, o], val)

    if warm_y is not None and (lb_min_dist is not None or lb_max_dist is not None):
        # Distance delta(warm_y, y) per Eq. (21)-(22)
        active_warm = {n for n, o in warm_y.items() if n in node_ops and o in node_ops[n]}
        dist_expr = (
            quicksum(1 - y[n, warm_y[n]] for n in active_warm)
            + quicksum(y[n, o] for n in nodes if n not in active_warm for o in node_ops[n])
        )
        if lb_min_dist is not None and lb_min_dist > 0:
            model.addCons(dist_expr >= int(lb_min_dist), name="lb_dist_min")
        if lb_max_dist is not None:
            model.addCons(dist_expr <= int(lb_max_dist), name="lb_dist_max")

    # Warm-start partial solution if provided (SCIP checks feasibility automatically)
    if warm_y is not None:
        try:
            sol = model.createPartialSol()
            for (n, o) in y_keys:
                model.setSolVal(sol, y[n, o], 1.0 if warm_y.get(n) == o else 0.0)
            if warm_c is not None:
                for n, cv in warm_c.items():
                    if n in c:
                        cv_clamped = float(np.clip(cv, c_lo, c_up))
                        model.setSolVal(sol, c[n], cv_clamped)
            model.addSol(sol, free=True)
        except Exception:
            pass

    meta = {"y": y, "c": c, "v": v, "nodes": nodes, "node_ops": node_ops, "bounds": bounds, "d": d}
    return model, meta


def extract_tree_from_sol(model, meta, sol=None):
    """Extract (y_sol dict, c_sol dict, sympy_expr) from a SCIP solution."""
    if sol is None:
        sol = model.getBestSol()
    if sol is None:
        return None, None, None
    y, c, nodes, node_ops = meta["y"], meta["c"], meta["nodes"], meta["node_ops"]
    y_sol, c_sol = {}, {}
    for n in nodes:
        for o in node_ops[n]:
            if model.getSolVal(sol, y[n, o]) > 0.5:
                y_sol[n] = o
                break
        c_sol[n] = float(model.getSolVal(sol, c[n]))
    if 1 not in y_sol:
        return None, None, None
    expr = tree_dict_to_sympy(y_sol, c_sol, meta["d"])
    return y_sol, c_sol, expr


def tree_dict_to_sympy(y_sol, c_sol, d, node=1):
    """Convert {node: op} + {node: c} binary tree dict into SymPy expression."""
    op = y_sol.get(node)
    if op is None:
        return sp.Integer(0)
    if op == "cst":
        return sp.Float(c_sol.get(node, 0.0))
    if op.startswith("x"):
        return sp.Symbol(op, real=True)
    if op == "+":
        return tree_dict_to_sympy(y_sol, c_sol, d, 2 * node) + tree_dict_to_sympy(y_sol, c_sol, d, 2 * node + 1)
    if op == "-":
        return tree_dict_to_sympy(y_sol, c_sol, d, 2 * node) - tree_dict_to_sympy(y_sol, c_sol, d, 2 * node + 1)
    if op == "*":
        return tree_dict_to_sympy(y_sol, c_sol, d, 2 * node) * tree_dict_to_sympy(y_sol, c_sol, d, 2 * node + 1)
    if op == "/":
        return tree_dict_to_sympy(y_sol, c_sol, d, 2 * node) / tree_dict_to_sympy(y_sol, c_sol, d, 2 * node + 1)
    if op == "sqrt":
        return sp.sqrt(tree_dict_to_sympy(y_sol, c_sol, d, 2 * node + 1))
    if op == "sq":
        return (tree_dict_to_sympy(y_sol, c_sol, d, 2 * node + 1)) ** 2
    if op == "exp":
        return sp.exp(tree_dict_to_sympy(y_sol, c_sol, d, 2 * node + 1))
    if op == "log":
        return sp.log(tree_dict_to_sympy(y_sol, c_sol, d, 2 * node + 1))
    if op == "sin":
        return sp.sin(tree_dict_to_sympy(y_sol, c_sol, d, 2 * node + 1))
    if op == "cos":
        return sp.cos(tree_dict_to_sympy(y_sol, c_sol, d, 2 * node + 1))
    return sp.Integer(0)


def sympy_to_tree_dict(expr, max_depth=3, operators=("+", "-", "*", "/", "sqrt")):
    """
    Attempt to map a SymPy expression into a full binary tree assignment (y_sol, c_sol)
    up to max_depth, for warm-starting Local-Branching MINLP (EvoMINLP-DF).
    Returns (y_sol, c_sol) or (None, None) if expression exceeds max_depth or uses unsupported ops.
    """
    y_sol, c_sol = {}, {}
    max_node = 2 ** (max_depth + 1) - 1
    op_set = set(operators)

    def _fill(e, node):
        if node > max_node:
            return False
        if e.is_Number or e == sp.pi or e == sp.E or len(e.free_symbols) == 0:
            try:
                val = float(sp.N(e))
                if not math.isfinite(val):
                    return False
                y_sol[node] = "cst"
                c_sol[node] = val
                return True
            except Exception:
                return False
        if e.is_Symbol:
            y_sol[node] = str(e)
            return True
        if e.is_Add:
            args = list(e.args)
            if len(args) == 2:
                a, b = args
                # Handle a + (-1)*b as '-' if '-' available
                if b.is_Mul and len(b.args) >= 2 and b.args[0] == -1 and "-" in op_set:
                    y_sol[node] = "-"
                    return _fill(a, 2 * node) and _fill(-b, 2 * node + 1)
                if "+" in op_set:
                    y_sol[node] = "+"
                    return _fill(a, 2 * node) and _fill(b, 2 * node + 1)
                return False
            # Balanced split of n-ary Add
            mid = len(args) // 2
            left_e = sp.Add(*args[:mid])
            right_e = sp.Add(*args[mid:])
            if "+" not in op_set:
                return False
            y_sol[node] = "+"
            return _fill(left_e, 2 * node) and _fill(right_e, 2 * node + 1)
        if e.is_Mul:
            # Separate numerator and denominator
            num, den = sp.fraction(e)
            if den != 1 and "/" in op_set:
                y_sol[node] = "/"
                return _fill(num, 2 * node) and _fill(den, 2 * node + 1)
            args = list(e.args)
            if len(args) == 2:
                if "*" not in op_set:
                    return False
                y_sol[node] = "*"
                return _fill(args[0], 2 * node) and _fill(args[1], 2 * node + 1)
            mid = len(args) // 2
            left_e = sp.Mul(*args[:mid])
            right_e = sp.Mul(*args[mid:])
            if "*" not in op_set:
                return False
            y_sol[node] = "*"
            return _fill(left_e, 2 * node) and _fill(right_e, 2 * node + 1)
        if e.is_Pow:
            base, exp = e.args
            if exp == sp.Rational(1, 2) and "sqrt" in op_set:
                y_sol[node] = "sqrt"
                return _fill(base, 2 * node + 1)
            if exp == sp.Rational(-1, 2) and "/" in op_set and "sqrt" in op_set:
                y_sol[node] = "/"
                y_sol[2 * node] = "cst"
                c_sol[2 * node] = 1.0
                return _fill(sp.sqrt(base), 2 * node + 1)
            if exp == 2:
                if "sq" in op_set:
                    y_sol[node] = "sq"
                    return _fill(base, 2 * node + 1)
                elif "*" in op_set:
                    y_sol[node] = "*"
                    return _fill(base, 2 * node) and _fill(base, 2 * node + 1)
            if exp == -1 and "/" in op_set:
                y_sol[node] = "/"
                y_sol[2 * node] = "cst"
                c_sol[2 * node] = 1.0
                return _fill(base, 2 * node + 1)
            if exp == -2 and "/" in op_set:
                y_sol[node] = "/"
                y_sol[2 * node] = "cst"
                c_sol[2 * node] = 1.0
                return _fill(base ** 2, 2 * node + 1)
            if exp.is_Integer and int(exp) >= 3 and "*" in op_set:
                p = int(exp)
                y_sol[node] = "*"
                return _fill(base ** (p // 2), 2 * node) and _fill(base ** (p - p // 2), 2 * node + 1)
            return False
        if e.func == sp.exp and "exp" in op_set:
            y_sol[node] = "exp"
            return _fill(e.args[0], 2 * node + 1)
        if e.func == sp.log and "log" in op_set:
            y_sol[node] = "log"
            return _fill(e.args[0], 2 * node + 1)
        if e.func == sp.sin and "sin" in op_set:
            y_sol[node] = "sin"
            return _fill(e.args[0], 2 * node + 1)
        if e.func == sp.cos and "cos" in op_set:
            y_sol[node] = "cos"
            return _fill(e.args[0], 2 * node + 1)
        return False

    if _fill(expr, 1) and 1 in y_sol:
        return y_sol, c_sol
    return None, None


def solve_single_minlp(
    X, z,
    max_depth=2,
    operators=("+", "-", "*", "/", "sqrt"),
    formulation="Imp-FI",
    var_units=None,
    target_unit=None,
    c_lb=-10.0, c_ub=10.0,
    int_constants=False,
    time_limit=30.0,
    node_limit=-1,
    abs_gap=0.0,
    warm_y=None,
    warm_c=None,
    lb_min_dist=None,
    lb_max_dist=None,
    fixed_nodes=None,
    unused_nodes=None,
    allow_dim_constants=False,
    fast_primal=False,
    seed=42,
    max_nodes=None,
    include_build_time=False,
):
    """Solve one MINLP instance and return detailed JoC statistics (obj, expr, time, bnb_nodes, dual_bound, status)."""
    t0 = time.perf_counter()
    deadline = time.monotonic() + time_limit if include_build_time else None
    model, meta = build_sr_minlp(
        X, z,
        max_depth=max_depth,
        operators=operators,
        formulation=formulation,
        var_units=var_units,
        target_unit=target_unit,
        c_lb=c_lb, c_ub=c_ub,
        int_constants=int_constants,
        time_limit=time_limit,
        node_limit=node_limit,
        abs_gap=abs_gap,
        warm_y=warm_y, warm_c=warm_c,
        lb_min_dist=lb_min_dist, lb_max_dist=lb_max_dist,
        fixed_nodes=fixed_nodes, unused_nodes=unused_nodes,
        allow_dim_constants=allow_dim_constants,
        fast_primal=fast_primal,
        seed=seed,
        max_nodes=max_nodes,
        build_deadline=deadline,
    )
    if deadline is not None:
        model.setParam("limits/time", max(0., deadline-time.monotonic()))
    model.optimize()
    elapsed = time.perf_counter() - t0
    status = model.getStatus()
    bnb_nodes = int(model.getNNodes())
    # The objective is a nonnegative MSE. Before the first LP, SCIP can
    # return its minus-infinity sentinel even for a feasible problem.
    def finite_stat(method):
        getter = getattr(model, method, None)
        if getter is not None:
            try:
                value = float(getter())
                if math.isfinite(value) and not model.isInfinity(abs(value)):
                    return value
            except (RuntimeError, ValueError):
                pass
        return None

    reported = finite_stat("getDualbound")
    dual_bound = float("inf") if status == "infeasible" else max(0., reported or 0.)
    root_dual_bound = finite_stat("getDualboundRoot")
    lp_iters = finite_stat("getNLPIterations")
    n_lp_iters = int(lp_iters) if lp_iters is not None else None
    candidates = []
    best_expr, best_y, best_c, best_obj = None, None, None, float("inf")
    sols = model.getSols()
    for s in sols[:10]:
        ys, cs, ex = extract_tree_from_sol(model, meta, s)
        if ex is not None:
            val = float(model.getSolObjVal(s))
            candidates.append((val, ex, ys, cs))
    candidates.sort(key=lambda t: t[0])
    if candidates:
        best_obj, best_expr, best_y, best_c = candidates[0]
    model.freeProb()
    return {
        "status": status,
        "elapsed": elapsed,
        "bnb_nodes": bnb_nodes,
        "dual_bound": dual_bound,
        "root_dual_bound": root_dual_bound,
        "n_lp_iters": n_lp_iters,
        "best_obj": best_obj,
        "best_expr": best_expr,
        "best_y": best_y,
        "best_c": best_c,
        "candidates": [(val, ex) for (val, ex, _, _) in candidates],
    }


def _get_fixed_nodes_strech(y_sol, fix_level):
    if fix_level < 0 or not y_sol:
        return []
    active = set(y_sol.keys())
    cur = set(active)
    for _ in range(fix_level):
        cur = {n for n in cur if (2 * n in cur or 2 * n + 1 in cur)}
    return sorted(cur)


def run_strech(
    X, z,
    max_depth=3,
    init_depth=2,
    operators=("+", "-", "*", "/", "sqrt"),
    formulation="Imp-FI",
    var_units=None,
    target_unit=None,
    c_lb=-10.0, c_ub=10.0,
    total_time_limit=60.0,
    k_init=3, k_incr=2, k_max=7,
    beta_init=1, beta_max=2,
    gamma_init=5000, gamma_max=500000,
    warm_y=None, warm_c=None,
    seed=42,
    fast_primal=False,
):
    """
    Faithful implementation of Algorithm 1-3 (STreCH) from Kim, Leyffer & Balaprakash (2023),
    supporting optional warm-start (for EvoMINLP-DF) and optional Dimensional Flow Cuts (Imp-FI-DF).
    """
    t0 = time.perf_counter()
    EPS = 1e-10
    all_candidates = []
    total_nodes = 0

    # Step 1: Initial shallow solution (unless warm-started!)
    if warm_y is None:
        all_nodes_max = list(range(1, 2 ** (max_depth + 1)))
        unused_init = [n for n in all_nodes_max if n >= 2 ** (init_depth + 1)]
        init_budget = min(total_time_limit * 0.45, max(5.0, total_time_limit - 1.0))
        res0 = solve_single_minlp(
            X, z,
            max_depth=max_depth,
            operators=operators,
            formulation=formulation,
            var_units=var_units,
            target_unit=target_unit,
            c_lb=c_lb, c_ub=c_ub,
            time_limit=init_budget,
            unused_nodes=unused_init,
            seed=seed,
            fast_primal=fast_primal,
        )
        total_nodes += res0["bnb_nodes"]
        all_candidates.extend(res0["candidates"])
        best_obj = res0["best_obj"]
        best_y = res0["best_y"]
        best_c = res0["best_c"]
        best_expr = res0["best_expr"]
    else:
        best_y = dict(warm_y)
        best_c = dict(warm_c) if warm_c is not None else {}
        best_expr = tree_dict_to_sympy(best_y, best_c, X.shape[1])
        # Evaluate warm-start MSE
        if __package__:
            from .sym_eval import eval_sympy_safe
        else:
            from sym_eval import eval_sympy_safe
        yp = eval_sympy_safe(best_expr, X.shape[1], X)
        best_obj = float(np.mean((yp - z) ** 2)) if np.all(np.isfinite(yp)) else float("inf")
        all_candidates.append((best_obj, best_expr))

    if best_y is None or best_obj <= EPS:
        return {
            "best_obj": best_obj, "best_expr": best_expr,
            "best_y": best_y, "best_c": best_c,
            "elapsed": time.perf_counter() - t0,
            "bnb_nodes": total_nodes,
            "candidates": all_candidates,
        }

    # Step 2: Iterative Local-Branching Improvement (Algorithm 2 & 3)
    k1, k2 = 0, k_init
    beta = beta_init
    gamma = gamma_init
    iters = 0
    while (time.perf_counter() - t0) < total_time_limit - 0.5 and best_obj > EPS and iters < 25:
        iters += 1
        rem = total_time_limit - (time.perf_counter() - t0)
        fixed = _get_fixed_nodes_strech(best_y, beta)
        abs_gap = 0.0 if best_obj < 1e-6 else 0.90 * best_obj
        res = solve_single_minlp(
            X, z,
            max_depth=max_depth,
            operators=operators,
            formulation=formulation,
            var_units=var_units,
            target_unit=target_unit,
            c_lb=c_lb, c_ub=c_ub,
            time_limit=min(rem, max(3.0, total_time_limit * 0.4)),
            node_limit=gamma,
            abs_gap=abs_gap,
            warm_y=best_y, warm_c=best_c,
            lb_min_dist=k1, lb_max_dist=k2,
            fixed_nodes=fixed,
            seed=seed + iters,
            fast_primal=fast_primal,
        )
        total_nodes += res["bnb_nodes"]
        all_candidates.extend(res["candidates"])
        if res["best_expr"] is not None and res["best_obj"] < best_obj - 1e-10:
            best_obj = res["best_obj"]
            best_y = res["best_y"]
            best_c = res["best_c"]
            best_expr = res["best_expr"]
            # Reset search parameters on improvement
            k1, k2 = 0, k_init
            beta = beta_init
            gamma = gamma_init
        else:
            if res["status"] == "nodelimit" and 10 * gamma <= gamma_max:
                gamma *= 10
            else:
                k1, k2 = k2 + 1, k2 + k_incr
                if k2 > k_max:
                    k1, k2 = 0, k_init
                    beta += 1
                    if beta > beta_max:
                        break

    return {
        "best_obj": best_obj, "best_expr": best_expr,
        "best_y": best_y, "best_c": best_c,
        "elapsed": time.perf_counter() - t0,
        "bnb_nodes": total_nodes,
        "candidates": all_candidates,
    }
