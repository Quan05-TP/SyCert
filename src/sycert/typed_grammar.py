"""Ordered preorder interval grammar. Depth counts edges, size counts active nodes.

A partial AST is a tuple (operator, *children), including one-element leaf
tuples. A Hole refers to a reachable state, or to the super-root (state=None).
Each occurrence of cst is an independent real parameter.
"""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import prod
from operator import index
from time import monotonic

BINARY = ("+", "-", "*", "/")
UNARY = ("sqrt", "sq", "exp", "log", "sin", "cos")


class UnitType(tuple):
    """Exact exponent vector. Use strings or Fractions for nonbinary rationals."""

    def __new__(cls, exponents=()):
        return super().__new__(cls, (Fraction(str(x)) for x in exponents))


@lru_cache(maxsize=32768)
def result_unit(op, left, right=None):
    if op in ("+", "-"):
        return left if left == right else None
    if op == "*":
        return tuple(a + b for a, b in zip(left, right))
    if op == "/":
        return tuple(a - b for a, b in zip(left, right))
    if op in ("sq", "sqrt"):
        return tuple(v * 2 if op == "sq" else v / 2 for v in left)
    return None if any(left) else left


@dataclass(frozen=True, order=True)
class State:
    start: int
    size: int
    depth: int
    unit: tuple
    has_var: bool
    forbid: str = ""


_CANON_FORBID = {"exp": "log", "log": "exp", "sq": "sqrt"}


def canonicalize_ast(tree, var_units=None, params=None):
    """Reorder commutative (+, *) children into canonical (size, unit, has_var) order.

    Preserves exact value, natural domain, active size, depth, units, and constant count.
    When `params` is provided, reorders constant values in lockstep and returns (tree, params).
    """
    if isinstance(tree, Hole):
        return (tree, ()) if params is not None else tree
    vu = None if var_units is None else tuple(UnitType(u) for u in var_units)
    zero = UnitType([0] * len(vu[0])) if vu and len(vu) else UnitType(())
    it = iter(params) if params is not None else None

    def meta(t):
        op = t[0]
        if len(t) == 1:
            if op == "cst":
                pv = (next(it),) if it is not None else ()
                return t, 1, zero, False, pv
            u = vu[int(op[1:])] if vu else zero
            return t, 1, u, True, ()
        kids = [meta(c) for c in t[1:]]
        if op in ("+", "*") and len(kids) == 2:
            k0, k1 = kids
            if (k0[1], k0[2], k0[3]) > (k1[1], k1[2], k1[3]):
                kids = [k1, k0]
        sz = 1 + sum(k[1] for k in kids)
        hv = any(k[3] for k in kids)
        u = result_unit(op, *(k[2] for k in kids)) if vu else zero
        pv = tuple(v for k in kids for v in k[4])
        return (op, *(k[0] for k in kids)), sz, u if u is not None else zero, hv, pv

    out_tree, _, _, _, out_params = meta(tree)
    return (out_tree, out_params) if params is not None else out_tree


@dataclass(frozen=True)
class Edge:
    parent: object
    op: str
    children: tuple


@dataclass(frozen=True)
class Hole:
    dag: object
    state: object = None


class GrammarDAG:
    def reachable_units(self, state):
        if not hasattr(self, "_unit_sets"):
            self._unit_sets = {}
        if state not in self._unit_sets:
            units = {self.target_unit if state is None else state.unit}
            for eid in self.outgoing[state]:
                for child in self.edges[eid].children:
                    units.update(self.reachable_units(child))
            self._unit_sets[state] = frozenset(units)
        return self._unit_sets[state]

    @property
    def root(self):
        return Hole(self)

    def alternatives(self, hole):
        for eid in self.outgoing[hole.state]:
            edge = self.edges[eid]
            children = tuple(Hole(self, s) for s in edge.children)
            yield eid, children[0] if edge.parent is None else (edge.op, *children)

    def trees(self, state=None, *, parameter_free=False, typed=False):
        """Lazy ordered enumeration by root size; never materialize a Cartesian product."""

        def combinations(states):
            if not states:
                yield ()
            else:
                for tree in self.trees(states[0], parameter_free=parameter_free, typed=typed):
                    for rest in combinations(states[1:]):
                        yield (tree, *rest)

        for eid in self.outgoing[state]:
            edge = self.edges[eid]
            if parameter_free and (edge.op == "cst" or any(not c.has_var for c in edge.children)):
                continue
            for children in combinations(edge.children):
                if state is None:
                    yield children[0]
                else:
                    label = (edge.op, state.unit) if typed else edge.op
                    yield (label, *children)

    def count(self, state=None):
        @lru_cache(None)
        def visit(s):
            return sum(prod(visit(c) for c in self.edges[i].children) for i in self.outgoing[s])

        return visit(state)

    def accepts(self, tree):
        @lru_cache(None)
        def matches(s, t):
            for eid in self.outgoing[s]:
                e = self.edges[eid]
                if s is None:
                    if matches(e.children[0], t):
                        return True
                elif e.op == t[0] and len(e.children) == len(t) - 1:
                    if all(matches(c, v) for c, v in zip(e.children, t[1:])):
                        return True
            return False

        return matches(None, tree)


def reachable_typed_states(
    var_units,
    target_unit,
    operators,
    max_nodes,
    max_depth,
    allow_dim_const=False,
    require_var=True,
    *,
    deadline=None,
    canonical=False,
):
    """Build only the rooted portion of the bottom-up reachable grammar.

    In untyped mode supply one () per variable (or the number of variables).
    True permits constants with units from the input/target dictionary and
    dimensionless constants. An iterable provides an explicit finite dictionary.
    When canonical=True, applies exact commutative ordering for (+, *) and
    eliminates domain-preserving inverse pairs exp(log), log(exp), sq(sqrt).
    """
    dag = GrammarDAG()
    if isinstance(var_units, int):
        var_units = [()] * var_units
    vu = tuple(UnitType(u) for u in var_units)
    target = UnitType(target_unit if target_unit is not None else ())
    zero = UnitType([0] * len(target))
    cu = (zero,)
    if allow_dim_const is True:
        cu = tuple(dict.fromkeys((zero, *vu, target)))
    elif allow_dim_const is not False:
        cu = tuple(dict.fromkeys((zero, *(UnitType(u) for u in allow_dim_const))))
    if any(len(u) != len(target) for u in (*vu, *cu)):
        raise ValueError("Unit vectors must have identical lengths")
    ops = tuple(dict.fromkeys("sq" if o == "square" else o for o in operators))
    if set(ops) - set(BINARY + UNARY):
        raise ValueError("Unknown operator")
    B, D = index(max_nodes), index(max_depth)
    if B < 1 or D < 0:
        raise ValueError("Require positive node budget and nonnegative depth")
    dag.var_units, dag.target_unit, dag.const_units = vu, target, cu
    dag.operators, dag.max_nodes, dag.max_depth, dag.require_var = ops, B, D, bool(require_var)
    dag.canonical = bool(canonical)
    dag.edges, dag.outgoing = [], {}

    def check_time():
        if deadline is not None and monotonic() >= deadline:
            raise TimeoutError("Grammar construction budget reached")

    @lru_cache(None)
    def productions(size, depth, forbid=""):
        check_time()
        rules = defaultdict(list)
        if size == 1:
            for j, u in enumerate(vu):
                rules[u, True].append((f"x{j}", ()))
            for u in cu:
                rules[u, False].append(("cst", ()))
        elif depth and size <= 2 ** (depth + 1) - 1:
            for op in ops:
                if canonical and op == forbid:
                    continue
                if op in UNARY:
                    child_forbid = _CANON_FORBID.get(op, "") if canonical else ""
                    for u, f in productions(size - 1, depth - 1, child_forbid):
                        out = result_unit(op, u)
                        if out is not None:
                            rules[out, f].append((op, ((size - 1, u, f, child_forbid),)))
                else:
                    for n in range(1, size - 1):
                        m = size - 1 - n
                        if canonical and op in ("+", "*") and n > m:
                            continue
                        for u, f in productions(n, depth - 1, ""):
                            check_time()
                            for v, g in productions(m, depth - 1, ""):
                                if canonical and op in ("+", "*") and n == m and (u, f) > (v, g):
                                    continue
                                out = result_unit(op, u, v)
                                if out is not None:
                                    rules[out, f or g].append(
                                        (op, ((n, u, f, ""), (m, v, g, "")))
                                    )
        return rules

    def add(parent, op, children):
        dag.outgoing[parent].append(len(dag.edges))
        dag.edges.append(Edge(parent, op, children))

    def expand(s):
        check_time()
        if s in dag.outgoing:
            return
        dag.outgoing[s] = []
        for op, specs in productions(s.size, s.depth, s.forbid)[s.unit, s.has_var]:
            children, pos = [], s.start + 1
            for size, unit, flag, cforb in specs:
                children.append(State(pos, size, s.depth - 1, unit, flag, cforb))
                pos += size
            add(s, op, tuple(children))
            for child in children:
                expand(child)

    dag.outgoing[None] = []
    for size in range(1, min(B, 2 ** (D + 1) - 1) + 1):
        for unit, flag in productions(size, D, ""):
            if unit == target and (flag or not require_var):
                root = State(0, size, D, unit, flag, "")
                add(None, "root", (root,))
                expand(root)
    productions.cache_clear()
    return dag


def holes(tree, path=()):
    if isinstance(tree, Hole):
        yield path, tree
    else:
        for i, child in enumerate(tree[1:], 1):
            yield from holes(child, path + (i,))


def replace(tree, path, subtree):
    if not path:
        return subtree
    i, *rest = path
    return (*tree[:i], replace(tree[i], rest, subtree), *tree[i + 1 :])


class SpanMaster:
    def propose(self, seconds):
        """Solve the current cut master. Decode its integral AST as a search hint."""
        self.model.setParam("limits/time", self.model.getSolvingTime() + float(seconds))
        self.model.optimize()
        sol = self.model.getBestSol()
        if sol is None:
            return None
        selected = {i for i, z in self.z.items() if self.model.getSolVal(sol, z) > 0.5}
        edges = {self.dag.edges[i].parent: self.dag.edges[i] for i in selected}

        def decode(s):
            edge = edges[s]
            children = tuple(decode(c) for c in edge.children)
            return children[0] if s is None else (edge.op, *children)

        return selected, decode(None)

    def add_loss_cut(self, literals, block_ids, bound):
        """bound is a certified SUM loss for the union of disjoint atom blocks.

        literals maps global edge IDs to 0/1. Caller owns proof of this bound.
        Applicable only to the declared entire parameter domain.
        """
        import math
        from pyscipopt import SCIP_STAGE, quicksum

        ids = tuple(block_ids)
        if not ids or len(set(ids)) != len(ids) or any(i not in self.t for i in ids):
            raise ValueError("Invalid atom IDs")
        if any(i not in self.z or v not in (0, 1) for i, v in literals.items()):
            raise ValueError("Invalid production literal")
        b = float(bound)
        if not math.isfinite(b) or b < 0:
            raise ValueError("A cut needs a finite nonnegative bound")
        if Fraction(b) > bound:
            b = math.nextafter(b, 0.0)
        if self.model.getStage() != SCIP_STAGE.PROBLEM:
            self.model.freeTransform()
        mismatch = quicksum(1 - self.z[i] if v else self.z[i] for i, v in literals.items())
        return self.model.addCons(quicksum(self.t[i] for i in ids) >= b * (1 - mismatch))


def link_heap_hull(model, selectors, dag):
    """Disaggregate typed derivation flow by heap position, linking the MINLP y.

    Unary children in the MINLP occupy the right heap slot. Preorder grammar
    states can occur at multiple heap slots and must be lifted separately.
    """
    from pyscipopt import quicksum

    incoming, labels = defaultdict(list), defaultdict(list)
    agenda = {(1, None)}
    while agenda:
        following = set()
        for heap, state in sorted(agenda, key=lambda v: (v[0], repr(v[1]))):
            outgoing = []
            for eid in dag.outgoing[state]:
                edge = dag.edges[eid]
                z = model.addVar(name=f"typed_{heap}_{eid}", lb=0, ub=1)
                outgoing.append(z)
                if state is None:
                    positions = (heap,)
                else:
                    labels[heap, edge.op].append(z)
                    positions = (
                        (2 * heap, 2 * heap + 1) if len(edge.children) == 2 else (2 * heap + 1,)
                    )
                for pos, child in zip(positions, edge.children):
                    incoming[pos, child].append(z)
                    following.add((pos, child))
            model.addCons(
                quicksum(outgoing) == (1 if state is None else quicksum(incoming[heap, state]))
            )
        agenda = following
    for key, y in selectors.items():
        model.addCons(y == quicksum(labels[key]))


def build_span_master(grammar_dag, blocks, *, relax=False):
    from pyscipopt import Model, quicksum

    m = SpanMaster()
    m.dag = grammar_dag
    m.model = Model("typed_preorder_flow")
    m.model.hideOutput()
    m.blocks = tuple(tuple(b) for b in blocks)
    rows = [r for block in m.blocks for r in block]
    if any(not b for b in m.blocks) or len(rows) != len(set(rows)):
        raise ValueError("Atom blocks must be nonempty and disjoint")
    m.z = {
        i: m.model.addVar(name=f"z_{i}", vtype="C" if relax else "B", ub=1)
        for i in range(len(grammar_dag.edges))
    }
    incoming = defaultdict(list)
    for i, e in enumerate(grammar_dag.edges):
        for child in e.children:
            incoming[child].append(m.z[i])
    for state, ids in grammar_dag.outgoing.items():
        m.model.addCons(
            quicksum(m.z[i] for i in ids) == int(state is None) + quicksum(incoming[state])
        )
    m.t = {i: m.model.addVar(name=f"t_{i}", lb=0) for i in range(len(m.blocks))}
    m.model.setObjective(quicksum(m.t.values()), "minimize")
    return m


def independent_enumeration(dag, *, typed=False):
    """Enumerate AST shapes/labels first. Type-check bottom-up without flow states."""

    def label(op, u):
        return (op, u) if typed else op

    @lru_cache(None)
    def enum(n, d):
        if n == 1:
            return [((label(f"x{i}", u),), u, True) for i, u in enumerate(dag.var_units)] + [
                ((label("cst", u),), u, False) for u in dag.const_units
            ]
        result = []
        if d == 0:
            return result
        for op in dag.operators:
            if op in UNARY:
                for a, u, f in enum(n - 1, d - 1):
                    if op in ("sq", "sqrt"):
                        v = tuple(i * (2 if op == "sq" else Fraction(1, 2)) for i in u)
                    elif any(u):
                        continue
                    else:
                        v = u
                    result.append(((label(op, v), a), v, f))
            else:
                for k in range(1, n - 1):
                    for (a, u, f), (b, v, g) in product(enum(k, d - 1), enum(n - 1 - k, d - 1)):
                        if op in ("+", "-") and u != v:
                            continue
                        w = (
                            tuple(x + y if op == "*" else x - y for x, y in zip(u, v))
                            if op in ("*", "/")
                            else u
                        )
                        result.append(((label(op, w), a, b), w, f or g))
        return result

    return {
        t
        for n in range(1, min(dag.max_nodes, 2 ** (dag.max_depth + 1) - 1) + 1)
        for t, u, f in enum(n, dag.max_depth)
        if u == dag.target_unit and (f or not dag.require_var)
    }


def verify_hull_against_enumeration(grammar_dag, *, scip=False):
    expected = independent_enumeration(grammar_dag, typed=True)
    actual = set(grammar_dag.trees(typed=True))
    if scip:
        from pyscipopt import quicksum

        master = build_span_master(grammar_dag, [])
        model, found = master.model, set()
        while True:
            model.optimize()
            if model.getStatus() == "infeasible":
                break
            if model.getStatus() != "optimal":
                raise RuntimeError(model.getStatus())
            ids = [i for i, z in master.z.items() if model.getVal(z) > 0.5]
            edges = {grammar_dag.edges[i].parent: grammar_dag.edges[i] for i in ids}

            def decode(s):
                e = edges[s]
                children = tuple(decode(c) for c in e.children)
                return children[0] if s is None else ((e.op, s.unit), *children)

            found.add(decode(None))
            model.freeTransform()
            model.addCons(quicksum(master.z[i] for i in ids) <= len(ids) - 1)
        if found != actual:
            return {"valid": False, "scip_count": len(found)}
    return {
        "valid": actual == expected,
        "grammar_count": len(actual),
        "reference_count": len(expected),
    }
