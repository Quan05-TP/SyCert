"""Frozen synthetic families. Only Dataset is passed to a solver.

SI exponent order is kg, m, s, A, K, mol, cd. Generator version, PCG64
streams and family commitments are independent of sample count and noise.
Keep this module and grading outputs outside inference/training processes.
"""

import hashlib
import itertools
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

if __package__:
    from . import typed_grammar as tg
else:
    import typed_grammar as tg

VERSION = "joc-blind-2.1"
SIZES = (100, 1000, 10000)
NOISE = ("clean", "additive", "multiplicative", "outlier_5pct")
OPS = tg.BINARY + tg.UNARY
ZERO = (0,) * 7
LENGTH = (0, 1, 0, 0, 0, 0, 0)
SIGMA = 0.01


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _rng(*key):
    return np.random.Generator(np.random.PCG64(int(digest([VERSION, *key])[:32], 16)))


def _eval(t, X, k):
    op = t[0]
    if len(t) == 1:
        return k if op == "cst" else X[:, int(op[1:])]
    args = [_eval(c, X, k) for c in t[1:]]
    funcs = {"+": np.add, "-": np.subtract, "*": np.multiply, "/": np.divide, "sq": np.square}
    return (funcs[op] if op in funcs else getattr(np, op))(*args)


def _depth(t):
    return max((_depth(c) + 1 for c in t[1:]), default=0)


def _signature(t):
    # Ignore names, coefficient values, input permutation and commutative order.
    def canon(node, perm):
        op = node[0]
        if op.startswith("x"):
            return perm[int(op[1:])]
        kids = [canon(c, perm) for c in node[1:]]
        return (op, *sorted(kids, key=repr)) if op in ("+", "*") else (op, *kids)

    return min(repr(canon(t, order)) for order in itertools.permutations("abc"))


@lru_cache(None)
def _catalog(split="all"):
    bank, signatures = {}, set()
    probe = np.array(list(itertools.product([1.4, 1.6, 1.8], [0.91, 0.99, 1.07], [0.6, 0.75, 0.9])))
    a, b, c, k = (("x0",), ("x1",), ("x2",), ("cst",))
    for i in range(12 if split == "dev" else 36):
        group = "dev" if i < 12 else "blind"
        gen = _rng("family", i)
        depth = 2 + i % 4
        physical = i % 3 != 0
        scale = float(gen.uniform(0.52, 0.86))
        while True:
            base = ("/", a, b) if physical else (str(gen.choice(("+", "-", "*", "/"))), a, b)
            t = base
            while _depth(t) < depth:
                op = str(gen.choice(OPS))
                if op in tg.UNARY:
                    if (op, t[0]) in (
                        ("log", "exp"),
                        ("exp", "log"),
                        ("sqrt", "sq"),
                        ("sq", "sqrt"),
                    ):
                        continue
                    t = (op, t)
                else:
                    operand = (c, k, base)[int(gen.integers(3))]
                    if operand == t:
                        continue
                    t = (op, operand, t) if gen.integers(2) else (op, t, operand)
            # Some families have a common nonlinear scale in two subexpressions.
            if i % 6 == 5:
                op = str(gen.choice(("sin", "cos", "exp", "sqrt", "sq")))
                t = ("+", (op, ("*", k, base)), ("/", c, k))
                if depth == 5:
                    t = ("sqrt", t)
            with np.errstate(all="ignore"):
                v = _eval(t, probe, scale)
            sig = _signature(t)
            if sig not in signatures and np.all((v > 0.34) & (v < 20)) and np.ptp(v) > 0.025:
                break
        signatures.add(sig)
        # Drop unused columns so no feature name carries generator information.
        d = 3 if "'x2'" in repr(t) else 2
        units = (LENGTH, LENGTH, ZERO)[:d] if physical else ((),) * d
        target = ZERO if physical else ()
        commit = digest([VERSION, t, scale.hex(), units, target])
        bank[commit[:20]] = (group, t, scale, units, target, commit)
    if split != "dev" and digest([(k, v[-1]) for k, v in bank.items()]) != (
        "df07df10722c4276b1edf91de9fae3c748bcf65774ebdfcc265332e21699b379"
    ):
        raise ValueError("Frozen family commitments changed")
    return bank


def _entry(fid):
    dev = _catalog("dev")
    return dev[fid] if fid in dev else _catalog()[fid]


def family_ids(split):
    if split not in ("dev", "blind"):
        raise ValueError("Expected dev or blind")
    return tuple(
        fid
        for fid, entry in _catalog("dev" if split == "dev" else "all").items()
        if entry[0] == split
    )


@dataclass(frozen=True)
class Dataset:
    X: np.ndarray
    y: np.ndarray
    units: tuple
    target: tuple

    @property
    def columns(self):
        return [f"x{i}" for i in range(self.X.shape[1])]

    @property
    def sha256(self):
        h = hashlib.sha256(digest([self.X.shape, self.units, self.target]).encode())
        for a in (self.X, self.y):
            h.update(np.ascontiguousarray(a, dtype="<f8").tobytes())
        return h.hexdigest()


def dataset(fid, n=100, noise="clean", seed=42, *, stream="train"):
    if n not in SIZES or noise not in NOISE or stream not in ("train", "grade"):
        raise ValueError("Unknown sample design")
    _, tree, k, units, target, _ = _entry(fid)
    d = len(units)
    X = _rng(fid, seed, stream).uniform([1.4, 0.91, 0.6][:d], [1.8, 1.07, 0.9][:d], (n, d))
    y = _eval(tree, X, k)
    rng = _rng(fid, seed, stream, noise, n)
    if noise == "multiplicative":
        y = y * (1 + rng.normal(0, 0.05, n))
    elif noise in ("additive", "outlier_5pct"):
        eps = rng.normal(0, SIGMA, n)
        if noise == "outlier_5pct":
            eps[rng.choice(n, n // 20, replace=False)] *= 10
        y = y + eps
    if not np.isfinite(y).all():
        raise ArithmeticError("Frozen target is undefined on a sampled row")
    return Dataset(X, y, units, target)


def structure_recovered(fid, tree):
    """Grader only. Ordered operators/variable identities up to commutation.

    Fitted coefficient values are evaluated separately by clean-target risk.
    """

    def canonical(t):
        kids = [canonical(c) for c in t[1:]]
        return (t[0], *(sorted(kids, key=repr) if t[0] in ("+", "*") else kids))

    return tree is not None and canonical(tree) == canonical(_catalog()[fid][1])


def manifest(directory=None, *, sizes=SIZES, noises=NOISE, seed=42):
    """Freeze commitments and logical dataset hashes; optionally export anonymous arrays."""
    rows = []
    for fid, (split, _, _, _, _, commitment) in _catalog().items():
        for n, noise in itertools.product(sizes, noises):
            data = dataset(fid, n, noise, seed)
            row = dict(
                split=split,
                family=fid,
                commitment=commitment,
                n=n,
                noise=noise,
                seed=seed,
                sha256=data.sha256,
            )
            if directory is not None:
                folder = Path(directory) / split / fid
                folder.mkdir(parents=True, exist_ok=True)
                file = folder / f"{n}-{noise}-{seed}.npz"
                np.savez(
                    file,
                    **dict(zip(data.columns, data.X.T)),
                    y=data.y,
                    units=data.units,
                    target=data.target,
                )
                row["file_sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
            rows.append(row)
    out = dict(version=VERSION, datasets=rows, sha256=digest(rows))
    if directory is not None:
        (Path(directory) / "manifest.json").write_text(json.dumps(out, indent=2), encoding="utf8")
    return out


@lru_cache(4)
def _disk_manifest(directory):
    doc = json.loads((Path(directory) / "manifest.json").read_text(encoding="utf8"))
    if doc["version"] != VERSION or digest(doc["datasets"]) != doc["sha256"]:
        raise ValueError("Frozen manifest checksum mismatch")
    rows = {(r["family"], r["n"], r["noise"], r["seed"]): r for r in doc["datasets"]}
    if len(rows) != len(doc["datasets"]):
        raise ValueError("Duplicate dataset key")
    return rows


def load_frozen(directory, fid, n, noise, seed):
    row = _disk_manifest(directory)[fid, n, noise, seed]
    split, _, _, units, target, commitment = _entry(fid)
    if row["split"] != split or row["commitment"] != commitment:
        raise ValueError("Frozen family commitment mismatch")
    file = Path(directory) / split / fid / f"{n}-{noise}-{seed}.npz"
    if hashlib.sha256(file.read_bytes()).hexdigest() != row["file_sha256"]:
        raise ValueError("Frozen file checksum mismatch")
    with np.load(file, allow_pickle=False) as data:
        columns = [f"x{i}" for i in range(len(units))]
        if (
            set(data) != {*columns, "y", "units", "target"}
            or data["units"].tolist() != list(map(list, units))
            or data["target"].tolist() != list(target)
        ):
            raise ValueError("Frozen anonymous schema mismatch")
        sample = Dataset(np.column_stack([data[c] for c in columns]), data["y"], units, target)
    if sample.sha256 != row["sha256"] or sample.y.shape != (n,):
        raise ValueError("Frozen observation checksum mismatch")
    return sample


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(manifest(parser.parse_args().directory)["sha256"])
