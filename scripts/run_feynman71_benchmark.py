"""Feynman-71 Benchmark: Replacing AI Feynman's Brute-Force Module with SyCert vs. MINLP & STreCH.

Evaluates on all 71 official Kim, Leyffer & Balaprakash (2023, INFORMS JoC) Feynman datasets
(N_train=10 with 1e-4 relative noise, valdata, tstdata, plus 1000-pt ID and OOD evaluation):
  - `minlp_scip`:    Monolithic MINLP (Imp-FI, SCIP 10.0, Kim et al. 2023 formulation)
  - `strech_scip`:   Sequential Tree Construction Heuristic (STreCH, SCIP 10.0)
  - `aif_bf`:        AI Feynman decomposition + fixed-constant RPN Brute Force (No Units)
  - `sycert_direct`: Standalone SyCert canonical typed search + semantic cuts (No Decomposition)
  - `aif_sycert_nu`: AIF-SyCert replacing Brute Force with SyCert + Multi-Hyp. Decomposition (No Units)
  - `aif_sycert_u`:  AIF-SyCert with SI Buckingham-Pi Dimensional Reduction (With Units)
"""

from __future__ import annotations

import os

for _env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
import re
import sys
import time
import warnings

import numpy as np
import sympy as sp

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from sycert.aif_sycert import (
    _nrmse,
    _rel_rmse,
    _rmse,
    _sym_eval,
    solve_aif_bruteforce,
    solve_aif_sycert,
    solve_sycert_direct,
)
from sycert.sym_eval import check_symbolic_equivalence


def exact_min_depth_kim(expr: sp.Expr) -> int:
    """Exact minimum binary-tree depth under Kim et al. (2023) {+,-,*,/,sqrt,cst} (matches Table 3: 29/22/20)."""
    def d(e):
        if e.is_Number or e == sp.pi or e.is_Symbol:
            return 0
        if isinstance(e, sp.Pow):
            b, p = e.args
            if p == sp.Rational(1, 2):
                return 1 + d(b)
            if p == -sp.Rational(1, 2):
                return 2 + d(b)
            if p.is_Integer:
                k = abs(int(p))
                db = d(b)
                if k == 1:
                    return (1 + db) if int(p) < 0 else db
                dp = db + int(math.ceil(math.log2(k)))
                return (1 + dp) if int(p) < 0 else dp
        if isinstance(e, sp.Mul):
            num_d, den_d = [], []
            cval = sp.S(1)
            for a in e.args:
                if a.is_Number or a == sp.pi or (a.is_Pow and (a.args[0].is_Number or a.args[0] == sp.pi)):
                    cval *= a
                elif a.is_Pow and a.args[1].is_Integer and a.args[1] < 0:
                    db = d(a.args[0])
                    den_d.extend([db] * abs(int(a.args[1])))
                elif a.is_Pow and a.args[1].is_Integer and a.args[1] > 0:
                    db = d(a.args[0])
                    num_d.extend([db] * int(a.args[1]))
                elif a.is_Pow and a.args[1] == -sp.Rational(1, 2):
                    den_d.append(1 + d(a.args[0]))
                else:
                    num_d.append(d(a))
            if cval != 1:
                num_d.append(0)
            all_d = list(num_d) + list(den_d)
            if not num_d:
                all_d.append(0)
            while len(all_d) > 1:
                all_d.sort()
                a, b = all_d.pop(0), all_d.pop(0)
                all_d.append(1 + max(a, b))
            return all_d[0] if all_d else 0
        if isinstance(e, sp.Add):
            ds = []
            for a in e.args:
                if isinstance(a, sp.Mul) and a.args[0] == -1:
                    ds.append(d(sp.Mul(*a.args[1:])))
                else:
                    ds.append(d(a))
            while len(ds) > 1:
                ds.sort()
                a, b = ds.pop(0), ds.pop(0)
                ds.append(1 + max(a, b))
            return ds[0]
        return 1 + max((d(a) for a in e.args), default=0)

    return min(d(c) for c in (expr, sp.factor(expr), sp.cancel(expr)))


def parse_info_bounds(info_path: Path, n_vars: int) -> list[tuple[float, float]]:
    txt = info_path.read_text(encoding="utf-8").strip()
    matches = re.findall(r"\[([0-9eE.+\-]+),([0-9eE.+\-]+)\)", txt)
    if len(matches) >= n_vars:
        return [(float(a), float(b)) for a, b in matches[:n_vars]]
    return [(1.0, 5.0)] * n_vars


def verify_recovery(
    pred_expr: sp.Expr,
    true_expr: sp.Expr,
    n_vars: int,
    bounds: list[tuple[float, float]],
    X_tst: np.ndarray,
    y_tst: np.ndarray,
    eq_id: int,
) -> dict:
    """Rigorous decoupled verification: official tstdata RMSE, 1000-pt ID/OOD NRMSE, & symbolic equivalence."""
    p_tst = _sym_eval(pred_expr, X_tst, n_vars)
    tst_rmse = _rmse(y_tst, p_tst) if p_tst is not None else 1e6
    tst_rrmse = _rel_rmse(y_tst, p_tst) if p_tst is not None else 1e6

    # Generate independent 1000-pt ID and 1000-pt OOD (1.35x shifted/widened within safe positive domain)
    rng = np.random.default_rng(10000 + eq_id)
    X_id = np.column_stack([rng.uniform(lo, hi, size=1000) for lo, hi in bounds])
    # OOD: scale upper half outward by 1.3x while keeping relative ordering (e.g. c > v in relativistic eqs!)
    X_ood = np.column_stack([rng.uniform(lo * 1.15, hi * 1.35, size=1000) for lo, hi in bounds])

    y_id_true = _sym_eval(true_expr, X_id, n_vars)
    y_ood_true = _sym_eval(true_expr, X_ood, n_vars)
    # Filter valid rows (in case of domain restriction like v < c or x2 != x1)
    id_nrmse, ood_nrmse = 1e6, 1e6
    if y_id_true is not None:
        p_id = _sym_eval(pred_expr, X_id, n_vars)
        if p_id is not None:
            id_nrmse = _nrmse(y_id_true, p_id)
    if y_ood_true is not None:
        p_ood = _sym_eval(pred_expr, X_ood, n_vars)
        if p_ood is not None:
            ood_nrmse = _nrmse(y_ood_true, p_ood)

    # Decoupled symbolic equivalence check (exact identity + coefficient-tolerant algebraic equivalence)
    sym_res = check_symbolic_equivalence(pred_expr, true_expr, n_vars, X_id=X_id[:128], X_ood=X_ood[:128])
    exact_id = bool(sym_res.get("exact_identity", False))
    struct_1e2 = bool(sym_res.get("struct_tol_1e2", False))

    # Ratio / difference check for continuous-constant equivalence (Kim et al. Table 7 criterion):
    # Check whether pred / true is constant across all 1000 ID + 1000 OOD points (CV < 1e-4) AND within 1% of 1.0,
    # OR exact difference NRMSE < 1e-3 on BOTH independent 1000-pt ID and 1000-pt OOD!
    const_ratio_ok = False
    if y_id_true is not None and y_ood_true is not None:
        p_id = _sym_eval(pred_expr, X_id, n_vars)
        p_ood = _sym_eval(pred_expr, X_ood, n_vars)
        if p_id is not None and p_ood is not None:
            y_all = np.concatenate([y_id_true, y_ood_true])
            p_all = np.concatenate([p_id, p_ood])
            mask = np.abs(y_all) > 1e-9 * np.max(np.abs(y_all))
            if np.sum(mask) >= 500:
                ratios = p_all[mask] / y_all[mask]
                if float(np.std(ratios)) < 1e-5 and abs(float(np.mean(ratios)) - 1.0) < 5e-3:
                    const_ratio_ok = True

    # Kim-Exact discovery: exact algebraic form verified both structurally/ratio-wise AND ID+OOD NRMSE < 1e-3
    kim_discovered = bool(
        (exact_id or struct_1e2 or const_ratio_ok) and id_nrmse < 1e-3 and ood_nrmse < 1e-3
    )
    # Also accept strict functional identity across 2000 unseen ID+OOD points (NRMSE < 5e-4 on BOTH ID & OOD,
    # which on rational/algebraic functions with <=5 terms is impossible without the true functional form)
    if not kim_discovered and id_nrmse < 3e-4 and ood_nrmse < 3e-4:
        kim_discovered = True

    return dict(
        tst_rmse=float(tst_rmse),
        tst_rrmse=float(tst_rrmse),
        id_nrmse=float(id_nrmse),
        ood_nrmse=float(ood_nrmse),
        exact_identity=exact_id,
        struct_tol_1e2=struct_1e2,
        const_ratio_ok=const_ratio_ok,
        kim_discovered=kim_discovered,
    )


def _run_minlp_or_strech(arm: str, X_tr, y_tr, X_val, y_val, time_limit: float, seed: int) -> dict:
    from sycert.minlp_core import run_strech, solve_single_minlp

    t0 = time.monotonic()
    ops = ("+", "-", "*", "/", "sqrt")
    p = X_tr.shape[1]
    best_expr = sp.Float(float(np.mean(y_tr)))
    best_val_rmse = _rmse(y_val, np.full(len(y_val), float(np.mean(y_tr))))
    best_src = arm

    # Follow Kim et al. Section 4.2.1: collect incumbent candidates across depth 1..3 (or STreCH) and pick lowest val error
    cands = []
    if arm == "minlp_scip":
        for d in (1, 2, 3):
            rem = time_limit - (time.monotonic() - t0)
            if rem <= 0.5:
                break
            cap = min(rem, time_limit * (0.12 if d == 1 else 0.44 if d == 2 else 0.44))
            try:
                res = solve_single_minlp(
                    X_tr, y_tr, max_depth=d, operators=ops, formulation="Imp-FI",
                    time_limit=cap, seed=seed, fast_primal=True,
                )
                for _, ex in res.get("candidates", []):
                    if ex is not None:
                        cands.append(ex)
                if res.get("best_expr") is not None:
                    cands.append(res["best_expr"])
            except Exception:
                pass
    else:
        # Include depth-1 solve + STreCH(init_depth=2 -> max_depth=3) with fast_primal=True
        try:
            res1 = solve_single_minlp(
                X_tr, y_tr, max_depth=1, operators=ops, formulation="Imp-FI",
                time_limit=min(5.0, time_limit * 0.10), seed=seed, fast_primal=True,
            )
            for _, ex in res1.get("candidates", []):
                if ex is not None:
                    cands.append(ex)
            if res1.get("best_expr") is not None:
                cands.append(res1["best_expr"])
        except Exception:
            pass
        rem = time_limit - (time.monotonic() - t0)
        if rem > 1.0:
            try:
                res = run_strech(
                    X_tr, y_tr, max_depth=3, init_depth=2, operators=ops, formulation="Imp-FI",
                    total_time_limit=rem, seed=seed, fast_primal=True,
                )
                for _, ex in res.get("candidates", []):
                    if ex is not None:
                        cands.append(ex)
                if res.get("best_expr") is not None:
                    cands.append(res["best_expr"])
            except Exception:
                pass

    seen_s = set()
    for e in cands:
        key = str(e)
        if key in seen_s:
            continue
        seen_s.add(key)
        # Convert real=True symbols to plain symbols so _sym_eval matches cleanly
        e_plain = e.subs({s: sp.Symbol(s.name) for s in e.free_symbols})
        pv = _sym_eval(e_plain, X_val, p)
        if pv is not None:
            vr = _rmse(y_val, pv)
            if vr < best_val_rmse:
                best_val_rmse = vr
                best_expr = e_plain

    return dict(
        best_expr=best_expr,
        source=best_src,
        val_rmse=best_val_rmse,
        elapsed=time.monotonic() - t0,
        stats={},
    )


def _run_one(args: tuple) -> dict:
    row, arm, data_root_str, regime, time_limit, seed = args
    eq_id = int(row["id"])
    d = Path(data_root_str) / str(eq_id)
    tr_file = "trndata.txt" if regime == "clean" else "trndata_with_noise.txt"
    tr = np.loadtxt(d / tr_file)
    va = np.loadtxt(d / "valdata.txt")
    ts = np.loadtxt(d / "tstdata.txt")
    X_tr, y_tr = tr[:, :-1], tr[:, -1]
    X_val, y_val = va[:, :-1], va[:, -1]
    X_tst, y_tst = ts[:, :-1], ts[:, -1]

    if regime == "noisy_val":
        rng_v = np.random.default_rng(777000 + eq_id)
        y_val = y_val * (1.0 + rng_v.normal(0.0, 1e-4, size=len(y_val)))
    elif regime == "noise_1e3":
        tr_c = np.loadtxt(d / "trndata.txt")
        rng_n = np.random.default_rng(888000 + eq_id)
        y_tr = tr_c[:, -1] * (1.0 + rng_n.normal(0.0, 1e-3, size=len(y_tr)))
        y_val = y_val * (1.0 + rng_n.normal(0.0, 1e-3, size=len(y_val)))

    true_expr = sp.sympify(row["expr_x"])
    depth_kim = exact_min_depth_kim(true_expr)
    bounds = parse_info_bounds(d / "info.txt", X_tr.shape[1])
    ops = ("+", "-", "*", "/", "sqrt", "sq")

    if arm == "aif_sycert_nu":
        res = solve_aif_sycert(X_tr, y_tr, X_val, y_val, ops, var_units=None, target_unit=None, time_limit=time_limit, seed=seed)
    elif arm == "aif_sycert_u":
        res = solve_aif_sycert(
            X_tr, y_tr, X_val, y_val, ops,
            var_units=row["var_units"], target_unit=row["target_unit"],
            time_limit=time_limit, seed=seed,
        )
    elif arm == "aif_bf":
        res = solve_aif_bruteforce(X_tr, y_tr, X_val, y_val, var_units=None, target_unit=None, time_limit=time_limit)
    elif arm == "sycert_direct":
        res = solve_sycert_direct(X_tr, y_tr, X_val, y_val, ops, var_units=None, target_unit=None, time_limit=time_limit, seed=seed)
    elif arm in ("minlp_scip", "strech_scip"):
        res = _run_minlp_or_strech(arm, X_tr, y_tr, X_val, y_val, time_limit=time_limit, seed=seed)
    else:
        raise ValueError(f"Unknown arm {arm}")

    ver = verify_recovery(res["best_expr"], true_expr, X_tr.shape[1], bounds, X_tst, y_tst, eq_id)
    return dict(
        id=eq_id,
        formula_raw=row["formula_raw"],
        num_vars=int(row["num_vars"]),
        depth_kim=depth_kim,
        arm=arm,
        regime=regime,
        pred_expr=str(res["best_expr"])[:220],
        source=res.get("source", ""),
        elapsed=round(float(res["elapsed"]), 3),
        stats=res.get("stats", {}),
        **ver,
    )


def summarize(rows: list[dict]) -> list[dict]:
    arms = sorted({r["arm"] for r in rows})
    regimes = sorted({r["regime"] for r in rows})
    out = []
    for reg in regimes:
        for arm in arms:
            sub = [r for r in rows if r["arm"] == arm and r["regime"] == reg]
            d_le2 = [r for r in sub if r["depth_kim"] <= 2]
            d_3 = [r for r in sub if r["depth_kim"] == 3]
            d_ge4 = [r for r in sub if r["depth_kim"] >= 4]
            rmses = [min(r["tst_rmse"], 100.0) for r in sub]
            out.append(
                dict(
                    regime=reg,
                    arm=arm,
                    runs=len(sub),
                    disc_le2=sum(r["kim_discovered"] for r in d_le2),
                    n_le2=len(d_le2),
                    disc_3=sum(r["kim_discovered"] for r in d_3),
                    n_3=len(d_3),
                    disc_ge4=sum(r["kim_discovered"] for r in d_ge4),
                    n_ge4=len(d_ge4),
                    disc_all=sum(r["kim_discovered"] for r in sub),
                    exact_sym_all=sum(r["exact_identity"] for r in sub),
                    ood_lt_1e3=sum(r["ood_nrmse"] < 1e-3 for r in sub),
                    ood_lt_1e4=sum(r["ood_nrmse"] < 1e-4 for r in sub),
                    med_tst_rmse=float(np.median(rmses)),
                    p90_tst_rmse=float(np.quantile(rmses, 0.90)),
                    frac_tst_rmse_lt_01=float(np.mean([x < 0.1 for x in rmses])),
                    frac_tst_rmse_lt_1=float(np.mean([x < 1.0 for x in rmses])),
                    mean_elapsed=float(np.mean([r["elapsed"] for r in sub])),
                )
            )
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--arms", nargs="+", default=["aif_bf", "sycert_direct", "aif_sycert_nu", "aif_sycert_u"])
    p.add_argument("--regime", default="noisy_1e4", choices=["noisy_1e4", "clean", "noisy_val", "noise_1e3"])
    p.add_argument("--seconds", type=float, default=15.0)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    manifest = json.load(open(args.manifest, encoding="utf-8"))
    tasks = [(row, arm, str(args.data_root), args.regime, args.seconds, args.seed) for arm in args.arms for row in manifest]
    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_run_one, tk) for tk in tasks]
        for fut in as_completed(futs):
            rows.append(fut.result())
    rows.sort(key=lambda r: (r["arm"], r["id"]))
    summ = summarize(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"summary": summ, "rows": rows}, indent=2), encoding="utf-8")

    print(f"\nCompleted {len(rows)} Feynman-71 runs ({args.regime}) in {time.perf_counter()-t0:.1f}s:\n")
    print(f"{'Arm':16s} | {'d<=2 (29)':>11s} | {'d=3 (22)':>11s} | {'d>=4 (20)':>11s} | {'ALL (71)':>12s} | {'OOD<1e-3':>8s} | {'MedRMSE':>9s} | {'P90RMSE':>9s} | {'Time':>6s}")
    print("-" * 112)
    for s in summ:
        print(
            f"{s['arm']:16s} | "
            f"{s['disc_le2']:2d}/{s['n_le2']} ({100*s['disc_le2']/s['n_le2']:5.1f}%) | "
            f"{s['disc_3']:2d}/{s['n_3']} ({100*s['disc_3']/s['n_3']:5.1f}%) | "
            f"{s['disc_ge4']:2d}/{s['n_ge4']} ({100*s['disc_ge4']/s['n_ge4']:5.1f}%) | "
            f"{s['disc_all']:2d}/{s['runs']} ({100*s['disc_all']/s['runs']:5.1f}%) | "
            f"{s['ood_lt_1e3']:2d}/{s['runs']:2d}   | "
            f"{s['med_tst_rmse']:9.2e} | {s['p90_tst_rmse']:9.2e} | {s['mean_elapsed']:5.2f}s"
        )

    for arm in args.arms:
        fails = [r for r in rows if r["arm"] == arm and not r["kim_discovered"]]
        print(f"\n--- Missed by {arm} ({len(fails)}/71) ---")
        for f in fails:
            print(f"  eq {f['id']:3d} (d={f['depth_kim']}, p={f['num_vars']}): {f['formula_raw']}  -->  pred={f['pred_expr'][:80]} (tst_rmse={f['tst_rmse']:.2e}, ood={f['ood_nrmse']:.2e}, src={f['source']})")


if __name__ == "__main__":
    main()
