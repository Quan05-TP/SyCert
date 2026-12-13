"""Reproducible official-protocol benchmark suite for QIP-SyCert (icml-qip branch).

Runs four studies under a single unified, zero-LLM, zero-units engine:
  1. LLM-SRBench (ICML 2025 Oral, 240 tasks): SymPy algebraic & skeleton symbolic equivalence
     (SymAcc), Strict ID+OOD generalization, ACC_0.1 ID/OOD, and Zhang-Shasha NED.
  2. SRSD-Feynman 120 (+2 Dummy) official Matsubara et al. protocol: exact recovery, R^2>0.999,
     Zhang-Shasha Normalized Edit Distance (NED), and Gaussian observation noise sweep (0%, 0.1%, 1%).
  3. Controlled 5-Module Ablation across SRSD-120 (120 tasks) + LLM-SRBench (240 tasks) at identical
     12s per-task budget (Full vs w/o Scale-Equiv, w/o Quotient-Peeling, w/o CWB-IRL1, w/o VarPro).
  4. ODEBench-63 official noisy-trajectory protocol (0%, 1%, 5% state noise, NO true derivatives):
     Weak-QIP-SyCert vs Finite-Difference SINDy (FD-STLSQ) on ODEFormer re-integrated trajectory R^2.
"""

from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time
import types
import warnings

import h5py
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
import sympy as sp

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from sycert.qip_sycert import calc_nrmse, safe_sym_eval, solve_qip_sycert
from sycert.sr_metrics import (
    normalized_edit_distance,
    parse_llmsr_true_expr,
    symbolic_equivalence_check,
)
from sycert.weak_sindy import (
    evaluate_ode_trajectory_r2,
    solve_ode_trajectory_fd_sindy,
    solve_ode_trajectory_weak_qip,
)


def _stub_srsd_optional_deps():
    for mod_name in ("graphviz", "torchdistill", "torchdistill.common", "torchdistill.common.file_util"):
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            if mod_name.endswith("file_util"):
                m.make_parent_dirs = lambda p: Path(p).parent.mkdir(parents=True, exist_ok=True)
            sys.modules[mod_name] = m


LLMSR_SPLITS = [
    ("lsr_transform", "lsr_transform", "lsr_transform-00000-of-00001.parquet"),
    ("lsr_synth_bio", "lsr_synth/bio_pop_growth", "lsr_synth_bio_pop_growth-00000-of-00001.parquet"),
    ("lsr_synth_chem", "lsr_synth/chem_react", "lsr_synth_chem_react-00000-of-00001.parquet"),
    ("lsr_synth_matsci", "lsr_synth/matsci", "lsr_synth_matsci-00000-of-00001.parquet"),
    ("lsr_synth_phys", "lsr_synth/phys_osc", "lsr_synth_phys_osc-00000-of-00001.parquet"),
]

ABLATION_ARMS = [
    ("full", dict(use_scale_equivariance=True, use_quotient_peeling=True, use_cwb_irl1=True, use_varpro=True)),
    ("no_scale", dict(use_scale_equivariance=False, use_quotient_peeling=True, use_cwb_irl1=True, use_varpro=True)),
    ("no_peel", dict(use_scale_equivariance=True, use_quotient_peeling=False, use_cwb_irl1=True, use_varpro=True)),
    ("no_irl1", dict(use_scale_equivariance=True, use_quotient_peeling=True, use_cwb_irl1=False, use_varpro=True)),
    ("no_varpro", dict(use_scale_equivariance=True, use_quotient_peeling=True, use_cwb_irl1=True, use_varpro=False)),
]


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray | None) -> float:
    if y_pred is None or not np.all(np.isfinite(y_pred)):
        return -1.0
    ss_res = float(np.sum((y_pred - y_true) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot < 1e-30:
        return 1.0 if ss_res < 1e-12 else -1.0
    return max(-1.0, min(1.0, 1.0 - ss_res / ss_tot))


# ------------------------------------------------------------------------------
# Worker 1: LLM-SRBench (Full + Ablation + Official Symbolic Equivalence Audit)
# ------------------------------------------------------------------------------
def _worker_llmsr(job: dict) -> dict:
    rng = np.random.default_rng(10000 + job["idx"])
    try:
        with h5py.File(job["h5_path"], "r") as f:
            grp = f[job["h5_group"]][job["name"]]
            tr_all = np.asarray(grp["train"], dtype=float)
            id_tst = np.asarray(grp["test"], dtype=float)
            ood_tst = np.asarray(grp["ood_test"], dtype=float) if "ood_test" in grp else None

        tr_all = tr_all[np.all(np.isfinite(tr_all), axis=1)]
        n_tot = len(tr_all)
        perm = rng.permutation(n_tot)
        n_cut = int(0.8 * n_tot)
        tr_pool = tr_all[perm[:n_cut]]
        va_pool = tr_all[perm[n_cut:]]
        n_tr = min(256, len(tr_pool))
        n_va = min(128, len(va_pool))
        X_tr, y_tr = tr_pool[:n_tr, 1:], tr_pool[:n_tr, 0]
        X_val, y_val = va_pool[:n_va, 1:], va_pool[:n_va, 0]

        t0 = time.monotonic()
        res = solve_qip_sycert(
            X_tr, y_tr, X_val, y_val,
            time_limit=job["time_limit"],
            seed=42,
            **job["flags"],
        )
        elapsed = time.monotonic() - t0
        pred_expr = res["best_expr"]

        id_tst = id_tst[np.all(np.isfinite(id_tst), axis=1)]
        p_id = safe_sym_eval(pred_expr, id_tst[:, 1:], id_tst.shape[1] - 1)
        id_nrmse = calc_nrmse(id_tst[:, 0], p_id) if p_id is not None else 1e6

        ood_nrmse = None
        if ood_tst is not None:
            ood_tst = ood_tst[np.all(np.isfinite(ood_tst), axis=1)]
            p_ood = safe_sym_eval(pred_expr, ood_tst[:, 1:], ood_tst.shape[1] - 1)
            ood_nrmse = calc_nrmse(ood_tst[:, 0], p_ood) if p_ood is not None else 1e6

        true_sym = parse_llmsr_true_expr(job["expression"], job["input_symbols"])
        sym_audit = symbolic_equivalence_check(
            pred_expr, true_sym, X_tr.shape[1],
            id_nrmse=id_nrmse, ood_nrmse=ood_nrmse,
        )

        return dict(
            arm=job["arm"],
            sub=job["split"],
            name=job["name"],
            n_vars=int(X_tr.shape[1]),
            id_nrmse=float(min(id_nrmse, 1e6)),
            ood_nrmse=float(min(ood_nrmse, 1e6)) if ood_nrmse is not None else None,
            strict_num=bool(id_nrmse < 1e-4 and (ood_nrmse is None or ood_nrmse < 1e-3)),
            id_1e3=bool(id_nrmse < 1e-3),
            acc_01_id=bool(id_nrmse < 0.1),
            acc_01_ood=bool(ood_nrmse < 0.1) if ood_nrmse is not None else None,
            sym_exact=bool(sym_audit["sym_exact_algebraic"]),
            sym_skel=bool(sym_audit["sym_skeleton_match"]),
            sym_reason=sym_audit["reason"],
            ned=float(sym_audit["ned"]),
            source=res["source"],
            elapsed=round(elapsed, 2),
            true_expr=job["expression"],
            pred_expr=str(pred_expr),
        )
    except Exception as exc:
        return dict(
            arm=job["arm"], sub=job["split"], name=job["name"], n_vars=0,
            id_nrmse=1e6, ood_nrmse=1e6, strict_num=False, id_1e3=False,
            acc_01_id=False, acc_01_ood=False, sym_exact=False, sym_skel=False,
            sym_reason="exc", ned=1.0, source="exc", elapsed=0.0,
            true_expr=job["expression"], pred_expr=f"EXC: {str(exc)[:120]}",
        )


# ------------------------------------------------------------------------------
# Worker 2: SRSD-120 (+Dummy, Noise Curve 0%/0.1%/1%, Zhang-Shasha NED, Ablations)
# ------------------------------------------------------------------------------
def _worker_srsd(job: dict) -> dict:
    _stub_srsd_optional_deps()
    if job["srsd_dir"] not in sys.path:
        sys.path.insert(0, job["srsd_dir"])
    from datasets.feynman import FEYNMAN_EQUATION_CLASS_DICT

    rng = np.random.default_rng(2026 + int(job["idx"]))
    try:
        np.random.seed(2026 + int(job["idx"]))
        eq_obj = FEYNMAN_EQUATION_CLASS_DICT[job["name"]]()
        arr = eq_obj.create_dataset(320)
        if arr is None or len(arr) < 80:
            return dict(
                arm=job["arm"], noise=job["noise"], add_dummy=job["add_dummy"],
                sub=job["sub"], name=job["name"], ok=False, r2_999=False,
                sym_exact=False, ned=1.0, tst_nrmse=1e6, elapsed=0.0,
            )
        X_all, y_clean = arr[:, :-1], arr[:, -1]
        true_expr = eq_obj.sympy_eq.subs({s: sp.Symbol(s.name) for s in eq_obj.sympy_eq.free_symbols})
        if job["add_dummy"]:
            d1 = 10.0 ** rng.uniform(-1.0, 2.0, size=len(X_all))
            d2 = 10.0 ** rng.uniform(-2.0, 1.0, size=len(X_all))
            X_all = np.column_stack([X_all, d1, d2])

        X_tr, y_tr_clean = X_all[:60], y_clean[:60]
        X_val, y_val_clean = X_all[60:120], y_clean[60:120]
        X_tst, y_tst_clean = X_all[120:], y_clean[120:]

        noise = float(job["noise"])
        if noise > 0.0:
            rms_y = max(float(np.sqrt(np.mean(y_tr_clean ** 2))), 1e-30)
            y_tr = y_tr_clean + rng.normal(0.0, noise * rms_y, size=len(y_tr_clean))
            y_val = y_val_clean + rng.normal(0.0, noise * rms_y, size=len(y_val_clean))
        else:
            y_tr, y_val = y_tr_clean, y_val_clean

        t0 = time.monotonic()
        res = solve_qip_sycert(
            X_tr, y_tr, X_val, y_val,
            time_limit=job["time_limit"],
            seed=42,
            **job["flags"],
        )
        elapsed = time.monotonic() - t0
        pred_expr = res["best_expr"]

        p_tst = safe_sym_eval(pred_expr, X_tst, X_tst.shape[1])
        tst_nrmse = calc_nrmse(y_tst_clean, p_tst) if p_tst is not None else 1e6
        r2 = _r2_score(y_tst_clean, p_tst)
        ned = normalized_edit_distance(pred_expr, true_expr)
        sym_chk = symbolic_equivalence_check(pred_expr, true_expr, X_tr.shape[1], id_nrmse=tst_nrmse)
        exact_thr = 1e-4 if noise == 0.0 else max(1e-4, 3.0 * noise)

        return dict(
            arm=job["arm"],
            noise=noise,
            add_dummy=bool(job["add_dummy"]),
            sub=job["sub"],
            name=job["name"],
            ok=bool(tst_nrmse < exact_thr),
            strict_1e4=bool(tst_nrmse < 1e-4),
            r2_999=bool(r2 > 0.999),
            r2=float(r2),
            sym_exact=bool(sym_chk["sym_exact_algebraic"]),
            ned=float(ned),
            tst_nrmse=float(min(tst_nrmse, 1e6)),
            source=res["source"],
            elapsed=round(elapsed, 2),
            true_expr=str(true_expr),
            pred_expr=str(pred_expr),
        )
    except Exception:
        return dict(
            arm=job["arm"], noise=job["noise"], add_dummy=job["add_dummy"],
            sub=job["sub"], name=job["name"], ok=False, strict_1e4=False,
            r2_999=False, r2=-1.0, sym_exact=False, ned=1.0, tst_nrmse=1e6, elapsed=0.0,
        )


# ------------------------------------------------------------------------------
# Worker 3: ODEBench-63 Official Noisy-Trajectory Protocol (0%, 1%, 5% state noise)
# ------------------------------------------------------------------------------
def _simulate_odebench_system(eq: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[sp.Expr]] | None:
    """Integrate an ODEBench system from its official initial condition to generate a clean trajectory."""
    dim = int(eq["dim"])
    syms = [sp.Symbol(f"x{j}") for j in range(dim)]
    subs_map = {sp.Symbol(f"x_{j}"): syms[j] for j in range(dim)}
    # Also handle consts substituted directly via strogatz_equations.py string format
    expr_list = []
    for raw_s in eq["eq_strs"]:
        e = sp.sympify(raw_s).subs(subs_map)
        expr_list.append(e)
    fns = [sp.lambdify(syms, e, "numpy") for e in expr_list]

    def _run_sim(T: float):
        t_eval = np.linspace(0.0, T, 260)
        t_dead = time.monotonic() + 0.8
        call_cnt = [0]

        def rhs(_t, s):
            call_cnt[0] += 1
            if call_cnt[0] > 8000 or (call_cnt[0] % 256 == 0 and time.monotonic() > t_dead):
                raise RuntimeError("sim_limit")
            if np.any(~np.isfinite(s)) or np.max(np.abs(s)) > 1e5:
                raise RuntimeError("sim_blowup")
            with np.errstate(all="ignore"):
                out = np.asarray([float(fn(*s)) for fn in fns], dtype=float)
            if not np.all(np.isfinite(out)) or np.max(np.abs(out)) > 1e6:
                raise RuntimeError("sim_blowup")
            return out

        sol = solve_ivp(rhs, (0.0, T), x0, t_eval=t_eval, method="RK45", rtol=1e-7, atol=1e-9)
        if sol.success and sol.y.shape == (dim, len(t_eval)) and np.all(np.isfinite(sol.y)):
            X = sol.y.T
            if float(np.max(np.abs(X))) < 1e5 and float(np.max(np.std(X, axis=0))) > 1e-4:
                return t_eval, x0, X, expr_list
        return None

    x0 = np.asarray([float(v) for v in eq["init"]], dtype=float)
    for T in (10.0, 5.0, 2.0, 1.0):
        try:
            got = _run_sim(T)
            if got is not None:
                return got
        except Exception:
            continue
    return None


def _worker_ode_traj(job: dict) -> dict:
    sim = _simulate_odebench_system(job["eq"])
    if sim is None:
        return dict(id=job["eq"]["id"], dim=job["eq"]["dim"], noise=job["noise"], valid=False)
    t_eval, x0, X_clean, true_exprs = sim
    noise = float(job["noise"])
    rng = np.random.default_rng(5000 + int(job["eq"]["id"]) * 17 + int(round(noise * 1000)))
    if noise > 0.0:
        sig = noise * np.maximum(np.std(X_clean, axis=0, keepdims=True), 1e-6)
        X_obs = X_clean + rng.normal(0.0, sig, size=X_clean.shape)
    else:
        X_obs = X_clean.copy()

    res_weak = solve_ode_trajectory_weak_qip(t_eval, X_obs, time_limit_per_dim=4.5, seed=42)
    ev_weak = evaluate_ode_trajectory_r2(res_weak["exprs"], true_exprs, t_eval, x0, X_clean)

    res_fd = solve_ode_trajectory_fd_sindy(t_eval, X_obs)
    ev_fd = evaluate_ode_trajectory_r2(res_fd["exprs"], true_exprs, t_eval, x0, X_clean)

    return dict(
        id=job["eq"]["id"],
        dim=int(job["eq"]["dim"]),
        noise=noise,
        valid=True,
        weak_r2=ev_weak["traj_r2"],
        weak_r2_99=ev_weak["r2_gt_099"],
        weak_r2_90=ev_weak["r2_gt_090"],
        weak_rhs_nrmse=ev_weak["mean_rhs_nrmse"],
        weak_time=round(res_weak["elapsed"], 2),
        fd_r2=ev_fd["traj_r2"],
        fd_r2_99=ev_fd["r2_gt_099"],
        fd_r2_90=ev_fd["r2_gt_090"],
        fd_rhs_nrmse=ev_fd["mean_rhs_nrmse"],
        fd_time=round(res_fd["elapsed"], 2),
        true_exprs=[str(e) for e in true_exprs],
        weak_pred_exprs=[str(e) for e in res_weak["exprs"]],
        fd_pred_exprs=[str(e) for e in res_fd["exprs"]],
    )


def _load_odebench_systems(ode_dir: str) -> list[dict]:
    import re
    if ode_dir not in sys.path:
        sys.path.insert(0, ode_dir)
    import strogatz_equations as se
    systems = []
    for eq in se.equations:
        consts = eq["consts"][0]
        raw_eqs = eq["eq"].split("|")
        dim = int(eq["dim"])
        eq_strs = []
        for s in raw_eqs:
            cur = s.strip().replace("^", "**")
            for ci, cv in enumerate(consts):
                cur = re.sub(rf"\bc_{ci}\b", f"({repr(float(cv))})", cur)
            for xi in range(dim):
                cur = re.sub(rf"\bx_{xi}\b", f"x{xi}", cur)
            eq_strs.append(cur)
        systems.append(dict(
            id=int(eq["id"]),
            dim=dim,
            init=eq["init"][0],
            eq_strs=eq_strs,
        ))
    return systems


def _load_srsd_catalog(srsd_dir: str) -> list[dict]:
    import re
    _stub_srsd_optional_deps()
    if srsd_dir not in sys.path:
        sys.path.insert(0, srsd_dir)
    from datasets.feynman import FEYNMAN_EQUATION_CLASS_DICT
    cfg_dir = Path(srsd_dir) / "configs" / "datasets" / "feynman"
    tier_map = {}
    for tier, fn in [("easy", "easy_set.yaml"), ("medium", "medium_set.yaml"), ("hard", "hard_set.yaml")]:
        txt = (cfg_dir / fn).read_text(encoding="utf-8")
        for m in re.finditer(r"^([A-Za-z0-9_]+):\s*$", txt, re.M):
            tier_map[m.group(1)] = tier
    tasks = []
    for idx, cls_name in enumerate(FEYNMAN_EQUATION_CLASS_DICT.keys()):
        tier = tier_map.get(cls_name, "unknown")
        if tier == "unknown":
            continue
        tasks.append(dict(idx=idx, name=cls_name, sub=tier))
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default=str(ROOT / "data"), help="Directory containing llm_srbench_hf, srsd-benchmark, and odebench")
    ap.add_argument("--out", type=str, default=str(ROOT / "results" / "icml_official_benchmark_results.json"))
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--time-limit", type=float, default=12.0, help="Cooperative per-task soft time budget in seconds")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    hf_dir = data_root / "llm_srbench_hf"
    h5_path = str(hf_dir / "lsr_bench_data.hdf5")
    srsd_dir = str(data_root / "srsd-benchmark")
    ode_dir = str(data_root / "odebench")

    t_start = time.perf_counter()

    # Load task lists
    llmsr_base = []
    idx = 0
    for sname, h5g, pq_fn in LLMSR_SPLITS:
        df = pd.read_parquet(hf_dir / "data" / pq_fn)
        for _, row in df.iterrows():
            syms = [str(s) for s in list(row["symbols"])]
            llmsr_base.append(dict(
                idx=idx, split=sname, h5_group=h5g, name=str(row["name"]),
                expression=str(row["expression"]), input_symbols=syms[1:], h5_path=h5_path,
            ))
            idx += 1

    srsd_base = _load_srsd_catalog(srsd_dir)
    ode_systems = _load_odebench_systems(ode_dir)

    # Build ALL jobs cleanly
    llmsr_jobs = []
    for arm_name, flags in ABLATION_ARMS:
        for tk in llmsr_base:
            llmsr_jobs.append({**tk, "arm": arm_name, "flags": flags, "time_limit": args.time_limit})

    srsd_jobs = []
    # Full + 4 ablations at noise=0, add_dummy=False
    for arm_name, flags in ABLATION_ARMS:
        for tk in srsd_base:
            srsd_jobs.append({**tk, "arm": arm_name, "flags": flags, "noise": 0.0, "add_dummy": False, "srsd_dir": srsd_dir, "time_limit": args.time_limit})
    # Official SRSD +2 Dummy at noise=0 + Official Noise sweep (0.1%, 1.0%) for full arm
    full_flags = ABLATION_ARMS[0][1]
    for tk in srsd_base:
        srsd_jobs.append({**tk, "arm": "full_dummy", "flags": full_flags, "noise": 0.0, "add_dummy": True, "srsd_dir": srsd_dir, "time_limit": args.time_limit})
        srsd_jobs.append({**tk, "arm": "full_noise_1e3", "flags": full_flags, "noise": 1e-3, "add_dummy": False, "srsd_dir": srsd_dir, "time_limit": args.time_limit})
        srsd_jobs.append({**tk, "arm": "full_noise_1e2", "flags": full_flags, "noise": 1e-2, "add_dummy": False, "srsd_dir": srsd_dir, "time_limit": args.time_limit})

    ode_jobs = []
    for noise in (0.0, 0.01, 0.05):
        for eq in ode_systems:
            ode_jobs.append(dict(eq=eq, noise=noise))

    print(
        f"=== Launching Official-Protocol ICML Evaluation Suite ({args.workers} cores, {args.time_limit:.0f}s/task) ===\n"
        f"    LLM-SRBench jobs: {len(llmsr_jobs)} (5 arms x 240)\n"
        f"    SRSD-120 jobs:    {len(srsd_jobs)} (5 ablation arms + Dummy + 0.1%/1% noise)\n"
        f"    ODEBench jobs:    {len(ode_jobs)} (3 trajectory noise levels x {len(ode_systems)} systems)"
    )

    llmsr_res, srsd_res, ode_res = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        f_llm = [ex.submit(_worker_llmsr, j) for j in llmsr_jobs]
        f_srsd = [ex.submit(_worker_srsd, j) for j in srsd_jobs]
        f_ode = [ex.submit(_worker_ode_traj, j) for j in ode_jobs]
        for fut in as_completed(f_llm):
            llmsr_res.append(fut.result())
        for fut in as_completed(f_srsd):
            srsd_res.append(fut.result())
        for fut in as_completed(f_ode):
            ode_res.append(fut.result())

    print(f"\nCompleted ALL {len(llmsr_res) + len(srsd_res) + len(ode_res)} runs in {time.perf_counter() - t_start:.1f}s!\n")

    # ---- Print Summary 1: LLM-SRBench Full Official SymAcc + StrictNum + NED ----
    print("================ STUDY 1: LLM-SRBench Official Symbolic Equivalence & Generalization (240 Tasks) ================")
    full_llm = [r for r in llmsr_res if r["arm"] == "full"]
    hdr = f"{'Split':18s} | {'N':>3s} | {'SymExact':>13s} | {'StrictNum':>13s} | {'ID<1e-3':>13s} | {'ACC0.1 ID':>11s} | {'ACC0.1 OOD':>11s} | {'MeanNED':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for sname, _, _ in LLMSR_SPLITS:
        sr = [r for r in full_llm if r["sub"] == sname]
        n = len(sr)
        se = sum(r["sym_exact"] for r in sr)
        sn = sum(r["strict_num"] for r in sr)
        e3 = sum(r["id_1e3"] for r in sr)
        a1 = sum(r["acc_01_id"] for r in sr)
        ao = [r["acc_01_ood"] for r in sr if r["acc_01_ood"] is not None]
        ao_s = f"{sum(ao):2d}/{len(ao)} ({100*sum(ao)/len(ao):4.1f}%)" if ao else "    ---    "
        mned = float(np.mean([r["ned"] for r in sr]))
        print(f"{sname:18s} | {n:3d} | {se:3d}/{n:3d} ({100*se/n:4.1f}%) | {sn:3d}/{n:3d} ({100*sn/n:4.1f}%) | {e3:3d}/{n:3d} ({100*e3/n:4.1f}%) | {a1:3d}/{n:3d} ({100*a1/n:4.1f}%) | {ao_s:>11s} | {mned:7.3f}")
    n = len(full_llm)
    ao = [r["acc_01_ood"] for r in full_llm if r["acc_01_ood"] is not None]
    print("-" * len(hdr))
    print(f"{'ALL LLM-SRBench':18s} | {n:3d} | {sum(r['sym_exact'] for r in full_llm):3d}/{n:3d} ({100*sum(r['sym_exact'] for r in full_llm)/n:4.1f}%) | {sum(r['strict_num'] for r in full_llm):3d}/{n:3d} ({100*sum(r['strict_num'] for r in full_llm)/n:4.1f}%) | {sum(r['id_1e3'] for r in full_llm):3d}/{n:3d} ({100*sum(r['id_1e3'] for r in full_llm)/n:4.1f}%) | {sum(r['acc_01_id'] for r in full_llm):3d}/{n:3d} ({100*sum(r['acc_01_id'] for r in full_llm)/n:4.1f}%) | {sum(ao):2d}/{len(ao)} ({100*sum(ao)/len(ao):4.1f}%) | {float(np.mean([r['ned'] for r in full_llm])):7.3f}")

    # ---- Print Summary 2: SRSD-120 Official NED + Noise Curve + Dummy ----
    print("\n================ STUDY 2: SRSD-Feynman 120 Official Matsubara Protocol (NED, R2>0.999, Noise, Dummy) ================")
    for tag in ("full", "full_dummy", "full_noise_1e3", "full_noise_1e2"):
        sr = [r for r in srsd_res if r["arm"] == tag]
        n = len(sr)
        ex_r = sum(r["ok"] for r in sr)
        st_r = sum(r["strict_1e4"] for r in sr)
        r2_r = sum(r["r2_999"] for r in sr)
        sy_r = sum(r["sym_exact"] for r in sr)
        mned = float(np.mean([r["ned"] for r in sr]))
        medned = float(np.median([r["ned"] for r in sr]))
        print(f"  {tag:15s}: Exact={ex_r:3d}/{n} ({100*ex_r/n:5.1f}%) | <1e-4={st_r:3d}/{n} ({100*st_r/n:5.1f}%) | R2>0.999={r2_r:3d}/{n} ({100*r2_r/n:5.1f}%) | SymExact={sy_r:3d}/{n} ({100*sy_r/n:5.1f}%) | MeanNED={mned:.3f} | MedNED={medned:.3f}")
        if tag in ("full", "full_dummy"):
            for sub in ("easy", "medium", "hard"):
                ss = [r for r in sr if r["sub"] == sub]
                print(f"      [{sub:6s}] Exact={sum(r['ok'] for r in ss):2d}/{len(ss)} ({100*sum(r['ok'] for r in ss)/len(ss):5.1f}%) | R2>0.999={sum(r['r2_999'] for r in ss):2d}/{len(ss)} ({100*sum(r['r2_999'] for r in ss)/len(ss):5.1f}%) | MeanNED={float(np.mean([r['ned'] for r in ss])):.3f}")

    # ---- Print Summary 3: Controlled 5-Module Ablation ----
    print("\n================ STUDY 3: Controlled 5-Module Ablation (Identical 12s Cap) ================")
    print(f"{'Arm':12s} | {'SRSD-120 Exact':>16s} | {'SRSD MeanNED':>12s} | {'LLM-SR SymExact':>16s} | {'LLM-SR StrictNum':>16s} | {'PhysOsc Strict':>14s}")
    print("-" * 98)
    for arm_name, _ in ABLATION_ARMS:
        ss = [r for r in srsd_res if r["arm"] == arm_name]
        ll = [r for r in llmsr_res if r["arm"] == arm_name]
        po = [r for r in ll if r["sub"] == "lsr_synth_phys"]
        print(
            f"{arm_name:12s} | {sum(r['ok'] for r in ss):3d}/{len(ss):3d} ({100*sum(r['ok'] for r in ss)/len(ss):5.1f}%) | "
            f"{float(np.mean([r['ned'] for r in ss])):12.3f} | "
            f"{sum(r['sym_exact'] for r in ll):3d}/{len(ll):3d} ({100*sum(r['sym_exact'] for r in ll)/len(ll):5.1f}%) | "
            f"{sum(r['strict_num'] for r in ll):3d}/{len(ll):3d} ({100*sum(r['strict_num'] for r in ll)/len(ll):5.1f}%) | "
            f"{sum(r['strict_num'] for r in po):2d}/{len(po):2d} ({100*sum(r['strict_num'] for r in po)/len(po):5.1f}%)"
        )

    # ---- Print Summary 4: ODEBench-63 Noisy-Trajectory Protocol ----
    print("\n================ STUDY 4: ODEBench-63 Official Noisy-Trajectory Protocol (NO True Derivatives!) ================")
    for noise in (0.0, 0.01, 0.05):
        sr = [r for r in ode_res if r["noise"] == noise and r["valid"]]
        n = len(sr)
        w99 = sum(r["weak_r2_99"] for r in sr)
        w90 = sum(r["weak_r2_90"] for r in sr)
        wmed = float(np.median([r["weak_r2"] for r in sr]))
        f99 = sum(r["fd_r2_99"] for r in sr)
        f90 = sum(r["fd_r2_90"] for r in sr)
        fmed = float(np.median([r["fd_r2"] for r in sr]))
        print(
            f"  Noise={100*noise:4.1f}% (N_valid={n:2d}/63): "
            f"Weak-QIP R2>0.99={w99:2d}/{n} ({100*w99/n:5.1f}%), R2>0.90={w90:2d}/{n} ({100*w90/n:5.1f}%), MedR2={wmed:.4f} | "
            f"FD-SINDy R2>0.99={f99:2d}/{n} ({100*f99/n:5.1f}%), R2>0.90={f90:2d}/{n} ({100*f90/n:5.1f}%), MedR2={fmed:.4f}"
        )

    import platform
    import scipy
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            dict(
                meta=dict(
                    soft_time_limit=args.time_limit,
                    workers=args.workers,
                    python=platform.python_version(),
                    numpy=np.__version__,
                    scipy=scipy.__version__,
                    sympy=sp.__version__,
                ),
                llmsrbench=llmsr_res,
                srsd120=srsd_res,
                odebench_trajectory=ode_res,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved full official-protocol results to {out_path}")


if __name__ == "__main__":
    main()
