"""ICML 2026 Complete Reproducible Benchmark Suite for QIP-SR (v2 — Post-Audit Integrity & Mechanistic Suite).

Enforces:
  - Forced single-thread BLAS/OpenMP (os.environ[...] = "1", overriding preexisting env).
  - Full cryptographic manifest: SHA-256 of ALL solver/metric/baseline/suite source files + CPU/OS/packages.
  - Scale-invariant relative metrics across 10^-300..10^300 (zero 1e-30 denominator floor bug).
  - Zero-heuristic separated symbolic classification (exact_identity, structure_exact, coeff_approx, strict_num)
    plus exact Matsubara zss NED backend/status logging and official Shojaee et al. task-level ACC_0.1.
  - True BaseException POSIX SIGALRM hard wall-clock budget enforced end-to-end across ALL methods (incl. ODE).
  - Native predictor evaluation for gplearn & PyOperon plus native-vs-SymPy agreement check.
  - Complete 7-Study suite:
      1. SRSD-Feynman 120 (3 seeds Clean, 1 seed Official 10^[-32..32] Dummy, 1% Noise, + 1s/8s/30s Budget Sweep).
      2. Holdout-50 (Classical-30 + RealScale-20 reported separately, 3 seeds x 5 methods).
      3. Controlled Scale-Equivariance Intervention (20 fixed-structure laws x 5 spans S=10^0..10^24 x 5 methods + kappa_2).
      4. LLM-SRBench (111 LSR-Transform ID-only + 129 LSR-Synth ID+OOD reported separately, 5 methods).
      5. Mechanistic 10-Arm Controlled Ablation (scale_indep, scale_none, no_two_mon, no_qpeel, no_ratio,
         no_pullback, no_snap, no_dedup, lp_bp_matched, omp_only) across SRSD-120 (3 seeds) & LLM-SRBench (240).
      6. Disjoint-Window ODEBench-63 (0%, 1%, 5% noise, 3 seeds) comparing Weak-QIP-SR, Weak-QIP-NoFallback,
         Weak-QIP-Matched (exact same poly+Fourier library as PySINDy), and seeded official PySINDy (Weak/SmoothFD/FD).
      7. Theorem 2 Finite-Sample Noisy Two-Monomial Phase-Transition Verification (dominance ratio x noise grid).
"""

from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import sys
import time
import types
import warnings

import h5py
import numpy as np
import pandas as pd
import scipy
from scipy.integrate import solve_ivp
import sympy as sp

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from sycert.baselines import run_gplearn, run_omp_elem, run_pyoperon, run_pyoperon_scaled
from sycert.blind_suite import (
    load_blind_suite,
    load_boundary_cluster_suite,
    load_scale_intervention_suite,
    sample_blind_task,
    sample_boundary_cluster_task,
    sample_scale_intervention,
)
from sycert.qip_sr import (
    _safe_rms,
    build_elementary_algebraic_dict,
    calc_nrmse,
    compute_scale_equivariance,
    engine_sha256,
    fit_two_monomial_sum,
    safe_sym_eval,
    solve_qip_sr,
)
from sycert.sr_metrics import (
    calc_official_acc_tau,
    calc_official_nmse,
    calc_pointwise_coverage_tau,
    parse_llmsr_true_expr,
    srsd_official_ned_detail,
    symbolic_equivalence_check,
)
from sycert.weak_qip_ode import (
    evaluate_ode_generalization,
    solve_ode_pysindy,
    solve_ode_weak_qip,
)


LLMSR_SPLITS = [
    ("lsr_transform", "lsr_transform", "lsr_transform-00000-of-00001.parquet"),
    ("lsr_synth_bio", "lsr_synth/bio_pop_growth", "lsr_synth_bio_pop_growth-00000-of-00001.parquet"),
    ("lsr_synth_chem", "lsr_synth/chem_react", "lsr_synth_chem_react-00000-of-00001.parquet"),
    ("lsr_synth_matsci", "lsr_synth/matsci", "lsr_synth_matsci-00000-of-00001.parquet"),
    ("lsr_synth_phys", "lsr_synth/phys_osc", "lsr_synth_phys_osc-00000-of-00001.parquet"),
]

# Full 10-Arm Mechanistic Ablation (every component isolated cleanly; matched LP tolerances!)
MECHANISTIC_ABLATIONS = [
    ("full", dict(scale_mode="clustered", use_two_monomial=True, use_quotient_peel=True, use_ratio_coords=True, use_pullbacks=True, use_constant_snapping=True, use_dedup=True, sparse_solver="irl1")),
    ("scale_indep", dict(scale_mode="independent", use_two_monomial=True, use_quotient_peel=True, use_ratio_coords=True, use_pullbacks=True, use_constant_snapping=True, use_dedup=True, sparse_solver="irl1")),
    ("scale_none", dict(scale_mode="none", use_two_monomial=True, use_quotient_peel=True, use_ratio_coords=True, use_pullbacks=True, use_constant_snapping=True, use_dedup=True, sparse_solver="irl1")),
    ("no_two_mon", dict(scale_mode="clustered", use_two_monomial=False, use_quotient_peel=True, use_ratio_coords=True, use_pullbacks=True, use_constant_snapping=True, use_dedup=True, sparse_solver="irl1")),
    ("no_qpeel", dict(scale_mode="clustered", use_two_monomial=True, use_quotient_peel=False, use_ratio_coords=True, use_pullbacks=True, use_constant_snapping=True, use_dedup=True, sparse_solver="irl1")),
    ("no_ratio", dict(scale_mode="clustered", use_two_monomial=True, use_quotient_peel=True, use_ratio_coords=False, use_pullbacks=True, use_constant_snapping=True, use_dedup=True, sparse_solver="irl1")),
    ("no_pullback", dict(scale_mode="clustered", use_two_monomial=True, use_quotient_peel=True, use_ratio_coords=True, use_pullbacks=False, use_constant_snapping=True, use_dedup=True, sparse_solver="irl1")),
    ("no_snap", dict(scale_mode="clustered", use_two_monomial=True, use_quotient_peel=True, use_ratio_coords=True, use_pullbacks=True, use_constant_snapping=False, use_dedup=True, sparse_solver="irl1")),
    ("no_dedup", dict(scale_mode="clustered", use_two_monomial=True, use_quotient_peel=True, use_ratio_coords=True, use_pullbacks=True, use_constant_snapping=True, use_dedup=False, sparse_solver="irl1")),
    ("lp_bp_matched", dict(scale_mode="clustered", use_two_monomial=True, use_quotient_peel=True, use_ratio_coords=True, use_pullbacks=True, use_constant_snapping=True, use_dedup=True, sparse_solver="lp_bp")),
    ("omp_only", dict(scale_mode="clustered", use_two_monomial=True, use_quotient_peel=True, use_ratio_coords=True, use_pullbacks=True, use_constant_snapping=True, use_dedup=True, sparse_solver="omp")),
]


def _stub_srsd_optional_deps():
    for mod_name in ("graphviz", "torchdistill", "torchdistill.common", "torchdistill.common.file_util"):
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            if mod_name.endswith("file_util"):
                m.make_parent_dirs = lambda p: Path(p).parent.mkdir(parents=True, exist_ok=True)
            sys.modules[mod_name] = m


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray | None) -> float:
    """Strictly scale-invariant R^2 across 10^-300..10^300 (zero 1e-30 underflow false positives)."""
    if y_pred is None:
        return -1.0
    yt_raw = np.asarray(y_true, dtype=float)
    yp_raw = np.asarray(y_pred, dtype=float)
    if yt_raw.shape != yp_raw.shape or not (np.all(np.isfinite(yt_raw)) and np.all(np.isfinite(yp_raw))):
        return -1.0
    s = float(np.max(np.abs(yt_raw)))
    if s == 0.0:
        return 1.0 if float(np.max(np.abs(yp_raw))) == 0.0 else -1.0
    yt = yt_raw / s
    yp = yp_raw / s
    yc = yt - float(np.mean(yt))
    ss_tot = float(np.sum(yc * yc))
    ss_res = float(np.sum((yp - yt) ** 2))
    if ss_tot <= 0.0:
        return 1.0 if ss_res == 0.0 else -1.0
    return max(-1.0, min(1.0, 1.0 - ss_res / ss_tot))


def _eval_pred_with_native(res: dict, X: np.ndarray, n_vars: int) -> tuple[np.ndarray | None, float | None]:
    """Evaluate native predictor if provided (preserving exact gplearn/PyOperon semantics) & log SymPy parity."""
    p_sym = safe_sym_eval(res["best_expr"], X, n_vars)
    p_nat = None
    fn = res.get("predict_fn")
    if fn is not None:
        try:
            cand = np.asarray(fn(X), dtype=float)
            if cand.ndim == 0:
                cand = np.full(len(X), float(cand), dtype=float)
            if cand.shape == (len(X),) and np.all(np.isfinite(cand)):
                p_nat = cand
        except Exception:
            p_nat = None
    agree_nrmse = calc_nrmse(p_nat, p_sym) if (p_nat is not None and p_sym is not None) else None
    return (p_nat if p_nat is not None else p_sym), agree_nrmse


def _dispatch_method(method: str, X_tr, y_tr, X_val, y_val, time_limit: float, seed: int, flags: dict | None = None) -> dict:
    if method == "qip_sr":
        return solve_qip_sr(X_tr, y_tr, X_val, y_val, time_limit=time_limit, seed=seed, enforce_hard_timeout=True, **(flags or {}))
    if method == "pyoperon":
        return run_pyoperon(X_tr, y_tr, X_val, y_val, time_limit=time_limit, seed=seed)
    if method == "pyoperon_scaled":
        return run_pyoperon_scaled(X_tr, y_tr, X_val, y_val, time_limit=time_limit, seed=seed)
    if method == "gplearn":
        return run_gplearn(X_tr, y_tr, X_val, y_val, time_limit=time_limit, seed=seed)
    if method == "omp_elem":
        return run_omp_elem(X_tr, y_tr, X_val, y_val, time_limit=time_limit, seed=seed)
    raise ValueError(f"Unknown method: {method}")


# ------------------------------------------------------------------------------
# Worker 1: SRSD-Feynman 120 (Clean, Official Dummy, Noise, Budget Sweep)
# ------------------------------------------------------------------------------
def _worker_srsd(job: dict) -> dict:
    _stub_srsd_optional_deps()
    if job["srsd_dir"] not in sys.path:
        sys.path.insert(0, job["srsd_dir"])
    from datasets.feynman import FEYNMAN_EQUATION_CLASS_DICT

    seed = int(job["seed"])
    rng = np.random.default_rng(2026 + 1000 * seed + int(job["idx"]))
    try:
        np.random.seed(2026 + 1000 * seed + int(job["idx"]))
        eq_obj = FEYNMAN_EQUATION_CLASS_DICT[job["name"]]()
        arr = eq_obj.create_dataset(400)
        if arr is None or len(arr) < 100:
            return dict(suite="srsd120", tag=job["tag"], method=job["method"], seed=seed, sub=job["sub"], name=job["name"], time_limit=job["time_limit"], ok_1e4=False, r2_999=False, exact_identity=False, structure_exact=False, coeff_approx=False, ned=1.0, ned_backend="none", ned_status="invalid", tst_nrmse=1e6, elapsed=0.0)
        X_raw, y_clean = arr[:, :-1], arr[:, -1]
        true_expr = eq_obj.sympy_eq.subs({s: sp.Symbol(s.name) for s in eq_obj.sympy_eq.free_symbols})

        if job["add_dummy"]:
            p_orig = X_raw.shape[1]
            n_dummy = 2
            pos_list = sorted([int(rng.integers(0, p_orig + 1)) for _ in range(n_dummy)], reverse=True)
            org_indices = list(range(p_orig))
            for pos in pos_list:
                for k_i in range(len(org_indices)):
                    if pos <= org_indices[k_i]:
                        org_indices[k_i] += 1
            tmp_subs = {sp.Symbol(f"x{k}"): sp.Symbol(f"_tmp_{org_indices[k]}") for k in range(p_orig)}
            fin_subs = {sp.Symbol(f"_tmp_{org_indices[k]}"): sp.Symbol(f"x{org_indices[k]}") for k in range(p_orig)}
            true_expr = true_expr.subs(tmp_subs).subs(fin_subs)
            X_all = X_raw.copy()
            for pos in pos_list:
                r_int = int(rng.integers(-32, 33))
                d_col = 10.0 ** rng.uniform(r_int - 1.0, r_int + 1.0, size=len(X_all))
                if bool(rng.random() < 0.5):
                    d_col = d_col * rng.choice([-1.0, 1.0], size=len(X_all))
                X_all = np.insert(X_all, pos, d_col, axis=1)
        else:
            X_all = X_raw

        X_tr, y_tr_clean = X_all[:100], y_clean[:100]
        X_val, y_val_clean = X_all[100:200], y_clean[100:200]
        X_tst, y_tst_clean = X_all[200:], y_clean[200:]

        noise = float(job["noise"])
        if noise > 0.0:
            rms_y = _safe_rms(y_tr_clean)
            y_tr = y_tr_clean + rng.normal(0.0, noise * rms_y, size=len(y_tr_clean))
            y_val = y_val_clean + rng.normal(0.0, noise * rms_y, size=len(y_val_clean))
        else:
            y_tr, y_val = y_tr_clean, y_val_clean

        res = _dispatch_method(job["method"], X_tr, y_tr, X_val, y_val, job["time_limit"], 42 + seed, job.get("flags"))
        pred_expr = res["best_expr"]
        p_tst, agree = _eval_pred_with_native(res, X_tst, X_tst.shape[1])
        tst_nrmse = calc_nrmse(y_tst_clean, p_tst) if p_tst is not None else 1e6
        r2 = _r2_score(y_tst_clean, p_tst)
        chk = symbolic_equivalence_check(pred_expr, true_expr, X_tr.shape[1], id_nrmse=tst_nrmse)
        return dict(
            suite="srsd120", tag=job["tag"], method=job["method"], seed=seed, sub=job["sub"], name=job["name"],
            time_limit=float(job["time_limit"]),
            ok_1e4=bool(tst_nrmse < 1e-4),
            r2_999=bool(r2 > 0.999),
            r2=float(r2),
            exact_identity=bool(chk["exact_identity"]),
            structure_exact=bool(chk["structure_exact"]),
            coeff_approx=bool(chk["coeff_approx"]),
            ned=float(chk["ned"]),
            ned_backend=chk["ned_backend"],
            ned_status=chk["ned_status"],
            tst_nrmse=float(min(tst_nrmse, 1e6)),
            native_sympy_diff=float(min(agree, 1e6)) if agree is not None and math.isfinite(agree) else None,
            status=res.get("status", "ok"),
            elapsed=round(float(res["elapsed"]), 4),
            timed_out=bool(res.get("timed_out", False)),
            true_expr=str(true_expr),
            pred_expr=str(pred_expr),
        )
    except Exception as exc:
        return dict(
            suite="srsd120", tag=job["tag"], method=job["method"], seed=seed, sub=job["sub"], name=job["name"],
            time_limit=float(job["time_limit"]),
            ok_1e4=False, r2_999=False, r2=-1.0, exact_identity=False, structure_exact=False, coeff_approx=False,
            ned=1.0, ned_backend="none", ned_status="invalid", tst_nrmse=1e6, elapsed=0.0, timed_out=False, err=str(exc)[:100],
        )


# ------------------------------------------------------------------------------
# Worker 2: Holdout-50 (Classical-30 + RealScale-20 reported separately)
# ------------------------------------------------------------------------------
def _worker_blind(job: dict) -> dict:
    seed = int(job["seed"])
    tk = job["task"]
    try:
        X_tr, y_tr, X_val, y_val, X_tst, y_tst = sample_blind_task(tk, n_tr=80, n_val=60, n_tst=200, seed=7000 + 100 * seed + job["idx"])
        res = _dispatch_method(job["method"], X_tr, y_tr, X_val, y_val, job["time_limit"], 42 + seed, job.get("flags"))
        pred_expr = res["best_expr"]
        p_tst, agree = _eval_pred_with_native(res, X_tst, tk["dim"])
        tst_nrmse = calc_nrmse(y_tst, p_tst) if p_tst is not None else 1e6
        r2 = _r2_score(y_tst, p_tst)
        chk = symbolic_equivalence_check(pred_expr, tk["expr"], tk["dim"], id_nrmse=tst_nrmse)
        return dict(
            suite="blind50", tag=job["tag"], method=job["method"], seed=seed, sub=tk["group"],
            pop="realscale" if tk["group"] == "blind_scale" else "classical",
            name=tk["name"],
            ok_1e4=bool(tst_nrmse < 1e-4),
            r2_999=bool(r2 > 0.999),
            r2=float(r2),
            exact_identity=bool(chk["exact_identity"]),
            structure_exact=bool(chk["structure_exact"]),
            coeff_approx=bool(chk["coeff_approx"]),
            ned=float(chk["ned"]),
            ned_backend=chk["ned_backend"],
            ned_status=chk["ned_status"],
            tst_nrmse=float(min(tst_nrmse, 1e6)),
            native_sympy_diff=float(min(agree, 1e6)) if agree is not None and math.isfinite(agree) else None,
            status=res.get("status", "ok"),
            elapsed=round(float(res["elapsed"]), 4),
            timed_out=bool(res.get("timed_out", False)),
            true_expr=str(tk["expr"]),
            pred_expr=str(pred_expr),
        )
    except Exception as exc:
        return dict(
            suite="blind50", tag=job["tag"], method=job["method"], seed=seed, sub=tk["group"],
            pop="realscale" if tk["group"] == "blind_scale" else "classical", name=tk["name"],
            ok_1e4=False, r2_999=False, r2=-1.0, exact_identity=False, structure_exact=False, coeff_approx=False,
            ned=1.0, ned_backend="none", ned_status="invalid", tst_nrmse=1e6, elapsed=0.0, timed_out=False, err=str(exc)[:100],
        )


# ------------------------------------------------------------------------------
# Worker 3: Controlled Scale-Equivariance Intervention (S = 10^0 .. 10^24)
# ------------------------------------------------------------------------------
def _design_conditioning(X: np.ndarray) -> tuple[float, float]:
    """Compute homogeneous degree-2 design column-norm ratio and singular-value condition number kappa_2."""
    syms = [sp.Symbol(f"x{j}") for j in range(X.shape[1])]
    n, d = X.shape
    cols = []
    for i in range(d):
        cols.append(X[:, i] ** 2)
        for j in range(i + 1, d):
            cols.append(X[:, i] * X[:, j])
    Phi = np.column_stack(cols)
    if not np.all(np.isfinite(Phi)):
        return 1e30, 1e30
    norms = np.linalg.norm(Phi, axis=0)
    nz = norms[norms > 0]
    col_ratio = float(np.max(nz) / np.min(nz)) if len(nz) >= 2 else 1.0
    try:
        svals = np.linalg.svd(Phi, compute_uv=False)
        kappa = float(svals[0] / max(svals[-1], 1e-300)) if svals[0] > 0 else 1e30
    except Exception:
        kappa = 1e30
    return min(col_ratio, 1e30), min(kappa, 1e30)


def _worker_scale_intervention(job: dict) -> dict:
    item = job["item"]
    span = float(job["span"])
    seed = int(job["seed"])
    method = job["method"]
    try:
        X_tr, y_tr, X_val, y_val, X_tst, y_tst, true_e, _, _ = sample_scale_intervention(
            item, span, n_tr=80, n_val=60, n_tst=200, seed=9000 + 100 * seed + job["idx"]
        )
        raw_ratio, raw_kappa = _design_conditioning(X_tr)
        x_sc, _, _ = compute_scale_equivariance(X_tr, y_tr, mode="clustered")
        cl_ratio, cl_kappa = _design_conditioning(X_tr / x_sc[None, :])

        flags = None
        m_call = method
        if method == "qip_clustered":
            m_call, flags = "qip_sr", dict(scale_mode="clustered")
        elif method == "qip_independent":
            m_call, flags = "qip_sr", dict(scale_mode="independent")
        elif method == "qip_unscaled":
            m_call, flags = "qip_sr", dict(scale_mode="none")

        res = _dispatch_method(m_call, X_tr, y_tr, X_val, y_val, job["time_limit"], 42 + seed, flags)
        pred_expr = res["best_expr"]
        p_tst, _ = _eval_pred_with_native(res, X_tst, item["dim"])
        tst_nrmse = calc_nrmse(y_tst, p_tst) if p_tst is not None else 1e6
        chk = symbolic_equivalence_check(pred_expr, true_e, item["dim"], id_nrmse=tst_nrmse)
        return dict(
            suite="scale_intervention", method=method, span=span, seed=seed, name=item["name"],
            ok_1e4=bool(tst_nrmse < 1e-4),
            structure_exact=bool(chk["structure_exact"]),
            coeff_approx=bool(chk["coeff_approx"]),
            ned=float(chk["ned"]),
            raw_col_ratio=raw_ratio, raw_kappa=raw_kappa,
            clustered_col_ratio=cl_ratio, clustered_kappa=cl_kappa,
            elapsed=round(float(res["elapsed"]), 4),
            timed_out=bool(res.get("timed_out", False)),
        )
    except Exception as exc:
        return dict(
            suite="scale_intervention", method=method, span=span, seed=seed, name=item["name"],
            ok_1e4=False, structure_exact=False, coeff_approx=False, ned=1.0,
            raw_col_ratio=1e30, raw_kappa=1e30, clustered_col_ratio=1.0, clustered_kappa=1.0,
            elapsed=0.0, timed_out=False, err=str(exc)[:100],
        )


# ------------------------------------------------------------------------------
# Worker 4: LLM-SRBench (Official Task-Level ACC_0.1 + Separate Transform / Synth)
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
        perm = rng.permutation(len(tr_all))
        n_cut = int(0.8 * len(tr_all))
        tr_pool, va_pool = tr_all[perm[:n_cut]], tr_all[perm[n_cut:]]
        n_tr, n_va = min(256, len(tr_pool)), min(128, len(va_pool))
        X_tr, y_tr = tr_pool[:n_tr, 1:], tr_pool[:n_tr, 0]
        X_val, y_val = va_pool[:n_va, 1:], va_pool[:n_va, 0]

        res = _dispatch_method(job["method"], X_tr, y_tr, X_val, y_val, job["time_limit"], 42, job.get("flags"))
        pred_expr = res["best_expr"]

        id_tst = id_tst[np.all(np.isfinite(id_tst), axis=1)]
        p_id, agree_id = _eval_pred_with_native(res, id_tst[:, 1:], id_tst.shape[1] - 1)
        id_nmse = calc_official_nmse(id_tst[:, 0], p_id)
        id_nrmse = calc_nrmse(id_tst[:, 0], p_id) if p_id is not None else 1e6
        id_acc01_task = calc_official_acc_tau(id_tst[:, 0], p_id, tau=0.1)
        id_cov01_pt = calc_pointwise_coverage_tau(id_tst[:, 0], p_id, tau=0.1)

        ood_nmse, ood_nrmse, ood_acc01_task, ood_cov01_pt = None, None, None, None
        if ood_tst is not None:
            ood_tst = ood_tst[np.all(np.isfinite(ood_tst), axis=1)]
            p_ood, _ = _eval_pred_with_native(res, ood_tst[:, 1:], ood_tst.shape[1] - 1)
            ood_nmse = calc_official_nmse(ood_tst[:, 0], p_ood)
            ood_nrmse = calc_nrmse(ood_tst[:, 0], p_ood) if p_ood is not None else 1e6
            ood_acc01_task = calc_official_acc_tau(ood_tst[:, 0], p_ood, tau=0.1)
            ood_cov01_pt = calc_pointwise_coverage_tau(ood_tst[:, 0], p_ood, tau=0.1)

        true_sym = parse_llmsr_true_expr(job["expression"], job["input_symbols"])
        chk = symbolic_equivalence_check(pred_expr, true_sym, X_tr.shape[1], id_nrmse=id_nrmse, ood_nrmse=ood_nrmse)
        return dict(
            suite="llmsrbench", tag=job["tag"], method=job["method"], sub=job["split"],
            has_ood=(ood_tst is not None), name=job["name"],
            id_nmse=float(id_nmse), ood_nmse=float(ood_nmse) if ood_nmse is not None else None,
            id_nrmse=float(min(id_nrmse, 1e6)), ood_nrmse=float(min(ood_nrmse, 1e6)) if ood_nrmse is not None else None,
            id_acc01_task=float(id_acc01_task), ood_acc01_task=float(ood_acc01_task) if ood_acc01_task is not None else None,
            id_cov01_pt=float(id_cov01_pt), ood_cov01_pt=float(ood_cov01_pt) if ood_cov01_pt is not None else None,
            strict_num=bool(chk["strict_num"]),
            exact_identity=bool(chk["exact_identity"]),
            structure_exact=bool(chk["structure_exact"]),
            coeff_approx=bool(chk["coeff_approx"]),
            ned=float(chk["ned"]),
            ned_backend=chk["ned_backend"],
            ned_status=chk["ned_status"],
            unknown_reason=chk["unknown_reason"],
            native_sympy_diff=float(min(agree_id, 1e6)) if agree_id is not None and math.isfinite(agree_id) else None,
            status=res.get("status", "ok"),
            elapsed=round(float(res["elapsed"]), 4),
            timed_out=bool(res.get("timed_out", False)),
            true_expr=job["expression"],
            pred_expr=str(pred_expr),
        )
    except Exception as exc:
        return dict(
            suite="llmsrbench", tag=job["tag"], method=job["method"], sub=job["split"], has_ood=False, name=job["name"],
            id_nmse=1e6, ood_nmse=1e6, id_nrmse=1e6, ood_nrmse=1e6,
            id_acc01_task=0.0, ood_acc01_task=0.0, id_cov01_pt=0.0, ood_cov01_pt=0.0,
            strict_num=False, exact_identity=False, structure_exact=False, coeff_approx=False,
            ned=1.0, ned_backend="none", ned_status="invalid", elapsed=0.0, timed_out=False, err=str(exc)[:100],
        )


# ------------------------------------------------------------------------------
# Worker 5: ODEBench-63 (Zero-Leakage + Matched-Library + Fallback Ablation + Hard Cap)
# ------------------------------------------------------------------------------
def _sim_ode(eq: dict):
    dim = int(eq["dim"])
    syms = [sp.Symbol(f"x{j}") for j in range(dim)]
    expr_list = [sp.sympify(s) for s in eq["eq_strs"]]
    fns = [sp.lambdify(syms, e, "numpy") for e in expr_list]

    def _run_ivp(T_lo: float, T_hi: float, x_init: np.ndarray, n_pts: int):
        t_ev = np.linspace(T_lo, T_hi, n_pts)
        t_dead = time.monotonic() + 0.8
        cnt = [0]

        def rhs(_t, s):
            cnt[0] += 1
            if cnt[0] > 8000 or (cnt[0] % 256 == 0 and time.monotonic() > t_dead):
                raise RuntimeError("sim_limit")
            if np.any(~np.isfinite(s)) or np.max(np.abs(s)) > 1e5:
                raise RuntimeError("sim_blowup")
            with np.errstate(all="ignore"):
                v = np.asarray([float(fn(*s)) for fn in fns], dtype=float)
            if not np.all(np.isfinite(v)) or np.max(np.abs(v)) > 1e6:
                raise RuntimeError("sim_blowup")
            return v

        sol = solve_ivp(rhs, (T_lo, T_hi), np.asarray(x_init, dtype=float), t_eval=t_ev, method="RK45", rtol=1e-7, atol=1e-9)
        if sol.success and sol.y.shape == (dim, n_pts) and np.all(np.isfinite(sol.y)):
            X = sol.y.T
            if float(np.max(np.abs(X))) < 1e5:
                return t_ev, X
        return None

    x0_a = np.asarray([float(v) for v in eq["init0"]], dtype=float)
    x0_b = np.asarray([float(v) for v in eq["init1"]], dtype=float)
    for T in (10.0, 5.0, 2.0, 1.0):
        try:
            got_obs = _run_ivp(0.0, T, x0_a, 240)
            if got_obs is None or float(np.max(np.std(got_obs[1], axis=0))) < 1e-4:
                continue
            t_obs, X_obs = got_obs
            got_fut = _run_ivp(T, 1.5 * T, X_obs[-1], 120)
            if got_fut is None:
                continue
            t_fut, X_fut = got_fut
            got_ic2 = _run_ivp(0.0, T, x0_b, 240)
            t_ic2, X_ic2 = (got_ic2[0], got_ic2[1]) if got_ic2 is not None else (None, None)
            return T, t_obs, X_obs, t_fut, X_obs[-1], X_fut, t_ic2, x0_b, X_ic2, expr_list
        except Exception:
            continue
    return None


def _worker_ode(job: dict) -> dict:
    sim = _sim_ode(job["eq"])
    if sim is None:
        return dict(id=job["eq"]["id"], dim=job["eq"]["dim"], noise=job["noise"], seed=job["seed"], valid=False)
    T_sim, t_obs, X_clean, t_fut, x0_fut, X_fut, t_ic2, x0_ic2, X_ic2, true_exprs = sim
    noise = float(job["noise"])
    seed = int(job["seed"])
    rng = np.random.default_rng(5000 + seed * 997 + int(job["eq"]["id"]) * 17 + int(round(noise * 1000)))
    if noise > 0.0:
        sig = noise * np.maximum(np.std(X_clean, axis=0, keepdims=True), 1e-300)
        X_noisy = X_clean + rng.normal(0.0, sig, size=X_clean.shape)
    else:
        X_noisy = X_clean.copy()

    out = dict(id=job["eq"]["id"], dim=int(job["eq"]["dim"]), horizon_T=float(T_sim), noise=noise, seed=seed, valid=True, has_ic2=(X_ic2 is not None))
    methods = [
        ("weak_qip", lambda: solve_ode_weak_qip(t_obs, X_noisy, time_limit=job["time_limit"], seed=42 + seed, matched_library=False, use_qip_fallback=True)),
        ("weak_qip_nofb", lambda: solve_ode_weak_qip(t_obs, X_noisy, time_limit=job["time_limit"], seed=42 + seed, matched_library=False, use_qip_fallback=False)),
        ("weak_qip_matched", lambda: solve_ode_weak_qip(t_obs, X_noisy, time_limit=job["time_limit"], seed=42 + seed, matched_library=True, use_qip_fallback=False)),
        ("pysindy_weak", lambda: solve_ode_pysindy(t_obs, X_noisy, mode="weak", time_limit=job["time_limit"], seed=42 + seed)),
        ("pysindy_smooth", lambda: solve_ode_pysindy(t_obs, X_noisy, mode="smooth_fd", time_limit=job["time_limit"], seed=42 + seed)),
        ("pysindy_fd", lambda: solve_ode_pysindy(t_obs, X_noisy, mode="fd", time_limit=job["time_limit"], seed=42 + seed)),
    ]
    for mname, fn in methods:
        res = fn()
        ev = evaluate_ode_generalization(res["exprs"], true_exprs, t_fut, x0_fut, X_fut, t_ic2, x0_ic2, X_ic2)
        out[mname] = dict(
            future_r2=ev["future_r2"],
            future_r2_90=ev["future_r2_90"],
            future_r2_99=ev["future_r2_99"],
            ic2_r2=ev["ic2_r2"],
            ic2_r2_90=ev["ic2_r2_90"],
            ic2_r2_99=ev["ic2_r2_99"],
            elapsed=round(float(res["elapsed"]), 4),
            timed_out=bool(res.get("timed_out", False)),
            pred_exprs=[str(e) for e in res["exprs"]],
        )
    return out


# ------------------------------------------------------------------------------
# Study 7: Theorem 2 Finite-Sample Noisy Phase-Transition Verification
# ------------------------------------------------------------------------------
def _thm2_cell_worker(args: tuple[float, float, int]) -> dict:
    rho_cap, eta, n_trials = args
    x0, x1, x2, x3 = sp.symbols("x0 x1 x2 x3")
    var_exprs = [x0, x1, x2, x3]
    target_exps = {
        (sp.Integer(2), sp.Integer(1), sp.Integer(-1), sp.Integer(0)),
        (sp.Integer(2), sp.Integer(0), sp.Integer(-1), sp.Integer(1)),
    }

    def _extract_two_mon_exps(expr: sp.Expr) -> set[tuple[sp.Rational, ...]] | None:
        expr_e = sp.expand(expr)
        if not isinstance(expr_e, sp.Add) or len(expr_e.args) != 2:
            return None
        out_set = set()
        for term in expr_e.args:
            ex = []
            for s in var_exprs:
                p_deg = term.as_coeff_exponent(s)[1]
                if not isinstance(p_deg, (sp.Integer, sp.Rational)):
                    return None
                ex.append(sp.Rational(p_deg))
            out_set.add(tuple(ex))
        return out_set

    cert_holds = 0
    emp_exact = 0
    rho_vals = []
    bound_vals = []
    for tr in range(n_trials):
        rng = np.random.default_rng(30000 + int(round(rho_cap * 10000)) * 37 + int(round(eta * 10000)) * 7 + tr)
        n = 160
        h = n // 2
        lx0 = rng.uniform(-1.2, 1.2, size=n)
        lx2 = rng.uniform(-1.2, 1.2, size=n)
        # Controlled two-regime tail separation (Theorem 2 deterministic dominance margin)
        lx1_p = rng.uniform(-1.2, 1.2, size=h)
        lx3_p = lx1_p + np.log(rng.uniform(0.25 * rho_cap, rho_cap, size=h))
        lx3_n = rng.uniform(-1.2, 1.2, size=h)
        lx1_n = lx3_n + np.log(rng.uniform(0.25 * rho_cap, rho_cap, size=h))
        X = np.exp(np.column_stack([lx0, np.concatenate([lx1_p, lx1_n]), lx2, np.concatenate([lx3_p, lx3_n])]))
        m1 = (X[:, 0] ** 2) * X[:, 1] / X[:, 2]
        m2 = (X[:, 0] ** 2) * X[:, 3] / X[:, 2]
        y_clean = m1 - m2
        if eta > 0.0:
            delta = rng.uniform(-eta, eta, size=n)
            y = y_clean * (1.0 + delta)
        else:
            y = y_clean

        pos_idx = np.where(y_clean > 0)[0]
        neg_idx = np.where(y_clean < 0)[0]
        p_ord = pos_idx[np.argsort(np.abs(y[pos_idx]))]
        n_ord = neg_idx[np.argsort(np.abs(y[neg_idx]))]
        ip = p_ord[-max(8, int(0.45 * len(p_ord))) :]
        in_ = n_ord[-max(8, int(0.45 * len(n_ord))) :]

        rho_p = float(np.max(m2[ip] / m1[ip]))
        rho_n = float(np.max(m1[in_] / m2[in_]))
        Lp = np.log(X[ip]) - np.mean(np.log(X[ip]), axis=0, keepdims=True)
        Ln = np.log(X[in_]) - np.mean(np.log(X[in_]), axis=0, keepdims=True)
        sp_min = float(np.linalg.svd(Lp, compute_uv=False)[-1])
        sn_min = float(np.linalg.svd(Ln, compute_uv=False)[-1])
        noise_term = (eta / (1.0 - eta)) if eta < 1.0 else math.inf
        b_p = (math.sqrt(len(ip)) / max(sp_min, 1e-12)) * ((rho_p / max(1.0 - rho_p, 1e-12)) + noise_term)
        b_n = (math.sqrt(len(in_)) / max(sn_min, 1e-12)) * ((rho_n / max(1.0 - rho_n, 1e-12)) + noise_term)
        b_max = max(b_p, b_n)
        rho_vals.append(max(rho_p, rho_n))
        bound_vals.append(min(b_max, 50.0))
        if b_max < 0.25:
            cert_holds += 1

        cands = fit_two_monomial_sum(X, y, var_exprs)
        ok_emp = False
        for _, e_pred in cands[:2]:
            if _extract_two_mon_exps(e_pred) == target_exps:
                p_ev = safe_sym_eval(e_pred, X, 4)
                if p_ev is not None and calc_nrmse(y_clean, p_ev) < max(1e-3, 3.0 * eta):
                    ok_emp = True
                    break
        if ok_emp:
            emp_exact += 1

    return dict(
        rho_cap=rho_cap, noise_eta=eta, n_trials=n_trials,
        mean_rho_bar=round(float(np.mean(rho_vals)) if rho_vals else 1.0, 4),
        median_thm2_bound=round(float(np.median(bound_vals)) if bound_vals else 50.0, 4),
        thm2_cert_rate=round(cert_holds / n_trials, 4),
        empirical_recovery_rate=round(emp_exact / n_trials, 4),
    )


def run_theorem2_phase_verification(n_trials: int = 25, workers: int = 1) -> list[dict]:
    """Validate Theorem 2's analytical noisy opposite-sign recovery boundary against actual fit_two_monomial_sum."""
    rho_caps = [0.015, 0.03, 0.05, 0.08, 0.15, 0.35, 0.65, 0.78, 0.90]
    noises = [0.0, 0.005, 0.015, 0.022]
    tasks = [(rc, eta, n_trials) for rc in rho_caps for eta in noises]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(_thm2_cell_worker, tasks))
    return [_thm2_cell_worker(t) for t in tasks]


def _load_srsd_catalog(srsd_dir: str) -> list[dict]:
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
        if tier != "unknown":
            tasks.append(dict(idx=idx, name=cls_name, sub=tier))
    return tasks


def _load_odebench_systems(ode_dir: str) -> list[dict]:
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
            init0=eq["init"][0],
            init1=eq["init"][1] if len(eq["init"]) > 1 else eq["init"][0],
            eq_strs=eq_strs,
        ))
    return systems


def _worker_boundary_cluster(job: dict) -> dict:
    """Study 8: Boundary-crossing nonlinear intra-cluster additive intervention."""
    item = job["item"]
    seed = int(job["seed"])
    method = job["method"]
    try:
        X_tr, y_tr, X_val, y_val, X_tst, y_tst = sample_boundary_cluster_task(
            item, n_tr=80, n_val=60, n_tst=200, seed=9000 + 100 * seed + int(job["idx"])
        )
        if method == "qip_clustered":
            res = solve_qip_sr(X_tr, y_tr, X_val, y_val, time_limit=job["time_limit"], seed=42 + seed, scale_mode="clustered", enforce_hard_timeout=True)
        elif method == "qip_independent":
            res = solve_qip_sr(X_tr, y_tr, X_val, y_val, time_limit=job["time_limit"], seed=42 + seed, scale_mode="independent", enforce_hard_timeout=True)
        elif method == "qip_unscaled":
            res = solve_qip_sr(X_tr, y_tr, X_val, y_val, time_limit=job["time_limit"], seed=42 + seed, scale_mode="none", enforce_hard_timeout=True)
        elif method == "pyoperon_scaled":
            res = run_pyoperon_scaled(X_tr, y_tr, X_val, y_val, time_limit=job["time_limit"], seed=42 + seed)
        elif method == "pyoperon":
            res = run_pyoperon(X_tr, y_tr, X_val, y_val, time_limit=job["time_limit"], seed=42 + seed)
        else:
            raise ValueError(method)

        pred_expr = res["best_expr"]
        p_tst, agree = _eval_pred_with_native(res, X_tst, item["dim"])
        tst_nrmse = calc_nrmse(y_tst, p_tst) if p_tst is not None else 1e6
        chk = symbolic_equivalence_check(pred_expr, item["expr"], item["dim"], id_nrmse=tst_nrmse)
        return dict(
            suite="boundary_cluster", name=item["name"], method=method, seed=seed,
            time_limit=float(job["time_limit"]),
            ok_1e4=bool(tst_nrmse < 1e-4),
            exact_identity=bool(chk["exact_identity"]),
            structure_exact=bool(chk["structure_exact"]),
            coeff_approx=bool(chk["coeff_approx"]),
            ned=float(chk["ned"]),
            ned_backend=chk["ned_backend"],
            ned_status=chk["ned_status"],
            tst_nrmse=float(min(tst_nrmse, 1e6)),
            native_sympy_diff=float(min(agree, 1e6)) if agree is not None and math.isfinite(agree) else None,
            elapsed=round(float(res["elapsed"]), 4),
            timed_out=bool(res.get("timed_out", False)),
            true_expr=str(item["expr"]),
            pred_expr=str(pred_expr),
        )
    except Exception as exc:
        return dict(
            suite="boundary_cluster", name=item["name"], method=method, seed=seed,
            time_limit=float(job["time_limit"]), ok_1e4=False, exact_identity=False,
            structure_exact=False, coeff_approx=False, ned=1.0, ned_backend="none",
            ned_status="invalid", tst_nrmse=1e6, elapsed=0.0, timed_out=False, err=str(exc)[:100],
        )


def _build_dataset_manifest(data_root: Path) -> dict:
    out = {}
    candidates = [
        ("srsd_feynman_py", data_root / "srsd-benchmark" / "datasets" / "feynman.py"),
        ("llmsr_hdf5", data_root / "llm_srbench_hf" / "lsr_bench_data.hdf5"),
        ("odebench_equations_py", data_root / "odebench" / "odebench" / "strogatz_equations.py"),
    ]
    for _, _, pq_fn in LLMSR_SPLITS:
        candidates.append((f"llmsr_{pq_fn}", data_root / "llm_srbench_hf" / "data" / pq_fn))
    for k, p in candidates:
        if p.exists() and p.is_file():
            h = hashlib.sha256()
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            out[k] = dict(sha256=h.hexdigest(), bytes=p.stat().st_size)
    return out


def _build_source_manifest() -> dict:
    import importlib.metadata as imeta

    files = [
        "src/sycert/qip_sr.py",
        "src/sycert/blind_suite.py",
        "src/sycert/weak_qip_ode.py",
        "src/sycert/baselines.py",
        "src/sycert/sr_metrics.py",
        "scripts/run_icml2026_suite.py",
        "scripts/build_icml_paper_artifacts.py",
    ]
    hashes = {}
    for rel in files:
        p = ROOT / rel
        if p.exists():
            hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    pkgs = {}
    dist_map = {"sklearn": "scikit-learn"}
    for mod in ("numpy", "scipy", "sympy", "sklearn", "pandas", "h5py", "pyoperon", "gplearn", "pysindy", "zss"):
        ver = None
        try:
            ver = imeta.version(dist_map.get(mod, mod))
        except Exception:
            pass
        if not ver:
            try:
                m = __import__(mod)
                ver = str(getattr(m, "__version__", "installed"))
            except Exception:
                ver = "missing"
        pkgs[mod] = str(ver)
    cpu_model = platform.processor()
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    return dict(
        engine_sha256=engine_sha256(),
        source_sha256=hashes,
        packages=pkgs,
        platform=platform.platform(),
        cpu_model=cpu_model,
        cpu_count=os.cpu_count(),
        python=platform.python_version(),
        omp_threads=os.environ.get("OMP_NUM_THREADS"),
        openblas_threads=os.environ.get("OPENBLAS_NUM_THREADS"),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default=str(ROOT / "data"))
    ap.add_argument("--out", type=str, default=str(ROOT / "results" / "icml2026_frozen_results.json"))
    ap.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    ap.add_argument("--time-limit", type=float, default=8.0)
    args = ap.parse_args()

    data_root = Path(args.data_root)
    hf_dir = data_root / "llm_srbench_hf"
    h5_path = str(hf_dir / "lsr_bench_data.hdf5")
    srsd_dir = str(data_root / "srsd-benchmark")
    ode_dir = str(data_root / "odebench")

    srsd_cat = _load_srsd_catalog(srsd_dir)
    blind_cat = load_blind_suite()
    si_cat = load_scale_intervention_suite()
    ode_cat = _load_odebench_systems(ode_dir)
    llmsr_cat = []
    idx = 0
    for sname, h5g, pq_fn in LLMSR_SPLITS:
        df = pd.read_parquet(hf_dir / "data" / pq_fn)
        for _, row in df.iterrows():
            syms = [str(s) for s in list(row["symbols"])]
            llmsr_cat.append(dict(
                idx=idx, split=sname, h5_group=h5g, name=str(row["name"]),
                expression=str(row["expression"]), input_symbols=syms[1:], h5_path=h5_path,
            ))
            idx += 1

    t_start = time.perf_counter()
    full_flags = MECHANISTIC_ABLATIONS[0][1]

    srsd_jobs, blind_jobs, si_jobs, llmsr_jobs, ode_jobs = [], [], [], [], []

    # Study 1: SRSD-120 (3 seeds clean x 5 methods, 1 seed official dummy x 5, 1% noise x 3, + 1s/30s budget sweep x 3)
    for seed in (0, 1, 2):
        for method in ("qip_sr", "pyoperon_scaled", "pyoperon", "gplearn", "omp_elem"):
            for tk in srsd_cat:
                srsd_jobs.append({**tk, "tag": "clean", "method": method, "seed": seed, "noise": 0.0, "add_dummy": False, "srsd_dir": srsd_dir, "time_limit": args.time_limit, "flags": full_flags if method == "qip_sr" else None})
    for method in ("qip_sr", "pyoperon_scaled", "pyoperon", "gplearn", "omp_elem"):
        for tk in srsd_cat:
            srsd_jobs.append({**tk, "tag": "official_dummy", "method": method, "seed": 0, "noise": 0.0, "add_dummy": True, "srsd_dir": srsd_dir, "time_limit": args.time_limit, "flags": full_flags if method == "qip_sr" else None})
    for method in ("qip_sr", "pyoperon_scaled", "pyoperon"):
        for tk in srsd_cat:
            srsd_jobs.append({**tk, "tag": "noise_1e2", "method": method, "seed": 0, "noise": 1e-2, "add_dummy": False, "srsd_dir": srsd_dir, "time_limit": args.time_limit, "flags": full_flags if method == "qip_sr" else None})
    # Budget sweep (2.0s and 30.0s on seed 0; 8.0s already in clean seed 0! Integer max_time >= 1s fair to PyOperon)
    for blim, btag in ((2.0, "budget_2s"), (30.0, "budget_30s")):
        for method in ("qip_sr", "pyoperon_scaled", "pyoperon"):
            for tk in srsd_cat:
                srsd_jobs.append({**tk, "tag": btag, "method": method, "seed": 0, "noise": 0.0, "add_dummy": False, "srsd_dir": srsd_dir, "time_limit": blim, "flags": full_flags if method == "qip_sr" else None})

    # Study 2: Holdout-50 (Classical-30 + RealScale-20, 3 seeds x 5 methods)
    for seed in (0, 1, 2):
        for method in ("qip_sr", "pyoperon_scaled", "pyoperon", "gplearn", "omp_elem"):
            for i_b, tk in enumerate(blind_cat):
                blind_jobs.append(dict(idx=i_b, task=tk, tag="blind", method=method, seed=seed, time_limit=args.time_limit, flags=full_flags if method == "qip_sr" else None))

    # Study 3: Controlled Scale-Equivariance Intervention (20 equations x 5 spans x 5 methods)
    for span in (0.0, 4.0, 8.0, 16.0, 24.0):
        for method in ("qip_clustered", "qip_independent", "qip_unscaled", "pyoperon_scaled", "pyoperon"):
            for i_s, item in enumerate(si_cat):
                si_jobs.append(dict(idx=i_s, item=item, span=span, method=method, seed=0, time_limit=args.time_limit))

    # Study 4: LLM-SRBench (240 tasks x 5 methods)
    for method in ("qip_sr", "pyoperon_scaled", "pyoperon", "gplearn", "omp_elem"):
        for tk in llmsr_cat:
            llmsr_jobs.append({**tk, "tag": "main", "method": method, "time_limit": args.time_limit, "flags": full_flags if method == "qip_sr" else None})

    # Study 5: Mechanistic 10-Arm Controlled Ablation (SRSD-120 x 3 seeds for 7 core arms + seed 0 for all 10; LLM-SRBench 240 for all 10)
    core_3seed_arms = {"scale_indep", "scale_none", "no_two_mon", "no_qpeel", "no_pullback", "lp_bp_matched", "omp_only"}
    for arm_name, flags in MECHANISTIC_ABLATIONS[1:]:
        seeds_use = (0, 1, 2) if arm_name in core_3seed_arms else (0,)
        for seed in seeds_use:
            for tk in srsd_cat:
                srsd_jobs.append({**tk, "tag": f"abl_{arm_name}", "method": "qip_sr", "seed": seed, "noise": 0.0, "add_dummy": False, "srsd_dir": srsd_dir, "time_limit": args.time_limit, "flags": flags})
        for tk in llmsr_cat:
            llmsr_jobs.append({**tk, "tag": f"abl_{arm_name}", "method": "qip_sr", "time_limit": args.time_limit, "flags": flags})

    # Study 6: ODEBench-63 (3 seeds x 3 noise levels x 63 systems x 6 methods)
    for seed in (0, 1, 2):
        for noise in (0.0, 0.01, 0.05):
            for eq in ode_cat:
                ode_jobs.append(dict(eq=eq, noise=noise, seed=seed, time_limit=args.time_limit))

    # Study 8: Boundary-crossing nonlinear intra-cluster additive intervention (10 laws x 3 seeds x 5 methods)
    bc_cat = load_boundary_cluster_suite()
    bc_jobs = []
    for seed in (0, 1, 2):
        for method in ("qip_clustered", "qip_independent", "qip_unscaled", "pyoperon_scaled", "pyoperon"):
            for i_bc, item in enumerate(bc_cat):
                bc_jobs.append(dict(idx=i_bc, item=item, method=method, seed=seed, time_limit=args.time_limit))

    total_jobs = len(srsd_jobs) + len(blind_jobs) + len(si_jobs) + len(bc_jobs) + len(llmsr_jobs) + len(ode_jobs)
    manifest = _build_source_manifest()
    manifest["dataset_sha256"] = _build_dataset_manifest(data_root)
    print(f"=== ICML 2026 Frozen QIP-SR Suite v2 (workers={args.workers}, HARD cap={args.time_limit:.1f}s) ===", flush=True)
    print(f"    ENGINE_SHA256 = {manifest['engine_sha256']}", flush=True)
    print(f"    Jobs: SRSD={len(srsd_jobs)}, Holdout50={len(blind_jobs)}, ScaleInt={len(si_jobs)}, BoundaryCl={len(bc_jobs)}, LLM-SR={len(llmsr_jobs)}, ODE={len(ode_jobs)} (Total={total_jobs})", flush=True)

    # Study 7: Run Theorem 2 finite-sample noisy phase-transition experiment first (~10s)
    thm2_phase = run_theorem2_phase_verification(workers=min(8, args.workers))
    print(f"    Completed Theorem 2 phase-transition verification ({len(thm2_phase)} grid points) in {time.perf_counter()-t_start:.1f}s", flush=True)

    srsd_res, blind_res, si_res, bc_res, llmsr_res, ode_res = [], [], [], [], [], []
    done_cnt = 0

    def _collect(futs, bucket, label):
        nonlocal done_cnt
        for fut in as_completed(futs):
            bucket.append(fut.result())
            done_cnt += 1
            if done_cnt % 500 == 0 or done_cnt == total_jobs:
                print(f"  [progress] {done_cnt}/{total_jobs} ({100.0*done_cnt/max(total_jobs,1):.1f}%) | {label} | {time.perf_counter()-t_start:.1f}s", flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        # Submit smallest/fastest suites first so progress streams continuously!
        fbc = [ex.submit(_worker_boundary_cluster, j) for j in bc_jobs]
        fsi = [ex.submit(_worker_scale_intervention, j) for j in si_jobs]
        fo = [ex.submit(_worker_ode, j) for j in ode_jobs]
        fb = [ex.submit(_worker_blind, j) for j in blind_jobs]
        fl = [ex.submit(_worker_llmsr, j) for j in llmsr_jobs]
        fs = [ex.submit(_worker_srsd, j) for j in srsd_jobs]
        _collect(fbc, bc_res, "BoundaryCl")
        _collect(fsi, si_res, "ScaleInt")
        _collect(fo, ode_res, "ODEBench")
        _collect(fb, blind_res, "Holdout50")
        _collect(fl, llmsr_res, "LLM-SR")
        _collect(fs, srsd_res, "SRSD-120")

    dt_all = time.perf_counter() - t_start
    print(f"\nCompleted {total_jobs} jobs in {dt_all:.1f}s!", flush=True)

    # Strict hard-budget audit across ALL 8.0s runs (zero soft tolerance!)
    el_8s = [r["elapsed"] for r in srsd_res + blind_res + si_res + bc_res + llmsr_res if r.get("time_limit", args.time_limit) == args.time_limit]
    if el_8s:
        a = np.asarray(el_8s, dtype=float)
        print(f"Strict 8.0s Hard-Budget Audit: median={np.median(a):.2f}s | p95={np.quantile(a, 0.95):.2f}s | max={np.max(a):.3f}s | >8.00s={int(np.sum(a > args.time_limit))}/{len(a)} | >8.10s={int(np.sum(a > args.time_limit + 0.1))}/{len(a)}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        meta={
            **manifest,
            "hard_time_limit": args.time_limit,
            "workers": args.workers,
            "elapsed_total_sec": round(dt_all, 1),
            "cli_args": vars(args),
        },
        srsd120=srsd_res,
        blind50=blind_res,
        scale_intervention=si_res,
        boundary_cluster=bc_res,
        llmsrbench=llmsr_res,
        odebench=ode_res,
        theorem2_phase=thm2_phase,
    )
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
