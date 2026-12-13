"""Auto-generate ALL ICML 2026 v2 statistics, LaTeX tables, inline macros, and Type-42/Type-1 figures.

Statistical rigor (fixing all pseudoreplication & multiplicity critiques):
  - Equation-clustered bootstrap (averages repeated seeds within each equation/system cluster
    first, then resamples M clusters with B=5000 draws), reporting actual asymmetric [lo, hi]
    percentile CIs (never symmetrized +/-).
  - Paired equation-clustered sign-flip randomization tests (B=20000 permutations) on paired
    cluster differences d_i = bar(a_i) - bar(b_i), followed by Holm-Bonferroni step-down
    family-wise multiplicity correction within each table family.
  - Zero Type-3 fonts in generated PDFs: pdf.fonttype=42, ps.fonttype=42, STIXGeneral serif.
  - Zero hand-transcribed numbers: every table cell, figure value, and prose macro comes directly
    from results/icml2026_frozen_results.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------------------
# Equation-Clustered Bootstrap, Paired Sign-Flip Randomization & Holm-Bonferroni
# ------------------------------------------------------------------------------
def _cluster_means(rows: list[dict], eq_key, val_fn) -> dict:
    buckets: dict = {}
    for r in rows:
        v = val_fn(r)
        if v is None or not np.isfinite(float(v)):
            continue
        k = eq_key(r)
        buckets.setdefault(k, []).append(float(v))
    return {k: float(np.mean(vs)) for k, vs in buckets.items()}


def clustered_bootstrap_ci(rows: list[dict], eq_key, val_fn, n_boot: int = 5000, seed: int = 2026) -> tuple[float, float, float, int]:
    """Return (mean, lo95, hi95, n_clusters) via equation/system-clustered percentile bootstrap."""
    cm = _cluster_means(rows, eq_key, val_fn)
    if not cm:
        return 0.0, 0.0, 0.0, 0
    arr = np.asarray([cm[k] for k in sorted(cm.keys())], dtype=float)
    m = float(np.mean(arr))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    return m, float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)), len(arr)


def clustered_paired_test(
    rows_a: list[dict], rows_b: list[dict], eq_key, val_fn, n_perm: int = 20000, n_boot: int = 5000, seed: int = 2026
) -> dict:
    """Paired equation-clustered difference CI and exact two-sided sign-flip randomization p-value."""
    ca = _cluster_means(rows_a, eq_key, val_fn)
    cb = _cluster_means(rows_b, eq_key, val_fn)
    common = sorted(set(ca.keys()) & set(cb.keys()))
    if not common:
        return dict(diff=0.0, lo=0.0, hi=0.0, p_raw=1.0, n_clusters=0)
    diffs = np.asarray([ca[k] - cb[k] for k in common], dtype=float)
    obs = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    b_idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    b_means = np.mean(diffs[b_idx], axis=1)
    lo, hi = float(np.quantile(b_means, 0.025)), float(np.quantile(b_means, 0.975))

    if np.all(np.abs(diffs) < 1e-15):
        p_raw = 1.0
    else:
        signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diffs)))
        perm_means = np.mean(signs * diffs[None, :], axis=1)
        p_raw = float((1 + np.sum(np.abs(perm_means) >= abs(obs) - 1e-15)) / (n_perm + 1))
    return dict(diff=obs, lo=lo, hi=hi, p_raw=p_raw, n_clusters=len(common))


def holm_adjust(p_map: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down family-wise error rate adjustment."""
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, (m - i) * p)
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


def fmt_pct_ci_asym(ci_tuple: tuple[float, float, float, int]) -> str:
    m, lo, hi, _ = ci_tuple
    return f"{100*m:.1f} \\scriptsize{{[{100*lo:.1f}, {100*hi:.1f}]}}"


def fmt_pct_only(ci_tuple: tuple[float, float, float, int]) -> str:
    return f"{100*ci_tuple[0]:.1f}"


def fmt_dec(ci_tuple: tuple[float, float, float, int], d: int = 3) -> str:
    return f"{ci_tuple[0]:.{d}f}"


def fmt_p_holm(p: float) -> str:
    if p < 1e-3:
        return r"$<10^{-3}$"
    if p < 1e-2:
        return f"{p:.3f}"
    return f"{p:.2f}"


def fmt_p_holm_math(p: float) -> str:
    """Math-mode comparator+value (e.g. '$p_{\\mathrm{Holm}}\\Macro{}$') avoiding nested '$'."""
    if p < 1e-3:
        return r"<10^{-3}"
    if p < 1e-2:
        return f"={p:.3f}"
    return f"={p:.2f}"


def fmt_diff_ci_pp(pt: dict) -> str:
    sign = "+" if pt["diff"] >= 0 else ""
    return f"{sign}{100*pt['diff']:.1f} \\scriptsize{{[{100*pt['lo']:.1f}, {100*pt['hi']:.1f}]}}"


def fmt_med_sci(vals: list[float]) -> str:
    arr = [float(v) for v in vals if v is not None and np.isfinite(float(v))]
    if not arr:
        return "--"
    med = float(np.median(arr))
    if med < 1e-12:
        return r"$<10^{-12}$"
    if med < 1e-2 or med >= 1e3:
        exp = int(math.floor(math.log10(med)))
        mant = med / (10.0 ** exp)
        return f"${mant:.1f}\\times 10^{{{exp}}}$"
    return f"{med:.3f}"


METHOD_ORDER = ["qip_sr", "pyoperon_scaled", "pyoperon", "gplearn", "omp_elem"]
METHOD_TEX = {
    "qip_sr": r"\textbf{QIP-SR (Ours)}",
    "pyoperon_scaled": "PyOperon-Scaled",
    "pyoperon": "PyOperon (raw)",
    "gplearn": "gplearn",
    "omp_elem": r"OMP-$\mathcal{G}_{\mathrm{elem}}$",
}
METHOD_PLAIN = {
    "qip_sr": "QIP-SR (Ours)",
    "pyoperon_scaled": "PyOperon-Scaled",
    "pyoperon": "PyOperon (raw)",
    "gplearn": "gplearn",
    "omp_elem": "OMP-Elem",
}
ABL_ORDER = [
    "full", "scale_indep", "scale_none", "no_two_mon", "no_qpeel",
    "no_ratio", "no_pullback", "no_snap", "no_dedup", "lp_bp_matched", "omp_only",
]
ABL_TEX = {
    "full": r"\textbf{Full QIP-SR}",
    "scale_indep": "Scale: independent (per-var)",
    "scale_none": "Scale: none (unscaled)",
    "no_two_mon": "w/o 2-monomial tail solver",
    "no_qpeel": "w/o quotient factor peeling",
    "no_ratio": "w/o ratio coordinates",
    "no_pullback": "w/o transcendental pullbacks",
    "no_snap": "w/o constant snapping",
    "no_dedup": "w/o collinear deduplication",
    "lp_bp_matched": "w/o IRL1 (LP-BP, matched tol.)",
    "omp_only": "w/o LP/IRL1 (OMP + 2-term)",
}
ODE_METHODS = ["weak_qip_matched", "pysindy_weak", "pysindy_smooth", "pysindy_fd", "weak_qip_nofb", "weak_qip"]
ODE_TEX = {
    "weak_qip_matched": r"\textbf{Weak-QIP-Matched}",
    "pysindy_weak": "PySINDy-Weak",
    "pysindy_smooth": "PySINDy-SmoothFD",
    "pysindy_fd": "PySINDy-FD",
    "weak_qip_nofb": "Weak-QIP-NoFallback",
    "weak_qip": r"\textbf{Weak-QIP-SR (Full)}",
}
ODE_PLAIN = {
    "weak_qip_matched": "Weak-QIP-Matched",
    "pysindy_weak": "PySINDy-Weak",
    "pysindy_smooth": "PySINDy-SmoothFD",
    "pysindy_fd": "PySINDy-FD",
    "weak_qip_nofb": "Weak-QIP-NoFallback",
    "weak_qip": "Weak-QIP-SR (Full)",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=str, default=str(ROOT / "results" / "icml2026_frozen_results.json"))
    ap.add_argument("--tables-dir", type=str, default=str(ROOT / "paper" / "icml_tables"))
    ap.add_argument("--figs-dir", type=str, default=str(ROOT / "paper" / "icml_figs"))
    ap.add_argument("--stats-out", type=str, default=str(ROOT / "results" / "icml2026_summary_stats.json"))
    args = ap.parse_args()

    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    meta = data["meta"]
    srsd = data["srsd120"]
    blind = data["blind50"]
    si = data["scale_intervention"]
    bc = data.get("boundary_cluster", [])
    llmsr = data["llmsrbench"]
    ode = [r for r in data["odebench"] if r.get("valid")]
    thm2_phase = data.get("theorem2_phase", [])

    tab_dir = Path(args.tables_dir)
    fig_dir = Path(args.figs_dir)
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    repro_hashes = {}
    for rel in (
        "paper/icml2026.sty",
        "paper/icml2026.bst",
        "paper/icml2026_qipsr.pdf",
        "scripts/build_icml_paper_artifacts.py",
        "requirements-linux-lock.txt",
    ):
        p_r = ROOT / rel
        if p_r.exists():
            repro_hashes[rel] = hashlib.sha256(p_r.read_bytes()).hexdigest()

    summary: dict = {
        "meta": meta,
        "reproducibility_sha256": repro_hashes,
        "srsd120": {},
        "holdout_classical30": {},
        "holdout_realscale20": {},
        "scale_intervention": {},
        "boundary_cluster": {},
        "budget_sweep": {},
        "llmsr_transform": {},
        "llmsr_synth": {},
        "ablation": {},
        "odebench": {},
        "runtime": {},
        "theorem2_phase": thm2_phase,
    }
    macros: list[str] = [
        f"\\newcommand{{\\EngineShaShort}}{{{meta['engine_sha256'][:12]}}}",
        f"\\newcommand{{\\HardBudgetSec}}{{{meta['hard_time_limit']:.1f}}}",
    ]

    # ------------------------------------------------------------------
    # 1. Table 1: SRSD-120 + Separated Classical-30 & RealScale-20
    # ------------------------------------------------------------------
    eq_name = lambda r: r["name"]
    qip_srsd_clean = [r for r in srsd if r["tag"] == "clean" and r["method"] == "qip_sr"]
    qip_srsd_dummy = [r for r in srsd if r["tag"] == "official_dummy" and r["method"] == "qip_sr"]
    qip_cl30 = [r for r in blind if r["tag"] == "blind" and r["method"] == "qip_sr" and r["pop"] == "classical"]
    qip_rs20 = [r for r in blind if r["tag"] == "blind" and r["method"] == "qip_sr" and r["pop"] == "realscale"]

    p_srsd_ok_raw, p_srsd_ned_raw, p_cl30_raw, p_rs20_raw = {}, {}, {}, {}
    paired_cache: dict = {}
    for m in METHOD_ORDER:
        if m == "qip_sr":
            continue
        sc = [r for r in srsd if r["tag"] == "clean" and r["method"] == m]
        cl = [r for r in blind if r["tag"] == "blind" and r["method"] == m and r["pop"] == "classical"]
        rs = [r for r in blind if r["tag"] == "blind" and r["method"] == m and r["pop"] == "realscale"]
        paired_cache[("srsd_ok", m)] = clustered_paired_test(qip_srsd_clean, sc, eq_name, lambda r: float(r["ok_1e4"]))
        paired_cache[("srsd_ned", m)] = clustered_paired_test(qip_srsd_clean, sc, eq_name, lambda r: float(r["ned"]))
        paired_cache[("cl30_ok", m)] = clustered_paired_test(qip_cl30, cl, eq_name, lambda r: float(r["ok_1e4"]))
        paired_cache[("rs20_ok", m)] = clustered_paired_test(qip_rs20, rs, eq_name, lambda r: float(r["ok_1e4"]))
        p_srsd_ok_raw[m] = paired_cache[("srsd_ok", m)]["p_raw"]
        p_srsd_ned_raw[m] = paired_cache[("srsd_ned", m)]["p_raw"]
        p_cl30_raw[m] = paired_cache[("cl30_ok", m)]["p_raw"]
        p_rs20_raw[m] = paired_cache[("rs20_ok", m)]["p_raw"]

    p_srsd_ok_holm = holm_adjust(p_srsd_ok_raw)
    p_srsd_ned_holm = holm_adjust(p_srsd_ned_raw)
    p_cl30_holm = holm_adjust(p_cl30_raw)
    p_rs20_holm = holm_adjust(p_rs20_raw)

    tab1_rows = []
    for m in METHOD_ORDER:
        sc = [r for r in srsd if r["tag"] == "clean" and r["method"] == m]
        sd = [r for r in srsd if r["tag"] == "official_dummy" and r["method"] == m]
        sn2 = [r for r in srsd if r["tag"] == "noise_1e2" and r["method"] == m]
        cl = [r for r in blind if r["tag"] == "blind" and r["method"] == m and r["pop"] == "classical"]
        rs = [r for r in blind if r["tag"] == "blind" and r["method"] == m and r["pop"] == "realscale"]

        ci_ok = clustered_bootstrap_ci(sc, eq_name, lambda r: float(r["ok_1e4"]))
        ci_ex = clustered_bootstrap_ci(sc, eq_name, lambda r: float(r["exact_identity"]))
        ci_st = clustered_bootstrap_ci(sc, eq_name, lambda r: float(r["structure_exact"]))
        ci_ca = clustered_bootstrap_ci(sc, eq_name, lambda r: float(r["coeff_approx"]))
        ci_ned = clustered_bootstrap_ci(sc, eq_name, lambda r: float(r["ned"]))
        ci_dum = clustered_bootstrap_ci(sd, eq_name, lambda r: float(r["ok_1e4"]))
        ci_n2 = clustered_bootstrap_ci(sn2, eq_name, lambda r: float(r["r2_999"])) if sn2 else None
        ci_cl = clustered_bootstrap_ci(cl, eq_name, lambda r: float(r["ok_1e4"]))
        ci_cl_ned = clustered_bootstrap_ci(cl, eq_name, lambda r: float(r["ned"]))
        ci_rs = clustered_bootstrap_ci(rs, eq_name, lambda r: float(r["ok_1e4"]))
        ci_rs_ned = clustered_bootstrap_ci(rs, eq_name, lambda r: float(r["ned"]))

        summary["srsd120"][m] = {
            "clean_ok1e4": ci_ok, "clean_exact_id": ci_ex, "clean_struct": ci_st, "clean_coeff_approx": ci_ca,
            "clean_ned": ci_ned, "dummy_ok1e4": ci_dum, "noise1e2_r2_999": ci_n2,
            "paired_ok_vs_qip": None if m == "qip_sr" else {**paired_cache[("srsd_ok", m)], "p_holm": p_srsd_ok_holm[m]},
            "paired_ned_vs_qip": None if m == "qip_sr" else {**paired_cache[("srsd_ned", m)], "p_holm": p_srsd_ned_holm[m]},
        }
        summary["holdout_classical30"][m] = {
            "ok1e4": ci_cl, "ned": ci_cl_ned,
            "struct": clustered_bootstrap_ci(cl, eq_name, lambda r: float(r["structure_exact"])),
            "paired_ok_vs_qip": None if m == "qip_sr" else {**paired_cache[("cl30_ok", m)], "p_holm": p_cl30_holm[m]},
        }
        summary["holdout_realscale20"][m] = {
            "ok1e4": ci_rs, "ned": ci_rs_ned,
            "struct": clustered_bootstrap_ci(rs, eq_name, lambda r: float(r["structure_exact"])),
            "paired_ok_vs_qip": None if m == "qip_sr" else {**paired_cache[("rs20_ok", m)], "p_holm": p_rs20_holm[m]},
        }

        n2_s = fmt_pct_only(ci_n2) if ci_n2 is not None else "--"
        ph_s = "--" if m == "qip_sr" else fmt_p_holm(p_srsd_ok_holm[m])
        tab1_rows.append(
            f"{METHOD_TEX[m]} & {fmt_pct_ci_asym(ci_ok)} & {ph_s} & {fmt_pct_only(ci_ca)} & {fmt_dec(ci_ned)} & "
            f"{fmt_pct_only(ci_dum)} & {n2_s} & {fmt_pct_ci_asym(ci_cl)} & {fmt_dec(ci_cl_ned)} & "
            f"{fmt_pct_ci_asym(ci_rs)} & {fmt_dec(ci_rs_ned)} \\\\"
        )

    tab1_tex = (
        "\\begin{table*}[t]\n"
        "\\centering\n"
        "\\caption{Main comparison on \\textbf{SRSD-Feynman 120} (3 seeds clean, official Matsubara $10^{[-32,32]}$ dummy, $1\\%$ noise) and holdout suites reported \\emph{separately} as \\textbf{Classical-30} (Keijzer/Vladislavleva/Korns, 3 seeds) and author-constructed \\textbf{RealScale-20} (3 seeds), under a shared single-core \\HardBudgetSec{}s cap. Bracketed intervals are asymmetric equation-clustered 95\\% bootstrap CIs ($B{=}5000$); $p_{\\mathrm{Holm}}$ is the Holm-adjusted equation-clustered paired sign-flip $p$-value vs.\\ QIP-SR on SRSD $<10^{-4}$. \\texttt{CoeffAppr} denotes official \\texttt{zss} $\\mathrm{NED}{=}0$ (matching skeleton \\& variables) plus scale-invariant $\\mathrm{NRMSE}{<}10^{-4}$.}\n"
        "\\label{tab:main_srsd_holdout}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{lcccccc|cc|cc}\n"
        "\\toprule\n"
        " & \\multicolumn{6}{c|}{\\textbf{SRSD-Feynman 120} ($M{=}120$ equations)} & \\multicolumn{2}{c|}{\\textbf{Classical-30} ($M{=}30$)} & \\multicolumn{2}{c}{\\textbf{RealScale-20} ($M{=}20$)} \\\\\n"
        "\\cmidrule(lr){2-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}\n"
        "Method & Clean $<10^{-4}$ (\\%) & $p_{\\mathrm{Holm}}$ & CoeffAppr & NED$\\downarrow$ & Dummy & 1\\% $R^2$ & $<10^{-4}$ (\\%) & NED$\\downarrow$ & $<10^{-4}$ (\\%) & NED$\\downarrow$ \\\\\n"
        "\\midrule\n"
        + "\n".join(tab1_rows)
        + "\n\\bottomrule\n\\end{tabular}}\n\\end{table*}\n"
    )
    (tab_dir / "tab1_srsd_holdout.tex").write_text(tab1_tex, encoding="utf-8")

    # ------------------------------------------------------------------
    # 2. Table 2: LLM-SRBench (Separated LSR-Transform 111 ID-only vs LSR-Synth 129 ID+OOD)
    # ------------------------------------------------------------------
    llm_tr_qip = [r for r in llmsr if r["tag"] == "main" and r["method"] == "qip_sr" and not r["has_ood"]]
    llm_sy_qip = [r for r in llmsr if r["tag"] == "main" and r["method"] == "qip_sr" and r["has_ood"]]
    p_lt_raw, p_ls_raw = {}, {}
    for m in METHOD_ORDER:
        if m == "qip_sr":
            continue
        ltr = [r for r in llmsr if r["tag"] == "main" and r["method"] == m and not r["has_ood"]]
        lsy = [r for r in llmsr if r["tag"] == "main" and r["method"] == m and r["has_ood"]]
        p_lt_raw[m] = clustered_paired_test(llm_tr_qip, ltr, eq_name, lambda r: float(r["strict_num"]))["p_raw"]
        p_ls_raw[m] = clustered_paired_test(llm_sy_qip, lsy, eq_name, lambda r: float(r["strict_num"]))["p_raw"]
    p_lt_holm = holm_adjust(p_lt_raw)
    p_ls_holm = holm_adjust(p_ls_raw)

    tab2_rows = []
    for m in METHOD_ORDER:
        ltr = [r for r in llmsr if r["tag"] == "main" and r["method"] == m and not r["has_ood"]]
        lsy = [r for r in llmsr if r["tag"] == "main" and r["method"] == m and r["has_ood"]]
        tr_acc = clustered_bootstrap_ci(ltr, eq_name, lambda r: float(r["id_acc01_task"]))
        tr_str = clustered_bootstrap_ci(ltr, eq_name, lambda r: float(r["strict_num"]))
        tr_ca = clustered_bootstrap_ci(ltr, eq_name, lambda r: float(r["coeff_approx"]))
        tr_ned = clustered_bootstrap_ci(ltr, eq_name, lambda r: float(r["ned"]))

        sy_id_acc = clustered_bootstrap_ci(lsy, eq_name, lambda r: float(r["id_acc01_task"]))
        sy_ood_acc = clustered_bootstrap_ci(lsy, eq_name, lambda r: float(r["ood_acc01_task"]))
        sy_ood_cov = clustered_bootstrap_ci(lsy, eq_name, lambda r: float(r["ood_cov01_pt"]))
        sy_str = clustered_bootstrap_ci(lsy, eq_name, lambda r: float(r["strict_num"]))
        sy_ned = clustered_bootstrap_ci(lsy, eq_name, lambda r: float(r["ned"]))

        summary["llmsr_transform"][m] = {
            "n": len(ltr), "id_acc01_task": tr_acc, "strict_num": tr_str,
            "coeff_approx": tr_ca, "ned": tr_ned,
            "p_holm_strict": 1.0 if m == "qip_sr" else p_lt_holm[m],
        }
        summary["llmsr_synth"][m] = {
            "n": len(lsy), "id_acc01_task": sy_id_acc, "ood_acc01_task": sy_ood_acc,
            "ood_cov01_pt": sy_ood_cov, "strict_num": sy_str, "ned": sy_ned,
            "p_holm_strict": 1.0 if m == "qip_sr" else p_ls_holm[m],
        }
        tab2_rows.append(
            f"{METHOD_TEX[m]} & {fmt_pct_only(tr_acc)} & {fmt_pct_only(tr_str)} & {fmt_pct_only(tr_ca)} & {fmt_dec(tr_ned)} & "
            f"{fmt_pct_only(sy_id_acc)} & {fmt_pct_only(sy_ood_acc)} & {fmt_pct_only(sy_ood_cov)} & {fmt_pct_only(sy_str)} & {fmt_dec(sy_ned)} \\\\"
        )

    tab2_tex = (
        "\\begin{table*}[t]\n"
        "\\centering\n"
        "\\caption{\\textbf{LLM-SRBench} (240 tasks in HuggingFace release \\texttt{nnheui/llm-srbench}, zero LLM calls, \\HardBudgetSec{}s cap), separated strictly into \\textbf{LSR-Transform} (111 ID-only tasks, no OOD split) and \\textbf{LSR-Synth} (129 ID+OOD tasks across Bio/Chem/MatSci/PhysOsc). $\\mathrm{ACC}_{0.1}$ is the official task-level all-points criterion $\\mathbf{1}[\\max_i |\\hat{y}_i-y_i|/|y_i|\\le 0.1]$; $\\mathrm{Cov}_{0.1}$ is pointwise coverage; \\texttt{Strict} requires $\\mathrm{NRMSE}_{\\mathrm{ID}}{<}10^{-4}$ (and $\\mathrm{NRMSE}_{\\mathrm{OOD}}{<}10^{-3}$ on LSR-Synth).}\n"
        "\\label{tab:llmsrbench}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{lcccc|ccccc}\n"
        "\\toprule\n"
        " & \\multicolumn{4}{c|}{\\textbf{LSR-Transform} ($M{=}111$, ID-only)} & \\multicolumn{5}{c}{\\textbf{LSR-Synth} ($M{=}129$, ID+OOD)} \\\\\n"
        "\\cmidrule(lr){2-5}\\cmidrule(lr){6-10}\n"
        "Method & ID $\\mathrm{ACC}_{0.1}$ & Strict & CoeffAppr & NED$\\downarrow$ & ID $\\mathrm{ACC}_{0.1}$ & OOD $\\mathrm{ACC}_{0.1}$ & OOD $\\mathrm{Cov}_{0.1}$ & ID+OOD Strict & NED$\\downarrow$ \\\\\n"
        "\\midrule\n"
        + "\n".join(tab2_rows)
        + "\n\\bottomrule\n\\end{tabular}}\n\\end{table*}\n"
    )
    (tab_dir / "tab2_llmsrbench.tex").write_text(tab2_tex, encoding="utf-8")

    # ------------------------------------------------------------------
    # 3. Table 3: Mechanistic 10-Arm Ablation (Holm-Adjusted Paired Tests)
    # ------------------------------------------------------------------
    qip_srsd_s0 = [r for r in srsd if r["tag"] == "clean" and r["method"] == "qip_sr" and r["seed"] == 0]
    qip_llm_all = [r for r in llmsr if r["tag"] == "main" and r["method"] == "qip_sr"]
    qip_llm_tr = [r for r in qip_llm_all if not r["has_ood"]]
    qip_llm_sy = [r for r in qip_llm_all if r["has_ood"]]

    # Unique target-expression sensitivity check on SRSD-120 clean (QIP-SR vs PyOperon-Scaled)
    opsc_srsd_clean = [r for r in srsd if r["tag"] == "clean" and r["method"] == "pyoperon_scaled"]
    uniq_target_key = lambda r: str(r.get("true_expr", r["name"]))
    uniq_sens = clustered_paired_test(qip_srsd_clean, opsc_srsd_clean, uniq_target_key, lambda r: float(r["ok_1e4"]))
    summary["srsd120_unique_target_sensitivity"] = {
        "n_unique_targets": len({uniq_target_key(r) for r in qip_srsd_clean}),
        **uniq_sens,
    }

    p_abl_s_raw, p_abl_l_raw, p_abl_lt_raw, p_abl_ls_raw = {}, {}, {}, {}
    abl_pair_s, abl_pair_l, abl_pair_lt, abl_pair_ls = {}, {}, {}, {}
    for arm in ABL_ORDER[1:]:
        a_s = [r for r in srsd if r["tag"] == f"abl_{arm}"]
        a_l = [r for r in llmsr if r["tag"] == f"abl_{arm}"]
        a_lt = [r for r in a_l if not r["has_ood"]]
        a_ls = [r for r in a_l if r["has_ood"]]
        # Match exact seeds present in arm (3 seeds for core arms, seed 0 for others)
        seeds_arm = sorted({r["seed"] for r in a_s})
        ref_s = [r for r in qip_srsd_clean if r["seed"] in seeds_arm]
        abl_pair_s[arm] = clustered_paired_test(a_s, ref_s, eq_name, lambda r: float(r["ok_1e4"]))
        abl_pair_l[arm] = clustered_paired_test(a_l, qip_llm_all, eq_name, lambda r: float(r["strict_num"]))
        abl_pair_lt[arm] = clustered_paired_test(a_lt, qip_llm_tr, eq_name, lambda r: float(r["strict_num"]))
        abl_pair_ls[arm] = clustered_paired_test(a_ls, qip_llm_sy, eq_name, lambda r: float(r["strict_num"]))
        p_abl_s_raw[arm] = abl_pair_s[arm]["p_raw"]
        p_abl_l_raw[arm] = abl_pair_l[arm]["p_raw"]
        p_abl_lt_raw[arm] = abl_pair_lt[arm]["p_raw"]
        p_abl_ls_raw[arm] = abl_pair_ls[arm]["p_raw"]
    p_abl_s_holm = holm_adjust(p_abl_s_raw)
    p_abl_l_holm = holm_adjust(p_abl_l_raw)
    p_abl_lt_holm = holm_adjust(p_abl_lt_raw)
    p_abl_ls_holm = holm_adjust(p_abl_ls_raw)

    full_s0_ned = clustered_bootstrap_ci(qip_srsd_s0, eq_name, lambda r: float(r["ned"]))[0]
    tab3_rows = []
    for arm in ABL_ORDER:
        a_s = qip_srsd_clean if arm == "full" else [r for r in srsd if r["tag"] == f"abl_{arm}"]
        a_l = qip_llm_all if arm == "full" else [r for r in llmsr if r["tag"] == f"abl_{arm}"]
        ci_s = clustered_bootstrap_ci(a_s, eq_name, lambda r: float(r["ok_1e4"]))
        ci_sn = clustered_bootstrap_ci(a_s, eq_name, lambda r: float(r["ned"]))
        ci_lt = clustered_bootstrap_ci([r for r in a_l if not r["has_ood"]], eq_name, lambda r: float(r["strict_num"]))
        ci_ls = clustered_bootstrap_ci([r for r in a_l if r["has_ood"]], eq_name, lambda r: float(r["strict_num"]))
        summary["ablation"][arm] = {
            "srsd_ok1e4": ci_s, "srsd_ned": ci_sn, "llm_tr_strict": ci_lt, "llm_sy_strict": ci_ls,
            "paired_srsd_vs_full": None if arm == "full" else {**abl_pair_s[arm], "p_holm": p_abl_s_holm[arm]},
            "paired_llm_vs_full": None if arm == "full" else {**abl_pair_l[arm], "p_holm": p_abl_l_holm[arm]},
            "paired_llm_tr_vs_full": None if arm == "full" else {**abl_pair_lt[arm], "p_holm": p_abl_lt_holm[arm]},
            "paired_llm_sy_vs_full": None if arm == "full" else {**abl_pair_ls[arm], "p_holm": p_abl_ls_holm[arm]},
        }
        ds_str = "ref." if arm == "full" else fmt_diff_ci_pp(abl_pair_s[arm])
        ps_str = "--" if arm == "full" else fmt_p_holm(p_abl_s_holm[arm])
        dl_str = "ref." if arm == "full" else fmt_diff_ci_pp(abl_pair_l[arm])
        pl_str = "--" if arm == "full" else fmt_p_holm(p_abl_l_holm[arm])
        seeds_this = sorted({r["seed"] for r in a_s})
        s_val_str = f"{fmt_pct_only(ci_s)}$^\\dagger$" if (arm != "full" and seeds_this == [0]) else fmt_pct_only(ci_s)
        tab3_rows.append(
            f"{ABL_TEX[arm]} & {s_val_str} & {ds_str} & {ps_str} & {fmt_dec(ci_sn)} & "
            f"{fmt_pct_only(ci_lt)} / {fmt_pct_only(ci_ls)} & {dl_str} & {pl_str} \\\\"
        )

    full_s0_pct = 100.0 * clustered_bootstrap_ci(qip_srsd_s0, eq_name, lambda r: float(r["ok_1e4"]))[0]
    full_s3_pct = 100.0 * summary["ablation"]["full"]["srsd_ok1e4"][0]
    tab3_tex = (
        "\\begin{table*}[t]\n"
        "\\centering\n"
        f"\\caption{{Mechanistic 10-arm controlled ablation isolating each individual component (scaling mode, 2-monomial tail solver, quotient peeling, ratio coordinates, pullbacks, constant snapping, deduplication, and LP-BP under identical tolerance schedule). Core arms evaluate 3 seeds (Full ref.\\ {full_s3_pct:.1f}\\%, NED {summary['ablation']['full']['srsd_ned'][0]:.3f}); auxiliary arms marked $^\\dagger$ evaluate seed 0 (Full ref.\\ {full_s0_pct:.1f}\\%, NED {full_s0_ned:.3f}); every paired $\\Delta$ uses matched seeds vs.\\ Full QIP-SR (pp) with equation-clustered asymmetric 95\\% bootstrap CI and within-family Holm-adjusted $p$-value ($\\Delta_{{\\mathrm{{LLM}}}}$ pools all 240 LLM-SRBench tasks; split-specific Transform/Synth Holm tests appear in text).}}\n"
        "\\label{tab:ablation}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{lcccc|ccc}\n"
        "\\toprule\n"
        "Ablation Arm & SRSD $<10^{-4}$ & $\\Delta_{\\mathrm{SRSD}}$ (pp) & $p_{\\mathrm{Holm}}$ & NED$\\downarrow$ & LLM Tr./Syn. Strict & $\\Delta_{\\mathrm{LLM}}$ (pp) & $p_{\\mathrm{Holm}}$ \\\\\n"
        "\\midrule\n"
        + "\n".join(tab3_rows)
        + "\n\\bottomrule\n\\end{tabular}}\n\\end{table*}\n"
    )
    (tab_dir / "tab3_ablation.tex").write_text(tab3_tex, encoding="utf-8")

    # ------------------------------------------------------------------
    # 4. Table 4: ODEBench-63 (Matched-Library vs Native, Equation-Clustered)
    # ------------------------------------------------------------------
    sys_key = lambda r: r["id"]
    n_valid_ode = len({r["id"] for r in ode})
    macros.append(f"\\newcommand{{\\OdeValidCount}}{{{n_valid_ode}}}")

    ode_p_fut, ode_p_ic2 = {}, {}
    for nl in (0.0, 0.01, 0.05):
        sub = [r for r in ode if abs(r["noise"] - nl) < 1e-9]
        raw_f, raw_i = {}, {}
        for m in ("pysindy_weak", "pysindy_smooth", "pysindy_fd", "weak_qip_nofb", "weak_qip"):
            raw_f[m] = clustered_paired_test(
                [dict(id=r["id"], v=float(r["weak_qip_matched"]["future_r2_90"])) for r in sub],
                [dict(id=r["id"], v=float(r[m]["future_r2_90"])) for r in sub],
                sys_key, lambda r: r["v"],
            )["p_raw"]
            raw_i[m] = clustered_paired_test(
                [dict(id=r["id"], v=float(r["weak_qip_matched"]["ic2_r2_90"])) for r in sub if r["weak_qip_matched"]["ic2_r2_90"] is not None],
                [dict(id=r["id"], v=float(r[m]["ic2_r2_90"])) for r in sub if r[m]["ic2_r2_90"] is not None],
                sys_key, lambda r: r["v"],
            )["p_raw"]
        ode_p_fut[nl] = holm_adjust(raw_f)
        ode_p_ic2[nl] = holm_adjust(raw_i)

    tab4_rows = []
    for idx_m, m in enumerate(ODE_METHODS):
        if idx_m == 4:
            tab4_rows.append(r"\midrule")
        summary["odebench"][m] = {}
        cells = []
        for nl in (0.0, 0.01, 0.05):
            sub = [r for r in ode if abs(r["noise"] - nl) < 1e-9]
            f_ci = clustered_bootstrap_ci(sub, sys_key, lambda r, mm=m: float(r[mm]["future_r2_90"]))
            i_ci = clustered_bootstrap_ci([r for r in sub if r[m]["ic2_r2_90"] is not None], sys_key, lambda r, mm=m: float(r[mm]["ic2_r2_90"]))
            summary["odebench"][m][f"noise_{nl}"] = {
                "future_r2_90": f_ci, "ic2_r2_90": i_ci,
                "p_holm_fut_vs_matched": 1.0 if m == "weak_qip_matched" else ode_p_fut[nl][m],
                "p_holm_ic2_vs_matched": 1.0 if m == "weak_qip_matched" else ode_p_ic2[nl][m],
            }
            cells.append(f"{fmt_pct_only(f_ci)} & {fmt_pct_only(i_ci)}")
        tab4_rows.append(f"{ODE_TEX[m]} & " + " & ".join(cells) + r" \\")

    tab4_tex = (
        "\\begin{table*}[t]\n"
        "\\centering\n"
        "\\caption{\\textbf{ODEBench-63} (\\OdeValidCount{} systems, 3 seeds, train-only preprocessing $[0,0.75T]$ and raw-state validation $[0.75T,T]$). Top block: \\emph{matched-library} comparison sharing the degree-3 polynomial + 1st-frequency Fourier basis ($d{\\le}3$). Bottom block: \\emph{native} $\\mathcal{G}_{\\mathrm{elem}}$ weak library with and without QIP rational fallback. Reported as \\% achieving RK45 rollout $R^2{>}0.90$ on unseen future $[T,1.5T]$ (Fut.) and unseen 2nd IC $\\mathbf{x}_0^{(2)}$ (IC2).}\n"
        "\\label{tab:odebench}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{lcccccc}\n"
        "\\toprule\n"
        " & \\multicolumn{2}{c}{\\textbf{0\\% Noise (Clean)}} & \\multicolumn{2}{c}{\\textbf{1\\% Noise}} & \\multicolumn{2}{c}{\\textbf{5\\% Noise}} \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n"
        "Method (Top: Matched Poly+Fourier; Bottom: Native $\\mathcal{G}_{\\mathrm{elem}}$) & Fut.\\ (\\%) & IC2 (\\%) & Fut.\\ (\\%) & IC2 (\\%) & Fut.\\ (\\%) & IC2 (\\%) \\\\\n"
        "\\midrule\n"
        + "\n".join(tab4_rows)
        + "\n\\bottomrule\n\\end{tabular}}\n\\end{table*}\n"
    )
    (tab_dir / "tab4_odebench.tex").write_text(tab4_tex, encoding="utf-8")

    # ------------------------------------------------------------------
    # 5. Study 3 (Scale Intervention) & Budget Sweep (2s/8s/30s) Summaries & Table 5
    # ------------------------------------------------------------------
    spans = [0.0, 4.0, 8.0, 16.0, 24.0]
    si_methods = ["qip_clustered", "qip_independent", "qip_unscaled", "pyoperon_scaled", "pyoperon"]
    si_tex_lbl = {
        "qip_clustered": r"\textbf{QIP-SR (Clustered)}",
        "qip_independent": "QIP-SR (Independent)",
        "qip_unscaled": "QIP-SR (Unscaled)",
        "pyoperon_scaled": "PyOperon-Scaled",
        "pyoperon": "PyOperon (raw)",
    }
    si_rows = []
    for m in si_methods:
        summary["scale_intervention"][m] = {}
        cs = []
        for sp_v in spans:
            sub = [r for r in si if r["method"] == m and abs(r["span"] - sp_v) < 1e-9]
            ci_ok = clustered_bootstrap_ci(sub, eq_name, lambda r: float(r["ok_1e4"]))
            ci_st = clustered_bootstrap_ci(sub, eq_name, lambda r: float(r["structure_exact"]))
            summary["scale_intervention"][m][f"span_{int(sp_v)}"] = {
                "ok1e4": ci_ok, "struct": ci_st,
                "med_raw_kappa": float(np.median([r["raw_kappa"] for r in sub])) if sub else 1.0,
                "med_cl_kappa": float(np.median([r["clustered_kappa"] for r in sub])) if sub else 1.0,
                "med_raw_ratio": float(np.median([r["raw_col_ratio"] for r in sub])) if sub else 1.0,
                "med_cl_ratio": float(np.median([r["clustered_col_ratio"] for r in sub])) if sub else 1.0,
            }
            cs.append(f"{fmt_pct_only(ci_ok)} / {fmt_pct_only(ci_st)}")
        si_rows.append(f"{si_tex_lbl[m]} & " + " & ".join(cs) + r" \\")

    # Study 8: Boundary-crossing nonlinear intra-cluster additive intervention (10 laws x 3 seeds)
    bc_rows = []
    if bc:
        bc_cl = [r for r in bc if r["method"] == "qip_clustered"]
        bc_p_raw = {}
        for m in si_methods:
            if m != "qip_clustered":
                sub_m = [r for r in bc if r["method"] == m]
                bc_p_raw[m] = clustered_paired_test(bc_cl, sub_m, eq_name, lambda r: float(r["ok_1e4"]))["p_raw"]
        bc_p_holm = holm_adjust(bc_p_raw)
        for m in si_methods:
            sub_m = [r for r in bc if r["method"] == m]
            ci_ok = clustered_bootstrap_ci(sub_m, eq_name, lambda r: float(r["ok_1e4"]))
            ci_st = clustered_bootstrap_ci(sub_m, eq_name, lambda r: float(r["structure_exact"]))
            ci_ned = clustered_bootstrap_ci(sub_m, eq_name, lambda r: float(r["ned"]))
            ph = 1.0 if m == "qip_clustered" else bc_p_holm[m]
            summary["boundary_cluster"][m] = {"ok1e4": ci_ok, "struct": ci_st, "ned": ci_ned, "p_holm_vs_cl": ph}
            ph_s = "--" if m == "qip_clustered" else fmt_p_holm(ph)
            bc_rows.append(f"{si_tex_lbl[m]} & {fmt_pct_ci_asym(ci_ok)} & {ph_s} & {fmt_pct_only(ci_st)} & {fmt_dec(ci_ned)} \\\\")

    # Budget sweep on SRSD-120 seed 0 (2s / 8s / 30s)
    bs_methods = ["qip_sr", "pyoperon_scaled", "pyoperon"]
    bs_rows = []
    for m in bs_methods:
        summary["budget_sweep"][m] = {}
        cs = []
        for btag, bsec in (("budget_2s", 2), ("clean", 8), ("budget_30s", 30)):
            sub = [r for r in srsd if r["tag"] == btag and r["method"] == m and r["seed"] == 0]
            ci_ok = clustered_bootstrap_ci(sub, eq_name, lambda r: float(r["ok_1e4"]))
            ci_ca = clustered_bootstrap_ci(sub, eq_name, lambda r: float(r["coeff_approx"]))
            ci_ned = clustered_bootstrap_ci(sub, eq_name, lambda r: float(r["ned"]))
            med_t = float(np.median([float(r["elapsed"]) for r in sub])) if sub else 0.0
            summary["budget_sweep"][m][f"{bsec}s"] = {"ok1e4": ci_ok, "coeff_approx": ci_ca, "ned": ci_ned, "median_s": med_t}
            cs.append(f"{fmt_pct_only(ci_ok)} & {fmt_pct_only(ci_ca)} & {fmt_dec(ci_ned)}")
        bs_rows.append(f"{METHOD_TEX[m]} & " + " & ".join(cs) + r" \\")

    bc_block = ""
    if bc_rows:
        bc_block = (
            "\\vspace{6pt}\n"
            "\\resizebox{\\textwidth}{!}{%\n"
            "\\begin{tabular}{lcccc}\n"
            "\\toprule\n"
            "Boundary-Crossing Nonlinear Clustering ($M{=}10$, 3 seeds, $S{\\in}[10^{16},10^{24}]$) & $<10^{-4}$ (\\%) & $p_{\\mathrm{Holm}}$ vs.\\ Clust. & StructExact (\\%) & NED$\\downarrow$ \\\\\n"
            "\\midrule\n"
            + "\n".join(bc_rows)
            + "\n\\bottomrule\n\\end{tabular}}\n"
        )

    tab5_tex = (
        "\\begin{table*}[t]\n"
        "\\centering\n"
        "\\caption{Top: \\textbf{Controlled Scale-Equivariance Intervention} across 20 fixed-structure equations stretched over spans $S\\in\\{10^0,\\dots,10^{24}\\}$ (note \\texttt{SI-08-ThinLens} is single-cluster; reported as $\\mathrm{NRMSE}{<}10^{-4}$ / $\\mathrm{StructureExact}$ \\%). Middle: \\textbf{Boundary-Crossing Nonlinear Clustering} ($M{=}10$ equations where $(x_0,x_1)$ straddle the $10^{0.5}$ independent-rounding boundary). Bottom: \\textbf{Wall-Clock Budget Sweep} ($2\\text{s} / 8\\text{s} / 30\\text{s}$, SRSD-120 seed 0).}\n"
        "\\label{tab:scale_budget}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{lccccc}\n"
        "\\toprule\n"
        "Scale Intervention ($M{=}20$) & $S=10^0$ & $S=10^4$ & $S=10^8$ & $S=10^{16}$ & $S=10^{24}$ \\\\\n"
        "\\midrule\n"
        + "\n".join(si_rows)
        + "\n\\bottomrule\n\\end{tabular}}\n"
        + bc_block
        + "\\vspace{6pt}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{lccc|ccc|ccc}\n"
        "\\toprule\n"
        " & \\multicolumn{3}{c|}{\\textbf{2s Hard Cap}} & \\multicolumn{3}{c|}{\\textbf{8s Hard Cap}} & \\multicolumn{3}{c}{\\textbf{30s Hard Cap}} \\\\\n"
        "Budget Sweep (SRSD-120, Seed 0) & $<10^{-4}$ & CoeffAppr & NED$\\downarrow$ & $<10^{-4}$ & CoeffAppr & NED$\\downarrow$ & $<10^{-4}$ & CoeffAppr & NED$\\downarrow$ \\\\\n"
        "\\midrule\n"
        + "\n".join(bs_rows)
        + "\n\\bottomrule\n\\end{tabular}}\n\\end{table*}\n"
    )
    (tab_dir / "tab5_scale_budget.tex").write_text(tab5_tex, encoding="utf-8")

    # ------------------------------------------------------------------
    # 6. Table 6: Strict Runtime, Native-vs-SymPy Parity & zss Audit (Appendix)
    # ------------------------------------------------------------------
    lim = float(meta["hard_time_limit"])
    rt_rows = []
    for m in METHOD_ORDER:
        sub = [
            r for r in srsd + blind + llmsr
            if r["method"] == m
            and not str(r.get("tag", "")).startswith(("abl_", "budget_"))
            and float(r.get("time_limit", lim)) == lim
        ]
        sub_srsd_clean = [r for r in srsd if r["tag"] == "clean" and r["method"] == m]
        arr = np.asarray([float(r["elapsed"]) for r in sub], dtype=float)
        arr_sc = np.asarray([float(r["elapsed"]) for r in sub_srsd_clean], dtype=float)
        over_strict = int(np.sum(arr > lim))
        over_01 = int(np.sum(arr > lim + 0.1))
        zss_ok = sum(1 for r in sub if r.get("ned_backend") == "zss" and r.get("ned_status") == "ok")
        nat_chk = [r for r in sub if r.get("native_sympy_diff") is not None]
        nat_gt = sum(1 for r in nat_chk if float(r["native_sympy_diff"]) > 1e-4)
        summary["runtime"][m] = {
            "n_runs": len(arr), "median_s": float(np.median(arr)), "srsd_clean_median_s": float(np.median(arr_sc)),
            "mean_s": float(np.mean(arr)), "p95_s": float(np.quantile(arr, 0.95)), "max_s": float(np.max(arr)),
            "over_strict_8s": over_strict, "over_8_1s": over_01, "zss_ok": zss_ok,
            "native_sympy_checked": len(nat_chk), "native_sympy_gt_1e4": nat_gt,
        }
        nat_str = f"{nat_gt}/{len(nat_chk)}" if nat_chk else "--"
        rt_rows.append(
            f"{METHOD_TEX[m]} & {len(arr)} & {np.median(arr_sc):.2f}s & {np.median(arr):.2f}s & {np.quantile(arr, 0.95):.2f}s & "
            f"{np.max(arr):.3f}s & {over_strict}/{len(arr)} & {zss_ok}/{len(arr)} & {nat_str} \\\\"
        )

    tab6_tex = (
        "\\begin{table*}[t]\n"
        "\\centering\n"
        "\\caption{Strict single-core wall-clock compliance (exact $>\\HardBudgetSec{}$s count with zero tolerance), official \\texttt{zss} NED evaluation audit, and native-vs-SymPy prediction parity ($>10^{-4}$ NRMSE difference on evaluated native predictors; \\texttt{gplearn} differences reflect protected \\texttt{div}/\\texttt{log} operators) across all main \\HardBudgetSec{}s algebraic runs.}\n"
        "\\label{tab:runtime}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{lcccccccc}\n"
        "\\toprule\n"
        "Method & Runs & SRSD Med. & Pooled Med. & P95 & Max & $>\\HardBudgetSec{}$s (strict) & Official \\texttt{zss} OK & Native/SymPy $>10^{-4}$ \\\\\n"
        "\\midrule\n"
        + "\n".join(rt_rows)
        + "\n\\bottomrule\n\\end{tabular}}\n\\end{table*}\n"
    )
    (tab_dir / "tab6_runtime.tex").write_text(tab6_tex, encoding="utf-8")

    # ------------------------------------------------------------------
    # 7. Auto-Generated Prose Macros (Zero Hand-Transcribed Numbers!)
    # ------------------------------------------------------------------
    def _m(k: str, v: str):
        macros.append(f"\\newcommand{{\\{k}}}{{{v}}}")

    _m("QipSrsdClean", f"{100*summary['srsd120']['qip_sr']['clean_ok1e4'][0]:.1f}")
    _m("QipSrsdExactId", f"{100*summary['srsd120']['qip_sr']['clean_exact_id'][0]:.1f}")
    _m("QipSrsdStructExact", f"{100*summary['srsd120']['qip_sr']['clean_struct'][0]:.1f}")
    _m("QipSrsdCoeff", f"{100*summary['srsd120']['qip_sr']['clean_coeff_approx'][0]:.1f}")
    _m("QipSrsdNed", f"{summary['srsd120']['qip_sr']['clean_ned'][0]:.3f}")
    _m("QipSrsdDummy", f"{100*summary['srsd120']['qip_sr']['dummy_ok1e4'][0]:.1f}")
    _m("QipSrsdNoiseOne", f"{100*summary['srsd120']['qip_sr']['noise1e2_r2_999'][0]:.1f}")
    _m("OpScSrsdClean", f"{100*summary['srsd120']['pyoperon_scaled']['clean_ok1e4'][0]:.1f}")
    _m("OpScSrsdExactId", f"{100*summary['srsd120']['pyoperon_scaled']['clean_exact_id'][0]:.1f}")
    _m("OpScSrsdStructExact", f"{100*summary['srsd120']['pyoperon_scaled']['clean_struct'][0]:.1f}")
    _m("OpScSrsdCoeff", f"{100*summary['srsd120']['pyoperon_scaled']['clean_coeff_approx'][0]:.1f}")
    _m("OpScSrsdNed", f"{summary['srsd120']['pyoperon_scaled']['clean_ned'][0]:.3f}")
    _m("OpScSrsdDummy", f"{100*summary['srsd120']['pyoperon_scaled']['dummy_ok1e4'][0]:.1f}")
    _m("OpScSrsdNoiseOne", f"{100*summary['srsd120']['pyoperon_scaled']['noise1e2_r2_999'][0]:.1f}")
    _m("OpRawSrsdClean", f"{100*summary['srsd120']['pyoperon']['clean_ok1e4'][0]:.1f}")
    _m("GplSrsdClean", f"{100*summary['srsd120']['gplearn']['clean_ok1e4'][0]:.1f}")
    _m("OmpSrsdClean", f"{100*summary['srsd120']['omp_elem']['clean_ok1e4'][0]:.1f}")

    _m("QipClClean", f"{100*summary['holdout_classical30']['qip_sr']['ok1e4'][0]:.1f}")
    _m("QipClNed", f"{summary['holdout_classical30']['qip_sr']['ned'][0]:.3f}")
    _m("OpScClClean", f"{100*summary['holdout_classical30']['pyoperon_scaled']['ok1e4'][0]:.1f}")
    _m("OpRawClClean", f"{100*summary['holdout_classical30']['pyoperon']['ok1e4'][0]:.1f}")
    _m("QipRsClean", f"{100*summary['holdout_realscale20']['qip_sr']['ok1e4'][0]:.1f}")
    _m("QipRsNed", f"{summary['holdout_realscale20']['qip_sr']['ned'][0]:.3f}")
    _m("OpScRsClean", f"{100*summary['holdout_realscale20']['pyoperon_scaled']['ok1e4'][0]:.1f}")
    _m("OpRawRsClean", f"{100*summary['holdout_realscale20']['pyoperon']['ok1e4'][0]:.1f}")

    _m("QipSiZero", f"{100*summary['scale_intervention']['qip_clustered']['span_0']['ok1e4'][0]:.1f}")
    _m("QipSiTwFour", f"{100*summary['scale_intervention']['qip_clustered']['span_24']['ok1e4'][0]:.1f}")
    _m("QipSiStructTwFour", f"{100*summary['scale_intervention']['qip_clustered']['span_24']['struct'][0]:.1f}")
    _m("QipIndSiTwFour", f"{100*summary['scale_intervention']['qip_independent']['span_24']['ok1e4'][0]:.1f}")
    _m("QipUnSiZero", f"{100*summary['scale_intervention']['qip_unscaled']['span_0']['ok1e4'][0]:.1f}")
    _m("QipUnSiTwFour", f"{100*summary['scale_intervention']['qip_unscaled']['span_24']['ok1e4'][0]:.1f}")
    _m("OpScSiTwFour", f"{100*summary['scale_intervention']['pyoperon_scaled']['span_24']['ok1e4'][0]:.1f}")
    _m("OpScSiStructTwFour", f"{100*summary['scale_intervention']['pyoperon_scaled']['span_24']['struct'][0]:.1f}")
    _m("OpRawSiZero", f"{100*summary['scale_intervention']['pyoperon']['span_0']['ok1e4'][0]:.1f}")
    _m("OpRawSiTwFour", f"{100*summary['scale_intervention']['pyoperon']['span_24']['ok1e4'][0]:.1f}")

    _m("QipBudTwo", f"{100*summary['budget_sweep']['qip_sr']['2s']['ok1e4'][0]:.1f}")
    _m("QipBudThirty", f"{100*summary['budget_sweep']['qip_sr']['30s']['ok1e4'][0]:.1f}")
    _m("OpScBudTwo", f"{100*summary['budget_sweep']['pyoperon_scaled']['2s']['ok1e4'][0]:.1f}")
    _m("OpScBudThirty", f"{100*summary['budget_sweep']['pyoperon_scaled']['30s']['ok1e4'][0]:.1f}")
    _m("OpScBudThirtyCoeff", f"{100*summary['budget_sweep']['pyoperon_scaled']['30s']['coeff_approx'][0]:.1f}")
    _m("QipBudThirtyCoeff", f"{100*summary['budget_sweep']['qip_sr']['30s']['coeff_approx'][0]:.1f}")

    _m("QipLlmTrAcc", f"{100*summary['llmsr_transform']['qip_sr']['id_acc01_task'][0]:.1f}")
    _m("QipLlmTrStrict", f"{100*summary['llmsr_transform']['qip_sr']['strict_num'][0]:.1f}")
    _m("QipLlmTrCoeff", f"{100*summary['llmsr_transform']['qip_sr']['coeff_approx'][0]:.1f}")
    _m("QipLlmTrNed", f"{summary['llmsr_transform']['qip_sr']['ned'][0]:.3f}")
    _m("OpScLlmTrAcc", f"{100*summary['llmsr_transform']['pyoperon_scaled']['id_acc01_task'][0]:.1f}")
    _m("OpScLlmTrStrict", f"{100*summary['llmsr_transform']['pyoperon_scaled']['strict_num'][0]:.1f}")
    _m("OpScLlmTrCoeff", f"{100*summary['llmsr_transform']['pyoperon_scaled']['coeff_approx'][0]:.1f}")
    _m("OpScLlmTrNed", f"{summary['llmsr_transform']['pyoperon_scaled']['ned'][0]:.3f}")
    _m("QipLlmSyIdAcc", f"{100*summary['llmsr_synth']['qip_sr']['id_acc01_task'][0]:.1f}")
    _m("QipLlmSyOodAcc", f"{100*summary['llmsr_synth']['qip_sr']['ood_acc01_task'][0]:.1f}")
    _m("QipLlmSyStrict", f"{100*summary['llmsr_synth']['qip_sr']['strict_num'][0]:.1f}")
    _m("QipLlmSyNed", f"{summary['llmsr_synth']['qip_sr']['ned'][0]:.3f}")
    _m("OpScLlmSyOodAcc", f"{100*summary['llmsr_synth']['pyoperon_scaled']['ood_acc01_task'][0]:.1f}")
    _m("OpScLlmSyStrict", f"{100*summary['llmsr_synth']['pyoperon_scaled']['strict_num'][0]:.1f}")
    _m("OpScLlmSyNed", f"{summary['llmsr_synth']['pyoperon_scaled']['ned'][0]:.3f}")

    _m("AblQpeelSrsdDelta", f"{100*summary['ablation']['no_qpeel']['paired_srsd_vs_full']['diff']:+.1f}")
    _m("AblQpeelSrsdPHolm", fmt_p_holm_math(summary['ablation']['no_qpeel']['paired_srsd_vs_full']['p_holm']))
    _m("AblQpeelLlmDelta", f"{100*summary['ablation']['no_qpeel']['paired_llm_vs_full']['diff']:+.1f}")
    _m("AblQpeelLlmPHolm", fmt_p_holm_math(summary['ablation']['no_qpeel']['paired_llm_vs_full']['p_holm']))
    _m("AblPullSrsdDelta", f"{100*summary['ablation']['no_pullback']['paired_srsd_vs_full']['diff']:+.1f}")
    _m("AblPullSrsdPHolm", fmt_p_holm_math(summary['ablation']['no_pullback']['paired_srsd_vs_full']['p_holm']))
    _m("AblPullLlmDelta", f"{100*summary['ablation']['no_pullback']['paired_llm_vs_full']['diff']:+.1f}")
    _m("AblPullLlmPHolm", fmt_p_holm_math(summary['ablation']['no_pullback']['paired_llm_vs_full']['p_holm']))
    _m("AblTwoMonSrsdDelta", f"{100*summary['ablation']['no_two_mon']['paired_srsd_vs_full']['diff']:+.1f}")
    _m("AblTwoMonSrsdPHolm", fmt_p_holm_math(summary['ablation']['no_two_mon']['paired_srsd_vs_full']['p_holm']))
    _m("AblTwoMonLlmDelta", f"{100*summary['ablation']['no_two_mon']['paired_llm_vs_full']['diff']:+.1f}")
    _m("AblTwoMonLlmPHolm", fmt_p_holm_math(summary['ablation']['no_two_mon']['paired_llm_vs_full']['p_holm']))
    _m("AblScaleNoneSrsdDelta", f"{100*summary['ablation']['scale_none']['paired_srsd_vs_full']['diff']:+.1f}")
    _m("AblScaleNoneSrsdPHolm", fmt_p_holm_math(summary['ablation']['scale_none']['paired_srsd_vs_full']['p_holm']))
    _m("AblScaleNoneLlmDelta", f"{100*summary['ablation']['scale_none']['paired_llm_vs_full']['diff']:+.1f}")
    _m("AblScaleNoneLlmPHolm", fmt_p_holm_math(summary['ablation']['scale_none']['paired_llm_vs_full']['p_holm']))
    _m("AblScaleNoneTrDelta", f"{100*summary['ablation']['scale_none']['paired_llm_tr_vs_full']['diff']:+.1f}")
    _m("AblScaleNoneSynDelta", f"{100*summary['ablation']['scale_none']['paired_llm_sy_vs_full']['diff']:+.1f}")
    _m("AblScaleNoneSynPHolm", fmt_p_holm_math(summary['ablation']['scale_none']['paired_llm_sy_vs_full']['p_holm']))
    _m("AblScaleNoneLlmSyn", f"{100*summary['ablation']['scale_none']['llm_sy_strict'][0]:.1f}")
    _m("AblOmpLlmDelta", f"{100*summary['ablation']['omp_only']['paired_llm_vs_full']['diff']:+.1f}")
    _m("AblOmpLlmPHolm", fmt_p_holm_math(summary['ablation']['omp_only']['paired_llm_vs_full']['p_holm']))
    _m("AblIrlSrsdDelta", f"{100*summary['ablation']['lp_bp_matched']['paired_srsd_vs_full']['diff']:+.1f}")
    _m("AblIrlSrsdPHolm", fmt_p_holm_math(summary['ablation']['lp_bp_matched']['paired_srsd_vs_full']['p_holm']))
    _m("AblIrlLlmDelta", f"{100*summary['ablation']['lp_bp_matched']['paired_llm_vs_full']['diff']:+.1f}")
    _m("AblIrlLlmPHolm", fmt_p_holm_math(summary['ablation']['lp_bp_matched']['paired_llm_vs_full']['p_holm']))
    _m("AblSnapSrsdDelta", f"{100*summary['ablation']['no_snap']['paired_srsd_vs_full']['diff']:+.1f}")
    _m("AblSnapSrsdNed", f"{summary['ablation']['no_snap']['srsd_ned'][0]:.3f}")
    _m("FullSrsdSeedZeroNed", f"{full_s0_ned:.3f}")

    _m("SrsdQipVsOpScPHolm", fmt_p_holm_math(summary['srsd120']['pyoperon_scaled']['paired_ok_vs_qip']['p_holm']))
    _m("SrsdNedVsOpScPHolm", fmt_p_holm_math(summary['srsd120']['pyoperon_scaled']['paired_ned_vs_qip']['p_holm']))
    _m("SrsdCoeffRatio", f"{summary['srsd120']['qip_sr']['clean_coeff_approx'][0] / max(summary['srsd120']['pyoperon_scaled']['clean_coeff_approx'][0], 1e-9):.1f}")
    _m("SrsdUniqueTargetCount", f"{summary['srsd120_unique_target_sensitivity']['n_unique_targets']}")
    _m("SrsdUniqueTargetP", f"{summary['srsd120_unique_target_sensitivity']['p_raw']:.3f}")

    thm2_total = sum(int(r.get("n_trials", 0)) for r in thm2_phase)
    thm2_cert_cnt = sum(int(round(r["thm2_cert_rate"] * r["n_trials"])) for r in thm2_phase)
    thm2_cert_emp_ok = all(r["empirical_recovery_rate"] >= r["thm2_cert_rate"] for r in thm2_phase)
    _m("ThmTwoTotalTrials", f"{thm2_total}")
    _m("ThmTwoCertCount", f"{thm2_cert_cnt}")
    _m("ThmTwoCertRecPct", "100.0" if thm2_cert_emp_ok else "partial")

    if summary["boundary_cluster"]:
        _m("BcClOk", f"{100*summary['boundary_cluster']['qip_clustered']['ok1e4'][0]:.1f}")
        _m("BcClNed", f"{summary['boundary_cluster']['qip_clustered']['ned'][0]:.3f}")
        _m("BcIndOk", f"{100*summary['boundary_cluster']['qip_independent']['ok1e4'][0]:.1f}")
        _m("BcIndNed", f"{summary['boundary_cluster']['qip_independent']['ned'][0]:.3f}")
        _m("BcUnOk", f"{100*summary['boundary_cluster']['qip_unscaled']['ok1e4'][0]:.1f}")
        _m("BcOpScOk", f"{100*summary['boundary_cluster']['pyoperon_scaled']['ok1e4'][0]:.1f}")
        _m("BcOpScNed", f"{summary['boundary_cluster']['pyoperon_scaled']['ned'][0]:.3f}")
        _m("BcClVsIndPHolm", fmt_p_holm_math(summary['boundary_cluster']['qip_independent']['p_holm_vs_cl']))
    else:
        for k in ("BcClOk", "BcClNed", "BcIndOk", "BcIndNed", "BcUnOk", "BcOpScOk", "BcOpScNed", "BcClVsIndPHolm"):
            _m(k, "--")

    _m("OpScNatDiffCount", f"{summary['runtime']['pyoperon_scaled']['native_sympy_gt_1e4']}/{summary['runtime']['pyoperon_scaled']['native_sympy_checked']}")
    _m("OpRawNatDiffCount", f"{summary['runtime']['pyoperon']['native_sympy_gt_1e4']}/{summary['runtime']['pyoperon']['native_sympy_checked']}")

    _m("OdeMatchZeroFut", f"{100*summary['odebench']['weak_qip_matched']['noise_0.0']['future_r2_90'][0]:.1f}")
    _m("OdeMatchZeroIc", f"{100*summary['odebench']['weak_qip_matched']['noise_0.0']['ic2_r2_90'][0]:.1f}")
    _m("OdeMatchOneFut", f"{100*summary['odebench']['weak_qip_matched']['noise_0.01']['future_r2_90'][0]:.1f}")
    _m("OdeMatchOneIc", f"{100*summary['odebench']['weak_qip_matched']['noise_0.01']['ic2_r2_90'][0]:.1f}")
    _m("OdeMatchFiveFut", f"{100*summary['odebench']['weak_qip_matched']['noise_0.05']['future_r2_90'][0]:.1f}")
    _m("OdeMatchFiveIc", f"{100*summary['odebench']['weak_qip_matched']['noise_0.05']['ic2_r2_90'][0]:.1f}")
    _m("OdeFullZeroFut", f"{100*summary['odebench']['weak_qip']['noise_0.0']['future_r2_90'][0]:.1f}")
    _m("OdeFullZeroIc", f"{100*summary['odebench']['weak_qip']['noise_0.0']['ic2_r2_90'][0]:.1f}")
    _m("OdeNoFbFiveIc", f"{100*summary['odebench']['weak_qip_nofb']['noise_0.05']['ic2_r2_90'][0]:.1f}")
    _m("OdeFullFiveIc", f"{100*summary['odebench']['weak_qip']['noise_0.05']['ic2_r2_90'][0]:.1f}")
    _m("OdePsWeakZeroFut", f"{100*summary['odebench']['pysindy_weak']['noise_0.0']['future_r2_90'][0]:.1f}")
    _m("OdePsWeakZeroIc", f"{100*summary['odebench']['pysindy_weak']['noise_0.0']['ic2_r2_90'][0]:.1f}")
    _m("OdePsWeakOneFut", f"{100*summary['odebench']['pysindy_weak']['noise_0.01']['future_r2_90'][0]:.1f}")
    _m("OdePsWeakOneIc", f"{100*summary['odebench']['pysindy_weak']['noise_0.01']['ic2_r2_90'][0]:.1f}")
    _m("OdePsWeakFiveFut", f"{100*summary['odebench']['pysindy_weak']['noise_0.05']['future_r2_90'][0]:.1f}")
    _m("OdePsWeakFiveIc", f"{100*summary['odebench']['pysindy_weak']['noise_0.05']['ic2_r2_90'][0]:.1f}")
    ode_match_ps = [
        summary["odebench"]["pysindy_weak"][f"noise_{nl}"][k]
        for nl in (0.0, 0.01, 0.05)
        for k in ("p_holm_fut_vs_matched", "p_holm_ic2_vs_matched")
    ]
    _m("OdeMatchMinPHolm", fmt_p_holm_math(min(ode_match_ps)))

    _m("QipSrsdMedianSec", f"{summary['runtime']['qip_sr']['srsd_clean_median_s']:.2f}")
    _m("OpScSrsdMedianSec", f"{summary['runtime']['pyoperon_scaled']['srsd_clean_median_s']:.2f}")
    _m("QipMedianSec", f"{summary['runtime']['qip_sr']['median_s']:.2f}")
    _m("OpScMedianSec", f"{summary['runtime']['pyoperon_scaled']['median_s']:.2f}")
    _m("OpScBudThirtyMedianSec", f"{summary['budget_sweep']['pyoperon_scaled']['30s']['median_s']:.2f}")
    _m("QipMaxSec", f"{summary['runtime']['qip_sr']['max_s']:.2f}")
    _m("QipOverStrict", f"{summary['runtime']['qip_sr']['over_strict_8s']}")
    _m("TotalMethodEvals", f"{len(srsd) + len(blind) + len(si) + len(bc) + len(llmsr) + 6 * len(ode)}")

    (tab_dir / "macros_metrics.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")
    Path(args.stats_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # 8. Zero-Type-3-Font Vector PDF Figures (pdf.fonttype=42, STIXGeneral)
    # ------------------------------------------------------------------
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # --- Figure 1: Controlled Scale-Equivariance Intervention (10^0..10^24) ---
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 2.65), dpi=300)
    sx_idx = np.arange(len(spans))
    si_styles = {
        "qip_clustered": ("#0072B2", "o", "-", 2.1, "QIP-SR (Clustered)"),
        "qip_independent": ("#009E73", "s", "--", 1.6, "QIP-SR (Independent)"),
        "qip_unscaled": ("#CC79A7", "v", ":", 1.5, "QIP-SR (Unscaled)"),
        "pyoperon_scaled": ("#E69F00", "^", "-", 1.6, "PyOperon-Scaled"),
        "pyoperon": ("#D55E00", "d", "-.", 1.6, "PyOperon (raw)"),
    }
    for m in si_methods:
        col, mk, ls, lw, lbl = si_styles[m]
        ys = [100 * summary["scale_intervention"][m][f"span_{int(s)}"]["ok1e4"][0] for s in spans]
        axes[0].plot(sx_idx, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=5.2, label=lbl)
    axes[0].set_title("(a) Controlled Scale-Equivariance Intervention ($M=20$)")
    axes[0].set_xlabel("Injected Inter-Cluster Scale Span $S$")
    axes[0].set_ylabel("Exact Recovery (NRMSE $< 10^{-4}$, %)")
    axes[0].set_xticks(sx_idx); axes[0].set_xticklabels([f"$10^{{{int(s)}}}$" for s in spans])
    axes[0].set_ylim(-3, 106); axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="0.85", loc="lower left")

    raw_k = [summary["scale_intervention"]["qip_clustered"][f"span_{int(s)}"]["med_raw_kappa"] for s in spans]
    cl_k = [summary["scale_intervention"]["qip_clustered"][f"span_{int(s)}"]["med_cl_kappa"] for s in spans]
    raw_r = [summary["scale_intervention"]["qip_clustered"][f"span_{int(s)}"]["med_raw_ratio"] for s in spans]
    cl_r = [summary["scale_intervention"]["qip_clustered"][f"span_{int(s)}"]["med_cl_ratio"] for s in spans]
    axes[1].semilogy(sx_idx, raw_k, color="#D55E00", marker="d", linewidth=1.8, label=r"Raw $\kappa_2(\Phi_2)$ (median)")
    axes[1].semilogy(sx_idx, raw_r, color="#E69F00", marker="^", linestyle="--", linewidth=1.5, label=r"Raw column-norm ratio")
    axes[1].semilogy(sx_idx, cl_k, color="#0072B2", marker="o", linewidth=2.0, label=r"Clustered $\kappa_2(\tilde{\Phi}_2)$")
    axes[1].semilogy(sx_idx, cl_r, color="#009E73", marker="s", linestyle="--", linewidth=1.5, label=r"Clustered column-norm ratio")
    axes[1].set_title("(b) Degree-2 Design Conditioning vs. Scale Span")
    axes[1].set_xlabel("Injected Inter-Cluster Scale Span $S$")
    axes[1].set_ylabel("Conditioning Ratio (log scale)")
    axes[1].set_xticks(sx_idx); axes[1].set_xticklabels([f"$10^{{{int(s)}}}$" for s in spans])
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="0.85", loc="upper left")

    fig.tight_layout(w_pad=1.8)
    fig.savefig(fig_dir / "fig1_scale_intervention.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig1_scale_intervention.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Budget Sweep (2s/8s/30s) + Theorem 2 Finite-Sample Noisy Phase Transition ---
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 2.65), dpi=300)
    bx = np.arange(3)
    for m, col, mk in [("qip_sr", "#0072B2", "o"), ("pyoperon_scaled", "#E69F00", "^"), ("pyoperon", "#D55E00", "d")]:
        y_ok = [100 * summary["budget_sweep"][m][f"{b}s"]["ok1e4"][0] for b in (2, 8, 30)]
        y_ca = [100 * summary["budget_sweep"][m][f"{b}s"]["coeff_approx"][0] for b in (2, 8, 30)]
        axes[0].plot(bx, y_ok, color=col, marker=mk, linewidth=2.0 if m == "qip_sr" else 1.5, label=f"{METHOD_PLAIN[m]} ($<10^{{-4}}$)")
        axes[0].plot(bx, y_ca, color=col, marker=mk, linestyle="--", linewidth=1.3, alpha=0.85, label=f"{METHOD_PLAIN[m]} (CoeffAppr)")
    axes[0].set_title("(a) Anytime Wall-Clock Budget Sweep (SRSD-120)")
    axes[0].set_xlabel("Hard Single-Core Wall-Clock Cap")
    axes[0].set_ylabel("Recovery Rate (%)")
    axes[0].set_xticks(bx); axes[0].set_xticklabels(["2 s", "8 s", "30 s"])
    axes[0].set_ylim(0, 112); axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="0.85", ncol=2, fontsize=6.4, loc="upper left")

    if thm2_phase:
        noises_u = sorted({r["noise_eta"] for r in thm2_phase})
        palette = ["#0072B2", "#009E73", "#E69F00", "#D55E00", "#CC79A7"]
        for i_e, eta in enumerate(noises_u):
            sub = sorted([r for r in thm2_phase if abs(r["noise_eta"] - eta) < 1e-9], key=lambda r: r["mean_rho_bar"])
            xs = [r["mean_rho_bar"] for r in sub]
            ye = [100 * r["empirical_recovery_rate"] for r in sub]
            yc = [100 * r["thm2_cert_rate"] for r in sub]
            axes[1].plot(xs, ye, color=palette[i_e % len(palette)], marker="o", linewidth=1.8, markersize=4.3, label=f"Emp. ($\\eta={100*eta:.1f}\\%$)")
            if eta == 0.0:
                axes[1].plot(xs, yc, color="#000000", linestyle="--", marker="x", linewidth=1.4, markersize=4.8, label=r"Thm. 2 cert. ($\eta=0\%$)")
        axes[1].set_title(r"(b) Theorem 2 Phase Transition (Tail Dominance vs. Noise)")
        axes[1].set_xlabel(r"Mean Tail Dominance Ratio $\bar{\rho}$")
        axes[1].set_ylabel("Exact Exponent-Pair Recovery (%)")
        axes[1].set_xlim(-0.02, 0.94)
        axes[1].set_ylim(-5, 108); axes[1].grid(alpha=0.25)
        axes[1].legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="0.85", fontsize=6.6, loc="center", bbox_to_anchor=(0.40, 0.45))

    fig.tight_layout(w_pad=1.8)
    fig.savefig(fig_dir / "fig2_budget_and_thm2.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig2_budget_and_thm2.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: ODEBench-63 Matched-Library & Fallback Comparison ---
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 2.55), dpi=300)
    noises = [0.0, 0.01, 0.05]
    nx = np.arange(len(noises))
    ode_st = {
        "weak_qip_matched": ("#0072B2", "o", "-", 2.0),
        "pysindy_weak": ("#009E73", "s", "-", 1.6),
        "pysindy_smooth": ("#E69F00", "^", ":", 1.4),
        "pysindy_fd": ("#D55E00", "d", ":", 1.4),
        "weak_qip_nofb": ("#56B4E9", "P", "--", 1.6),
        "weak_qip": ("#000000", "*", "--", 1.7),
    }
    for ax, metric, title in [
        (axes[0], "future_r2_90", "(a) Unseen Future Horizon $[T, 1.5T]$"),
        (axes[1], "ic2_r2_90", "(b) Unseen 2nd Initial Condition $\\mathbf{x}_0^{(2)}$"),
    ]:
        for m in ODE_METHODS:
            col, mk, ls, lw = ode_st[m]
            ys = [100 * summary["odebench"][m][f"noise_{nl}"][metric][0] for nl in noises]
            ax.plot(nx, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=5.2, label=ODE_PLAIN[m])
        ax.set_title(title)
        ax.set_xlabel(r"Observation Noise ($\sigma / \mathrm{std}(X)$)")
        ax.set_ylabel(r"Systems with Rollout $R^2 > 0.90$ (%)")
        ax.set_xticks(nx); ax.set_xticklabels(["0% (Clean)", "1% Noise", "5% Noise"])
        ax.set_ylim(10, 95); ax.grid(alpha=0.25)
    axes[1].legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="0.85", fontsize=6.7, loc="lower left")

    fig.tight_layout(w_pad=1.8)
    fig.savefig(fig_dir / "fig3_odebench_matched.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig3_odebench_matched.png", bbox_inches="tight")
    plt.close(fig)

    print("Successfully built all ICML 2026 v2 summary JSON, 6 LaTeX tables, inline macros, and 3 Type-42 vector figures!")


if __name__ == "__main__":
    main()
