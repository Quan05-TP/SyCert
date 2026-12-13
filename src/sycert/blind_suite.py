"""Held-Out Benchmark Suites & Controlled Scale-Equivariance Intervention.

Contains:
  1. load_blind_suite(): 50 holdout problems split transparently into two separate populations:
       - Classical-30 (27 distinct symbolic targets; 3 published interval/duplication pairs:
         Keijzer-1/2, Keijzer-4/Vlad-2, Keijzer-13/Vlad-6; Keijzer-3 uses x^2+sin(x) variant):
           * Keijzer-15 (Keijzer, EuroGP 2003)
           * Vladislavleva-8 (Vladislavleva et al., IEEE TEVC 2009)
           * Korns-7 (Korns, GPTP 2011)
       - RealScale-20 (author-constructed cross-domain physical-scale benchmark, 10^-20..10^20).
  2. load_scale_intervention_suite(): 20 fixed-structure multi-variable equations transformed
     across controlled inter-cluster scale spans S in {10^0, 10^4, 10^8, 10^16, 10^24} while
     holding functional structure fixed, directly testing scale-equivariance (Clustered vs
     Independent vs Unscaled vs PyOperon-Scaled vs PyOperon raw).
"""

from __future__ import annotations

import numpy as np
import sympy as sp


def load_blind_suite() -> list[dict]:
    """Return 50 deterministic unseen benchmark specifications."""
    x0, x1, x2, x3, x4 = sp.symbols("x0 x1 x2 x3 x4")
    tasks: list[dict] = []

    def add(group: str, name: str, expr: sp.Expr, dim: int, sampler_spec: list[tuple[str, float, float]]):
        tasks.append(dict(group=group, name=name, expr=expr, dim=dim, sampler=sampler_spec))

    # --- 1. Keijzer-15 (Keijzer 2003) ---
    add("keijzer", "Keijzer-1", sp.Rational(3, 10) * x0 * sp.sin(2 * sp.pi * x0), 1, [("u", -1.0, 1.0)])
    add("keijzer", "Keijzer-2", sp.Rational(3, 10) * x0 * sp.sin(2 * sp.pi * x0), 1, [("u", -2.0, 2.0)])
    add("keijzer", "Keijzer-4", x0**3 * sp.exp(-x0) * sp.cos(x0) * sp.sin(x0) * (sp.sin(x0)**2 * sp.cos(x0) - 1), 1, [("u", 0.1, 4.0)])
    add("keijzer", "Keijzer-5", 30 * x0 * x2 / ((x0 - 10) * x1**2), 3, [("u", -1.0, 1.0), ("u", 1.0, 2.0), ("u", -1.0, 1.0)])
    add("keijzer", "Keijzer-6", x0 * (x0 + 1) / 2, 1, [("u", 1.0, 50.0)])
    add("keijzer", "Keijzer-7", sp.log(x0), 1, [("u", 1.0, 100.0)])
    add("keijzer", "Keijzer-8", sp.sqrt(x0), 1, [("u", 0.5, 100.0)])
    add("keijzer", "Keijzer-9", sp.asinh(x0), 1, [("u", 0.5, 100.0)])
    add("keijzer", "Keijzer-10", x0**x1, 2, [("u", 0.1, 1.0), ("u", 0.1, 1.0)])
    add("keijzer", "Keijzer-11", x0 * x1 + sp.sin((x0 - 1) * (x1 - 1)), 2, [("u", -3.0, 3.0), ("u", -3.0, 3.0)])
    add("keijzer", "Keijzer-12", x0**4 - x0**3 + x1**2 / 2 - x1, 2, [("u", -3.0, 3.0), ("u", -3.0, 3.0)])
    add("keijzer", "Keijzer-13", 6 * sp.sin(x0) * sp.cos(x1), 2, [("u", -3.0, 3.0), ("u", -3.0, 3.0)])
    add("keijzer", "Keijzer-14", 8 / (2 + x0**2 + x1**2), 2, [("u", -3.0, 3.0), ("u", -3.0, 3.0)])
    add("keijzer", "Keijzer-15", x0**3 / 5 + x1**3 / 2 - x1 - x0, 2, [("u", -3.0, 3.0), ("u", -3.0, 3.0)])
    add("keijzer", "Keijzer-3", x0**2 + sp.sin(x0), 1, [("u", -3.0, 3.0)])

    # --- 2. Vladislavleva-8 (Vladislavleva et al. 2009) ---
    add("vladislavleva", "Vlad-1", sp.exp(-((x0 - 1)**2)) / (sp.Float(1.2) + (x1 - sp.Float(2.5))**2), 2, [("u", 0.3, 4.0), ("u", 0.3, 4.0)])
    add("vladislavleva", "Vlad-2", sp.exp(-x0) * x0**3 * sp.cos(x0) * sp.sin(x0) * (sp.cos(x0) * sp.sin(x0)**2 - 1), 1, [("u", 0.1, 5.0)])
    add("vladislavleva", "Vlad-3", sp.exp(-x0) * x0**3 * sp.cos(x0) * sp.sin(x0) * (sp.cos(x0) * sp.sin(x0)**2 - 1) * (x1 - 5), 2, [("u", 0.1, 5.0), ("u", 0.1, 5.0)])
    add("vladislavleva", "Vlad-4", 10 / (5 + (x0 - 3)**2 + (x1 - 3)**2 + (x2 - 3)**2 + (x3 - 3)**2 + (x4 - 3)**2), 5, [("u", 0.05, 6.05)] * 5)
    add("vladislavleva", "Vlad-5", 30 * (x0 - 1) * (x2 - 1) / ((x0 - 10) * x1**2), 3, [("u", 0.05, 2.0), ("u", 1.0, 2.0), ("u", 0.05, 2.0)])
    add("vladislavleva", "Vlad-6", 6 * sp.sin(x0) * sp.cos(x1), 2, [("u", 0.1, 5.9), ("u", 0.1, 5.9)])
    add("vladislavleva", "Vlad-7", (x0 - 3) * (x1 - 3) + 2 * sp.sin((x0 - 4) * (x1 - 4)), 2, [("u", 0.05, 6.05), ("u", 0.05, 6.05)])
    add("vladislavleva", "Vlad-8", ((x0 - 3)**4 + (x1 - 3)**3 - (x1 - 3)) / ((x1 - 2)**4 + 10), 2, [("u", 0.05, 6.05), ("u", 0.05, 6.05)])

    # --- 3. Korns-7 (Korns 2011 — 5 inputs with irrelevant variables!) ---
    add("korns", "Korns-1", sp.Float(1.57) + sp.Float(24.3) * x3, 5, [("u", -10.0, 10.0)] * 5)
    add("korns", "Korns-2", sp.Float(0.23) + sp.Float(14.2) * (x3 + x1) / (3 * x4), 5, [("u", 0.5, 10.0)] * 5)
    add("korns", "Korns-4", sp.Float(-2.3) + sp.Float(0.13) * sp.sin(x2), 5, [("u", -3.0, 3.0)] * 5)
    add("korns", "Korns-5", 3 + sp.Float(2.13) * sp.log(x4), 5, [("u", 0.5, 20.0)] * 5)
    add("korns", "Korns-6", sp.Float(1.3) + sp.Float(0.13) * sp.sqrt(x0), 5, [("u", 0.5, 20.0)] * 5)
    add("korns", "Korns-7", sp.Float(213.80940889) * (1 - sp.exp(sp.Float(-0.54723748542) * x0)), 5, [("u", 0.2, 5.0)] * 5)
    add("korns", "Korns-8", sp.Float(6.87) + 11 * sp.sqrt(sp.Float(7.23) * x0 * x3 * x4), 5, [("u", 0.5, 10.0)] * 5)

    # --- 4. Blind-RealScale-20 (Disjoint cross-domain extreme-scale scientific laws, 10^-20..10^20) ---
    # Fluid mechanics: Hagen-Poiseuille flow Q = pi * r^4 * (P1 - P2) / (8 * mu * L)
    add("blind_scale", "Fluid-Poiseuille", sp.pi * x0**4 * (x1 - x2) / (8 * x3 * x4), 5,
        [("l", -4, -2), ("l", 4, 6), ("l", 4, 6), ("l", -4, -2), ("l", -1, 1)])
    # Fluid mechanics: Darcy-Weisbach head loss h = f * L * v^2 / (2 * g * D)
    add("blind_scale", "Fluid-Darcy", x0 * x1 * x2**2 / (2 * sp.Float(9.80665) * x3), 4,
        [("l", -3, -1), ("l", 1, 3), ("l", -1, 1), ("l", -2, 0)])
    # Fluid mechanics: Stokes drag terminal velocity v = 2 * r^2 * (rho_p - rho_f) * g / (9 * mu)
    add("blind_scale", "Fluid-Stokes", 2 * x0**2 * (x1 - x2) * sp.Float(9.81) / (9 * x3), 4,
        [("l", -6, -4), ("l", 2, 4), ("l", 2, 4), ("l", -4, -2)])
    # Astrophysics: Schwarzschild radius r_s = 2 * G * M / c^2 (with 2 irrelevant vars)
    add("blind_scale", "Astro-Schwarzschild", 2 * sp.Float(6.6743e-11) * x0 / (sp.Float(2.99792458e8) ** 2), 3,
        [("l", 28, 32), ("l", -5, 5), ("l", 8, 12)])
    # Astrophysics: Stefan-Boltzmann luminosity L = 4 * pi * R^2 * sigma * T^4 (with 1 dummy)
    add("blind_scale", "Astro-Luminosity", 4 * sp.pi * sp.Float(5.670374e-8) * x0**2 * x1**4, 3,
        [("l", 8, 10), ("l", 3, 4), ("l", -10, -6)])
    # Astrophysics: Jeans mass scaling M_J = (5 * k_B * T / (G * m))^(3/2) * (3 / (4*pi*rho))^(1/2)
    add("blind_scale", "Astro-Jeans", (5 * sp.Float(1.380649e-23) * x0 / (sp.Float(6.6743e-11) * x1))**sp.Rational(3, 2) * sp.sqrt(3 / (4 * sp.pi * x2)), 3,
        [("l", 1, 3), ("l", -27, -25), ("l", -21, -18)])
    # Astrophysics: Vis-viva orbital speed v = sqrt(G * M * (2/r - 1/a))
    add("blind_scale", "Astro-VisViva", sp.sqrt(sp.Float(6.6743e-11) * x0 * (2 / x1 - 1 / x2)), 3,
        [("l", 24, 26), ("l", 7, 8), ("l", 8, 9)])
    # Thermodynamics: Carnot efficiency eta = 1 - T_c / T_h (with 2 dummies)
    add("blind_scale", "Thermo-Carnot", 1 - x0 / x1, 4,
        [("l", 2, 2.5), ("l", 2.6, 3.2), ("l", -8, -4), ("l", 6, 10)])
    # Thermodynamics: Ideal gas isothermal work W = n * R * T * log(V2 / V1)
    add("blind_scale", "Thermo-IsoWork", x0 * sp.Float(8.31446) * x1 * sp.log(x2 / x3), 4,
        [("l", -2, 1), ("l", 2, 3), ("l", -3, -1), ("l", -3, -1)])
    # Thermodynamics: Thermal conduction flux q = k * A * (T1 - T2) / d
    add("blind_scale", "Thermo-Fourier", x0 * x1 * (x2 - x3) / x4, 5,
        [("l", 1, 3), ("l", -4, -1), ("l", 2, 3), ("l", 2, 3), ("l", -3, -1)])
    # Acoustics: Acoustic intensity inverse square I = P / (4 * pi * (r1^2 + r2^2))
    add("blind_scale", "Acoust-Intensity", x0 / (4 * sp.pi * (x1**2 + x2**2)), 3,
        [("l", -4, -1), ("l", 1, 3), ("l", 1, 3)])
    # Acoustics: Speed of sound in ideal gas c = sqrt(gamma * R * T / M)
    add("blind_scale", "Acoust-SoundSpeed", sp.sqrt(x0 * sp.Float(8.31446) * x1 / x2), 3,
        [("u", 1.1, 1.67), ("l", 2, 3), ("l", -3, -1)])
    # Electromagnetism: RC circuit impedance Z = sqrt(R^2 + 1 / (w * C)^2)
    add("blind_scale", "EM-RCImpedance", sp.sqrt(x0**2 + 1 / (x1 * x2)**2), 3,
        [("l", 2, 4), ("l", 3, 5), ("l", -8, -6)])
    # Electromagnetism: Skin depth delta = sqrt(2 * rho / (w * mu))
    add("blind_scale", "EM-SkinDepth", sp.sqrt(2 * x0 / (x1 * x2)), 3,
        [("l", -8, -6), ("l", 4, 7), ("l", -7, -5)])
    # Optics: Thin lens image distance di = 1 / (1/f - 1/do) = f*do / (do - f)
    add("blind_scale", "Optics-ThinLens", (x0 * x1) / (x1 - x0), 2,
        [("l", -2, -1.5), ("l", -1.2, -0.5)])
    # Optics: Rayleigh scattering intensity ratio I ~ I0 * a^6 / (r^2 * lam^4)
    add("blind_scale", "Optics-Rayleigh", x0 * x1**6 / (x2**2 * x3**4), 4,
        [("l", -2, 1), ("l", -9, -8), ("l", 0, 2), ("l", -7, -6)])
    # Biochemistry: Michaelis-Menten competitive inhibition v = Vmax * S / (Km*(1 + I/Ki) + S)
    add("blind_scale", "Bio-CompInhib", x0 * x1 / (x2 * (1 + x3 / x4) + x1), 5,
        [("l", -6, -4), ("l", -5, -3), ("l", -5, -3), ("l", -5, -3), ("l", -5, -3)])
    # Epidemiology: SIR effective reproduction threshold R_eff = beta * S / (gamma * N) (with 1 dummy)
    add("blind_scale", "Epi-Reff", x0 * x1 / (x2 * x3), 5,
        [("l", -2, 0), ("l", 5, 7), ("l", -2, 0), ("l", 6, 8), ("l", -12, -8)])
    # Materials: Euler buckling load P_cr = pi^2 * E * I / (K * L)^2
    add("blind_scale", "Mat-Buckling", sp.pi**2 * x0 * x1 / (x2 * x3)**2, 4,
        [("l", 9, 11), ("l", -8, -5), ("u", 0.5, 2.0), ("l", 0, 1.5)])
    # Finance / Applied Math: Continuous compound discount PV = C * exp(-r * t) + F * exp(-r * t)
    add("blind_scale", "App-Discount", (x0 + x1) * sp.exp(-x2 * x3), 4,
        [("l", 3, 5), ("l", 3, 5), ("u", 0.01, 0.15), ("u", 1.0, 20.0)])

    assert len(tasks) == 50, f"Expected 50 blind tasks, got {len(tasks)}"
    return tasks


def sample_blind_task(task: dict, n_tr: int = 80, n_val: int = 60, n_tst: int = 200, seed: int = 0):
    """Deterministically sample disjoint train/val/test arrays for a blind task."""
    rng = np.random.default_rng(seed)
    n_tot = n_tr + n_val + n_tst
    cols = []
    for mode, lo, hi in task["sampler"]:
        if mode == "u":
            cols.append(rng.uniform(lo, hi, size=n_tot))
        elif mode == "l":
            cols.append(10.0 ** rng.uniform(lo, hi, size=n_tot))
        else:
            raise ValueError(f"Unknown sampler mode: {mode}")
    X = np.column_stack(cols)
    syms = [sp.Symbol(f"x{j}") for j in range(task["dim"])]
    fn = sp.lambdify(syms, task["expr"], "numpy")
    with np.errstate(all="ignore"):
        y = np.asarray(fn(*[X[:, j] for j in range(task["dim"])]), dtype=float)
    if y.ndim == 0:
        y = np.full(n_tot, float(y), dtype=float)
    return (
        X[:n_tr], y[:n_tr],
        X[n_tr : n_tr + n_val], y[n_tr : n_tr + n_val],
        X[n_tr + n_val :], y[n_tr + n_val :],
    )


def load_scale_intervention_suite() -> list[dict]:
    """20 fixed-structure equations for controlled scale-equivariance intervention across spans S=10^0..10^24.

    Each entry defines:
      - name, expr (base O(1) symbolic target in x0..x_{d-1}), dim,
      - cluster_ids: variables sharing a cluster ID stay within 0.6 decades when S varies,
        preserving physically co-scaled additive pairs (x_i +/- x_j) while distinct clusters
        separate across the target decade span S.
      - base_bounds: O(1) sampling bounds before scale injection.
    """
    x0, x1, x2, x3, x4 = sp.symbols("x0 x1 x2 x3 x4")
    items = [
        # Monomial & rational-power laws (5)
        ("SI-01-Mon3", sp.Float(2.5) * x0 * x1 / x2**2, 3, [0, 1, 2], [(1.0, 3.0)] * 3),
        ("SI-02-Mon4", sp.Float(1.7) * x0**2 * x1 / (x2 * x3), 4, [0, 1, 2, 0], [(1.0, 3.0)] * 4),
        ("SI-03-Mon5", sp.pi * x0**3 * x1 / (x2**2 * x3), 4, [0, 2, 1, 2], [(1.0, 3.0)] * 4),
        ("SI-04-SqrtMon", sp.sqrt(sp.Float(3.0) * x0 * x1 / x2), 3, [0, 1, 2], [(1.0, 4.0)] * 3),
        ("SI-05-Pow32", (x0 / x1) ** sp.Rational(3, 2) * sp.sqrt(x2), 3, [0, 1, 2], [(1.0, 4.0)] * 3),
        # Intra-cluster additive/difference invariants (6 — directly test Clustered vs Independent!)
        ("SI-06-DiffProd", x0 * (x1 - x2) / x3, 4, [0, 1, 1, 2], [(1.0, 3.0), (2.5, 4.5), (1.0, 2.0), (1.0, 3.0)]),
        ("SI-07-SumQuad", x0 / (x1**2 + x2**2), 3, [0, 1, 1], [(1.0, 3.0), (1.0, 3.0), (1.0, 3.0)]),
        ("SI-08-ThinLens", (x0 * x1) / (x1 - x0), 2, [0, 0], [(1.0, 2.0), (2.5, 5.0)]),
        ("SI-09-AddSqDiff", x0 * (x1 - x2) ** 2 / x3, 4, [0, 1, 1, 2], [(1.0, 3.0), (2.5, 4.5), (1.0, 2.0), (1.0, 3.0)]),
        ("SI-10-RatioSum", (x0 + x1) / (x2 + x3), 4, [0, 0, 1, 1], [(1.0, 3.0)] * 4),
        ("SI-11-SumInv", x0 * (1 / x1 + 1 / x2), 3, [0, 1, 1], [(1.0, 3.0)] * 3),
        # Opposite-sign 2-monomial sums (4)
        ("SI-12-TwoMon4", x0 * x1 / x2 - sp.Float(0.7) * x0 * x3 / x2, 4, [0, 1, 2, 1], [(1.0, 3.0)] * 4),
        ("SI-13-TwoMon5", x0**2 * x1 / x2 - x0**2 * x3 / x4, 5, [0, 1, 2, 1, 2], [(1.0, 3.0)] * 5),
        ("SI-14-EnergyDiff", sp.Rational(1, 2) * x0 * x1**2 - x0 * x2 * x3, 4, [0, 1, 2, 1], [(1.0, 3.0), (1.5, 4.0), (1.0, 2.0), (1.0, 2.0)]),
        ("SI-15-InvSqDiff", x0 * (1 / x1**2 - 1 / x2**2), 3, [0, 1, 1], [(1.0, 3.0), (1.0, 2.0), (2.5, 4.5)]),
        # Pullback & transcendental compositions (5)
        ("SI-16-SqrtDiff", sp.sqrt(x0 * (2 / x1 - 1 / x2)), 3, [0, 1, 1], [(1.0, 3.0), (1.0, 2.0), (2.2, 4.5)]),
        ("SI-17-LogRatio", x0 * x1 * sp.log(x2 / x3), 4, [0, 2, 1, 1], [(1.0, 3.0), (1.0, 3.0), (2.2, 4.5), (1.0, 2.0)]),
        ("SI-18-ExpRatio", x0 * sp.exp(-x1 / x2), 3, [0, 1, 1], [(1.0, 3.0), (1.0, 2.5), (1.5, 3.5)]),
        ("SI-19-Impedance", sp.sqrt(x0**2 + (x1 / x2)**2), 3, [0, 1, 2], [(1.0, 3.0)] * 3),
        ("SI-20-CosRatio", x0 * x1 * sp.cos(x2 / x3), 4, [0, 2, 1, 1], [(1.0, 3.0), (1.0, 3.0), (0.5, 2.0), (1.5, 3.0)]),
    ]
    return [dict(name=nm, expr=e, dim=d, cluster_ids=cids, base_bounds=bnds) for nm, e, d, cids, bnds in items]


def sample_scale_intervention(
    item: dict, span_decades: float, *, n_tr: int = 80, n_val: int = 60, n_tst: int = 200, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, sp.Expr, np.ndarray, float]:
    """Apply exact controlled multiplicative rescaling x'_j = 10^{a_j} x_j, y' = 10^b y of total span S=10^{span_decades}."""
    rng = np.random.default_rng(seed)
    n_tot = n_tr + n_val + n_tst
    d = item["dim"]
    cids = item["cluster_ids"]
    uniq_c = sorted(set(cids))

    # Place cluster centers symmetrically across [-span/2, +span/2]; within-cluster offsets <= 0.4 decades
    if span_decades <= 0.0:
        c_exps = {c: 0.0 for c in uniq_c}
        y_exp = 0.0
    else:
        if len(uniq_c) == 1:
            c_exps = {uniq_c[0]: 0.5 * span_decades}
        else:
            grid = np.linspace(-0.5 * span_decades, 0.5 * span_decades, len(uniq_c))
            c_exps = {c: float(grid[i]) for i, c in enumerate(uniq_c)}
        y_exp = 0.25 * span_decades if (seed % 2 == 0) else -0.25 * span_decades

    a_exps = []
    seen_c: dict[int, int] = {}
    for cid in cids:
        cnt = seen_c.get(cid, 0)
        seen_c[cid] = cnt + 1
        # Keep co-scaled intra-cluster variables strictly within 0.4 decades of cluster center!
        off = 0.0 if span_decades <= 0.0 else (0.3 * (cnt % 2))
        a_exps.append(c_exps[cid] + off)
    sx = np.asarray([10.0 ** e for e in a_exps], dtype=float)
    sy = float(10.0 ** y_exp)

    X_base = np.column_stack([rng.uniform(lo, hi, size=n_tot) for lo, hi in item["base_bounds"]])
    syms = [sp.Symbol(f"x{j}") for j in range(d)]
    fn_base = sp.lambdify(syms, item["expr"], "numpy")
    y_base = np.asarray(fn_base(*[X_base[:, j] for j in range(d)]), dtype=float)

    X_sc = X_base * sx[None, :]
    y_sc = y_base * sy
    subs_inv = {syms[j]: syms[j] / sp.Float(sx[j]) for j in range(d)}
    true_sc = sp.Float(sy) * item["expr"].subs(subs_inv)
    return (
        X_sc[:n_tr], y_sc[:n_tr],
        X_sc[n_tr : n_tr + n_val], y_sc[n_tr : n_tr + n_val],
        X_sc[n_tr + n_val :], y_sc[n_tr + n_val :],
        true_sc, sx, sy,
    )


def load_boundary_cluster_suite() -> list[dict]:
    """10 nonlinear intra-cluster additive laws explicitly straddling the 10^{0.5} independent-rounding boundary.

    Cluster A = (x0, x1) has x0 in [1.0, 2.2] (median 1.6, log10=0.20 -> independent s0=10^0)
    and x1 in [3.5, 5.0] (median 4.25, log10=0.63 -> independent s1=10^1), separated by only
    0.43 decades (<= Delta=1.5), so complete-linkage clustering assigns BOTH s_r=10^0 while
    independent scaling splits them by 10x and breaks nonlinear additive arguments (x0 +- x1).
    Cluster B = (x2[, x3]) carries physical magnitudes spanning up to S = 10^{24}.
    """
    x0, x1, x2, x3 = sp.symbols("x0 x1 x2 x3")
    items = [
        ("BC-01-SinDiffPref",  x2 * sp.sin(x0 - x1),          3, [(1.0, 2.2), (3.5, 5.0), (1e16, 4e16)]),
        ("BC-02-CosDiffPref",  x2 * sp.cos(x0 - x1),          3, [(1.0, 2.2), (3.5, 5.0), (1e16, 4e16)]),
        ("BC-03-SinSumPref",   x2 * sp.sin(x0 + x1),          3, [(1.0, 2.2), (3.5, 5.0), (1e16, 4e16)]),
        ("BC-04-CosSumPref",   x2 * sp.cos(x0 + x1),          3, [(1.0, 2.2), (3.5, 5.0), (1e16, 4e16)]),
        ("BC-05-SinDiffRatio", (x2 / x3) * sp.sin(x0 - x1),   4, [(1.0, 2.2), (3.5, 5.0), (1e12, 4e12), (1e-12, 4e-12)]),
        ("BC-06-CosDiffRatio", (x2 / x3) * sp.cos(x0 - x1),   4, [(1.0, 2.2), (3.5, 5.0), (1e12, 4e12), (1e-12, 4e-12)]),
        ("BC-07-SinSumRatio",  (x2 / x3) * sp.sin(x0 + x1),   4, [(1.0, 2.2), (3.5, 5.0), (1e12, 4e12), (1e-12, 4e-12)]),
        ("BC-08-CosSumRatio",  (x2 / x3) * sp.cos(x0 + x1),   4, [(1.0, 2.2), (3.5, 5.0), (1e12, 4e12), (1e-12, 4e-12)]),
        ("BC-09-SinDiffBias",  x2 * (1 + sp.sin(x0 - x1)),    3, [(1.0, 2.2), (3.5, 5.0), (1e16, 4e16)]),
        ("BC-10-CosDiffBias",  x2 * (1 + sp.cos(x0 - x1)),    3, [(1.0, 2.2), (3.5, 5.0), (1e16, 4e16)]),
    ]
    return [dict(name=nm, expr=e, dim=d, bounds=bnds) for nm, e, d, bnds in items]


def sample_boundary_cluster_task(
    item: dict, *, n_tr: int = 80, n_val: int = 60, n_tst: int = 200, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_tot = n_tr + n_val + n_tst
    d = item["dim"]
    X = np.column_stack([rng.uniform(lo, hi, size=n_tot) for lo, hi in item["bounds"]])
    syms = [sp.Symbol(f"x{j}") for j in range(d)]
    fn = sp.lambdify(syms, item["expr"], "numpy")
    y = np.asarray(fn(*[X[:, j] for j in range(d)]), dtype=float)
    return X[:n_tr], y[:n_tr], X[n_tr : n_tr + n_val], y[n_tr : n_tr + n_val], X[n_tr + n_val :], y[n_tr + n_val :]
