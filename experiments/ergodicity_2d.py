# experiments/ergodicity_2d.py
"""Ergodicity of the 2D drift-reset PDMP on R̂² ≅ S², acceptance criteria 1–4.

Model: ∂_t ρ + ∇·(A x ρ) = −λρ + λ δ(x − x0) with A = −k I + ω J (spiral towards 0).
Stationary measure μ∞ = law of e^{AU} x0, U ~ Exp(λ). It is singular
(supported on the spiral path of x0), so there is no 2D density.
In measure space the MMD with a Gaussian kernel on S² is used (RKHS).

  1. Ensemble mean E[x_t] → m∞ = λ(λ − A)^{-1} x0, componentwise in SE.
  2. Mass M(t) = 1 + (M0 − 1) e^{−λt} → 1 (Dirac comb semigroup in R²).
  3. Birkhoff: time average (1/T)∫x ds against m∞ and against the ensemble mean,
     spread against 2[(λ−A)^{-1}Σ]_ii / T. Measure space: MMD(occupation measure_T, μ∞) ∝ T^{−1/2}.
  4. Coherence: C(τ) = e^{(A−λ)τ}Σ (damped oscillation, spectrum with a peak
     at ω/2π), coupling P(separated) = e^{−λt}, E|Δx_t| = e^{−λt}|e^{At}Δx0|.

Output: results/ergodicity_2d.png, results/stationary_2d_3d.png,
         results/stationary_2d_sphere_stable.png, results/stationary_2d_sphere_unstable.png,
         results/stationary_2d_sphere.html (interactive, needs plotly),
         results/ergodicity_2d_summary.txt
Only the interactive view: python experiments/ergodicity_2d.py --html
"""
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import os
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import LinearSegmentedColormap

from dcflow.model.generators import stationary_measure
from dcflow.model.measures import DiracMeasure
from dcflow.model.planar import (
    LinearDriftResetGenerator2D, stationary_quantile_comb, stationary_mean_2d,
    stationary_covariance_2d, stationary_autocovariance_2d,
    integrated_autocorrelation_times_2d, stationary_spectrum_2d, mean_at,
    coupling_distance_2d,
)
from dcflow.solvers.semigroup import SemiGroupEvolution
from dcflow.solvers.trajectories import PlanarPDMPSimulator
from dcflow.analysis import ergodicity as erg
from dcflow.analysis.observables import SphereRFF, to_riemann_sphere

C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2 = "#191919", "#666666"
REF = dict(color=INK, ls="--", lw=1.2)
SEQ = LinearSegmentedColormap.from_list("seq", cm.Blues(np.linspace(0.12, 1.0, 256)))


def style(ax, title):
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)


def mean_of(mu: DiracMeasure) -> np.ndarray:
    return mu.w @ mu.x


def gauss_embedding(points, atoms, w, h, chunk=256):
    """m(p) = Σ_j w_j exp(−|p − a_j|² / 2h²), in blocks."""
    out = np.zeros(points.shape[0])
    for i in range(0, atoms.shape[0], chunk):
        d2 = np.sum((points[:, None, :] - atoms[None, i:i + chunk, :]) ** 2, axis=-1)
        out += np.exp(-0.5 * d2 / h ** 2) @ w[i:i + chunk]
    return out


def main(k=1.0, omega=3.0, lam=0.5, x0=(1.0, 0.0), seed=0, n_workers=None,
         n_ens=20_000, t_ens=20.0,
         n_birk=64, T_birk=20_000.0,
         n_acf=32, T_acf=4_000.0, dt=0.02, burn=40.0):
    x0 = np.asarray(x0, dtype=float)
    x0b = np.array([-0.3, 0.4])                    # second starting point for the coupling
    s0, s0b = str(tuple(x0.tolist())), str(tuple(x0b.tolist()))
    g =LinearDriftResetGenerator2D.spiral(k=k, omega=omega, lam=lam, x0=x0)
    sim = PlanarPDMPSimulator(g, seed=seed, n_workers=n_workers)
    workers = sim.n_workers
    m_inf, Sig = stationary_mean_2d(g), stationary_covariance_2d(g)
    tau_i = integrated_autocorrelation_times_2d(g)
    v_asym = 2 * tau_i * np.diag(Sig)                  # T·Var[time average_i]
    gamma = lam + k
    fmt = lambda v: "(" + ", ".join(f"{c:+.6f}" for c in np.atleast_1d(v)) + ")"
    lines = [f"Parameters: A = −k I + ω J, k={k}, ω={omega}, λ={lam}, x0={s0}, seed={seed}",
             f"Exact: m∞={fmt(m_inf)}, diag Σ={fmt(np.diag(Sig))}, Σ12={Sig[0, 1]:+.6f}",
             f"       τ_int,i={fmt(tau_i)}, damping λ+k={gamma}, frequency ω/2π={omega / (2 * np.pi):.4f}",
             ""]
    tic = time.perf_counter()

    # ---- 1. ensemble mean -------------------------------------------------
    t_grid = np.linspace(0.0, t_ens, 201)
    E = sim.ensemble_paths(x0, t_grid, n_ens)                 # (N, n_t, 2)
    ens_mean, ens_se = erg.ensemble_mean(E)                   # (n_t, 2)
    exact_mean_t = mean_at(g, x0, t_grid)
    sg = SemiGroupEvolution(g, n_nodes=256)
    mu0 = DiracMeasure(x0[None, :], np.array([1.0]))
    quad_mean_t = np.array([mean_of(sg.evolve(mu0, t)) for t in t_grid])
    z1 = (ens_mean[-1] - m_inf) / ens_se[-1]
    z1_all = (ens_mean[1:] - exact_mean_t[1:]) / ens_se[1:]
    lines += ["[1] Ensemble mean",
              f"    t={t_ens}: {fmt(ens_mean[-1])} ± {fmt(ens_se[-1])}",
              f"    z against m∞: {fmt(z1)}",
              f"    max|z| over all t and components (against the exact curve): {np.abs(z1_all).max():.2f}",
              f"    max|quadrature − exact|: {np.abs(quad_mean_t - exact_mean_t).max():.2e}",
              f"    -> {'OK' if np.abs(z1).max() < 3 else 'ANOMALOUS'} (|z| < 3)", ""]

    # ---- 2. mass ----------------------------------------------------------
    t_m = np.linspace(0.0, 30.0 / lam, 121)
    mass_curves = {}
    for M0 in (0.3, 1.0, 2.0):
        mu = DiracMeasure(np.array([[0.2, 0.3], x0]), np.array([0.5, 0.5]) * M0)
        mass_curves[M0] = np.array([sg.evolve(mu, t).mass for t in t_m])
    mass_err = max(abs(c[-1] - 1.0) for c in mass_curves.values())
    mass_ode = max(np.abs(c - (1 + (M0 - 1) * np.exp(-lam * t_m))).max()
                   for M0, c in mass_curves.items())
    lines += ["[2] Mass",
              f"    max|M(T) − 1| at T={t_m[-1]:.0f}: {mass_err:.2e}",
              f"    max|M(t) − (1 + (M0−1)e^(−λt))|: {mass_ode:.2e}",
              f"    -> {'OK' if mass_err < 1e-10 else 'ANOMALOUS'}", ""]

    # ---- 3. Birkhoff ------------------------------------------------------
    T_check = np.logspace(0, np.log10(T_birk), 60)
    I = sim.ensemble_time_integrals(x0, T_check, n_birk)      # (n_birk, n_T, 2)
    A_T = erg.birkhoff_average(I, T_check[:, None])
    ta_mean, ta_se = erg.ensemble_mean(A_T[:, -1])
    z_ta = (ta_mean - m_inf) / ta_se
    z_te = (ta_mean - ens_mean[-1]) / np.sqrt(ta_se ** 2 + ens_se[-1] ** 2)
    sd_ratio = A_T[:, -1].std(axis=0, ddof=1) / np.sqrt(v_asym / T_birk)
    dist = np.linalg.norm(A_T - m_inf, axis=-1)               # (n_birk, n_T)
    rms = np.sqrt(np.mean(dist ** 2, axis=0))
    rms_th = np.sqrt(v_asym.sum() / T_check)
    t_single = np.arange(0.0, T_acf, dt)
    single = sim.path(0, x0, t_single)[t_single >= burn]
    bm = [erg.batch_means(single[:, i]) for i in range(2)]
    z_bm = [erg.z_score(b, s, m_inf[i]) for i, (b, s) in enumerate(bm)]
    lines += ["[3] Birkhoff (time average) against ensemble mean",
              f"    {n_birk} trajectories, T={T_birk:.0f}: ⟨A_T⟩ = {fmt(ta_mean)} ± {fmt(ta_se)}",
              f"      against exact:            z = {fmt(z_ta)}",
              f"      against ensemble (t={t_ens}): z = {fmt(z_te)}",
              f"    SD(A_T) / sqrt(2 τ_int,i Σ_ii / T) = {fmt(sd_ratio)} (expected ≈ 1)",
              f"    RMS|A_T − m∞| / theory at T={T_birk:.0f}: {rms[-1] / rms_th[-1]:.3f}",
              f"    one trajectory, batch means: x1 {bm[0][0]:+.6f} ± {bm[0][1]:.6f} (z={z_bm[0]:+.2f}), "
              f"x2 {bm[1][0]:+.6f} ± {bm[1][1]:.6f} (z={z_bm[1]:+.2f})",
              f"    -> {'OK' if max(np.abs(z_ta).max(), np.abs(z_te).max()) < 3 else 'ANOMALOUS'}", ""]

    # measure space: MMD on S² between occupation measure and μ∞
    rff = SphereRFF(sigma=0.3, n_features=512, seed=seed)
    mu_inf = stationary_measure(g, n=400)
    ref = rff.embed(mu_inf)
    t_acf = np.arange(0.0, T_acf, dt)
    P = sim.ensemble_paths(x0, t_acf, n_acf)[:, t_acf >= burn]    # (n_acf, n, 2)
    n_pts = np.unique(np.logspace(2, np.log10(P.shape[1]), 16).astype(int))
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            mmd_paths = np.array(list(ex.map(rff.occupation_mmd, P, repeat(n_pts), repeat(ref))))
    else:
        mmd_paths = np.array([rff.occupation_mmd(p, n_pts, ref) for p in P])
    mmd_occ, mmd_occ_se = erg.ensemble_mean(mmd_paths)
    T_occ = n_pts * dt
    mu_ens = DiracMeasure(E[:, -1], np.full(n_ens, 1.0 / n_ens))
    mmd_ens = float(np.linalg.norm(rff.embed(mu_ens) - ref))
    mmd_comb = rff.mmd(mu_inf, stationary_measure(g, n=800))
    slope = np.polyfit(np.log(T_occ[T_occ > 50]), np.log(mmd_occ[T_occ > 50]), 1)[0]
    lines += [f"    measure space: E MMD(occupation measure_T, μ∞), Gaussian kernel on S² (σ=0.3, RFF D=512), {n_acf} traj.",
              f"      T={T_occ[-1]:.0f}: {mmd_occ[-1]:.2e} ± {mmd_occ_se[-1]:.1e}, "
              f"slope log-log (T>50): {slope:.2f} (CLT: −0.5)",
              f"      ensemble measure N={n_ens}, t={t_ens}: {mmd_ens:.2e}",
              f"      check Gauss-Laguerre n=400 against n=800: {mmd_comb:.1e}", ""]

    # ---- 4. coherence -----------------------------------------------------
    max_lag = int(8.0 / (gamma * dt))
    lags = dt * np.arange(max_lag + 1)
    C_ex = stationary_autocovariance_2d(g, lags)
    acf, acf_ex, tau_est, spec = [], [], [], []
    for i in range(2):
        a = erg.autocorrelation(P[..., i], max_lag, mean=m_inf[i])
        acf.append(a)
        acf_ex.append(C_ex[:, i, i] / Sig[i, i])
        tau_est.append(dt * (a.sum() - 0.5 * a[0] - 0.5 * a[-1]))   # full window
        f, S = erg.power_spectrum(P[..., i], dt, mean=m_inf[i])
        spec.append(S)
    S_ex = stationary_spectrum_2d(g, f)
    band_f = (f > 0) & (f < 5 * gamma)
    spec_rel = [np.median(np.abs(spec[i][band_f] / S_ex[band_f, i] - 1)) for i in range(2)]
    acf_err = [np.abs(acf[i] - acf_ex[i]).max() for i in range(2)]
    f_peak = f[1:][np.argmax(spec[1][1:])]

    t_c =np.linspace(0.0, 12.0 / lam, 121)
    Pa = sim.ensemble_paths(x0, t_c, n_ens)
    Pb = sim.ensemble_paths(x0b, t_c, n_ens)
    p_apart, d_mean, d_se = erg.coupling_statistics(Pa, Pb)
    d_ex = coupling_distance_2d(g, x0 - x0b, t_c)
    p_ex = np.exp(-lam * t_c)
    ok = (p_apart * n_ens >= 30) & (t_c > 0)
    z_d = np.abs(d_mean - d_ex)[ok] / d_se[ok]
    lines += ["[4] Coherence",
              f"    autocorrelation: max|C_est − C_exact| x1 {acf_err[0]:.3f}, x2 {acf_err[1]:.3f}",
              f"    τ_int estimated {fmt(tau_est)}, exact {fmt(tau_i)}",
              f"    spectrum: median |S/S_exact − 1| (f < 5γ): x1 {spec_rel[0]:.3f}, x2 {spec_rel[1]:.3f}",
              f"    spectral peak x2 at f = {f_peak:.3f} (ω/2π = {omega / (2 * np.pi):.3f}, "
              f"peak of the exact S_22: {f[1:][np.argmax(S_ex[1:, 1])]:.3f})",
              f"    coupling x0={s0} vs {s0b}: max|P_separated − e^(−λt)| = "
              f"{np.abs(p_apart - p_ex).max():.3f} (SE ≤ {0.5 / np.sqrt(n_ens):.3f})",
              f"    max|E|Δx_t| − e^(−λt)|e^(At)Δx0|| / SE (≥30 separated pairs) = {z_d.max():.2f}", ""]
    lines.append(f"Analysis runtime: {time.perf_counter() - tic:.1f} s")

    # ---- figure 1: criteria ----------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    fig.suptitle(f"Ergodicity of the 2D drift-reset PDMP on R̂² ≅ S²  "
                 f"(A = −kI + ωJ, k={k}, ω={omega}, λ={lam}, x0={s0})",
                 fontsize=12, color=INK)

    ax = axes[0, 0]
    for i, col in enumerate((C1, C2)):
        ax.fill_between(t_grid, ens_mean[:, i] - 2 * ens_se[:, i],
                        ens_mean[:, i] + 2 * ens_se[:, i], color=col, alpha=0.25, lw=0)
        ax.plot(t_grid, ens_mean[:, i], color=col, lw=2, label=f"E[x{i + 1}(t)], N={n_ens}")
        ax.plot(t_grid, quad_mean_t[:, i], color=INK2, lw=1.2, ls=":",
                label="Dirac comb (quadrature)" if i == 0 else None)
        ax.plot(t_grid, exact_mean_t[:, i], **REF, label="exact" if i == 0 else None)
    ax.set_xlim(0, min(t_ens, 8.0))
    ax.set_xlabel("t")
    style(ax, "(1) Ensemble mean, damped rotation")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[0, 1]
    for (M0, c), col in zip(mass_curves.items(), (C1, C2, C3)):
        ax.plot(t_m, c, color=col, lw=2, label=f"M0 = {M0}")
        ax.plot(t_m, 1 + (M0 - 1) * np.exp(-lam * t_m), **REF)
    ax.set_xlabel("t")
    ax.set_ylabel("M(t) = ∫ρ dx")
    style(ax, "(2) Mass, dashed: 1 + (M0 − 1)e^(−λt)")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[0, 2]
    for j in range(min(8, n_birk)):
        ax.loglog(T_check, dist[j], color=C1, lw=0.7, alpha=0.5,
                  label="|A_T − m∞| of single trajectories" if j == 0 else None)
    ax.loglog(T_check, rms, color=C2, lw=2, label=f"RMS over {n_birk} trajectories")
    ax.loglog(T_check, rms_th, **REF, label="sqrt(Σ_i 2τ_int,i Σ_ii / T)")
    ax.set_xlabel("T")
    ax.set_ylabel("|(1/T)∫x ds − m∞|")
    style(ax, "(3) Birkhoff: time average → m∞")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1, 0]
    ax.fill_between(T_occ, mmd_occ - 2 * mmd_occ_se, mmd_occ + 2 * mmd_occ_se,
                    color=C1, alpha=0.25, lw=0)
    ax.loglog(T_occ, mmd_occ, "o-", color=C1, ms=4, lw=1.5,
              label=f"E MMD(occupation measure_T, μ∞), {n_acf} traj.")
    ax.loglog(T_occ, mmd_occ[-1] * np.sqrt(T_occ[-1] / T_occ), **REF, label="∝ T^(−1/2)")
    ax.axhline(mmd_ens, color=C2, lw=1.5, label=f"ensemble measure, N={n_ens}")
    ax.set_xlabel("T")
    ax.set_ylabel("MMD (Gaussian kernel on S²)")
    style(ax, "(3) Birkhoff in measure space (RKHS)")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1, 1]
    for i, col in enumerate((C1, C2)):
        ax.plot(lags, acf[i], color=col, lw=2, label=f"x{i + 1} estimated")
        ax.plot(lags, acf_ex[i], **REF, label="e^((A−λ)τ)Σ, exact" if i == 0 else None)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xlabel("τ")
    ax.set_ylabel("Corr(x_i(0), x_i(τ))")
    style(ax, "(4a) Autocorrelation, damped oscillation")
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    ins = ax.inset_axes([0.58, 0.52, 0.4, 0.4])
    for i, col in enumerate((C1, C2)):
        ins.loglog(f[1:], spec[i][1:], color=col, lw=1)
        ins.loglog(f[1:], S_ex[1:, i], **REF)
    ins.axvline(omega / (2 * np.pi), color=INK2, lw=0.6, ls=":")
    ins.set_xlabel("frequency", fontsize=7)
    ins.set_title("spectrum, peak at ω/2π", fontsize=7)
    ins.tick_params(labelsize=6, colors=INK2)

    ax = axes[1, 2]
    ax.semilogy(t_c, np.clip(p_apart, 1e-5, None), color=C1, lw=2,
                label="P(not yet merged)")
    ax.semilogy(t_c, p_ex, **REF)
    ax.semilogy(t_c, np.clip(d_mean, 1e-12, None), color=C2, lw=2, label="E|x_t − x'_t|")
    ax.semilogy(t_c, d_ex, **REF, label="exact: e^(−λt), e^(−λt)|e^(At)Δx0|")
    ax.set_ylim(1e-6, 2)
    ax.set_xlabel("t")
    style(ax, f"(4b) Synchronous coupling, x0={s0} vs. {s0b}")
    ax.legend(fontsize=8, frameon=False)

    fig.tight_layout()
    fig.savefig("results/ergodicity_2d.png", dpi=170)
    plt.close(fig)

    # ---- figure 2: stationary measure in 3D -------------------------------
    plot_stationary_3d(g, LinearDriftResetGenerator2D.spiral(k, omega, lam, x0, sign=+1),
                       sim, x0)

    summary = "\n".join(lines)
    with open("results/ergodicity_2d_summary.txt", "w") as fh:
        fh.write(summary + "\n")
    print(summary)


def sphere_panel(ax, mu, title, elev, h=0.12):
    """S² colored with the kernel embedding of μ (Gaussian kernel in R³), plus the atoms."""
    th, ph = np.meshgrid(np.linspace(0, np.pi, 90), np.linspace(0, 2 * np.pi, 180), indexing="ij")
    X, Y, Z = np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)
    grid = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    atoms = to_riemann_sphere(mu.x)
    m = gauss_embedding(grid, atoms, mu.w, h).reshape(X.shape)
    ax.plot_surface(X, Y, Z, facecolors=SEQ(m / m.max()), rstride=1, cstride=1,
                    linewidth=0, antialiased=False, shade=False)
    s = 1.01 * atoms[:: max(1, atoms.shape[0] // 1500)]
    ax.plot(s[:, 0], s[:, 1], s[:, 2], color=C2, lw=0.8)
    ax.scatter([0], [0], [1.04], color=INK, s=25)
    ax.text(0, 0, 1.15, "∞", color=INK, fontsize=12, ha="center")
    ax.scatter([0], [0], [-1.04], color=INK, s=25)
    ax.text(0, 0, -1.25, "0", color=INK, fontsize=10, ha="center")
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()
    ax.view_init(elev=elev, azim=-55)
    ax.set_title(title, fontsize=10, color=INK)


def plot_stationary_3d(g, g_plus, sim, x0):
    fig = plt.figure(figsize=(14, 12))
    fig.suptitle("Stationary measure μ∞ = law of e^{AU} x0, U ~ Exp(λ), on R² and R̂² ≅ S²",
                 fontsize=13, color=INK)
    mu = stationary_quantile_comb(g, 4000)

    # (a) kernel embedding over R²: m_μ(x) = ∫ N(x; y, h²I) dμ(y)
    ax = fig.add_subplot(2, 2, 1, projection="3d")
    lo, hi = mu.x.min(axis=0) - 0.15, mu.x.max(axis=0) + 0.15
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 160), np.linspace(lo[1], hi[1], 160))
    h = 0.04
    dens = gauss_embedding(np.stack([gx.ravel(), gy.ravel()], 1), mu.x, mu.w, h)
    dens = dens.reshape(gx.shape) / (2 * np.pi * h ** 2)
    zcap = np.quantile(dens, 0.995)
    ax.plot_surface(gx, gy, np.minimum(dens, zcap), cmap=SEQ, rstride=2, cstride=2,
                    linewidth=0, antialiased=True, alpha=0.95)
    ax.plot(mu.x[:, 0], mu.x[:, 1], np.zeros(mu.x.shape[0]), color=C2, lw=0.8,
            label="support: spiral path of x0")
    ax.scatter([x0[0]], [x0[1]], [0], color=INK, s=20, label="reset point x0")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_zlabel(f"density, smoothed (h={h})")
    ax.view_init(elev=35, azim=-60)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.set_title("(a) RKHS embedding of μ∞ in R² (singular measure, smoothed)",
                 fontsize=10, color=INK)

    # (b) Riemann sphere, stable spiral (mass collects at the south pole = 0)
    sphere_panel(fig.add_subplot(2, 2, 2, projection="3d"), mu,
                 "(b) μ∞ on S², A = −kI + ωJ: mass at 0 (south pole)", elev=-30)

    # (c) one trajectory, time as height
    ax = fig.add_subplot(2, 2, 3, projection="3d")
    t = np.arange(0.0, 25.0, 0.005)
    x = sim.path(1, x0, t)
    jumps = np.flatnonzero(np.linalg.norm(np.diff(x, axis=0), axis=1) > 0.05) + 1
    for seg in np.split(np.arange(t.size), jumps):
        ax.plot(x[seg, 0], x[seg, 1], t[seg], color=C1, lw=1.0)
    ax.scatter(np.full(jumps.size, x0[0]), np.full(jumps.size, x0[1]), t[jumps],
               color=C2, s=12, label="reset to x0 (rate λ)")
    ax.plot([0, 0], [0, 0], [0, t[-1]], color=INK2, lw=0.6, ls="--")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_zlabel("t")
    ax.view_init(elev=18, azim=-60)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.set_title("(c) PDMP trajectory: spiral towards 0, jump to x0", fontsize=10, color=INK)

    # (d) Riemann sphere, unstable spiral (mass moves to ∞)
    sphere_panel(fig.add_subplot(2, 2, 4, projection="3d"), stationary_quantile_comb(g_plus, 4000),
                 "(d) μ∞ on S², A = +kI + ωJ: mass at ∞ (north pole)", elev=30)

    sm = cm.ScalarMappable(cmap=SEQ, norm=plt.Normalize(0, 1))
    fig.colorbar(sm, ax=fig.axes, shrink=0.35, pad=0.02,
                 label="kernel embedding m_μ, normalized to max = 1")
    fig.savefig("results/stationary_2d_3d.png", dpi=170)
    plt.close(fig)

    # single figures in high resolution
    plot_sphere_hires(mu, "μ∞ on R̂² ≅ S², A = −kI + ωJ: mass collects at 0 (south pole)",
                      "results/stationary_2d_sphere_stable.png", x0, elev=-30)
    plot_sphere_hires(stationary_quantile_comb(g_plus, 4000),
                      "μ∞ on R̂² ≅ S², A = +kI + ωJ: mass moves to ∞ (north pole)",
                      "results/stationary_2d_sphere_unstable.png", x0, elev=30)

    # interactive (rotatable in the browser)
    plot_sphere_interactive(
        [("A = −kI + ωJ (stable, mass at 0)", mu),
         ("A = +kI + ωJ (unstable, mass at ∞)", stationary_quantile_comb(g_plus, 4000))],
        x0, "results/stationary_2d_sphere.html")


# accent ramp for the measure: neutral sphere → orange → dark red (one hue, light → dark)
ACCENT = LinearSegmentedColormap.from_list("accent", ["#ededed", "#f9b48a", C2, "#b23c00", "#5c1a00"])

# Multi-hue ramp for the interactive view: gray → yellow → orange → pink → violet → night blue.
# Lightness decreases monotonically, so the order stays readable without color vision (no rainbow).
DENSITY = LinearSegmentedColormap.from_list(
    "density", ["#ededed", "#fbdc7a", "#f9a03f", "#e8476a", "#a02c9a", "#4b1d91", "#140b3d"])


def _front(P, view):
    """Replace points on the back side (P·view < 0) by NaN, so that lines are hidden."""
    P = P.copy()
    P[P @ view < 0] = np.nan
    return P


def plot_sphere_hires(mu, title, path, x0, elev, azim=-55, h=0.06, gamma=0.5, dpi=300):
    """Single figure of μ on the Riemann sphere in high resolution.

    Neutral gray sphere with Lambert shading, on it the kernel embedding
    m_μ (Gaussian kernel in R³, width h) in an accent ramp (PowerNorm with gamma,
    so that the mass away from the pole stays visible), plus the support
    (spiral path of x0) and a graticule in coordinates of R²:
    circles of latitude are |x| = const, meridians arg x = const.
    Lines on the back side are hidden (orthographic projection).
    """
    view = np.array([np.cos(np.radians(elev)) * np.cos(np.radians(azim)),
                     np.cos(np.radians(elev)) * np.sin(np.radians(azim)),
                     np.sin(np.radians(elev))])
    light = view + np.array([-0.4, 0.3, 0.5])
    light /= np.linalg.norm(light)

    th, ph = np.meshgrid(np.linspace(0, np.pi, 300), np.linspace(0, 2 * np.pi, 600), indexing="ij")
    X, Y, Z = np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)
    grid = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    atoms = to_riemann_sphere(mu.x)
    m = gauss_embedding(grid, atoms, mu.w, h).reshape(X.shape)
    level = (m / m.max()) ** gamma
    shade = 0.72 + 0.28 * np.clip(grid @ light, 0, 1).reshape(X.shape)
    rgba = ACCENT(level)
    rgba[..., :3] *= shade[..., None]

    fig = plt.figure(figsize=(11, 10))
    ax = fig.add_subplot(projection="3d", computed_zorder=False)
    ax.set_proj_type("ortho")
    ax.plot_surface(X, Y, Z, facecolors=rgba, rstride=1, cstride=1,
                    linewidth=0, antialiased=False, shade=False, zorder=1)

    # graticule: circles of latitude |x| = r, meridians arg x = φ
    t = np.linspace(0, 2 * np.pi, 721)
    grid_kw = dict(color="#ffffff", lw=0.9, alpha=0.9, zorder=2)
    for r in (0.25, 0.5, 1.0, 2.0, 4.0):
        zc = (r ** 2 - 1) / (r ** 2 + 1)
        rc = np.sqrt(1 - zc ** 2)
        P = _front(1.002 * np.stack([rc * np.cos(t), rc * np.sin(t), np.full_like(t, zc)], 1), view)
        ax.plot(P[:, 0], P[:, 1], P[:, 2], **(grid_kw | dict(lw=1.4 if r == 1 else 0.9)))
        lab = 1.03 * np.array([rc * np.cos(np.radians(azim + 20)), rc * np.sin(np.radians(azim + 20)), zc])
        if lab @ view > 0.1:
            ax.text(*lab, f"|x|={r:g}", fontsize=8, color=INK2, zorder=5)
    s = np.linspace(0, np.pi, 361)
    for phi in np.radians(np.arange(0, 360, 30)):
        P = _front(1.002 * np.stack([np.sin(s) * np.cos(phi), np.sin(s) * np.sin(phi), np.cos(s)], 1), view)
        ax.plot(P[:, 0], P[:, 1], P[:, 2], **grid_kw)
    for deg in (0, 90, 180, 270):
        lab = 1.08 * np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg)), 0.0])
        if lab @ view > 0.1:
            ax.text(*lab, f"arg x={deg}°", fontsize=8, color=INK2, ha="center", zorder=5)

    # support: spiral path of x0 (front side only)
    S = _front(1.004 * atoms, view)
    ax.plot(S[:, 0], S[:, 1], S[:, 2], color=INK, lw=0.7, alpha=0.8, zorder=3,
            label="support: spiral path of x0")
    p0 = to_riemann_sphere(np.asarray(x0)[None, :])[0] * 1.01
    ax.scatter(*p0, color=C1, s=60, edgecolor="white", lw=1.5, zorder=4, label="reset point x0")
    for z, lab, dz in ((1.0, "∞", 0.1), (-1.0, "0", -0.14)):
        if np.array([0, 0, z]) @ view <= 0:
            continue
        ax.scatter([0], [0], [1.01 * z], color=INK, s=30, zorder=4)
        ax.text(0, 0, z + dz, lab, color=INK, fontsize=16, ha="center", va="center", zorder=5)

    ax.set_box_aspect((1, 1, 1))
    lim = 1.05
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), zlim=(-lim, lim))
    ax.set_axis_off()
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(title, fontsize=13, color=INK, pad=0)
    ax.legend(fontsize=10, frameon=False, loc="upper left")
    sm = cm.ScalarMappable(cmap=ACCENT, norm=plt.Normalize(0, 1))
    fig.colorbar(sm, ax=ax, shrink=0.55, pad=0.02,
                 label=f"kernel embedding (m_μ / max m_μ)^{gamma}, Gaussian kernel h={h}")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# Keyboard control for the HTML output: arrow keys rotate, +/− zoom, 0 resets.
_KEYBOARD_JS = """
var gd = document.getElementById('{plot_id}');
var home = JSON.parse(JSON.stringify(gd.layout.scene.camera.eye));
document.addEventListener('keydown', function (e) {
  var ey = gd._fullLayout.scene.camera.eye;
  var r = Math.hypot(ey.x, ey.y, ey.z), az = Math.atan2(ey.y, ey.x), el = Math.asin(ey.z / r);
  var d = (e.shiftKey ? 1 : 5) * Math.PI / 180;
  switch (e.key) {
    case 'ArrowLeft':  az -= d; break;
    case 'ArrowRight': az += d; break;
    case 'ArrowUp':    el = Math.min(el + d,  1.5707); break;
    case 'ArrowDown':  el = Math.max(el - d, -1.5707); break;
    case '+': case '=': r *= 0.9; break;
    case '-': case '_': r /= 0.9; break;
    case '0': Plotly.relayout(gd, {'scene.camera.eye': home}); e.preventDefault(); return;
    default: return;
  }
  e.preventDefault();
  Plotly.relayout(gd, {'scene.camera.eye': {x: r * Math.cos(el) * Math.cos(az),
                                            y: r * Math.cos(el) * Math.sin(az),
                                            z: r * Math.sin(el)},
                       'scene.camera.up': {x: 0, y: 0, z: 1}});
});
"""


def plot_sphere_interactive(measures, x0, path, h=0.06, gamma=0.5, n_theta=150, n_phi=300):
    """Interactive 3D view of μ on the Riemann sphere as a self-contained HTML file.

    Layout as in `plot_sphere_hires` (graticule in coordinates of R², support, reset point,
    poles 0 and ∞), but the kernel embedding in the multi-hue ramp `DENSITY`, so that
    local densities also differ in hue. Controls (Plotly):
    rotate with mouse/touchpad (drag), zoom with mouse wheel/pinch, plus keyboard
    (arrow keys rotate, Shift for fine steps, +/− zoom, 0 resets the view).
    Several measures are switched with buttons. plotly.js is embedded,
    so the file works offline.

    Parameters
    ----------
    measures : list of (str, DiracMeasure)
        Label and measure with atoms of shape (n, 2).
    x0 : array_like, shape (2,)
        Reset point.
    path : str
        Target file (.html).
    h : float
        Width of the Gaussian kernel in R³.
    gamma : float
        Exponent of the color scale, (m / max m)^gamma. The colorbar shows m / max m.
    n_theta, n_phi : int
        Resolution of the sphere grid.
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        print(f"plotly not installed, {path} skipped (pip install plotly)")
        return
    from matplotlib.colors import to_hex

    th, ph = np.meshgrid(np.linspace(0, np.pi, n_theta), np.linspace(0, 2 * np.pi, n_phi),
                         indexing="ij")
    X, Y, Z = np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)
    grid = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    scale = [[v, to_hex(DENSITY(v))] for v in np.linspace(0, 1, 25)]
    ticks = [0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1]  # values of m / max m

    # graticule: circles of latitude |x| = r, meridians arg x = φ (one trace, separated by NaN)
    t = np.linspace(0, 2 * np.pi, 361)
    s = np.linspace(0, np.pi, 181)
    lines = []
    for r in (0.25, 0.5, 1.0, 2.0, 4.0):
        zc = (r ** 2 - 1) / (r ** 2 + 1)
        rc = np.sqrt(1 - zc ** 2)
        lines.append(np.stack([rc * np.cos(t), rc * np.sin(t), np.full_like(t, zc)], 1))
    for phi in np.radians(np.arange(0, 360, 30)):
        lines.append(np.stack([np.sin(s) * np.cos(phi), np.sin(s) * np.sin(phi), np.cos(s)], 1))
    G = 1.003 * np.concatenate([np.vstack([L, np.full((1, 3), np.nan)]) for L in lines])

    lab_r = [0.25, 0.5, 1.0, 2.0, 4.0]
    lab_z = [(r ** 2 - 1) / (r ** 2 + 1) for r in lab_r]
    lab_p = np.array([[np.sqrt(1 - z ** 2) * np.cos(-0.6), np.sqrt(1 - z ** 2) * np.sin(-0.6), z]
                      for z in lab_z]) * 1.04
    p0 = to_riemann_sphere(np.asarray(x0, float)[None, :])[0]

    traces, groups = [], []
    for i, (label, mu) in enumerate(measures):
        atoms = to_riemann_sphere(mu.x)
        m = gauss_embedding(grid, atoms, mu.w, h).reshape(X.shape)
        vis = i == 0
        group = [
            go.Surface(x=X, y=Y, z=Z, surfacecolor=(m / m.max()) ** gamma,
                       colorscale=scale, cmin=0, cmax=1, visible=vis,
                       colorbar=dict(title=dict(text="relative density m_μ / max m_μ", side="right"),
                                     tickvals=[v ** gamma for v in ticks],
                                     ticktext=[f"{v:g}" for v in ticks],
                                     len=0.6, thickness=14),
                       lighting=dict(ambient=0.75, diffuse=0.35, specular=0.05, roughness=0.9),
                       hoverinfo="skip", name="kernel embedding"),
            go.Scatter3d(x=G[:, 0], y=G[:, 1], z=G[:, 2], mode="lines", visible=vis,
                         line=dict(color="white", width=2), hoverinfo="skip",
                         name="grid (|x|, arg x)"),
            go.Scatter3d(x=1.005 * atoms[:, 0], y=1.005 * atoms[:, 1], z=1.005 * atoms[:, 2],
                         mode="lines", visible=vis, line=dict(color=INK, width=2),
                         hoverinfo="skip", name="support: spiral path of x0"),
            go.Scatter3d(x=[1.01 * p0[0]], y=[1.01 * p0[1]], z=[1.01 * p0[2]],
                         mode="markers", visible=vis, name="reset point x0",
                         marker=dict(size=7, color=C1, line=dict(color="white", width=2))),
            go.Scatter3d(x=[0, 0, *lab_p[:, 0]], y=[0, 0, *lab_p[:, 1]],
                         z=[1.12, -1.12, *lab_p[:, 2]], mode="text", visible=vis,
                         text=["∞", "0", *[f"|x|={r:g}" for r in lab_r]],
                         textfont=dict(size=[22, 22, *[11] * len(lab_r)], color=INK),
                         hoverinfo="skip", showlegend=False),
        ]
        # point the camera at the hemisphere with the mass
        eye = dict(x=1.1, y=-1.6, z=float(np.copysign(1.0, mu.w @ atoms[:, 2])))
        groups.append((label, len(traces), len(group), eye))
        traces += group

    buttons = []
    for label, start, n, eye in groups:
        visible = [start <= j < start + n for j in range(len(traces))]
        buttons.append(dict(label=label, method="update",
                            args=[{"visible": visible},
                                  {"title.text": f"μ∞ on R̂² ≅ S², {label}",
                                   "scene.camera.eye": eye}]))

    axis = dict(visible=False, range=[-1.2, 1.2])
    fig = go.Figure(traces)
    fig.update_layout(
        title=dict(text=f"μ∞ on R̂² ≅ S², {groups[0][0]}", x=0.5),
        scene=dict(xaxis=axis, yaxis=axis, zaxis=axis, aspectmode="cube",
                   camera=dict(eye=groups[0][3], projection=dict(type="orthographic"))),
        updatemenus=[dict(type="buttons", direction="down", x=0.01, y=0.95, xanchor="left",
                          buttons=buttons, showactive=True)],
        legend=dict(x=0.01, y=0.05),
        annotations=[dict(text="Drag: rotate · Scroll/pinch: zoom · "
                               "Arrow keys (+Shift fine), +/−, 0: reset view",
                          showarrow=False, x=0.5, y=0.0, xref="paper", yref="paper",
                          font=dict(size=11, color=INK2))],
        paper_bgcolor="white", margin=dict(l=0, r=0, t=50, b=30),
    )
    fig.write_html(path, include_plotlyjs=True, full_html=True, post_script=_KEYBOARD_JS,
                   config=dict(scrollZoom=True, displaylogo=False))
    print(f"interactive view: {path}")


def main_interactive(k=1.0, omega=3.0, lam=0.5, x0=(1.0, 0.0), n_atoms=4000):
    """Generate only the interactive HTML view of μ∞ (without the ergodicity study)."""
    os.makedirs("results", exist_ok=True)
    g = LinearDriftResetGenerator2D.spiral(k, omega, lam, x0, sign=-1)
    g_plus = LinearDriftResetGenerator2D.spiral(k, omega, lam, x0, sign=+1)
    plot_sphere_interactive(
        [("A = −kI + ωJ (stable, mass at 0)", stationary_quantile_comb(g, n_atoms)),
         ("A = +kI + ωJ (unstable, mass at ∞)", stationary_quantile_comb(g_plus, n_atoms))],
        x0, "results/stationary_2d_sphere.html")


if __name__ == "__main__":
    import sys
    if "--html" in sys.argv:
        main_interactive()
    else:
        main()
