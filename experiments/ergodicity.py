# experiments/ergodicity.py
"""Ergodicity of the drift-reset PDMP (sign = −1), acceptance criteria 1–4.

  1. Ensemble mean E[α_t] → α0 λ/(λ+k), deviation in standard errors.
  2. Mass M(t) = 1 + (M0 − 1) e^{−λt} → 1, also for M0 ≠ 1.
  3. Birkhoff: time average (1/T)∫_0^T α ds of single trajectories against
     the ensemble mean and the exact value. Additionally in measure space:
     W1(occupation measure_T, μ∞) → 0.
  4. Coherence:
     (a) temporal: autocorrelation C(τ) = e^{−(λ+k)τ}, τ_int = 1/(λ+k),
         Lorentzian spectrum.
     (b) coupling: same reset times, different starting points.
         P(not merged) = e^{−λt}, E|Δα_t| = |Δα0| e^{−(λ+k)t}.

Output: results/ergodicity.png, results/ergodicity_summary.txt
"""
import time
import numpy as np
import matplotlib.pyplot as plt

from dcflow.model.generators import (
    DriftResetGenerator, stationary_measure, stationary_mean, stationary_moment,
    stationary_variance, stationary_cdf, stationary_autocorrelation,
    integrated_autocorrelation_time,
)
from dcflow.model.measures import DiracMeasure
from dcflow.solvers.semigroup import SemiGroupEvolution
from dcflow.solvers.trajectories import PDMPSimulator
from dcflow.analysis import ergodicity as erg

# Palette: three validated categorical slots, references dashed in text gray
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2 = "#191919", "#666666"
REF = dict(color=INK, ls="--", lw=1.2)


def style(ax, title):
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)


def main(k=1.0, lam=0.5, alpha0=1.0, seed=0, n_workers=None,
         n_ens=20_000, t_ens=20.0,
         n_birk=64, T_birk=20_000.0,
         n_acf=32, T_acf=4_000.0, dt=0.02, burn=40.0):
    g = DriftResetGenerator(k=k, lam=lam, alpha0=alpha0, sign=-1)
    sim = PDMPSimulator(g, seed=seed, n_workers=n_workers)
    m_inf, var_inf = stationary_mean(g), stationary_variance(g)
    tau_int = integrated_autocorrelation_time(g)
    gamma = lam + k
    lines = [f"Parameters: k={k}, λ={lam}, α0={alpha0}, seed={seed}",
             f"Exact: E∞[α]={m_inf:.6f}, Var∞[α]={var_inf:.6f}, τ_int={tau_int:.4f}", ""]
    tic = time.perf_counter()

    # ---- 1. ensemble mean -------------------------------------------------
    t_grid = np.linspace(0.0, t_ens, 201)
    E = sim.ensemble_paths(alpha0, t_grid, n_ens)
    ens_mean, ens_se = erg.ensemble_mean(E)
    exact_mean_t = np.exp(-gamma * t_grid) * alpha0 + m_inf * (1 - np.exp(-gamma * t_grid))
    sg = SemiGroupEvolution(g, n_nodes=256)
    mu0 = DiracMeasure(np.array([alpha0]), np.array([1.0]))
    quad_mean_t = np.array([sg.evolve(mu0, t).integrate(lambda a: a) for t in t_grid])
    z1 = erg.z_score(ens_mean[-1], ens_se[-1], m_inf)
    with np.errstate(divide="ignore", invalid="ignore"):     # t=0: SE = 0
        z1_all = (ens_mean - exact_mean_t) / ens_se
    lines += ["[1] Ensemble mean",
              f"    t={t_ens}: {ens_mean[-1]:.6f} ± {ens_se[-1]:.6f}  (exact {m_inf:.6f}, z={z1:+.2f})",
              f"    max|z| over all t (against the exact curve E[α_t]): {np.abs(z1_all[1:]).max():.2f}",
              f"    max|quadrature − exact| over t: {np.abs(quad_mean_t - exact_mean_t).max():.2e}",
              f"    -> {'OK' if abs(z1) < 3 else 'ANOMALOUS'} (|z| < 3)", ""]

    # ---- 2. mass ----------------------------------------------------------
    t_m = np.linspace(0.0, 30.0 / lam, 121)
    mass_curves = {}
    for M0 in (0.3, 1.0, 2.0):
        mu = DiracMeasure(np.array([0.2 * alpha0, alpha0]), np.array([0.5, 0.5]) * M0)
        mass_curves[M0] = np.array([sg.evolve(mu, t).mass for t in t_m])
    mass_err = max(abs(c[-1] - 1.0) for c in mass_curves.values())
    mass_ode = max(np.abs(c - (1 + (M0 - 1) * np.exp(-lam * t_m))).max()
                   for M0, c in mass_curves.items())
    lines += ["[2] Mass",
              f"    max|M(T) − 1| at T={t_m[-1]:.0f}: {mass_err:.2e}",
              f"    max|M(t) − (1 + (M0−1)e^(−λt))|: {mass_ode:.2e}",
              f"    -> {'OK' if mass_err < 1e-10 else 'ANOMALOUS'}", ""]

    # ---- 3. Birkhoff: time average against ensemble mean ------------------
    T_check = np.logspace(0, np.log10(T_birk), 60)
    I1 = sim.ensemble_time_integrals(alpha0, T_check, n_birk, p=1.0)
    I2 = sim.ensemble_time_integrals(alpha0, T_check, n_birk, p=2.0)
    A1 = erg.birkhoff_average(I1, T_check)
    A2 = erg.birkhoff_average(I2, T_check)
    band = np.sqrt(2 * tau_int * var_inf / T_check)          # asymptotic SD
    ta_mean, ta_se = erg.ensemble_mean(A1[:, -1])             # spread between trajectories
    z_ta = erg.z_score(ta_mean, ta_se, m_inf)
    z_te = erg.z_score(ta_mean, ta_se, ens_mean[-1], ens_se[-1])
    frac_in = np.mean(np.abs(A1[:, -1] - m_inf) < 2 * band[-1])
    ta2_mean, ta2_se = erg.ensemble_mean(A2[:, -1])
    z_ta2 = erg.z_score(ta2_mean, ta2_se, stationary_moment(g, 2.0))
    # single trajectory with batch-means error (no ensemble)
    t_single = np.arange(0.0, T_acf, dt)
    single = sim.path(0, alpha0, t_single)
    single = single[t_single >= burn]
    bm, bm_se = erg.batch_means(single)
    lines += ["[3] Birkhoff (time average) against ensemble mean",
              f"    {n_birk} trajectories, T={T_birk:.0f}: ⟨A_T⟩ = {ta_mean:.6f} ± {ta_se:.6f}",
              f"      against exact:          z = {z_ta:+.2f}",
              f"      against ensemble (t={t_ens}): z = {z_te:+.2f}",
              f"    spread SD(A_T) = {A1[:, -1].std(ddof=1):.2e}, theory sqrt(2τ_int Var/T) = {band[-1]:.2e}",
              f"    fraction |A_T − E∞| < 2·SD_theo: {frac_in:.2f} (expected ≈ 0.95)",
              f"    second moment: ⟨A_T[α²]⟩ = {ta2_mean:.6f} ± {ta2_se:.6f}, exact "
              f"{stationary_moment(g, 2.0):.6f}, z = {z_ta2:+.2f}",
              f"    one trajectory, T={T_acf:.0f}, batch means: {bm:.6f} ± {bm_se:.6f}, "
              f"z = {erg.z_score(bm, bm_se, m_inf):+.2f}",
              f"    -> {'OK' if max(abs(z_ta), abs(z_te), abs(z_ta2)) < 3 else 'ANOMALOUS'}", ""]

    # Birkhoff in measure space: occupation measure against μ∞, averaged over n_acf
    # independent trajectories (a single curve is too noisy for the rate)
    cdf = lambda a: stationary_cdf(g, a)
    t_acf = np.arange(0.0, T_acf, dt)
    P = sim.ensemble_paths(alpha0, t_acf, n_acf)[:, t_acf >= burn]
    n_pts = np.unique(np.logspace(2, np.log10(P.shape[1]), 16).astype(int))
    w1_paths = np.array([[erg.w1_to_cdf(erg.occupation_measure(p[:n]), cdf, 0.0, alpha0)
                          for n in n_pts] for p in P])
    w1_occ, w1_occ_se = erg.ensemble_mean(w1_paths)
    T_occ = n_pts * dt
    w1_ens = erg.w1_to_cdf(erg.ensemble_measure(E[:, -1]), cdf, 0.0, alpha0)
    w1_comb = erg.w1_to_cdf(stationary_measure(g), cdf, 0.0, alpha0)
    slope = np.polyfit(np.log(T_occ[T_occ > 50]), np.log(w1_occ[T_occ > 50]), 1)[0]
    lines += [f"    measure space: E W1(occupation measure_T, μ∞) in α coordinate, {n_acf} trajectories",
              f"      T={T_occ[-1]:.0f}: {w1_occ[-1]:.2e} ± {w1_occ_se[-1]:.1e}, "
              f"slope log-log (T>50): {slope:.2f} (CLT: −0.5)",
              f"      ensemble measure N={n_ens}, t={t_ens}: {w1_ens:.2e}",
              f"      check Gauss-Laguerre comb (n=200): {w1_comb:.2e}", ""]

    # ---- 4. coherence -----------------------------------------------------
    max_lag = int(8 * tau_int / dt)
    acf = erg.autocorrelation(P, max_lag, mean=m_inf)
    lags = dt * np.arange(max_lag + 1)
    tau_est = erg.integrated_autocorrelation_time(acf, dt)
    acf_ex = stationary_autocorrelation(g, lags)
    fit = slice(1, int(3 * tau_int / dt))
    gamma_est = -np.polyfit(lags[fit], np.log(np.clip(acf[fit], 1e-12, None)), 1)[0]
    f, S = erg.power_spectrum(P, dt, mean=m_inf)
    S_ex = 4 * var_inf * gamma / (gamma ** 2 + (2 * np.pi * f) ** 2)
    band_f = (f > 0) & (f < 5 * gamma)
    spec_rel = np.median(np.abs(S[band_f] / S_ex[band_f] - 1))

    x0b = 0.05 * alpha0
    t_c = np.linspace(0.0, 12.0 / lam, 121)
    Pa = sim.ensemble_paths(alpha0, t_c, n_ens)
    Pb = sim.ensemble_paths(x0b, t_c, n_ens)
    p_apart, d_mean, d_se = erg.coupling_statistics(Pa, Pb)
    d_ex = abs(alpha0 - x0b) * np.exp(-gamma * t_c)
    p_ex = np.exp(-lam * t_c)
    ok = (p_apart * n_ens >= 30) & (t_c > 0)                 # enough separated pairs
    z_d = np.abs(d_mean - d_ex)[ok] / d_se[ok]
    lines += ["[4] Coherence",
              f"    autocorrelation: rate γ estimated {gamma_est:.4f}, exact λ+k = {gamma:.4f}",
              f"    τ_int estimated {tau_est:.4f}, exact {tau_int:.4f}",
              f"    spectrum: median |S/S_Lorentz − 1| for f < 5γ: {spec_rel:.3f}",
              f"    coupling α0={alpha0} vs {x0b}: max|P_separated − e^(−λt)| = "
              f"{np.abs(p_apart - p_ex).max():.3f} (N={n_ens}, SE ≤ {0.5 / np.sqrt(n_ens):.3f})",
              f"    max|E|Δα_t| − |Δα0|e^(−(λ+k)t)| / SE (≥30 separated pairs) = "
              f"{z_d.max():.2f}", ""]
    lines.append(f"Runtime: {time.perf_counter() - tic:.1f} s")

    # ---- figure -----------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    fig.suptitle(f"Ergodicity of the drift-reset PDMP  (k={k}, λ={lam}, α0={alpha0})",
                 fontsize=12, color=INK)

    ax = axes[0, 0]
    ax.fill_between(t_grid, ens_mean - 2 * ens_se, ens_mean + 2 * ens_se,
                    color=C1, alpha=0.25, lw=0)
    ax.plot(t_grid, ens_mean, color=C1, lw=2, label=f"ensemble, N={n_ens} (±2 SE)")
    ax.plot(t_grid, quad_mean_t, color=C2, lw=2, ls=":", label="Dirac comb (quadrature)")
    ax.plot(t_grid, exact_mean_t, **REF, label="exact E[α_t]")
    ax.axhline(m_inf, color=INK2, lw=0.8)
    ax.set_xlabel("t")
    ax.set_ylabel("E[α_t]")
    style(ax, "(1) Ensemble mean")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[0, 1]
    for (M0, c), col in zip(mass_curves.items(), (C1, C2, C3)):
        ax.plot(t_m, c, color=col, lw=2, label=f"M0 = {M0}")
        ax.plot(t_m, 1 + (M0 - 1) * np.exp(-lam * t_m), **REF)
    ax.set_xlabel("t")
    ax.set_ylabel("M(t) = ∫ρ dα")
    style(ax, "(2) Mass, dashed: 1 + (M0 − 1)e^(−λt)")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[0, 2]
    for j in range(min(8, n_birk)):
        ax.semilogx(T_check, A1[j], color=C1, lw=0.8, alpha=0.6,
                    label="time average A_T of single trajectories" if j == 0 else None)
    ax.fill_between(T_check, m_inf - 2 * band, m_inf + 2 * band, color=INK2, alpha=0.12,
                    lw=0, label="±2 sqrt(2 τ_int Var∞ / T)")
    ax.axhline(m_inf, **REF, label="exact α0λ/(λ+k)")
    ax.axhline(ens_mean[-1], color=C2, lw=1.5, label=f"ensemble mean at t={t_ens:g}")
    ax.set_ylim(m_inf - 6 * band[np.searchsorted(T_check, 10.0)],
                m_inf + 6 * band[np.searchsorted(T_check, 10.0)])
    ax.set_xlabel("T")
    ax.set_ylabel("(1/T)∫α ds")
    style(ax, "(3) Birkhoff: time average → ensemble mean")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1, 0]
    ax.fill_between(T_occ, w1_occ - 2 * w1_occ_se, w1_occ + 2 * w1_occ_se,
                    color=C1, alpha=0.25, lw=0)
    ax.loglog(T_occ, w1_occ, "o-", color=C1, ms=4, lw=1.5,
              label=f"E W1(occupation measure_T, μ∞), {n_acf} traj. (±2 SE)")
    ax.loglog(T_occ, w1_occ[-1] * np.sqrt(T_occ[-1] / T_occ), **REF, label="∝ T^(−1/2)")
    ax.axhline(w1_ens, color=C2, lw=1.5, label=f"ensemble measure, N={n_ens}")
    ax.set_xlabel("T")
    ax.set_ylabel("W1 (α coordinate)")
    style(ax, "(3) Birkhoff in measure space")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1, 1]
    ax.semilogy(lags, np.clip(acf, 1e-4, None), color=C1, lw=2, label="estimated")
    ax.semilogy(lags, acf_ex, **REF, label="e^(−(λ+k)τ)")
    ax.set_ylim(1e-3, 1.2)
    ax.set_xlabel("τ")
    ax.set_ylabel("Corr(α_0, α_τ)")
    style(ax, f"(4a) Autocorrelation, τ_int = {tau_est:.3f} (exact {tau_int:.3f})")
    ax.legend(fontsize=8, frameon=False)
    ins = ax.inset_axes([0.55, 0.5, 0.42, 0.38])
    ins.loglog(f[1:], S[1:], color=C1, lw=1)
    ins.loglog(f[1:], S_ex[1:], **REF)
    ins.set_xlabel("frequency", fontsize=7)
    ins.set_title("spectrum vs. Lorentzian", fontsize=7)
    ins.tick_params(labelsize=6, colors=INK2)

    ax = axes[1, 2]
    ax.semilogy(t_c, np.clip(p_apart, 1e-5, None), color=C1, lw=2,
                label="P(not yet merged)")
    ax.semilogy(t_c, p_ex, **REF)
    ax.semilogy(t_c, np.clip(d_mean, 1e-12, None), color=C2, lw=2, label="E|α_t − α'_t|")
    ax.semilogy(t_c, d_ex, **REF, label="exact: e^(−λt), |Δα0|e^(−(λ+k)t)")
    ax.set_ylim(1e-6, 2)
    ax.set_xlabel("t")
    style(ax, f"(4b) Synchronous coupling, α0={alpha0} vs. {x0b}")
    ax.legend(fontsize=8, frameon=False)

    fig.tight_layout()
    fig.savefig("results/ergodicity.png", dpi=170)
    summary = "\n".join(lines)
    with open("results/ergodicity_summary.txt", "w") as fh:
        fh.write(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
