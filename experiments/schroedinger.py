# experiments/schroedinger.py
"""Drift-reset model with diffusion D in x = ln α, Schrödinger form. Criteria A1–A8.

  A1  Ensemble mean of α and ln α against the exact values.
  A2  Mass in the Schrödinger solver over t ≤ 60/λ.
  A3  Time average against ensemble mean and exact value (Birkhoff).
  A4  Autocorrelation rates against λ + k − D (α) and λ (ln α).
  A5  Synchronous coupling: P(not merged) = e^{−λt}.
  A6  Eigenvalues in the box and in the oscillator, order 2 in h.
  A7  W1(μ_D, μ_0) in x for D → 0: slope 1, prefactor 2/(e·k).
  A8  Simulation against solver at the same t: W1 ~ N^{−1/2}.

In addition the convergence rates per distance (TV, W1, ‖ψ‖, pointwise) and a scan in D
across the limits of finite variance and finite mean.

Output: results/schroedinger.png, results/schroedinger_summary.txt
"""
import time
import numpy as np
import matplotlib.pyplot as plt

from dcflow.model import log_diffusion as ld
from dcflow.model.measures import DiracMeasure
from dcflow.solvers.schroedinger import SchroedingerSolver
from dcflow.solvers.trajectories import LogDiffusionSimulator
from dcflow.analysis import ergodicity as erg
from dcflow.analysis.observables import wasserstein1_direct

# Palette as in ergodicity.py: three categorical slots, references dashed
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


def dirac(a):
    return DiracMeasure(np.array([a]), np.array([1.0]))


def verdict(ok):
    return f"    -> {'OK' if ok else 'ANOMALOUS'}"


def fit_rate(t, d, power=False):
    """Rate r from log d = c − r t, with power=True from log d = c − r t + b log t.

    Returns
    -------
    tuple of float
        (r, b), with b = 0 without the power term.
    """
    cols = [np.ones_like(t), -t] + ([np.log(t)] if power else [])
    coef = np.linalg.lstsq(np.column_stack(cols), np.log(d), rcond=None)[0]
    return coef[1], (coef[2] if power else 0.0)


def acf_rate(paths, mean, rate, dt, n_groups=16):
    """Decay rate of the autocorrelation with standard error over independent groups.

    Fit up to 1.5 τ_int; `rate` (exact) only sets this window.
    """
    m = int(1.5 / (rate * dt))
    lags = dt * np.arange(m + 1)
    est = [fit_rate(lags, erg.autocorrelation(P, m, mean=mean))[0]
           for P in np.array_split(paths, n_groups)]
    return erg.ensemble_mean(est)


def spectrum_errors(make, exact, hs):
    """Relative eigenvalue errors, shape (len(hs), len(exact))."""
    return np.array([np.abs(make(h).spectrum(exact.size) / exact - 1) for h in hs])


def main(k=1.0, lam=0.5, alpha0=1.0, D=0.1, seed=0, n_workers=None,
         n_ens=20_000, t_ens=30.0, n_birk=64, T_birk=4_000.0, dt=0.02,
         n_acf=128, T_acf=2_000.0, burn=40.0, h=0.02, t_rate=25.0,
         D_scan=(0.1, 1.0, 2.0)):
    g = ld.LogDiffusionResetGenerator(k, lam, alpha0, D)
    sim = LogDiffusionSimulator(g, seed=seed, n_workers=n_workers)
    rates = ld.relaxation_rates_ld(g)
    m_a, v_a = ld.stationary_mean_ld(g), ld.stationary_variance_ld(g)
    m_x, v_x = ld.stationary_log_mean_ld(g), ld.stationary_log_variance_ld(g)
    lines = [f"Parameters: k={k}, λ={lam}, α0={alpha0}, D={D}, seed={seed}",
             f"Exact: E∞[α]={m_a:.6f}, Var∞[α]={v_a:.6f}, E∞[ln α]={m_x:.4f}, "
             f"Var∞[ln α]={v_x:.4f}", ""]
    tic = time.perf_counter()

    # ---- A1 ensemble mean ---------------------------------------------------
    X_end = sim.ensemble_log_paths(alpha0, np.array([0.0, t_ens]), n_ens)[:, -1]
    ens_a, ens_a_se = erg.ensemble_mean(np.exp(X_end))
    ens_x, ens_x_se = erg.ensemble_mean(X_end)
    z_a, z_x = erg.z_score(ens_a, ens_a_se, m_a), erg.z_score(ens_x, ens_x_se, m_x)
    lines += [f"[A1] Ensemble mean, N={n_ens}, t={t_ens:g}",
              f"    α:    {ens_a:.6f} ± {ens_a_se:.6f}, z = {z_a:+.2f}",
              f"    ln α: {ens_x:.6f} ± {ens_x_se:.6f}, z = {z_x:+.2f}",
              verdict(max(abs(z_a), abs(z_x)) < 3), ""]

    # ---- A2 mass in the solver ----------------------------------------------
    solver = SchroedingerSolver.from_generator(g, h=h)
    t_mass = np.linspace(0.0, 60.0 / lam, 25)
    mass = solver.evolve_weights(solver.weights(dirac(alpha0)), t_mass).sum(axis=1)
    mass_err = np.abs(mass - 1).max()
    p_err = np.abs(solver.stationary_weights / h
                   - ld.stationary_log_density_ld(g, solver.x)).max()
    lines += [f"[A2] Mass in the solver, h={h}, t ≤ {t_mass[-1]:g}",
              f"    max|M(t) − 1| = {mass_err:.2e}",
              f"    max|p∞(solver) − p∞(exact)| = {p_err:.2e}", verdict(mass_err < 1e-3), ""]

    # ---- A3 Birkhoff --------------------------------------------------------
    n_steps = np.unique(np.logspace(np.log10(1 / dt), np.log10(T_birk / dt), 40).round().astype(int))
    T_check = dt * n_steps
    lines += [f"[A3] Birkhoff, {n_birk} trajectories, T={T_check[-1]:g}, trapezoidal rule dt={dt}"]
    z3 = []
    for name, p, m, v, log, ens, ens_se in (("α", 1.0, m_a, v_a, False, ens_a, ens_a_se),
                                            ("ln α", None, m_x, v_x, True, ens_x, ens_x_se)):
        A = sim.ensemble_time_integrals(alpha0, T_check, n_birk, p=p, dt=dt)[:, -1] / T_check[-1]
        mean, se = erg.ensemble_mean(A)
        sd = np.sqrt(2 * ld.integrated_autocorrelation_time_ld(g, log) * v / T_check[-1])
        z = erg.z_score(mean, se, m), erg.z_score(mean, se, ens, ens_se)
        z3 += z
        lines.append(f"    {name}: {mean:.6f} ± {se:.6f}, z exact = {z[0]:+.2f}, "
                     f"z ensemble = {z[1]:+.2f}, SD/theory = {A.std(ddof=1) / sd:.2f}")
    # convergence of the trapezoidal rule in dt: the same paths, sampled more coarsely
    T_conv, dt_fine = 100.0, dt / 8
    fine = sim.ensemble_paths(alpha0, dt_fine * np.arange(round(T_conv / dt_fine) + 1), n_birk)
    I_ref = np.trapezoid(fine, dx=dt_fine, axis=1)
    conv = [(s * dt_fine, np.sqrt(np.mean((np.trapezoid(fine[:, ::s], dx=s * dt_fine, axis=1)
                                           - I_ref) ** 2)) / T_conv) for s in (2, 4, 8)]
    lines += [f"    trapezoidal error (RMS, T={T_conv:g}) against dt={dt_fine:g}: "
              + ", ".join(f"dt={d:g}: {e:.1e}" for d, e in conv),
              verdict(max(map(abs, z3)) < 3), ""]

    # ---- A4 autocorrelation ---------------------------------------------------
    t_acf = dt * np.arange(round(T_acf / dt))
    X = sim.ensemble_log_paths(alpha0, t_acf, n_acf)[:, t_acf >= burn]
    P = np.exp(X)
    r_a, r_a_se = acf_rate(P, m_a, rates["w1"], dt)
    r_x, r_x_se = acf_rate(X, m_x, lam, dt)
    z4 = erg.z_score(r_a, r_a_se, rates["w1"]), erg.z_score(r_x, r_x_se, lam)
    n_lag = int(6 / (lam * dt))
    lags = dt * np.arange(n_lag + 1)
    acf_a = erg.autocorrelation(P, n_lag, mean=m_a)
    acf_x = erg.autocorrelation(X, n_lag, mean=m_x)
    lines += ["[A4] Autocorrelation rates",
              f"    α:    {r_a:.4f} ± {r_a_se:.4f}, exact λ+k−D = {rates['w1']:.4f}, z = {z4[0]:+.2f}",
              f"    ln α: {r_x:.4f} ± {r_x_se:.4f}, exact λ = {lam:.4f}, z = {z4[1]:+.2f}",
              verdict(max(map(abs, z4)) < 3), ""]
    del X, P

    # ---- A5 coupling ------------------------------------------------------------
    b0 = 0.05 * alpha0
    t_c = np.linspace(0.0, 8.0 / lam, 81)
    La = sim.ensemble_log_paths(alpha0, t_c, n_ens)
    Lb = sim.ensemble_log_paths(b0, t_c, n_ens)
    p_apart, d_x, _ = erg.coupling_statistics(La, Lb)
    _, d_a, _ = erg.coupling_statistics(np.exp(La), np.exp(Lb))
    p_ex = np.exp(-lam * t_c)
    # five fixed times, otherwise the maximum over many tests is not a 3-SE criterion
    j = np.searchsorted(t_c, np.array([0.5, 1.0, 2.0, 3.0, 4.0]) / lam - 1e-9)
    z5 = (p_apart - p_ex)[j] / np.sqrt(p_ex * (1 - p_ex) / n_ens)[j]
    lines += [f"[A5] Coupling α0={alpha0} against {b0}, N={n_ens}",
              "    z of P(not merged) at t = "
              + ", ".join(f"{t_c[i]:g}: {z:+.2f}" for i, z in zip(j, z5)),
              verdict(np.abs(z5).max() < 3), ""]

    # ---- A6 spectrum ---------------------------------------------------------------
    hs, n_ev, L, kappa = (0.02, 0.01, 0.005), 5, 10.0, 1.0
    E_box = rates["psi"] + D * (np.arange(1, n_ev + 1) * np.pi / L) ** 2
    E_osc = lam + kappa * np.arange(n_ev)
    e_box = spectrum_errors(lambda s: SchroedingerSolver(D, g.mu, lam, L1=6, L2=4, h=s), E_box, hs)
    e_osc = spectrum_errors(lambda s: SchroedingerSolver(D, lambda x: -kappa * x, lam,
                                                         L1=4, L2=4, h=s), E_osc, hs)
    ord_box = np.log2(e_box[1] / e_box[2])
    ord_osc = np.log2(e_osc[1, 1:] / e_osc[2, 1:])          # E_0 = λ is exact
    ok6 = (max(e_box[-1].max(), e_osc[-1].max()) < 1e-4
           and np.abs(np.concatenate([ord_box, ord_osc]) - 2).max() < 0.1)
    lines += [f"[A6] Eigenvalues, {n_ev} smallest, h={hs[-1]}",
              f"    box L={L:g}:     max rel. error {e_box[-1].max():.1e}, "
              f"order {ord_box.min():.2f} to {ord_box.max():.2f}",
              f"    oscillator: max rel. error {e_osc[-1].max():.1e}, "
              f"order {ord_osc.min():.2f} to {ord_osc.max():.2f}", verdict(ok6), ""]

    # ---- A7 limit D → 0 ---------------------------------------------------------------
    Ds = 0.2 * 2.0 ** -np.arange(10)
    w_D = np.array([ld.w1_to_zero_diffusion(ld.LogDiffusionResetGenerator(k, lam, alpha0, d))
                    for d in Ds])
    lead = 2 * Ds / (np.e * k)
    slope7 = np.polyfit(np.log(Ds[-5:]), np.log(w_D[-5:]), 1)[0]
    lines += ["[A7] W1(μ_D, μ_0) in x, closed formula",
              "    ratio to 2D/(e·k): " + ", ".join(f"D={d:.3g}: {q:.4f}"
                                                    for d, q in zip(Ds[:4], w_D / lead)),
              f"    slope log-log for D ≤ {Ds[-5]:.2g}: {slope7:.3f}",
              verdict(abs(slope7 - 1) < 0.05), ""]

    # ---- A8 simulation against solver ----------------------------------------------------
    t8, Ns, n8 = 5.0, np.array([256, 1024, 4096]), 65_536
    half = SchroedingerSolver.from_generator(g, h=h / 2)
    mu_fine = half.evolve(dirac(alpha0), t8)
    grid_err = wasserstein1_direct(solver.evolve(dirac(alpha0), t8), mu_fine)
    S = sim.ensemble_paths(alpha0, np.array([0.0, t8]), n8)[:, -1]
    w8 = np.array([np.mean([wasserstein1_direct(erg.ensemble_measure(b), mu_fine)
                            for b in S[: 16 * n].reshape(-1, n)]) for n in Ns])
    slope8 = np.polyfit(np.log(Ns), np.log(w8), 1)[0]
    lines += [f"[A8] Simulation against solver (h={h / 2:g}) at t={t8:g}, W1 in α, 16 samples each",
              "    " + ", ".join(f"N={n}: {w:.2e}" for n, w in zip(Ns, w8)),
              f"    slope {slope8:.2f} (CLT: −0.5), W1(h={h:g}, h={h / 2:g}) = {grid_err:.1e}",
              verdict(abs(slope8 + 0.5) < 0.1), ""]

    # ---- convergence rates per distance (F1) ----------------------------------------------
    # Two Dirac starts, difference without source. Start b on a grid point.
    b1 = alpha0 * np.exp(-h * round(1.2 / h))
    ts = np.linspace(0.25, t_rate, 100)
    # the box must hold the mass that drifts away (drift −kt)
    wide = SchroedingerSolver.from_generator(g, h=h, L1=1.2 + k * t_rate + 6 * np.sqrt(2 * D * t_rate))
    wa, wb = wide.weights(dirac(alpha0)), wide.weights(dirac(b1))
    diff = wide.evolve_homogeneous(wa - wb, ts)
    F = np.cumsum(diff, axis=1)[:, :-1]                        # F_μ − F_μ' between the atoms
    tv = np.abs(diff).sum(axis=1)
    w1x = np.abs(F).sum(axis=1) * h
    w1a = np.abs(F) @ np.diff(np.exp(wide.x))
    # ψ does not drift, a small box suffices here
    mid = SchroedingerSolver.from_generator(g, h=h, L1=15.0, L2=15.0)
    psi = mid.evolve_psi(mid.weights(dirac(alpha0)) - mid.weights(dirac(b1)), ts)
    psi_n = mid.psi_norm(psi)
    point = np.abs(psi[:, np.argmin(np.abs(mid.x - g.x0))])    # p = ψ at x0, since Φ(x0) = 0
    late, early = ts >= 0.4 * t_rate, ts <= 0.4 * t_rate
    lines += [f"[F1] Rates, starts {alpha0:g} and {b1:.3f} (solver, h={h})",
              "    distance       estimated  exact    power of t (target)"]
    for name, d, sel, r, b in (("TV", tv, late, rates["tv"], -0.5),
                               ("W1 in α", w1a, early, rates["w1"], None),
                               ("W1 in ln α", w1x, early, rates["w1_log"], None),
                               ("‖ψ‖", psi_n, late, rates["psi"], -0.25),
                               ("pointwise x0", point, late, rates["psi"], -0.5)):
        est, pw = fit_rate(ts[sel], d[sel], power=b is not None)
        extra = "" if b is None else f"    {pw:+.2f} ({b:+.2f})"
        lines.append(f"    {name:<14} {est:.4f}     {r:.4f}{extra}")
    exact = {"tv": ld.total_variation_ld(g, alpha0, b1, ts),
             "w1": ld.coupling_distance_ld(g, alpha0, b1, ts),
             "psi": ld.psi_distance_ld(g, alpha0, b1, ts)}
    dev = max(np.abs(tv / exact["tv"] - 1).max(), np.abs(w1a / exact["w1"] - 1)[early].max())
    lines += [f"    max rel. deviation of TV, W1 in α from the exact curves: {dev:.1e}", ""]

    # ---- scan in D (F3) -------------------------------------------------------------------
    lines += [f"[F3] Scan in D: Var∞[α] < ∞ for D < {(lam + 2 * k) / 4:g}, "
              f"E∞[α] < ∞ for D < {lam + k:g}; T={T_check[-1]:g}, {n_birk} trajectories"]
    scan = {}
    for d in D_scan:
        gd = ld.LogDiffusionResetGenerator(k, lam, alpha0, d)
        sd = LogDiffusionSimulator(gd, seed=seed, n_workers=n_workers)
        A = sd.ensemble_time_integrals(alpha0, T_check, n_birk, p=1.0, dt=dt) / T_check
        Ax = sd.ensemble_time_integrals(alpha0, T_check[-1:], n_birk, p=None, dt=dt)[:, 0] / T_check[-1]
        scan[d] = np.quantile(A, [0.1, 0.5, 0.9], axis=0)
        mx, sx = erg.ensemble_mean(Ax)
        ref = f"{ld.stationary_mean_ld(gd):.3f}" if d < lam + k else "∞"
        lines.append(f"    D={d:g}: time average of α, median {scan[d][1, -1]:.3g} "
                     f"(10–90 %: {scan[d][0, -1]:.3g} to {scan[d][2, -1]:.3g}), exact {ref}; "
                     f"ln α: z = {erg.z_score(mx, sx, ld.stationary_log_mean_ld(gd)):+.2f}")
    lines += ["", f"Runtime: {time.perf_counter() - tic:.1f} s"]

    # ---- figure ---------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    fig.suptitle(f"Drift-reset model with diffusion in ln α  (k={k}, λ={lam}, α0={alpha0}, D={D})",
                 fontsize=12, color=INK)

    ax = axes[0, 0]
    ax.hist(X_end, bins=np.linspace(g.x0 - 8, g.x0 + 1.5, 96), density=True, color=C1,
            alpha=0.3, label=f"simulation, N={n_ens}, t={t_ens:g}")
    ax.plot(solver.x, solver.stationary_weights / h, color=C1, lw=2, label="Schrödinger solver")
    ax.plot(solver.x, ld.stationary_log_density_ld(g, solver.x), **REF, label="exact")
    left = np.linspace(g.x0 - 8, g.x0, 200)
    ax.plot(np.append(left, g.x0), np.append(lam / k * np.exp(lam / k * (left - g.x0)), 0.0),
            color=C2, lw=1.5, label="D = 0 (jump at α0)")
    ax.set_xlim(g.x0 - 8, g.x0 + 1.5)
    ax.set_xlabel("x = ln α")
    ax.set_ylabel("p∞(x)")
    style(ax, "Stationary density, boundary layer of width ~ D/k")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[0, 1]
    for key, d, col, lab in (("tv", tv, C1, f"TV, rate λ = {rates['tv']:g}"),
                             ("w1", w1a, C2, f"W1 in α, rate λ+k−D = {rates['w1']:g}"),
                             ("psi", psi_n, C3, f"‖ψ‖, rate λ+k²/4D = {rates['psi']:g}")):
        ax.semilogy(ts, d, color=col, lw=2, label=lab)
        ax.semilogy(ts, exact[key], **REF, label="exact" if key == "psi" else None)
    ax.set_xlim(0, 12)
    ax.set_ylim(1e-12, 5)
    ax.set_xlabel("t")
    ax.set_ylabel("distance")
    style(ax, "Three rates for the same process (two Dirac starts)")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[0, 2]
    ax.loglog(Ds, w_D, "o-", color=C1, ms=5, lw=1.5, label="W1(μ_D, μ_0), closed form")
    ax.loglog(Ds, lead, **REF, label="2D/(e·k)")
    ax.set_xlabel("D")
    ax.set_ylabel("W1 in x = ln α")
    style(ax, f"Limit D → 0, slope {slope7:.3f}")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1, 0]
    ax.semilogy(lags, np.clip(acf_a, 1e-5, None), color=C1, lw=2, label="α")
    ax.semilogy(lags, np.clip(acf_x, 1e-5, None), color=C2, lw=2, label="ln α")
    ax.semilogy(lags, ld.stationary_autocorrelation_ld(g, lags), **REF)
    ax.semilogy(lags, ld.stationary_autocorrelation_ld(g, lags, log=True), **REF, label="exact")
    ax.set_ylim(1e-3, 1.2)
    ax.set_xlabel("τ")
    ax.set_ylabel("autocorrelation")
    style(ax, f"Coherence: rates {r_a:.3f} (α) and {r_x:.3f} (ln α)")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1, 1]
    for d, ex, col, lab in (
            (p_apart, p_ex, C1, "P(not yet merged)"),
            (d_a, ld.coupling_distance_ld(g, alpha0, b0, t_c), C2, "E|α_t − α'_t|"),
            (d_x, ld.coupling_distance_ld(g, alpha0, b0, t_c, log=True), C3, "E|x_t − x'_t|")):
        ax.semilogy(t_c, np.where(d > 0, d, np.nan), color=col, lw=2, label=lab)
        ax.semilogy(t_c, ex, **REF, label="exact" if col == C3 else None)
    ax.set_ylim(1e-6, 5)
    ax.set_xlabel("t")
    style(ax, f"Synchronous coupling, α0={alpha0} against {b0}")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1, 2]
    for (d, q), col in zip(scan.items(), (C1, C2, C3)):
        finite = d < lam + k
        ax.fill_between(T_check, q[0], q[2], color=col, alpha=0.2, lw=0)
        ax.loglog(T_check, q[1], color=col, lw=2,
                  label=f"D = {d:g}" + ("" if finite else " (no finite mean)"))
        if finite:
            gd = ld.LogDiffusionResetGenerator(k, lam, alpha0, d)
            ax.axhline(ld.stationary_mean_ld(gd), **REF)
    ax.set_xlabel("T")
    ax.set_ylabel("time average of α")
    style(ax, "Birkhoff: median and 10–90 %, dashed E∞[α]")
    ax.legend(fontsize=8, frameon=False)

    fig.tight_layout()
    fig.savefig("results/schroedinger.png", dpi=170)
    summary = "\n".join(lines)
    with open("results/schroedinger_summary.txt", "w") as fh:
        fh.write(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
