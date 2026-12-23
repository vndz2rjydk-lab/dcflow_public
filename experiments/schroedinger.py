# experiments/schroedinger.py
"""Drift-Reset-Modell mit Diffusion D in x = ln α, Schrödinger-Form. Kriterien A1–A8.

  A1  Ensemble-Mittel von α und ln α gegen die exakten Werte.
  A2  Masse im Schrödinger-Löser über t ≤ 60/λ.
  A3  Zeitmittel gegen Ensemble-Mittel und exakten Wert (Birkhoff).
  A4  Autokorrelationsraten gegen λ + k − D (α) und λ (ln α).
  A5  Synchrone Kopplung: P(nicht verschmolzen) = e^{−λt}.
  A6  Eigenwerte im Kasten und im Oszillator, Ordnung 2 in h.
  A7  W1(μ_D, μ_0) in x für D → 0: Steigung 1, Vorfaktor 2/(e·k).
  A8  Simulation gegen Löser bei gleichem t: W1 ~ N^{−1/2}.

Dazu die Konvergenzraten je Abstand (TV, W1, ‖ψ‖, punktweise) und ein Scan in D
über die Grenzen endlicher Varianz und endlichen Mittels.

Ausgabe: results/schroedinger.png, results/schroedinger_summary.txt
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

# Palette wie in ergodicity.py: drei Kategorie-Slots, Referenzen gestrichelt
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
    return f"    -> {'OK' if ok else 'AUFFÄLLIG'}"


def fit_rate(t, d, power=False):
    """Rate r aus log d = c − r t, mit power=True aus log d = c − r t + b log t.

    Returns
    -------
    tuple of float
        (r, b), mit b = 0 ohne Potenzterm.
    """
    cols = [np.ones_like(t), -t] + ([np.log(t)] if power else [])
    coef = np.linalg.lstsq(np.column_stack(cols), np.log(d), rcond=None)[0]
    return coef[1], (coef[2] if power else 0.0)


def acf_rate(paths, mean, rate, dt, n_groups=16):
    """Abklingrate der Autokorrelation mit Standardfehler über unabhängige Gruppen.

    Fit bis 1.5 τ_int; `rate` (exakt) legt nur dieses Fenster fest.
    """
    m = int(1.5 / (rate * dt))
    lags = dt * np.arange(m + 1)
    est = [fit_rate(lags, erg.autocorrelation(P, m, mean=mean))[0]
           for P in np.array_split(paths, n_groups)]
    return erg.ensemble_mean(est)


def spectrum_errors(make, exact, hs):
    """Relative Eigenwertfehler, Form (len(hs), len(exact))."""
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
    lines = [f"Parameter: k={k}, λ={lam}, α0={alpha0}, D={D}, seed={seed}",
             f"Exakt: E∞[α]={m_a:.6f}, Var∞[α]={v_a:.6f}, E∞[ln α]={m_x:.4f}, "
             f"Var∞[ln α]={v_x:.4f}", ""]
    tic = time.perf_counter()

    # ---- A1 Ensemble-Mittel -------------------------------------------------
    X_end = sim.ensemble_log_paths(alpha0, np.array([0.0, t_ens]), n_ens)[:, -1]
    ens_a, ens_a_se = erg.ensemble_mean(np.exp(X_end))
    ens_x, ens_x_se = erg.ensemble_mean(X_end)
    z_a, z_x = erg.z_score(ens_a, ens_a_se, m_a), erg.z_score(ens_x, ens_x_se, m_x)
    lines += [f"[A1] Ensemble-Mittel, N={n_ens}, t={t_ens:g}",
              f"    α:    {ens_a:.6f} ± {ens_a_se:.6f}, z = {z_a:+.2f}",
              f"    ln α: {ens_x:.6f} ± {ens_x_se:.6f}, z = {z_x:+.2f}",
              verdict(max(abs(z_a), abs(z_x)) < 3), ""]

    # ---- A2 Masse im Löser --------------------------------------------------
    solver = SchroedingerSolver.from_generator(g, h=h)
    t_mass = np.linspace(0.0, 60.0 / lam, 25)
    mass = solver.evolve_weights(solver.weights(dirac(alpha0)), t_mass).sum(axis=1)
    mass_err = np.abs(mass - 1).max()
    p_err = np.abs(solver.stationary_weights / h
                   - ld.stationary_log_density_ld(g, solver.x)).max()
    lines += [f"[A2] Masse im Löser, h={h}, t ≤ {t_mass[-1]:g}",
              f"    max|M(t) − 1| = {mass_err:.2e}",
              f"    max|p∞(Löser) − p∞(exakt)| = {p_err:.2e}", verdict(mass_err < 1e-3), ""]

    # ---- A3 Birkhoff --------------------------------------------------------
    n_steps = np.unique(np.logspace(np.log10(1 / dt), np.log10(T_birk / dt), 40).round().astype(int))
    T_check = dt * n_steps
    lines += [f"[A3] Birkhoff, {n_birk} Trajektorien, T={T_check[-1]:g}, Trapezregel dt={dt}"]
    z3 = []
    for name, p, m, v, log, ens, ens_se in (("α", 1.0, m_a, v_a, False, ens_a, ens_a_se),
                                            ("ln α", None, m_x, v_x, True, ens_x, ens_x_se)):
        A = sim.ensemble_time_integrals(alpha0, T_check, n_birk, p=p, dt=dt)[:, -1] / T_check[-1]
        mean, se = erg.ensemble_mean(A)
        sd = np.sqrt(2 * ld.integrated_autocorrelation_time_ld(g, log) * v / T_check[-1])
        z = erg.z_score(mean, se, m), erg.z_score(mean, se, ens, ens_se)
        z3 += z
        lines.append(f"    {name}: {mean:.6f} ± {se:.6f}, z exakt = {z[0]:+.2f}, "
                     f"z Ensemble = {z[1]:+.2f}, SD/Theorie = {A.std(ddof=1) / sd:.2f}")
    # Konvergenz der Trapezregel in dt: dieselben Bahnen, gröber abgetastet
    T_conv, dt_fine = 100.0, dt / 8
    fine = sim.ensemble_paths(alpha0, dt_fine * np.arange(round(T_conv / dt_fine) + 1), n_birk)
    I_ref = np.trapezoid(fine, dx=dt_fine, axis=1)
    conv = [(s * dt_fine, np.sqrt(np.mean((np.trapezoid(fine[:, ::s], dx=s * dt_fine, axis=1)
                                           - I_ref) ** 2)) / T_conv) for s in (2, 4, 8)]
    lines += [f"    Trapezfehler (RMS, T={T_conv:g}) gegen dt={dt_fine:g}: "
              + ", ".join(f"dt={d:g}: {e:.1e}" for d, e in conv),
              verdict(max(map(abs, z3)) < 3), ""]

    # ---- A4 Autokorrelation ---------------------------------------------------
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
    lines += ["[A4] Autokorrelationsraten",
              f"    α:    {r_a:.4f} ± {r_a_se:.4f}, exakt λ+k−D = {rates['w1']:.4f}, z = {z4[0]:+.2f}",
              f"    ln α: {r_x:.4f} ± {r_x_se:.4f}, exakt λ = {lam:.4f}, z = {z4[1]:+.2f}",
              verdict(max(map(abs, z4)) < 3), ""]
    del X, P

    # ---- A5 Kopplung ------------------------------------------------------------
    b0 = 0.05 * alpha0
    t_c = np.linspace(0.0, 8.0 / lam, 81)
    La = sim.ensemble_log_paths(alpha0, t_c, n_ens)
    Lb = sim.ensemble_log_paths(b0, t_c, n_ens)
    p_apart, d_x, _ = erg.coupling_statistics(La, Lb)
    _, d_a, _ = erg.coupling_statistics(np.exp(La), np.exp(Lb))
    p_ex = np.exp(-lam * t_c)
    # fünf feste Zeiten, sonst ist das Maximum über viele Tests kein 3-SE-Kriterium
    j = np.searchsorted(t_c, np.array([0.5, 1.0, 2.0, 3.0, 4.0]) / lam - 1e-9)
    z5 = (p_apart - p_ex)[j] / np.sqrt(p_ex * (1 - p_ex) / n_ens)[j]
    lines += [f"[A5] Kopplung α0={alpha0} gegen {b0}, N={n_ens}",
              "    z von P(nicht verschmolzen) bei t = "
              + ", ".join(f"{t_c[i]:g}: {z:+.2f}" for i, z in zip(j, z5)),
              verdict(np.abs(z5).max() < 3), ""]

    # ---- A6 Spektrum ---------------------------------------------------------------
    hs, n_ev, L, kappa = (0.02, 0.01, 0.005), 5, 10.0, 1.0
    E_box = rates["psi"] + D * (np.arange(1, n_ev + 1) * np.pi / L) ** 2
    E_osc = lam + kappa * np.arange(n_ev)
    e_box = spectrum_errors(lambda s: SchroedingerSolver(D, g.mu, lam, L1=6, L2=4, h=s), E_box, hs)
    e_osc = spectrum_errors(lambda s: SchroedingerSolver(D, lambda x: -kappa * x, lam,
                                                         L1=4, L2=4, h=s), E_osc, hs)
    ord_box = np.log2(e_box[1] / e_box[2])
    ord_osc = np.log2(e_osc[1, 1:] / e_osc[2, 1:])          # E_0 = λ ist exakt
    ok6 = (max(e_box[-1].max(), e_osc[-1].max()) < 1e-4
           and np.abs(np.concatenate([ord_box, ord_osc]) - 2).max() < 0.1)
    lines += [f"[A6] Eigenwerte, {n_ev} kleinste, h={hs[-1]}",
              f"    Kasten L={L:g}:  max rel. Fehler {e_box[-1].max():.1e}, "
              f"Ordnung {ord_box.min():.2f} bis {ord_box.max():.2f}",
              f"    Oszillator: max rel. Fehler {e_osc[-1].max():.1e}, "
              f"Ordnung {ord_osc.min():.2f} bis {ord_osc.max():.2f}", verdict(ok6), ""]

    # ---- A7 Grenzfall D → 0 -----------------------------------------------------------
    Ds = 0.2 * 2.0 ** -np.arange(10)
    w_D = np.array([ld.w1_to_zero_diffusion(ld.LogDiffusionResetGenerator(k, lam, alpha0, d))
                    for d in Ds])
    lead = 2 * Ds / (np.e * k)
    slope7 = np.polyfit(np.log(Ds[-5:]), np.log(w_D[-5:]), 1)[0]
    lines += ["[A7] W1(μ_D, μ_0) in x, geschlossene Formel",
              "    Quotient zu 2D/(e·k): " + ", ".join(f"D={d:.3g}: {q:.4f}"
                                                         for d, q in zip(Ds[:4], w_D / lead)),
              f"    Steigung log-log für D ≤ {Ds[-5]:.2g}: {slope7:.3f}",
              verdict(abs(slope7 - 1) < 0.05), ""]

    # ---- A8 Simulation gegen Löser ------------------------------------------------------
    t8, Ns, n8 = 5.0, np.array([256, 1024, 4096]), 65_536
    half = SchroedingerSolver.from_generator(g, h=h / 2)
    mu_fine = half.evolve(dirac(alpha0), t8)
    grid_err = wasserstein1_direct(solver.evolve(dirac(alpha0), t8), mu_fine)
    S = sim.ensemble_paths(alpha0, np.array([0.0, t8]), n8)[:, -1]
    w8 = np.array([np.mean([wasserstein1_direct(erg.ensemble_measure(b), mu_fine)
                            for b in S[: 16 * n].reshape(-1, n)]) for n in Ns])
    slope8 = np.polyfit(np.log(Ns), np.log(w8), 1)[0]
    lines += [f"[A8] Simulation gegen Löser (h={h / 2:g}) bei t={t8:g}, W1 in α, je 16 Stichproben",
              "    " + ", ".join(f"N={n}: {w:.2e}" for n, w in zip(Ns, w8)),
              f"    Steigung {slope8:.2f} (CLT: −0.5), W1(h={h:g}, h={h / 2:g}) = {grid_err:.1e}",
              verdict(abs(slope8 + 0.5) < 0.1), ""]

    # ---- Konvergenzraten je Abstand (F1) -----------------------------------------------
    # Zwei Dirac-Starts, Differenz ohne Quelle. Start b auf einem Gitterpunkt.
    b1 = alpha0 * np.exp(-h * round(1.2 / h))
    ts = np.linspace(0.25, t_rate, 100)
    # Der Kasten muss die abwandernde Masse fassen (Drift −kt)
    wide = SchroedingerSolver.from_generator(g, h=h, L1=1.2 + k * t_rate + 6 * np.sqrt(2 * D * t_rate))
    wa, wb = wide.weights(dirac(alpha0)), wide.weights(dirac(b1))
    diff = wide.evolve_homogeneous(wa - wb, ts)
    F = np.cumsum(diff, axis=1)[:, :-1]                        # F_μ − F_μ' zwischen den Atomen
    tv = np.abs(diff).sum(axis=1)
    w1x = np.abs(F).sum(axis=1) * h
    w1a = np.abs(F) @ np.diff(np.exp(wide.x))
    # ψ wandert nicht, hier genügt ein kleiner Kasten
    mid = SchroedingerSolver.from_generator(g, h=h, L1=15.0, L2=15.0)
    psi = mid.evolve_psi(mid.weights(dirac(alpha0)) - mid.weights(dirac(b1)), ts)
    psi_n = mid.psi_norm(psi)
    point = np.abs(psi[:, np.argmin(np.abs(mid.x - g.x0))])    # p = ψ bei x0, da Φ(x0) = 0
    late, early = ts >= 0.4 * t_rate, ts <= 0.4 * t_rate
    lines += [f"[F1] Raten, Starts {alpha0:g} und {b1:.3f} (Löser, h={h})",
              "    Abstand        geschätzt  exakt    Potenz von t (Soll)"]
    for name, d, sel, r, b in (("TV", tv, late, rates["tv"], -0.5),
                               ("W1 in α", w1a, early, rates["w1"], None),
                               ("W1 in ln α", w1x, early, rates["w1_log"], None),
                               ("‖ψ‖", psi_n, late, rates["psi"], -0.25),
                               ("punktweise x0", point, late, rates["psi"], -0.5)):
        est, pw = fit_rate(ts[sel], d[sel], power=b is not None)
        extra = "" if b is None else f"    {pw:+.2f} ({b:+.2f})"
        lines.append(f"    {name:<14} {est:.4f}     {r:.4f}{extra}")
    exact = {"tv": ld.total_variation_ld(g, alpha0, b1, ts),
             "w1": ld.coupling_distance_ld(g, alpha0, b1, ts),
             "psi": ld.psi_distance_ld(g, alpha0, b1, ts)}
    dev = max(np.abs(tv / exact["tv"] - 1).max(), np.abs(w1a / exact["w1"] - 1)[early].max())
    lines += [f"    max rel. Abweichung TV, W1 in α von den exakten Kurven: {dev:.1e}", ""]

    # ---- Scan in D (F3) ------------------------------------------------------------------
    lines += [f"[F3] Scan in D: Var∞[α] < ∞ für D < {(lam + 2 * k) / 4:g}, "
              f"E∞[α] < ∞ für D < {lam + k:g}; T={T_check[-1]:g}, {n_birk} Trajektorien"]
    scan = {}
    for d in D_scan:
        gd = ld.LogDiffusionResetGenerator(k, lam, alpha0, d)
        sd = LogDiffusionSimulator(gd, seed=seed, n_workers=n_workers)
        A = sd.ensemble_time_integrals(alpha0, T_check, n_birk, p=1.0, dt=dt) / T_check
        Ax = sd.ensemble_time_integrals(alpha0, T_check[-1:], n_birk, p=None, dt=dt)[:, 0] / T_check[-1]
        scan[d] = np.quantile(A, [0.1, 0.5, 0.9], axis=0)
        mx, sx = erg.ensemble_mean(Ax)
        ref = f"{ld.stationary_mean_ld(gd):.3f}" if d < lam + k else "∞"
        lines.append(f"    D={d:g}: Zeitmittel von α, Median {scan[d][1, -1]:.3g} "
                     f"(10–90 %: {scan[d][0, -1]:.3g} bis {scan[d][2, -1]:.3g}), exakt {ref}; "
                     f"ln α: z = {erg.z_score(mx, sx, ld.stationary_log_mean_ld(gd)):+.2f}")
    lines += ["", f"Laufzeit: {time.perf_counter() - tic:.1f} s"]

    # ---- Abbildung -----------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    fig.suptitle(f"Drift-Reset-Modell mit Diffusion in ln α  (k={k}, λ={lam}, α0={alpha0}, D={D})",
                 fontsize=12, color=INK)

    ax = axes[0, 0]
    ax.hist(X_end, bins=np.linspace(g.x0 - 8, g.x0 + 1.5, 96), density=True, color=C1,
            alpha=0.3, label=f"Simulation, N={n_ens}, t={t_ens:g}")
    ax.plot(solver.x, solver.stationary_weights / h, color=C1, lw=2, label="Schrödinger-Löser")
    ax.plot(solver.x, ld.stationary_log_density_ld(g, solver.x), **REF, label="exakt")
    left = np.linspace(g.x0 - 8, g.x0, 200)
    ax.plot(np.append(left, g.x0), np.append(lam / k * np.exp(lam / k * (left - g.x0)), 0.0),
            color=C2, lw=1.5, label="D = 0 (Sprung bei α0)")
    ax.set_xlim(g.x0 - 8, g.x0 + 1.5)
    ax.set_xlabel("x = ln α")
    ax.set_ylabel("p∞(x)")
    style(ax, "Stationäre Dichte, Randschicht der Breite ~ D/k")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[0, 1]
    for key, d, col, lab in (("tv", tv, C1, f"TV, Rate λ = {rates['tv']:g}"),
                             ("w1", w1a, C2, f"W1 in α, Rate λ+k−D = {rates['w1']:g}"),
                             ("psi", psi_n, C3, f"‖ψ‖, Rate λ+k²/4D = {rates['psi']:g}")):
        ax.semilogy(ts, d, color=col, lw=2, label=lab)
        ax.semilogy(ts, exact[key], **REF, label="exakt" if key == "psi" else None)
    ax.set_xlim(0, 12)
    ax.set_ylim(1e-12, 5)
    ax.set_xlabel("t")
    ax.set_ylabel("Abstand")
    style(ax, "Drei Raten für denselben Prozess (zwei Dirac-Starts)")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[0, 2]
    ax.loglog(Ds, w_D, "o-", color=C1, ms=5, lw=1.5, label="W1(μ_D, μ_0), geschlossen")
    ax.loglog(Ds, lead, **REF, label="2D/(e·k)")
    ax.set_xlabel("D")
    ax.set_ylabel("W1 in x = ln α")
    style(ax, f"Grenzfall D → 0, Steigung {slope7:.3f}")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1, 0]
    ax.semilogy(lags, np.clip(acf_a, 1e-5, None), color=C1, lw=2, label="α")
    ax.semilogy(lags, np.clip(acf_x, 1e-5, None), color=C2, lw=2, label="ln α")
    ax.semilogy(lags, ld.stationary_autocorrelation_ld(g, lags), **REF)
    ax.semilogy(lags, ld.stationary_autocorrelation_ld(g, lags, log=True), **REF, label="exakt")
    ax.set_ylim(1e-3, 1.2)
    ax.set_xlabel("τ")
    ax.set_ylabel("Autokorrelation")
    style(ax, f"Kohärenz: Raten {r_a:.3f} (α) und {r_x:.3f} (ln α)")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1, 1]
    for d, ex, col, lab in (
            (p_apart, p_ex, C1, "P(noch nicht verschmolzen)"),
            (d_a, ld.coupling_distance_ld(g, alpha0, b0, t_c), C2, "E|α_t − α'_t|"),
            (d_x, ld.coupling_distance_ld(g, alpha0, b0, t_c, log=True), C3, "E|x_t − x'_t|")):
        ax.semilogy(t_c, np.where(d > 0, d, np.nan), color=col, lw=2, label=lab)
        ax.semilogy(t_c, ex, **REF, label="exakt" if col == C3 else None)
    ax.set_ylim(1e-6, 5)
    ax.set_xlabel("t")
    style(ax, f"Synchrone Kopplung, α0={alpha0} gegen {b0}")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1, 2]
    for (d, q), col in zip(scan.items(), (C1, C2, C3)):
        finite = d < lam + k
        ax.fill_between(T_check, q[0], q[2], color=col, alpha=0.2, lw=0)
        ax.loglog(T_check, q[1], color=col, lw=2,
                  label=f"D = {d:g}" + ("" if finite else " (kein endliches Mittel)"))
        if finite:
            gd = ld.LogDiffusionResetGenerator(k, lam, alpha0, d)
            ax.axhline(ld.stationary_mean_ld(gd), **REF)
    ax.set_xlabel("T")
    ax.set_ylabel("Zeitmittel von α")
    style(ax, "Birkhoff: Median und 10–90 %, gestrichelt E∞[α]")
    ax.legend(fontsize=8, frameon=False)

    fig.tight_layout()
    fig.savefig("results/schroedinger.png", dpi=170)
    summary = "\n".join(lines)
    with open("results/schroedinger_summary.txt", "w") as fh:
        fh.write(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
