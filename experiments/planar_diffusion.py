# experiments/planar_diffusion.py
"""2D-Spirale mit Diffusion und Reset (Fokker-Planck mit Reset). Kriterien B1–B8.

    ∂_t ρ = −∇·(A x ρ) + D Δρ − λρ + λ N(x0, v0 I),   A = −kI + ωJ

  B1 Ensemble-Mittel von x1, x2 und |x|² gegen exakt.
  B2 Gauß-Kamm: Masse, Mittel und Kovarianz gegen die Lyapunov-Formel.
  B3 Birkhoff: Zeitmittel gegen exakt und Ensemble; MMD(Aufenthaltsmaß, μ∞) ~ T^{−1/2}.
  B4 Komplexe Autokorrelation: Rate λ + k und Frequenz ω, unabhängig von D.
  B5 Synchrone Kopplung: P(getrennt) = e^{−λt}, E|Δ_t| = e^{−(λ+k)t}|Δ_0|.
  B6 Quantenanschluss: D = k/4, v0 = 1/4 gegen die Wigner-Funktion aus LindbladSolver.
  B7 Grenzfall D → 0: MMD(μ_D, μ_0) ~ D.
  B8 Simulation gegen Gauß-Kamm bei gleichem t: MMD ~ N^{−1/2}.

Ausgabe: results/planar_diffusion.png, results/planar_diffusion_summary.txt
Ausführen: python experiments/planar_diffusion.py (aus dem Projektwurzelverzeichnis)
"""
import os
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm

from dcflow.model.generators import stationary_measure
from dcflow.model.measures import DiracMeasure
from dcflow.model.planar import coupling_distance_2d
from dcflow.model.planar_diffusion import (
    GaussianComb, PlanarDiffusionResetGenerator, stationary_covariance_pd, stationary_mean_pd,
)
from dcflow.model.quantum import QuantumResetGenerator, coherent_state, density
from dcflow.solvers.lindblad import LindbladSolver
from dcflow.solvers.planar_diffusion import GaussianCombSolver
from dcflow.solvers.trajectories import PlanarDiffusionSimulator
from dcflow.analysis import ergodicity as erg
from dcflow.analysis import quantum as qa
from dcflow.analysis.planar_diffusion import PlanarRFF, complex_autocorrelation

C1, C2 = "#257de0", "#f47230"
INK, INK2 = "#191919", "#666666"
REF = dict(color=INK, ls="--", lw=1.2)
BLUES = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#6aabf1", C1, "#0b2d57"])


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlabel(xlabel, fontsize=9, color=INK2)
    ax.set_ylabel(ylabel, fontsize=9, color=INK2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)


def acf_fit(paths, mean, rate, dt):
    """(Rate, Frequenz) aus log C(τ) bis τ = 1/rate, gewichtete Gerade durch 0."""
    m = int(1.0 / (rate * dt))
    c, tau = complex_autocorrelation(paths, m, mean), dt * np.arange(m + 1)
    return np.array([-tau @ np.log(np.abs(c)), tau @ np.unwrap(np.angle(c))]) / (tau @ tau)


def main(k=1.0, omega=3.0, lam=0.5, D=0.05, x0=(1.0, 0.0), seed=0, n_workers=None,
         n_ens=20_000, t_ens=20.0, n_birk=64, T_birk=2_000.0, dt=0.02, burn=40.0, n_mmd=16):
    os.makedirs("results", exist_ok=True)
    tic = time.perf_counter()
    g = PlanarDiffusionResetGenerator(k, omega, lam, D, x0)
    solver, sim = GaussianCombSolver(g), PlanarDiffusionSimulator(g, seed, n_workers)
    rho_inf, rff = solver.stationary(), PlanarRFF(sigma=0.3)
    m, S = stationary_mean_pd(g), stationary_covariance_pd(g)
    ref = rff.embed_comb(rho_inf)
    lines = [f"Parameter: k={k:g}, ω={omega:g}, λ={lam:g}, D={D:g}, x0={tuple(x0)}, seed={seed}",
             f"Exakt: m∞ = ({m[0]:.6f}, {m[1]:.6f}), Spur Σ = {np.trace(S):.6f}", ""]
    passed = {}

    def verdict(key, ok, text):
        passed[key] = bool(ok)
        lines.extend([f"    -> {'OK' if ok else 'AUFFÄLLIG'} ({text})", ""])

    # ---- B1 ------------------------------------------------------------------
    X = sim.ensemble_paths(g.reset_point, [0.0, t_ens], n_ens)[:, -1]
    ens, ens_se = erg.ensemble_mean(X)
    r2, r2_se = erg.ensemble_mean(np.sum(X ** 2, axis=1))
    z1 = [erg.z_score(ens[i], ens_se[i], m[i]) for i in (0, 1)]
    z1.append(erg.z_score(r2, r2_se, np.trace(S) + m @ m))
    lines.append(f"[B1] Ensemble-Mittel, N={n_ens}, t={t_ens:g}: z(x1, x2, |x|²) = "
                 + ", ".join(f"{z:+.2f}" for z in z1))
    verdict("B1", max(map(abs, z1)) < 3, "|z| < 3")

    # ---- B2 ------------------------------------------------------------------
    two = DiracMeasure(np.array([x0, (-0.3, 0.4)]), np.array([1.0, 1.0]))
    e_mass = max(abs(solver.evolve(two, t).mass - 1 - np.exp(-lam * t)) for t in (0.1, 2.0, 60 / lam))
    e_mom = max(np.abs(rho_inf.mean() - m).max(), np.abs(rho_inf.covariance() - S).max())
    lines.append(f"[B2] Gauß-Kamm mit {rho_inf.w.size} Paketen: Masse {e_mass:.1e}, Momente {e_mom:.1e}")
    verdict("B2", e_mass < 1e-12 and e_mom < 1e-8, "Masse 1e−12, Momente 1e−8")

    # ---- B3 ------------------------------------------------------------------
    n_t = round(T_birk / dt) + 1
    P = PlanarDiffusionSimulator(g, seed + 1, n_workers).ensemble_paths(
        g.reset_point, dt * np.arange(n_t), n_birk)
    tm, tm_se = erg.ensemble_mean(np.trapezoid(P, dx=dt, axis=1) / T_birk)
    z3 = [erg.z_score(tm[i], tm_se[i], m[i]) for i in (0, 1)]
    z3 += [erg.z_score(tm[i], tm_se[i], ens[i], ens_se[i]) for i in (0, 1)]
    checks = np.unique(np.geomspace(5 / dt, n_t, 16).astype(int))
    T_checks = dt * checks
    occ = np.mean([rff.occupation_mmd(p, checks, ref) for p in P[:n_mmd]], axis=0)
    late = T_checks >= 50
    slope3 = np.polyfit(np.log(T_checks[late]), np.log(occ[late]), 1)[0]
    lines += [f"[B3] Birkhoff, {n_birk} Bahnen, T={T_birk:g}: z exakt = {z3[0]:+.2f}, {z3[1]:+.2f}; "
              f"z Ensemble = {z3[2]:+.2f}, {z3[3]:+.2f}",
              f"    MMD(Aufenthaltsmaß, μ∞): {occ[0]:.3f} → {occ[-1]:.4f}, Steigung {slope3:.3f}"]
    verdict("B3", max(map(abs, z3)) < 3 and abs(slope3 + 0.5) < 0.1, "|z| < 3, Steigung −0.5 ± 0.1")

    # ---- B4 ------------------------------------------------------------------
    P = P[:, round(burn / dt):]
    fits = [acf_fit(q, m, lam + k, dt) for q in np.array_split(P, min(16, n_birk // 2))]
    est, est_se = erg.ensemble_mean(fits)
    z4 = [erg.z_score(est[0], est_se[0], lam + k), erg.z_score(est[1], est_se[1], omega)]
    n_lag = int(4 / ((lam + k) * dt))
    acf = complex_autocorrelation(P, n_lag, m)
    del P
    lines.append(f"[B4] Autokorrelation: Rate {est[0]:.4f} ± {est_se[0]:.4f} (exakt {lam + k:g}), "
                 f"Frequenz {est[1]:.4f} ± {est_se[1]:.4f} (exakt {omega:g})")
    verdict("B4", max(map(abs, z4)) < 3, "|z| < 3")

    # ---- B5 ------------------------------------------------------------------
    other, t_c = np.array([-0.3, 0.4]), np.array([0.0, 0.5, 1.0, 2.0, 3.0, 4.0])
    a, b = (sim.ensemble_paths(s, t_c, n_ens) for s in (g.reset_point, other))
    p, d, d_se = erg.coupling_statistics(a, b)
    p_ex = np.exp(-lam * t_c)
    d_ex = coupling_distance_2d(g.drift, g.reset_point - other, t_c)
    # Der Abstand ist bis zum Reset deterministisch, beide Größen messen dieselbe Zufallszahl
    z5 = ((p - p_ex)[1:] / np.sqrt(p_ex * (1 - p_ex) / n_ens)[1:])
    ratio = np.abs(d[1:] / (p[1:] * d_ex[1:] / p_ex[1:]) - 1).max()
    lines.append("[B5] Kopplung: z von P(getrennt) = " + ", ".join(f"{z:+.2f}" for z in z5)
                 + f"; Abstand bis zum Reset, rel. Fehler {ratio:.1e}")
    verdict("B5", np.abs(z5).max() < 3 and ratio < 1e-9, "|z| < 3, 1e−9")

    # ---- B6 ------------------------------------------------------------------
    alpha0, zs, N = complex(*x0), -0.5 + 0.6j, 40
    gq = PlanarDiffusionResetGenerator.wigner(k, omega, lam, alpha0)
    sq = GaussianCombSolver(gq)
    lind = LindbladSolver(QuantumResetGenerator(k, omega, lam, coherent_state(alpha0, N)))
    q = np.linspace(-2.2, 2.2, 45)
    packet = GaussianComb(np.array([[zs.real, zs.imag]]), np.array([0.25]), np.array([1.0]))
    e6 = [np.abs(sq.stationary().density(q, q) - qa.wigner(lind.stationary(), q, q)).max()]
    e6 += [np.abs(sq.evolve(packet, t).density(q, q)
                  - qa.wigner(lind.evolve(density(coherent_state(zs, N)), t), q, q)).max()
           for t in (0.3, 1.0, 3.0)]
    lines.append("[B6] Gauß-Kamm gegen Wigner-Funktion, t = ∞, 0.3, 1, 3: "
                 + ", ".join(f"{e:.1e}" for e in e6))
    verdict("B6", max(e6) < 1e-8, "max. Abweichung 1e−8")

    # ---- B7 ------------------------------------------------------------------
    Ds = 0.1 * 2.0 ** -np.arange(8)
    ref0 = rff.embed_comb(GaussianComb.from_dirac(stationary_measure(g.drift, n=400)))
    w7 = np.array([rff.distance(ref0, rff.embed_comb(GaussianCombSolver(
        PlanarDiffusionResetGenerator(k, omega, lam, d_, x0)).stationary())) for d_ in Ds])
    slope7 = np.polyfit(np.log(Ds[-4:]), np.log(w7[-4:]), 1)[0]
    lines.append(f"[B7] MMD(μ_D, μ_0) für D = {Ds[0]:g} … {Ds[-1]:.2g}: {w7[0]:.3f} … {w7[-1]:.2e}, "
                 f"Steigung {slope7:.3f}")
    verdict("B7", abs(slope7 - 1) < 0.1, "Steigung 1 ± 0.1")

    # ---- B8 ------------------------------------------------------------------
    t8, Ns = 1.0, np.array([256, 1024, 4096])
    X8 = PlanarDiffusionSimulator(g, seed + 2, n_workers).ensemble_paths(
        other, [0.0, t8], 16 * Ns[-1])[:, -1]
    ref8 = rff.embed_comb(solver.evolve(DiracMeasure(other[None], np.ones(1)), t8))
    w8 = [np.mean([rff.distance(rff.embed_points(s), ref8) for s in X8[:16 * n].reshape(16, n, 2)])
          for n in Ns]
    slope8 = np.polyfit(np.log(Ns), np.log(w8), 1)[0]
    lines.append("[B8] Simulation gegen Gauß-Kamm, t=1: "
                 + ", ".join(f"N={n}: {w:.2e}" for n, w in zip(Ns, w8)) + f", Steigung {slope8:.3f}")
    verdict("B8", abs(slope8 + 0.5) < 0.1, "Steigung −0.5 ± 0.1")

    # ---- Abbildung -------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5), constrained_layout=True)
    fig.suptitle(f"2D-Spirale mit Diffusion und Reset  (k={k:g}, ω={omega:g}, λ={lam:g})",
                 fontsize=12, color=INK)
    L = 1.6 * max(1.0, np.linalg.norm(x0))
    q = np.linspace(-L, L, 400)                      # gerade Zahl: x0 liegt nicht auf dem Gitter
    orbit = g.drift.flow(g.reset_point, np.linspace(0, 8 / k, 800))
    small = PlanarDiffusionResetGenerator(k, omega, lam, D / 10, x0)
    for ax, comb, title in (
            (axes[0, 0], GaussianCombSolver(small).stationary(), f"μ∞ für D = {D / 10:g}"),
            (axes[0, 1], rho_inf, f"μ∞ für D = {D:g}"),
            (axes[0, 2], sq.stationary(), f"Quantenfall: D = k/4 = {k / 4:g}, v0 = 1/4")):
        dens = comb.density(q, q)
        im = ax.pcolormesh(q, q, dens, cmap=BLUES, rasterized=True,
                           norm=PowerNorm(0.5, 0, np.quantile(dens, 0.9995)))
        ax.plot(*orbit.T, color=INK, lw=0.8, ls="--", label="Träger für D = 0")
        ax.plot(*x0, "o", ms=7, color=C2, mec="white", mew=1.5, label="Resetpunkt x0")
        style(ax, title, "x1", "x2")
        ax.grid(False)
        ax.set_aspect("equal")
        ax.legend(fontsize=8, frameon=False, loc="upper left")
        fig.colorbar(im, ax=ax, shrink=0.8, label="Dichte", extend="max")

    ax = axes[1, 0]
    ax.loglog(T_checks, occ, "o-", color=C1, ms=5, lw=2, label=f"Mittel über {n_mmd} Bahnen")
    ax.loglog(T_checks, occ[-1] * (T_checks / T_checks[-1]) ** -0.5, **REF, label="T^(−1/2)")
    style(ax, f"(B3) Birkhoff im Maßraum, Steigung {slope3:.2f}", "T", "MMD(Aufenthaltsmaß, μ∞)")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1, 1]
    tau = dt * np.arange(n_lag + 1)
    ax.plot(tau, acf.real, color=C1, lw=2, label="Realteil")
    ax.plot(tau, acf.imag, color=C2, lw=2, label="Imaginärteil")
    exact = np.exp((-lam - k + 1j * omega) * tau)
    ax.plot(tau, exact.real, **REF, label="exakt")
    ax.plot(tau, exact.imag, **REF)
    style(ax, "(B4) Autokorrelation von x1 + i x2", "τ", "Korrelation")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1, 2]
    ax.loglog(Ds, w7, "o-", color=C1, ms=5, lw=2, label="MMD(μ_D, μ_0)")
    ax.loglog(Ds, w7[-1] * Ds / Ds[-1], **REF, label="Steigung 1")
    style(ax, f"(B7) Grenzfall D → 0, Steigung {slope7:.2f}", "D", "MMD")
    ax.legend(fontsize=8, frameon=False)
    fig.savefig("results/planar_diffusion.png", dpi=160)
    plt.close(fig)

    lines.append("Ergebnis: " + ", ".join(f"{key} {'OK' if ok else 'AUFFÄLLIG'}"
                                         for key, ok in passed.items()))
    lines.append(f"Laufzeit {time.perf_counter() - tic:.1f} s")
    text = "\n".join(lines)
    with open("results/planar_diffusion_summary.txt", "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(text)
    return passed


if __name__ == "__main__":
    main()
