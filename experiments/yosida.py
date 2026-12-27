# experiments/yosida.py
"""Yosida-Approximation exp(−tH_ν) des Drift-Diffusions-Reset-Modells. Kriterien Y1–Y8.

  Y1  Masse und Positivität für exp(−tH), exp(−tH_ν) und Euler rückwärts.
  Y2  μ∞ gegen die geschlossene Formel: beide Exponenten, Masse bei 0 und ∞.
  Y3  Fehler in ν: Ordnung 1, Yosida doppelt so groß wie Euler mit ν = n/t.
  Y4  Spektrum 0, λ, λ + E_j und die Abbildung E → νE/(ν + E).
  Y5  Totalvariation: δ_∞ gegen δ_0 fällt genau mit λ bzw. νλ/(ν + λ).
  Y6  Ergodizität über die Resolvente: Abel-Mittel → μ∞ für ν → 0.
  Y7  Vergleich mit der Simulation (LogDiffusionSimulator) bei gleichem t.
  Y8  E[ln α_t] unter exp(−tH_ν) gegen die exakte Kurve.

Alles außer Y7 ist deterministisch. Standard ist die Pareto-Drift nach ∞ (sign = +1).

Ausgabe: results/yosida.png, results/yosida_summary.txt
"""
import time

import matplotlib.pyplot as plt
import numpy as np

from dcflow.analysis import ergodicity as erg
from dcflow.analysis.observables import wasserstein1_direct
from dcflow.model import log_diffusion as ld
from dcflow.model.measures import DiracMeasure
from dcflow.solvers.trajectories import LogDiffusionSimulator
from dcflow.solvers.yosida import YosidaSolver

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


def verdict(ok):
    return f"    -> {'OK' if ok else 'AUFFÄLLIG'}"


def slope(x, y):
    return np.polyfit(np.log(x), np.log(y), 1)[0]


def tail_windows(s, margin):
    """Masken links und rechts von x0, ohne die Randschichten am Kasten."""
    d = s.x - s.g.x0
    left = (d < -0.5) & (s.x > s.x[0] + margin)
    right = (d > 0.5) & (s.x < s.x[-1] - margin)
    return left, right


def tail_exponents(s, w, margin):
    """Exponenten von p∞ in x links und rechts von x0 per log-linearem Fit."""
    return np.array([np.polyfit(s.x[m] - s.g.x0, np.log(w[m]), 1)[0]
                     for m in tail_windows(s, margin)])


def main(k=1.0, lam=0.5, alpha0=1.0, D=0.1, sign=1, N=10_000, L_short=6.0, L_long=44.0,
         t=4.0, nus=(32, 128, 512, 2048), seed=0, n_workers=None, n_ens=65_536):
    g = ld.LogDiffusionResetGenerator(k, lam, alpha0, D, sign)
    box = (L_short, L_long) if sign > 0 else (L_long, L_short)
    s = YosidaSolver(g, N, *box)
    nus = np.array(nus, dtype=float)
    lines = [f"Parameter: k={k}, λ={lam}, α0={alpha0}, D={D}, sign={sign:+d}, seed={seed}",
             f"Gitter: N={N}, h={s.h:.4g}, x ∈ [{s.x[0]:.2f}, {s.x[-1]:.2f}]", ""]
    tic = time.perf_counter()

    # Vier Starts zugleich: δ_{x0}, ein zweiter Dirac bei etwa x0 − 1.2, δ_0, δ_∞
    ib = s.i0 - round(1.2 / s.h)
    start = np.zeros((N, 4))
    start[[s.i0, ib, 0, N - 1], range(4)] = 1.0
    ts = np.array([0.5, 1.0, 2.0, 4.0, 8.0]) * t / 4
    j_t = 3                                                # ts[j_t] = t
    exact = s.evolve_exact(start, ts)
    w_inf = s.stationary_weights()

    # ---- Y1 Masse und Positivität ------------------------------------------------
    t_long = 60.0 / lam
    runs = {f"exp(−tH), t ≤ {ts[-1]:g}": exact,
            f"exp(−tH_ν), ν=16, t={t_long:g}": s.evolve_yosida(start, [t_long], 16.0),
            f"Euler, ν=16, t={t_long:g}": s.evolve_euler(start, t_long, round(16 * t_long))[None]}
    lines.append("[Y1] Masse und Positivität, vier Dirac-Starts")
    ok1 = True
    for name, W in runs.items():
        dm, low = np.abs(W.sum(axis=1) - 1).max(), W.min()
        ok1 &= dm < 1e-8 and low > -1e-12
        lines.append(f"    {name:<28} max|M − 1| = {dm:.1e}, min w = {low:.1e}")
    lines += [verdict(ok1), ""]

    # ---- Y2 Stationäres Maß ----------------------------------------------------------
    margin = 30 * D / g.R                                  # Randschicht hat die Breite D/R
    r_ex = np.array([g.r_plus, g.r_minus])
    r_num = tail_exponents(s, w_inf, margin)
    fine = YosidaSolver(g, 2 * N - 1, *box)
    r_fine = tail_exponents(fine, fine.stationary_weights(), margin)
    order = np.log2(np.abs(r_num - r_ex) / np.abs(r_fine - r_ex))
    m_left, m_right = tail_windows(s, margin)
    core = m_left | m_right
    p_ex = ld.stationary_log_density_ld(g, s.x)
    dens_err = np.abs(w_inf[core] / s.h / p_ex[core] - 1).max()
    ends = w_inf[[0, -1]]
    ends_ex = np.exp(r_ex * (s.x[[0, -1]] - g.x0))
    end_err = np.abs(ends / ends_ex - 1)
    drift = max(np.abs(s.evolve_yosida(w_inf, [t], nu)[0] - w_inf).sum() for nu in (1.0, 16.0))
    ok2 = (np.abs(r_num / r_ex - 1).max() < 1e-3 and dens_err < 1e-2 and end_err.max() < 1e-2
           and drift < 1e-9)
    lines += ["[Y2] μ∞ = λ(λ − T)^{−1} δ_{x0} gegen die geschlossene Formel",
              f"    Exponent links:  {r_num[0]:.6f}, exakt {r_ex[0]:.6f}, Ordnung in h {order[0]:.2f}",
              f"    Exponent rechts: {r_num[1]:.6f}, exakt {r_ex[1]:.6f}, Ordnung in h {order[1]:.2f}",
              f"    max rel. Fehler der Dichte: {dens_err:.1e} (kleinster Wert {p_ex[core].min():.1e})",
              f"    v_0 = {ends[0]:.3e} (exakt {ends_ex[0]:.3e}), "
              f"v_∞ = {ends[1]:.3e} (exakt {ends_ex[1]:.3e})",
              f"    ‖exp(−tH_ν)μ∞ − μ∞‖ für ν = 1, 16: {drift:.1e}", verdict(ok2), ""]

    # ---- Y3 Fehler in ν ------------------------------------------------------------------
    ref = exact[j_t, :, 0]
    err = {"Yosida": [], "Euler": []}
    profiles = []
    for nu in nus:
        y = s.evolve_yosida(start[:, 0], [t], nu)[0]
        e = s.evolve_euler(start[:, 0], t, round(nu * t))
        profiles.append(y)
        for name, v in (("Yosida", y), ("Euler", e)):
            err[name].append((np.abs(v - ref).sum(), np.abs(np.cumsum(v - ref)).sum() * s.h))
    err = {name: np.array(v) for name, v in err.items()}   # Spalten: TV, W1 in x
    sl = {name: [slope(nus[-2:], v[-2:, c]) for c in (0, 1)] for name, v in err.items()}
    ratio = err["Yosida"][-1] / err["Euler"][-1]
    ok3 = np.abs(np.array(list(sl.values())) + 1).max() < 0.1 and np.abs(ratio - 2).max() < 0.1
    lines.append(f"[Y3] Fehler gegen exp(−tH) δ_x0 bei t={t:g}")
    for i, nu in enumerate(nus):
        lines.append(f"    ν={nu:6g}: Yosida TV {err['Yosida'][i, 0]:.2e}, W1 {err['Yosida'][i, 1]:.2e};  "
                     f"Euler TV {err['Euler'][i, 0]:.2e}, W1 {err['Euler'][i, 1]:.2e}")
    lines += [f"    Steigung (TV, W1), letzte zwei ν: Yosida {sl['Yosida'][0]:.2f}, {sl['Yosida'][1]:.2f}; "
              f"Euler {sl['Euler'][0]:.2f}, {sl['Euler'][1]:.2f} (Soll −1)",
              f"    Yosida/Euler: {ratio[0]:.3f}, {ratio[1]:.3f} (Soll 2)", verdict(ok3), ""]

    # ---- Y4 Spektrum ------------------------------------------------------------------------
    # Kleiner Kasten: H ist nicht normal, die Kondition der Eigenwerte wächst wie e^{kL/2D}
    n_ev, nu4, L4 = 6, 10.0, 20 * D / k
    sm = YosidaSolver(g, 201, L4 / 2, L4 / 2)
    B = sm.B.toarray()
    B_nu = nu4 ** 2 * np.linalg.inv(nu4 * np.eye(sm.N) - B) - nu4 * np.eye(sm.N)
    E = sm.spectrum(n_ev)
    E_num, E_nu = (np.sort(-np.linalg.eigvals(A).real)[:n_ev] for A in (B, B_nu))
    E_cont = np.concatenate([[0.0, lam], lam + k ** 2 / (4 * D)
                             + D * (np.pi * np.arange(1, n_ev - 1) / L4) ** 2])
    d4 = np.abs(E_num - E).max(), np.abs(E_nu - sm.yosida_rate(nu4, E)).max()
    c4 = np.abs(E[1:] / E_cont[1:] - 1).max()
    ok4 = max(d4) < 1e-6 and c4 < 1e-3
    lines += [f"[Y4] Spektrum, Kasten L={L4:g}, N={sm.N}",
              "    H:              " + ", ".join(f"{e:.4f}" for e in E_num),
              "    Kontinuum:      " + ", ".join(f"{e:.4f}" for e in E_cont),
              f"    H_ν, ν={nu4:g}:      " + ", ".join(f"{e:.4f}" for e in E_nu),
              f"    max Abweichung von 0, λ, λ+E_j: {d4[0]:.1e}, von νE/(ν+E): {d4[1]:.1e}, "
              f"rel. zum Kontinuum {c4:.1e}", verdict(ok4), ""]

    # ---- Y5 Totalvariation --------------------------------------------------------------------
    nu5 = (0.5, 2.0)
    pairs = np.column_stack([start[:, 3] - start[:, 2], start[:, 0] - start[:, 1]])
    tv_exact = np.abs(exact @ np.array([[0, 1], [0, -1], [-1, 0], [1, 0]])).sum(axis=1)
    tv_nu = {nu: np.abs(s.evolve_yosida(pairs, ts, nu)).sum(axis=1) for nu in nu5}
    e_inf = np.abs(tv_exact[:, 0] / (2 * np.exp(-lam * ts)) - 1).max()
    e_nu = max(np.abs(v[:, 0] / (2 * np.exp(-s.yosida_rate(nu) * ts)) - 1).max()
               for nu, v in tv_nu.items())
    e_dir = np.abs(tv_exact[:, 1] / ld.total_variation_ld(g, alpha0, np.exp(s.x[ib]), ts) - 1).max()
    ok5 = max(e_inf, e_nu) < 1e-8 and e_dir < 1e-2
    lines += ["[Y5] Totalvariation zweier Starts",
              f"    δ_∞ gegen δ_0: rel. Abweichung von 2e^(−λt) {e_inf:.1e}, "
              f"von 2e^(−νλt/(ν+λ)) {e_nu:.1e}",
              f"    zwei Dirac-Starts gegen total_variation_ld: {e_dir:.1e}", verdict(ok5), ""]

    # ---- Y6 Abel-Mittel --------------------------------------------------------------------------
    nu6 = np.logspace(-4, 3, 29)
    abel = np.array([[np.abs(a[:, 0] - w_inf).sum(), np.abs(a[:, 3] - a[:, 2]).sum()]
                     for a in (s.resolvent(start, nu) for nu in nu6)])
    bound = 2 * nu6 / (nu6 + lam)
    sl6 = slope(nu6[:5], abel[:5, 0])
    e6 = np.abs(abel[:, 1] / bound - 1).max()
    ok6 = abs(sl6 - 1) < 0.01 and np.all(abel[:, 0] <= bound * (1 + 1e-9)) and e6 < 1e-6
    lines += ["[Y6] Abel-Mittel ν(ν + H)^{−1}",
              f"    ‖·δ_x0 − μ∞‖ für ν → 0: Steigung {sl6:.4f} (Soll 1), "
              f"Schranke 2ν/(ν+λ) {'eingehalten' if np.all(abel[:, 0] <= bound * (1 + 1e-9)) else 'verletzt'}",
              f"    δ_∞ gegen δ_0: rel. Abweichung von 2ν/(ν+λ) {e6:.1e}", verdict(ok6), ""]

    # ---- Y7 Simulation -----------------------------------------------------------------------------
    sim = LogDiffusionSimulator(g, seed=seed, n_workers=n_workers)
    X = sim.ensemble_log_paths(alpha0, np.array([0.0, t]), n_ens)[:, -1]
    m, se = erg.ensemble_mean(X)
    z7 = [erg.z_score(m, se, ref @ s.x)]
    # Verteilungsfunktion an drei Stellen. F(x_i + h/2) ist die Summe bis Knoten i.
    F = np.cumsum(ref)
    for q in (0.1, 0.5, 0.9):
        i = np.searchsorted(F, q)
        z7.append((np.mean(X <= s.x[i] + s.h / 2) - F[i]) / np.sqrt(F[i] * (1 - F[i]) / n_ens))
    grid = DiracMeasure(s.x, np.maximum(ref, 0.0))          # Atome in x = ln α
    Ns = np.array([64, 256, 1024])
    reps = min(64, n_ens // Ns[-1])
    w7 = np.array([np.mean([wasserstein1_direct(erg.ensemble_measure(b), grid)
                            for b in X[: reps * n].reshape(reps, n)]) for n in Ns])
    sl7 = slope(Ns, w7)
    ok7 = np.abs(z7).max() < 3 and abs(sl7 + 0.5) < 0.1
    lines += [f"[Y7] Simulation, {n_ens} Bahnen, gegen exp(−tH) bei t={t:g}",
              "    z (E[ln α], F bei 10, 50, 90 %): " + ", ".join(f"{z:+.2f}" for z in z7),
              "    W1 in x: " + ", ".join(f"N={n}: {w:.2e}" for n, w in zip(Ns, w7))
              + f", Steigung {sl7:.2f} (Soll −0.5)", verdict(ok7), ""]

    # ---- Y8 Mittelwert ---------------------------------------------------------------------------------
    nu8 = (0.5, 2.0, 16.0)
    t8 = np.linspace(0.0, 8.0, 33)
    mean_nu = {nu: s.evolve_yosida(start[:, 0], t8, nu) @ s.x for nu in nu8}

    def mean_exact(tt, rate):
        return g.x0 + g.mu / lam * -np.expm1(-rate * np.asarray(tt))

    scale = k / lam
    e8 = max([np.abs(exact[:, :, 0] @ s.x - mean_exact(ts, lam)).max() / scale]
             + [np.abs(v - mean_exact(t8, s.yosida_rate(nu))).max() / scale
                for nu, v in mean_nu.items()])
    lines += ["[Y8] E[ln α_t] gegen x0 + (μ/λ)(1 − e^(−rt)), r = λ bzw. νλ/(ν+λ)",
              f"    max Abweichung, relativ zu k/λ: {e8:.1e}", verdict(e8 < 1e-3), "",
              f"Laufzeit: {time.perf_counter() - tic:.1f} s"]

    # ---- Abbildung ---------------------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    fig.suptitle(f"Yosida-Approximation  (k={k}, λ={lam}, α0={alpha0}, D={D}, sign={sign:+d}, N={N})",
                 fontsize=12, color=INK)

    ax = axes[0, 0]
    for y, nu, col in zip(profiles, nus, (C1, C2, C3)):
        ax.plot(s.x, y / s.h, color=col, lw=1.8, label=f"exp(−tH_ν), ν={nu:g}")
    ax.plot(s.x, ref / s.h, **REF, label="exp(−tH)")
    ax.set_xlim(*np.sort([g.x0 - 1.5 * sign, g.x0 + (k * t + 3) * sign]))
    ax.set_xlabel("x = ln α")
    ax.set_ylabel("p_t(x)")
    style(ax, f"Dichte bei t={t:g}, Start δ_α0")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[0, 1]
    for name, col in (("Yosida", C1), ("Euler", C2)):
        ax.loglog(nus, err[name][:, 0], "o-", color=col, ms=5, lw=1.5, label=f"{name}, TV")
        ax.loglog(nus, err[name][:, 1], "s:", color=col, ms=4, lw=1.5, label=f"{name}, W1 in x")
    ax.loglog(nus, err["Yosida"][-1, 0] * nus[-1] / nus, **REF, label="∝ 1/ν")
    ax.set_xlabel("ν")
    ax.set_ylabel("Abstand zu exp(−tH)")
    style(ax, "Fehler der Yosida-Approximation")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[0, 2]
    # Masse jenseits von |x − x0| = y auf der Driftseite, einschließlich des Randzustands
    if sign > 0:
        y, tail, r = s.x[s.i0:] - g.x0, np.cumsum(w_inf[::-1])[::-1][s.i0:], -g.r_minus
    else:
        y, tail, r = (g.x0 - s.x[:s.i0 + 1])[::-1], np.cumsum(w_inf)[:s.i0 + 1][::-1], g.r_plus
    sim_inf = sim.ensemble_log_paths(alpha0, np.array([0.0, 30.0 / lam]), n_ens)[:, -1]
    S = np.sort((sim_inf - g.x0) * sign)
    S = S[S > 0]
    ax.semilogy(S, np.arange(S.size, 0, -1) / n_ens, color=C2, lw=2,
                label=f"Simulation, {n_ens} Bahnen, t={30 / lam:g}")
    ax.semilogy(y, tail, color=C1, lw=2, label="Resolvente")
    ax.semilogy(y, lam / (g.R * r) * np.exp(-r * y), **REF, label=f"exakt, Exponent {r:.3f}")
    ax.set_xlabel("y = |ln(α/α0)| in Driftrichtung")
    ax.set_ylabel("μ∞(jenseits von y)")
    style(ax, "Ausläufer von μ∞ (Potenzgesetz in α)")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1, 0]
    ax.semilogy(ts, tv_exact[:, 0], "o", color=C1, label="exp(−tH)")
    for nu, col in zip(nu5, (C2, C3)):
        ax.semilogy(ts, tv_nu[nu][:, 0], "o", color=col, label=f"exp(−tH_ν), ν={nu:g}")
        ax.semilogy(ts, 2 * np.exp(-s.yosida_rate(nu) * ts), **REF)
    ax.semilogy(ts, 2 * np.exp(-lam * ts), **REF, label="2e^(−λt), 2e^(−νλt/(ν+λ))")
    ax.set_xlabel("t")
    ax.set_ylabel("‖μ_t − μ'_t‖")
    style(ax, "Kontraktion: Start δ_∞ gegen δ_0")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1, 1]
    ax.loglog(nu6, abel[:, 0], "o-", color=C1, ms=4, lw=1.5, label="‖ν(ν+H)⁻¹δ_α0 − μ∞‖")
    ax.loglog(nu6, bound, **REF, label="Schranke 2ν/(ν+λ)")
    ax.set_xlabel("ν")
    ax.set_ylabel("Totalvariation")
    style(ax, "Ergodizität: Abel-Mittel für ν → 0")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1, 2]
    for nu, col in zip(nu8, (C1, C2, C3)):
        ax.plot(t8, mean_nu[nu], color=col, lw=2, label=f"ν={nu:g}")
        ax.plot(t8, mean_exact(t8, s.yosida_rate(nu)), **REF)
    ax.plot(t8, mean_exact(t8, lam), color=INK, lw=1.2, label="ν = ∞")
    ax.set_xlabel("t")
    ax.set_ylabel("E[ln α_t]")
    style(ax, "Mittelwert, gestrichelt mit Rate νλ/(ν+λ)")
    ax.legend(fontsize=8, frameon=False)

    fig.tight_layout()
    fig.savefig("results/yosida.png", dpi=170)
    summary = "\n".join(lines)
    with open("results/yosida_summary.txt", "w") as fh:
        fh.write(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
