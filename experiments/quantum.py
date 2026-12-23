# experiments/quantum.py
"""Quantenmodell (gedämpfter Oszillator mit Reset), Abnahmekriterien Q1–Q8.

    dρ/dt = iω[n, ρ] + 2k (a ρ a† − ½{n, ρ}) + λ (|φ0><φ0| Tr ρ − ρ)

Resetzustände: A kohärent |α0>, B Fock |1>, C gerade Katze.
  Q1 Ensemble-Mittel der Quantentrajektorien gegen exakt.
  Q2 ρ_t bleibt ein Zustand (Spur, Positivität, Hermitezität).
  Q3 Birkhoff: Zeitmittel gegen exakt und gegen Ensemble.
  Q4 Korrelation (Quantenregression): Rate λ + k, Frequenz ω.
  Q5 Klassischer Anschluss: ρ_t = Σ w_i|z_i><z_i|, HS-Abstand = MMD.
  Q6 Spektrum des Liouville-Operators.
  Q7 Spurabstand zweier kohärenter Starts, Übergang Rate λ → λ + k; Husimi-W1.
  Q8 Nichtklassisch: W∞(0) für |1> mit Schwelle λ = 2k, Dekohärenz der Katze.

Ausgabe: results/quantum.png, results/quantum_wigner.png, results/quantum_summary.txt
Ausführen: python experiments/quantum.py (aus dem Projektwurzelverzeichnis)
"""
import os
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.optimize import brentq, linear_sum_assignment

from dcflow.model.measures import DiracMeasure
from dcflow.model.quantum import (
    QuantumResetGenerator, fock_state, coherent_state, cat_state,
    density, coherent_mixture, stationary_amplitude_q, stationary_number_q,
    stationary_parity_q, number_at_q, liouville_spectrum_q,
    coherent_trace_distance_q, interference_factor_q,
)
from dcflow.solvers.lindblad import LindbladSolver
from dcflow.solvers.semigroup import SemiGroupEvolution
from dcflow.solvers.trajectories import QuantumJumpSimulator
from dcflow.analysis import ergodicity as erg
from dcflow.analysis import quantum as qa

C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2 = "#191919", "#666666"
REF = dict(color=INK, ls="--", lw=1.2)
DIV = LinearSegmentedColormap.from_list("div", [C2, "#f2f2f2", C1])   # W < 0 orange, W > 0 blau


def style(ax, title):
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)


def z_scores(mean, se, ref, se_ref=0.0):
    """Komponentenweise z. Größen ohne Streuung (z. B. <a> = 0 bei Fock) müssen exakt stimmen."""
    diff = np.asarray(mean - ref, dtype=float)
    s = np.broadcast_to(np.hypot(se, se_ref), diff.shape)
    fixed = s < 1e-12
    return np.where(fixed, np.where(np.abs(diff) < 1e-8, 0.0, np.inf), diff / np.where(fixed, 1.0, s))


def fmt(v):
    return "(" + ", ".join(f"{c:+.4f}" for c in np.atleast_1d(v)) + ")"


def main(k=1.0, omega=3.0, lam=0.5, alpha0=1.0, alpha_cat=2.0, lam_wigner=4.0,
         seed=0, n_workers=None, n_ens=10_000, t_ens=20.0, n_birk=64, T_birk=5_000.0):
    os.makedirs("results", exist_ok=True)
    tic = time.perf_counter()
    N = 40
    cases = {
        "A kohärent": QuantumResetGenerator(k, omega, lam, coherent_state(alpha0, N)),
        "B Fock |1>": QuantumResetGenerator(k, omega, lam, fock_state(1, N)),
        "C Katze": QuantumResetGenerator(k, omega, lam, cat_state(alpha_cat, N)),
    }
    colors = dict(zip(cases, (C1, C2, C3)))
    lines = [f"Parameter: k={k}, ω={omega}, λ={lam}, α0={alpha0}, α_Katze={alpha_cat}, "
             f"N={N}, seed={seed}", ""]
    passed = {}

    def verdict(key, ok, text):
        passed[key] = bool(ok)
        lines.extend([f"    -> {'OK' if ok else 'AUFFÄLLIG'} ({text})", ""])

    # ---- Q1 Ensemble, Q3 Birkhoff (gemeinsame Simulatoren) -----------------
    t_grid = np.linspace(0.0, t_ens, 101)
    T_check = np.logspace(0, np.log10(T_birk), 40)
    n_curves, birk_rms, z1, z3, text1, text3 = {}, {}, [], [], [], []
    for name, g in cases.items():
        sim = QuantumJumpSimulator(g, seed=seed, n_workers=n_workers)
        a = stationary_amplitude_q(g)
        exact = np.array([a.real, a.imag, stationary_number_q(g), stationary_parity_q(g)])
        m, se = erg.ensemble_mean(sim.ensemble_paths(g.reset_state, t_grid, n_ens))
        n_curves[name] = (m[:, 2], se[:, 2])
        z = z_scores(m[-1], se[-1], exact)
        z1.append(z)
        text1 += [f"    {name}: (Re<a>, Im<a>, <n>, <Π>) = {fmt(m[-1])}, exakt {fmt(exact)}",
                  f"      z = {fmt(z)}"]
        # andere Trajektorien als im Ensemble, damit beide Schätzer unabhängig sind
        sim_b = QuantumJumpSimulator(g, seed=seed + 1, n_workers=n_workers)
        A = erg.birkhoff_average(sim_b.ensemble_time_integrals(g.reset_state, T_check, n_birk),
                                 T_check[:, None])
        mb, sb = erg.ensemble_mean(A[:, -1])
        ze, zm = z_scores(mb, sb, exact), z_scores(mb, sb, m[-1], se[-1])
        z3 += [ze, zm]
        birk_rms[name] = np.sqrt(np.mean((A[..., 2] - exact[2]) ** 2, axis=0))
        late = T_check > 50
        slope = np.polyfit(np.log(T_check[late]), np.log(birk_rms[name][late]), 1)[0]
        text3 += [f"    {name}: Zeitmittel {fmt(mb)}",
                  f"      z gegen exakt {fmt(ze)}, gegen Ensemble {fmt(zm)}, "
                  f"Steigung RMS(<n>) {slope:.2f} (CLT: −0.5)"]
    lines += [f"[Q1] Ensemble-Mittel, {n_ens} Trajektorien, t={t_ens:g}", *text1]
    verdict("Q1", np.abs(z1).max() < 3, "|z| < 3")

    # ---- Q2 Zustand --------------------------------------------------------
    defects = []
    for g in cases.values():
        s = LindbladSolver(g)
        for start in (density(fock_state(3, N)), density(coherent_state(1.0 + 1.0j, N))):
            defects += [qa.state_defects(s.evolve(start, t))
                        for t in np.concatenate([[0.0], np.geomspace(1e-3, 60 / lam, 40)])]
    tr, low, herm = np.array(defects).T
    lines += ["[Q2] Zustand, t ≤ 60/λ",
              f"    max|Tr ρ − 1| = {tr.max():.1e}, kleinster Eigenwert = {low.min():.1e}, "
              f"max|ρ − ρ†| = {herm.max():.1e}"]
    verdict("Q2", tr.max() < 1e-10 and low.min() > -1e-10 and herm.max() < 1e-10, "Schranke 1e−10")

    lines += [f"[Q3] Birkhoff, {n_birk} Trajektorien, T={T_birk:g}", *text3]
    verdict("Q3", np.abs(z3).max() < 3, "|z| < 3")

    # ---- Q4 Korrelation ----------------------------------------------------
    lines.append("[Q4] Quantenregression <a†(0)a(τ)>")
    tau, err4 = np.linspace(0.0, 4.0 / (lam + k), 41), []
    for name, g in cases.items():
        C = LindbladSolver(g).correlation(tau)
        rate = -np.polyfit(tau, np.log(np.abs(C)), 1)[0]
        freq = np.polyfit(tau, np.unwrap(np.angle(C)), 1)[0]
        err4 += [abs(rate / (lam + k) - 1), abs(freq - omega) / max(abs(omega), 1.0)]
        lines.append(f"    {name}: Rate {rate:.8f} (λ+k={lam + k:g}), Frequenz {freq:.8f} (ω={omega:g})")
    verdict("Q4", max(err4) < 1e-6, f"max. rel. Fehler {max(err4):.1e} < 1e−6")

    # ---- Q5 Klassischer Anschluss ------------------------------------------
    gA = cases["A kohärent"]
    s, sg = LindbladSolver(gA), SemiGroupEvolution(gA.classical(alpha0), n_nodes=512)
    z, zb = -0.3 + 0.4j, 0.8j
    point = lambda c: DiracMeasure(np.array([[c.real, c.imag]]), np.array([1.0]))
    d_cl, d_mmd = [], []
    for t in (0.2, 1.0, 3.0, 10.0, 20.0):
        mu, nu = sg.evolve(point(z), t), sg.evolve(point(zb), t)
        rho = s.evolve(density(coherent_state(z, N)), t)
        sig = s.evolve(density(coherent_state(zb, N)), t)
        d_cl.append(qa.trace_distance(rho, coherent_mixture(mu, N)))
        # MMD² vergleichen: die Wurzel verstärkt Rundungsfehler bei kleinen Abständen
        d_mmd.append(abs(qa.hs_distance(rho, sig) ** 2 - qa.coherent_mmd(mu, nu) ** 2))
    lines += ["[Q5] Klassischer Anschluss (kohärenter Reset)",
              f"    max‖ρ_t − Σw_i|z_i><z_i|‖_1 = {max(d_cl):.1e}, max|HS² − MMD²| = {max(d_mmd):.1e}"]
    verdict("Q5", max(d_cl) < 1e-8 and max(d_mmd) < 1e-10, "1e−8 bzw. 1e−10")

    # ---- Q6 Spektrum -------------------------------------------------------
    gs = QuantumResetGenerator(k, omega, lam, [1.0, 1.0, 1.0j, 0, 0, 0, 0, 0])
    num, ex = LindbladSolver(gs).spectrum(), liouville_spectrum_q(gs)
    D = np.abs(num[:, None] - ex[None, :])
    i, j = linear_sum_assignment(D)
    err6 = (D[i, j] / np.maximum(np.abs(ex[j]), 1.0)).max()
    gap = -np.sort(num.real)[-2]
    lines += ["[Q6] Spektrum von L (N=8, φ0 ∝ |0>+|1>+i|2>)",
              f"    Spektrallücke {gap:.8f} (λ+k={lam + k:g})"]
    verdict("Q6", err6 < 1e-8, f"max. rel. Fehler {err6:.1e} < 1e−8")

    # ---- Q7 Abstände, Starts ±3 --------------------------------------------
    g7 = QuantumResetGenerator(k, 0.0, lam, coherent_state(alpha0, 60))
    s7, delta = LindbladSolver(g7), 6.0
    p0, q0 = (density(coherent_state(c, 60)) for c in (delta / 2, -delta / 2))
    t7, grid = np.linspace(0.0, 8.0 / k, 81), np.arange(-7.5, 7.51, 0.1)
    tdist, w1 = np.empty(t7.size), np.empty(t7.size)
    for i, t in enumerate(t7):
        rho, sig = s7.evolve(p0, t), s7.evolve(q0, t)
        tdist[i], w1[i] = qa.trace_distance(rho, sig), qa.husimi_w1(rho, sig, grid)[0]
    td_ex, w1_ex = coherent_trace_distance_q(g7, delta, t7), delta * np.exp(-(lam + k) * t7)
    err7, err7w = np.abs(tdist / td_ex - 1).max(), np.abs(w1 / w1_ex - 1).max()
    local = -np.gradient(np.log(tdist), t7)
    lines += [f"[Q7] Zwei kohärente Starts, Δ={delta:g}",
              f"    Spurabstand: rel. Fehler {err7:.1e}; lokale Rate {local[1]:.4f} (früh, λ={lam:g}) "
              f"→ {local[-2]:.4f} (spät, λ+k={lam + k:g})",
              f"    W1 der Husimi-Randverteilung gegen |Δ|e^(−(λ+k)t): rel. Fehler {err7w:.1e}"]
    verdict("Q7", err7 < 1e-6 and err7w < 1e-4 and abs(local[1] / lam - 1) < 0.02
            and abs(local[-2] / (lam + k) - 1) < 0.02, "Formel und beide Raten")

    # ---- Q8 Nichtklassisch -------------------------------------------------
    def w0_fock(l):
        return qa.wigner_origin(LindbladSolver(
            QuantumResetGenerator(k, 0.0, l, fock_state(1, 4))).stationary())

    ratios = np.linspace(0.25, 8.0, 32)
    w0 = np.array([w0_fock(r * k) for r in ratios])
    w0_ex = 2 / np.pi * (1 - 2 * ratios / (ratios + 2))
    crossing = brentq(w0_fock, 0.5 * k, 8.0 * k, xtol=1e-12) / k
    gc = QuantumResetGenerator(k, 0.0, lam, cat_state(alpha_cat, N))
    sc = LindbladSolver(gc)
    plus, minus = coherent_state(alpha_cat, N), coherent_state(-alpha_cat, N)
    cross = np.outer(plus, minus.conj())
    mixture = 0.5 * (density(plus) + density(minus))
    t8 = np.linspace(0.0, 1.5 / k, 61)
    inter = np.array([
        (coherent_state(alpha_cat * np.exp(-k * t), N).conj() @ sc.damp(cross, t)
         @ coherent_state(-alpha_cat * np.exp(-k * t), N)).real for t in t8])
    inter_ex = interference_factor_q(gc, alpha_cat, t8)
    err8 = max(np.abs(w0 - w0_ex).max(), np.abs(inter - inter_ex).max())
    cat_inf, mix_inf = sc.stationary(), sc.stationary(mixture)
    lines += ["[Q8] Nichtklassisch",
              f"    Fock |1>: Nulldurchgang von W∞(0) bei λ/k = {crossing:.10f} (exakt 2)",
              f"    Interferenz und W∞(0): max. Fehler {err8:.1e}; "
              f"anfängliche Dekohärenzrate 4k|α0|² = {4 * k * alpha_cat ** 2:g}, Energierate 2k = {2 * k:g}",
              f"    Katze gegen Mischung stationär (λ={lam:g}): <Π> {qa.parity(cat_inf):.4f} gegen "
              f"{qa.parity(mix_inf):.4f}, Spurabstand {qa.trace_distance(cat_inf, mix_inf):.4f}"]
    verdict("Q8", err8 < 1e-8 and abs(crossing - 2) < 1e-8, "1e−8")

    bad = [key for key, ok in sorted(passed.items()) if not ok]
    lines.append("Alle Kriterien Q1–Q8 erfüllt" if not bad else "AUFFÄLLIG: " + ", ".join(bad))
    lines.append(f"Laufzeit Analyse: {time.perf_counter() - tic:.1f} s")

    # ---- Abbildung 1 -------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    fig.suptitle(f"Quantenmodell: gedämpfter Oszillator mit Reset  (k={k}, ω={omega}, λ={lam})",
                 fontsize=12, color=INK)
    ax = axes[0, 0]
    for idx, (name, g) in enumerate(cases.items()):
        m, se = n_curves[name]
        ax.fill_between(t_grid, m - 2 * se, m + 2 * se, color=colors[name], alpha=0.25, lw=0)
        ax.plot(t_grid, m, color=colors[name], lw=2, label=name)
        n0 = np.arange(g.dim) @ np.abs(g.reset_state) ** 2
        ax.plot(t_grid, number_at_q(g, n0, t_grid), **REF, label="exakt" if idx == 2 else None)
    ax.set_xlim(0, min(t_ens, 6.0))
    ax.set_xlabel("t")
    ax.set_ylabel("<n>")
    style(ax, f"(Q1) Mittel über {n_ens} Quantentrajektorien")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[0, 1]
    for name, rms in birk_rms.items():
        ax.loglog(T_check, rms, color=colors[name], lw=2, label=name)
    ref = birk_rms["C Katze"]
    ax.loglog(T_check, 1.6 * ref[-1] * np.sqrt(T_check[-1] / T_check), **REF, label="∝ T^(−1/2)")
    ax.set_xlabel("T")
    ax.set_ylabel("RMS |(1/T)∫<n>ds − <n>∞|")
    style(ax, f"(Q3) Birkhoff, {n_birk} Trajektorien")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[0, 2]
    ax.semilogy(t7, tdist, color=C1, lw=2, label="Spurabstand ‖ρ_t − ρ'_t‖_1")
    ax.semilogy(t7, w1, color=C2, lw=2, label="W1 (Husimi-Rand in x)")
    ax.semilogy(t7, td_ex, **REF, label="exakt")
    ax.semilogy(t7, w1_ex, **REF)
    ax.semilogy(t7, 2 * np.exp(-lam * t7), color=INK2, ls=":", lw=1.2, label="2e^(−λt)")
    ax.axvline(np.log(delta) / k, color=INK2, lw=0.8)
    ax.text(np.log(delta) / k + 0.1, tdist.min(), "t = ln|Δ|/k", fontsize=8, color=INK2)
    ax.set_xlabel("t")
    style(ax, f"(Q7) Zwei kohärente Starts, Δ={delta:g}: Rate λ → λ+k")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1, 0]
    ax.axhline(0, color=INK2, lw=0.8)
    ax.axvline(2, color=INK2, lw=0.8)
    ax.plot(ratios, w0, color=C1, lw=2, label="Löser")
    ax.plot(ratios, w0_ex, **REF, label="(2/π)(1 − 2λ/(λ+2k))")
    ax.text(2.15, w0.max() * 0.8, "Schwelle λ = 2k", fontsize=8, color=INK2)
    ax.set_xlabel("λ/k")
    ax.set_ylabel("W∞(0)")
    style(ax, "(Q8) Fock |1>: Wigner-negativ für λ > 2k")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1, 1]
    ax.plot(t8, inter, color=C1, lw=2, label="Interferenzterm |α0><−α0|")
    ax.plot(t8, np.exp(-2 * k * t8), color=C2, lw=2, label="Energie e^(−2kt)")
    ax.plot(t8, inter_ex, **REF, label="e^(−2|α0|²(1−η))")
    ax.set_xlabel("t")
    ax.set_ylabel("Anteil vom Startwert")
    style(ax, f"(Q8) Dekohärenz der Katze, |α0|={alpha_cat:g}")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1, 2]
    ax.scatter(ex.real, ex.imag, s=60, facecolors="none", edgecolors=INK, lw=1.2, label="exakt")
    ax.scatter(num.real, num.imag, s=14, color=C1, label="numerisch")
    ax.axvline(-(lam + k), color=INK2, ls=":", lw=1)
    ax.set_xlabel("Re")
    ax.set_ylabel("Im")
    style(ax, "(Q6) Spektrum von L, gepunktet: Lücke λ+k")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig("results/quantum.png", dpi=170)
    plt.close(fig)

    plot_wigner(k, lam_wigner, alpha_cat, N)

    summary = "\n".join(lines)
    with open("results/quantum_summary.txt", "w") as fh:
        fh.write(summary + "\n")
    print(summary)


def plot_wigner(k, lam, alpha, N, path="results/quantum_wigner.png"):
    """Stationäre Wigner-Funktionen: Fock-Reset, Katzen-Reset und klassische Mischung (ω = 0)."""
    x = np.linspace(-3.5, 3.5, 141)
    cat = LindbladSolver(QuantumResetGenerator(k, 0.0, lam, cat_state(alpha, N)))
    fock = LindbladSolver(QuantumResetGenerator(k, 0.0, lam, fock_state(1, N)))
    mix = 0.5 * (density(coherent_state(alpha, N)) + density(coherent_state(-alpha, N)))
    panels = [("Reset in Fock |1>", fock.stationary()),
              (f"Reset in gerade Katze, |α0|={alpha:g}", cat.stationary()),
              ("Reset in Mischung aus |α0> und |−α0>", cat.stationary(mix))]
    maps = [qa.wigner(rho, x, x) for _, rho in panels]
    vmax = max(np.abs(W).max() for W in maps)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    fig.suptitle(f"Stationäre Wigner-Funktion W∞, k={k}, λ={lam}, ω=0", fontsize=12, color=INK)
    for ax, (title, _), W in zip(axes, panels, maps):
        im = ax.pcolormesh(x, x, W, cmap=DIV, vmin=-vmax, vmax=vmax, shading="gouraud")
        ax.set_aspect("equal")
        ax.set_xlabel("x = Re z")
        ax.set_ylabel("y = Im z")
        style(ax, f"{title}, min W = {W.min():.3f}")
        ax.grid(False)
    fig.colorbar(im, ax=axes, shrink=0.8, label="W∞ (orange: negativ)")
    fig.savefig(path, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
