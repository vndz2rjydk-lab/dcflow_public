# experiments/proton.py
"""Proton in a double well: tunneling, superposition, decoherence, reset. Criteria P1–P8.

    dρ/dt = −(i/ħ)[H, ρ] + γ(½ Σ_± K_± ρ K_±† − ρ) + λ(|φ0><φ0| Tr ρ − ρ)

Reset states: L (left), S (superposition with phase φ), plus the mixture ½(L + R).
  P1 Eigenstates: grid convergence of the tunnel splitting.
  P2 ρ_t stays a state (trace, positivity, hermiticity).
  P3 Two-level limit: solver against exact Bloch formulas.
  P4 Superposition against mixture: z∞ ∝ sin φ, mixture 0.
  P5 Coherent tunneling only for Γ < 2Δ (spectrum of L), rates from the correlation.
  P6 Ensemble mean of the quantum trajectories against the solver.
  P7 Birkhoff: time average against solver and against ensemble.
  P8 Truncation: N against N + 4 levels; deviation from the two-level model (reported only).

Output: results/proton.png, results/proton_wigner.png, results/proton_summary.txt
Run: python experiments/proton.py (from the project root)
"""
import os
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from dcflow.model.proton import (
    HBAR, ProtonDoubleWell, ProtonResetGenerator, superposition, superposition_bloch,
    free_bloch_tls, stationary_bloch_tls, bloch_at_tls, liouville_spectrum_tls,
)
from dcflow.model.quantum import density
from dcflow.solvers.proton import ProtonSolver
from dcflow.solvers.trajectories import ProtonSimulator
from dcflow.analysis import ergodicity as erg
from dcflow.analysis import proton as pa
from dcflow.analysis import quantum as qa

C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2 = "#191919", "#666666"
REF = dict(color=INK, ls="--", lw=1.2)
DIV = LinearSegmentedColormap.from_list("div", [C2, "#f2f2f2", C1])   # W < 0 orange, W > 0 blue


def style(ax, title):
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)


def fmt(v):
    return "(" + ", ".join(f"{c:+.4f}" for c in np.atleast_1d(v)) + ")"


def main(barrier=250.0, a=0.35, n_levels=12, lam_rel=0.3, gamma_rel=0.2, phi=np.pi / 2,
         seed=0, n_workers=None, n_ens=10_000, n_birk=64, T_birk=5_000.0):
    """Rates λ, γ in units of the tunnel frequency Δ, times T in 1/Δ. Symmetric potential."""
    os.makedirs("results", exist_ok=True)
    tic = time.perf_counter()
    well = ProtonDoubleWell(barrier, a, n_levels=n_levels)
    left, right = well.localized_states()
    delta = well.splitting / HBAR
    lam, gamma = lam_rel * delta, gamma_rel * delta
    sup, mix = superposition(left, right, phi), 0.5 * (density(left) + density(right))
    cases = {"L": ProtonResetGenerator.from_well(well, lam, gamma, left),
             "S": ProtonResetGenerator.from_well(well, lam, gamma, sup)}
    solvers = {name: ProtonSolver(g) for name, g in cases.items()}
    expect = lambda g, rho: np.einsum("omn,nm->o", g.operators, rho).real
    lines = [f"Parameters: V_b={barrier:g} meV, a={a:g} Å, N={n_levels}, λ/Δ={lam_rel:g}, "
             f"γ/Δ={gamma_rel:g}, φ={phi:.4f}, seed={seed}",
             f"Splitting ħΔ={well.splitting:.5f} meV, Δ={delta:.4f}/ps, "
             f"tunnel period 2π/Δ={2 * np.pi / delta:.4f} ps", ""]
    passed = {}

    def verdict(key, ok, text):
        passed[key] = bool(ok)
        lines.extend([f"    -> {'OK' if ok else 'ANOMALOUS'} ({text})", ""])

    # ---- P1 eigenstates ------------------------------------------------------
    fine = ProtonDoubleWell(barrier, a, n_levels=n_levels, n_grid=361, width=3.3)
    err1 = max(np.abs(well.energies / fine.energies - 1).max(),
               abs(well.splitting / fine.splitting - 1))
    below = int(np.sum(well.energies < barrier))
    lines += ["[P1] Eigenstates",
              "    E_0..E_5 = " + ", ".join(f"{e:.2f}" for e in well.energies[:6])
              + f" meV, {below} levels below the barrier"]
    verdict("P1", err1 < 1e-7 and below >= 2, f"grid error {err1:.1e} < 1e−7, doublet bound")

    # ---- P2 state --------------------------------------------------------------
    times = np.concatenate([[0.0], np.geomspace(1e-2 / delta, 60 / lam, 20)])
    tr, low, herm = np.array([qa.state_defects(s.evolve(density(right), t))
                              for s in solvers.values() for t in times]).T
    lines += ["[P2] State, t ≤ 60/λ", f"    max|Tr ρ − 1| = {tr.max():.1e}, smallest eigenvalue "
              f"= {low.min():.1e}, max|ρ − ρ†| = {herm.max():.1e}"]
    verdict("P2", max(tr.max(), -low.min(), herm.max()) < 1e-10, "bound 1e−10")

    # ---- P3 two-level limit (Δ = 1) ----------------------------------------------
    t3, start = np.linspace(0.0, 15.0, 61), np.array([0.0, 0.0, -1.0])
    err3 = []
    for c in ((1.0, 0.0), (1.0, np.exp(1j * phi)), (1.0, 1.0)):
        g = ProtonResetGenerator.two_level(1.0, lam_rel, gamma_rel, c)
        s, r = ProtonSolver(g), g.bloch(density(g.reset_state))
        num = np.array([g.bloch(s.evolve(density(g.left), t)) for t in t3])
        err3 += [np.abs(num - bloch_at_tls(1.0, g.dephasing, lam_rel, start, r, t3)).max(),
                 np.abs(g.bloch(s.stationary())
                        - stationary_bloch_tls(1.0, g.dephasing, lam_rel, r)).max()]
    lines.append("[P3] Two-level limit, Bloch vector against exact")
    verdict("P3", max(err3) < 1e-10, f"max. error {max(err3):.1e} < 1e−10")

    # ---- P4 superposition against mixture -----------------------------------------
    phis = np.linspace(-np.pi, np.pi, 49)
    Gamma = gamma_rel * (1 - np.cos(2 * cases["S"].theta))
    z_ex = np.array([stationary_bloch_tls(1.0, Gamma, lam_rel, superposition_bloch(f))[2] for f in phis])
    z_tls = np.array([g.bloch(ProtonSolver(g).stationary())[2] for g in (
        ProtonResetGenerator.two_level(1.0, lam_rel, gamma_rel, (1.0, np.exp(1j * f))) for f in phis)])
    P = cases["S"].operators[0]
    z_well = np.array([2 * qa.expectation(solvers["S"].stationary(
        density(superposition(left, right, f))), P).real - 1 for f in phis])
    rho_s, rho_m = solvers["S"].stationary(), solvers["S"].stationary(mix)
    z_mix = 2 * qa.expectation(rho_m, P).real - 1
    err4 = np.abs(z_tls - z_ex).max()
    lines += ["[P4] Reset into superposition against mixture, both start with P_R = ½",
              f"    P_R − P_L stationary: max over φ {z_well.max():.4f} (potential), "
              f"{z_ex.max():.4f} (two-level); mixture {z_mix:+.1e}",
              f"    trace distance superposition (φ={phi:.3f}) against mixture: {qa.trace_distance(rho_s, rho_m):.4f}"]
    verdict("P4", err4 < 1e-10 and abs(z_mix) < 1e-8 and z_well.max() > 0.01,
            f"two-level error {err4:.1e}, mixture symmetric")

    # ---- P5 coherent/incoherent transition ---------------------------------------------
    ratios = np.linspace(0.0, 4.0, 81)                 # Γ/Δ; θ = π/4, hence Γ = γ
    ev = np.array([liouville_spectrum_tls(1.0, r, lam_rel)[2:] for r in ratios])
    num5 = [ProtonSolver(ProtonResetGenerator.two_level(1.0, lam_rel, r)).spectrum() for r in ratios]
    freq5 = np.array([np.abs(e.imag).max() for e in num5])
    # at the exceptional point Γ = 2Δ, L is not diagonalizable, only ~√eps accurate there
    away = np.abs(ratios - 2) > 1e-9
    err5 = np.abs(freq5 - np.abs(ev[:, 0].imag))[away].max()
    g5 = ProtonResetGenerator.two_level(1.0, lam_rel, gamma_rel, (1.0, np.exp(1j * phi)))
    s5, tau = ProtonSolver(g5), np.linspace(0.0, 15.0, 121)
    Z = 2 * g5.operators[0] - np.eye(2)
    corr = s5.correlation(Z, tau)
    r5 = stationary_bloch_tls(1.0, g5.dephasing, lam_rel, superposition_bloch(phi))
    # Re(ρ∞Z) has trace z∞ and Bloch vector (0, 0, 1): C(τ) = z component of the relaxation
    corr_ex = np.exp(-lam_rel * tau) * free_bloch_tls(
        1.0, g5.dephasing, np.array([0, 0, 1.0]) - r5[2] * r5, tau)[:, 2]
    err5c = np.abs(corr - corr_ex).max()
    lines += ["[P5] Coherent tunneling for Γ < 2Δ",
              f"    oscillation frequency from spectrum: max. error {err5:.1e}; "
              f"correlation <z(0)z(τ)>: max. error {err5c:.1e}"]
    verdict("P5", err5 < 1e-7 and err5c < 1e-10, "1e−7 and 1e−10")

    # ---- P6 ensemble, P7 Birkhoff --------------------------------------------------------
    t_grid = np.linspace(0.0, 30.0, 121)
    checks = np.searchsorted(t_grid, [1.0, 3.0, 10.0, 30.0])
    T_check = np.logspace(1, np.log10(T_birk), 30)
    curves, exact, rms, z6, z7, text6, text7 = {}, {}, {}, [], [], [], []
    for name, g in cases.items():
        s = solvers[name]
        exact[name] = np.array([expect(g, s.evolve(density(left), t / delta)) for t in t_grid])
        sim = ProtonSimulator(g, seed=seed, n_workers=n_workers)
        m, se = erg.ensemble_mean(sim.ensemble_paths(left, t_grid / delta, n_ens))
        curves[name] = (m, se)
        z = (m - exact[name])[checks] / se[checks]
        z6.append(z)
        text6.append(f"    reset {name}: max|z| = {np.abs(z).max():.2f} over (P_R, coherence, energy) "
                     f"at tΔ = 1, 3, 10, 30")
        ref = expect(g, s.stationary())
        sim_b = ProtonSimulator(g, seed=seed + 1, n_workers=n_workers)   # independent of P6
        A = (sim_b.ensemble_time_integrals(g.reset_state, T_check / delta, n_birk)
             / (T_check / delta)[:, None])
        mb, sb = erg.ensemble_mean(A[:, -1])
        ze, zm = (mb - ref) / sb, (mb - m[-1]) / np.hypot(sb, se[-1])
        z7 += [ze, zm]
        rms[name] = np.sqrt(np.mean((A[..., 0] - ref[0]) ** 2, axis=0))
        slope = np.polyfit(np.log(T_check[T_check > 50]), np.log(rms[name][T_check > 50]), 1)[0]
        text7 += [f"    reset {name}: time average {fmt(mb)}, solver {fmt(ref)}",
                  f"      z against solver {fmt(ze)}, against ensemble {fmt(zm)}, "
                  f"slope RMS(P_R) {slope:.2f} (CLT: −0.5)"]
    # 24 and 12 correlated comparisons: threshold 4 instead of 3 against multiple-testing false alarms
    lines += [f"[P6] Ensemble mean, {n_ens} trajectories, start L", *text6]
    verdict("P6", np.abs(z6).max() < 4, "|z| < 4 for 24 comparisons")
    lines += [f"[P7] Birkhoff, {n_birk} trajectories, TΔ={T_birk:g}", *text7]
    verdict("P7", np.abs(z7).max() < 4, "|z| < 4 for 12 comparisons")

    # ---- P8 truncation --------------------------------------------------------------------
    big = ProtonDoubleWell(barrier, a, n_levels=n_levels + 4)
    g8 = ProtonResetGenerator.from_well(big, lam, gamma, superposition(*big.localized_states(), phi))
    ref8 = expect(g8, ProtonSolver(g8).stationary())
    val8 = expect(cases["S"], rho_s)
    err8 = np.abs(val8 - ref8) / np.array([1.0, 1.0, ref8[2]])
    outside = 1 - np.trace(rho_s[:2, :2]).real
    bloch = stationary_bloch_tls(1.0, Gamma, lam_rel, superposition_bloch(phi))
    lines += [f"[P8] Truncation N={n_levels} against {n_levels + 4}, reset S",
              f"    deviation (P_R, coherence, rel. energy) = {fmt(err8)}",
              f"    population above the doublet {outside:.4f} (heating by collisions), "
              f"P_R {val8[0]:.4f} against two-level {(1 + bloch[2]) / 2:.4f}"]
    verdict("P8", err8.max() < 1e-2, "deviation < 1e−2")

    bad = [key for key, ok in sorted(passed.items()) if not ok]
    lines.append("All criteria P1–P8 passed" if not bad else "ANOMALOUS: " + ", ".join(bad))
    lines.append(f"Analysis runtime: {time.perf_counter() - tic:.1f} s")

    # ---- figure 1 ---------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    fig.suptitle(f"Proton in a double well (ħΔ={well.splitting:.2f} meV, λ/Δ={lam_rel:g}, "
                 f"γ/Δ={gamma_rel:g})", fontsize=12, color=INK)
    ax = axes[0, 0]
    ax.plot(well.x, well.potential(well.x), color=INK2, lw=1.5, label="V(x)")
    for v, col, lab in ((left, C1, "|L>"), (right, C2, "|R>")):
        d = pa.position_density(density(v), well.psi)
        ax.plot(well.x, well.energies[0] + 0.4 * barrier * d / d.max(), color=col, lw=2, label=lab)
    for e in well.energies[:below]:
        ax.axhline(e, color=INK2, lw=0.6, ls=":")
    ax.set_xlim(-1.8 * a, 1.8 * a)
    ax.set_ylim(0, 1.8 * barrier)
    ax.set_xlabel("x [Å]")
    ax.set_ylabel("energy [meV]")
    style(ax, "Potential, levels, localized states (scaled)")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[0, 1]
    for name, col in (("L", C1), ("S", C2)):
        m, se = curves[name]
        ax.fill_between(t_grid, m[:, 0] - 2 * se[:, 0], m[:, 0] + 2 * se[:, 0], color=col, alpha=0.25, lw=0)
        ax.plot(t_grid, m[:, 0], color=col, lw=2, label=f"reset {name}")
        ax.plot(t_grid, exact[name][:, 0], **REF, label="solver" if name == "S" else None)
    ax.set_xlim(0, 20)
    ax.set_xlabel("tΔ")
    ax.set_ylabel("P(proton right)")
    style(ax, f"(P6) Start left, {n_ens} trajectories")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[0, 2]
    ax.axhline(z_mix, color=C3, lw=2, label="mixture")
    ax.plot(phis / np.pi, z_well, color=C1, lw=2, label="superposition, potential")
    ax.plot(phis / np.pi, z_ex, **REF, label="two-level, exact")
    ax.set_xlabel("φ/π")
    ax.set_ylabel("P_R − P_L stationary")
    style(ax, "(P4) The phase of the superposition shifts the proton")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1, 0]
    ax.plot(ratios, freq5, color=C1, lw=2, label="frequency |Im|, solver")
    ax.plot(ratios, np.abs(ev[:, 0].imag), **REF, label="exact")
    ax.axvline(2, color=INK2, lw=0.8)
    ax.text(2.05, 0.9, "Γ = 2Δ", fontsize=8, color=INK2)
    ax.set_xlabel("Γ/Δ")
    ax.set_ylabel("frequency/Δ")
    style(ax, "(P5) Coherent tunneling ends at Γ = 2Δ")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1, 1]
    for name, col in (("L", C1), ("S", C2)):
        ax.loglog(T_check, rms[name], color=col, lw=2, label=f"reset {name}")
    ax.loglog(T_check, 1.6 * rms["L"][-1] * np.sqrt(T_check[-1] / T_check), **REF, label="∝ T^(−1/2)")
    ax.set_xlabel("TΔ")
    ax.set_ylabel("RMS |time average P_R − exact|")
    style(ax, f"(P7) Birkhoff, {n_birk} trajectories")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1, 2]
    p = np.linspace(-25, 25, 501)
    for rho, col, lab in ((rho_s, C2, "reset S"), (rho_m, C3, "reset mixture")):
        ax.plot(p, pa.momentum_density(rho, well.psi, well.x, p), color=col, lw=2, label=lab)
    ax.set_xlabel("p/ħ [1/Å]")
    ax.set_ylabel("momentum density")
    style(ax, "Stationary momentum distribution, fringes = coherence")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig("results/proton.png", dpi=170)
    plt.close(fig)

    # ---- figure 2: Wigner -------------------------------------------------------------------
    p = np.linspace(-25, 25, 251)
    panels = [("superposition φ0", density(sup)), ("stationary, reset S", rho_s),
              ("stationary, reset mixture", rho_m)]
    maps = [pa.position_wigner(r, well.psi, well.x, p) for _, r in panels]
    vmax = max(np.abs(W).max() for W in maps)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    fig.suptitle("Wigner function of the proton", fontsize=12, color=INK)
    for ax, (title, _), W in zip(axes, panels, maps):
        im = ax.pcolormesh(well.x, p, W, cmap=DIV, vmin=-vmax, vmax=vmax, shading="gouraud")
        ax.set_xlim(-2 * a, 2 * a)
        ax.set_xlabel("x [Å]")
        ax.set_ylabel("p/ħ [1/Å]")
        style(ax, f"{title}, negativity {pa.wigner_negativity(W, well.x, p):.3f}")
        ax.grid(False)
    fig.colorbar(im, ax=axes, shrink=0.8, label="W (orange: negative)")
    fig.savefig("results/proton_wigner.png", dpi=170)
    plt.close(fig)

    summary = "\n".join(lines)
    with open("results/proton_summary.txt", "w") as fh:
        fh.write(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
