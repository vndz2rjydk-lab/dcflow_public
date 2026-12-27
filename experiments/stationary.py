# experiments/stationary.py
"""The stationary measure μ∞ of the drift-reset PDMP (sign = −1).

  μ∞ = ∫_0^∞ λ e^{−λu} δ_{α0 e^{−ku}} du,   ρ∞(α) = (λ/k) α0^{−λ/k} α^{λ/k − 1}

Panels:
  (a) density ρ∞ (log-log, power law α^{λ/k−1}) against histograms of the
      ensemble measure and of the occupation measure of one trajectory.
  (b) distribution function F∞ against the same empirical measures and the
      Gauss-Laguerre Dirac comb.
  (c) the Dirac comb itself: atoms α0 e^{−k u_j}, weights w_j.
  (d) shape of ρ∞ as a function of λ/k.

Output: results/stationary.png
"""
import numpy as np
import matplotlib.pyplot as plt

from dcflow.model.generators import (
    DriftResetGenerator, stationary_measure, stationary_density, stationary_cdf,
    stationary_mean,
)
from dcflow.solvers.trajectories import PDMPSimulator
from dcflow.analysis import ergodicity as erg

C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2 = "#191919", "#666666"
REF = dict(color=INK, ls="--", lw=1.2)
RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]   # ordinal blue 250–700


def style(ax, title):
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)


def log_hist(x, bins):
    """Density on logarithmic bins (mass per bin / bin width)."""
    c, _ = np.histogram(x, bins=bins)
    return c / (x.size * np.diff(bins))


def ecdf(ax, x, w=None, **kw):
    order = np.argsort(x)
    xs = x[order]
    F = np.cumsum(np.full(x.size, 1.0 / x.size) if w is None else w[order])
    ax.step(np.concatenate([[0.0], xs]), np.concatenate([[0.0], F]), where="post", **kw)


def main(k=1.0, lam=0.5, alpha0=1.0, seed=0, n_workers=None,
         n_ens=20_000, t_ens=20.0, T_path=4_000.0, dt=0.02, burn=40.0, n_comb=12):
    g = DriftResetGenerator(k=k, lam=lam, alpha0=alpha0, sign=-1)
    sim = PDMPSimulator(g, seed=seed, n_workers=n_workers)
    cdf = lambda a: stationary_cdf(g, a)

    ens = sim.ensemble_paths(alpha0, np.array([t_ens]), n_ens)[:, -1]
    t = np.arange(0.0, T_path, dt)
    occ = sim.path(0, alpha0, t)[t >= burn]
    comb = stationary_measure(g, n=n_comb)
    w1 = {name: erg.w1_to_cdf(mu, cdf, 0.0, alpha0) for name, mu in
          [("ens", erg.ensemble_measure(ens)), ("occ", erg.occupation_measure(occ)),
           ("comb", comb)]}

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    fig.suptitle(f"Stationary measure μ∞  (k={k}, λ={lam}, α0={alpha0},  λ/k={lam / k:g})",
                 fontsize=12, color=INK)

    # (a) density, log-log
    ax = axes[0, 0]
    bins = np.logspace(-4, np.log10(alpha0), 41)
    mid = np.sqrt(bins[1:] * bins[:-1])
    a = np.logspace(-4, np.log10(alpha0), 400)
    ax.loglog(a, stationary_density(g, a), **REF, label="exact ρ∞ ∝ α^(λ/k − 1)")
    ax.loglog(mid, log_hist(ens, bins), "o", color=C1, ms=5,
              label=f"ensemble, N={n_ens}, t={t_ens:g}")
    ax.loglog(mid, log_hist(occ, bins), "s", color=C2, ms=4, mfc="none", mew=1.2,
              label=f"occupation measure, 1 trajectory, T={T_path:g}")
    ax.set_xlabel("α")
    ax.set_ylabel("ρ∞(α)")
    style(ax, "(a) Density")
    ax.legend(fontsize=8, frameon=False)

    # (b) distribution function
    ax = axes[0, 1]
    a_lin = np.linspace(0.0, alpha0, 400)
    ecdf(ax, ens, color=C1, lw=2, label=f"ensemble (W1 = {w1['ens']:.1e})")
    ecdf(ax, occ, color=C2, lw=2, ls=":", label=f"occupation measure (W1 = {w1['occ']:.1e})")
    ecdf(ax, comb.x, comb.w, color=C3, lw=1.5,
         label=f"Gauss-Laguerre comb, n={n_comb} (W1 = {w1['comb']:.1e})")
    ax.plot(a_lin, cdf(a_lin), **REF, label="exact F∞(a) = (a/α0)^(λ/k)")
    ax.set_xlim(0, alpha0)
    ax.set_xlabel("a")
    ax.set_ylabel("μ∞([0, a])")
    style(ax, "(b) Distribution function")
    ax.legend(fontsize=8, frameon=False, loc="lower right")

    # (c) Dirac comb
    ax = axes[1, 0]
    ax.vlines(comb.x, 0, comb.w, color=C3, lw=2)
    ax.plot(comb.x, comb.w, "o", color=C3, ms=6)
    ax.set_xscale("log")
    ax.set_ylim(0, None)
    ax.axvline(stationary_mean(g), color=INK2, lw=1, ls=":")
    ax.text(stationary_mean(g), ax.get_ylim()[1] * 0.97, "  E∞[α] = α0λ/(λ+k)",
            fontsize=8, color=INK2, va="top")
    ax.set_xlabel("atom α_j = α0 e^(−k u_j)  (u_j = Laguerre nodes / λ)")
    ax.set_ylabel("weight w_j")
    style(ax, f"(c) Dirac comb μ∞ ≈ Σ w_j δ_(α_j), n={n_comb}")

    # (d) shape as a function of λ/k
    ax = axes[1, 1]
    a = np.linspace(1e-3, alpha0, 500) * alpha0
    for r, col in zip((0.25, 0.5, 1.0, 2.0, 4.0), RAMP):
        gr = DriftResetGenerator(k=1.0, lam=r, alpha0=alpha0, sign=-1)
        ax.plot(a, stationary_density(gr, a), color=col, lw=2)
        ax.text(alpha0 * 1.01, r, f"λ/k = {r:g}", fontsize=8, color=INK, va="center")
    ax.set_xlim(0, alpha0 * 1.15)
    ax.set_ylim(0, 4.5)
    ax.set_xlabel("α")
    ax.set_ylabel("ρ∞(α)")
    style(ax, "(d) ρ∞ for different λ/k  (λ/k < 1 singular at 0)")

    fig.tight_layout()
    fig.savefig("results/stationary.png", dpi=170)
    print("W1 against μ∞:", {kk: f"{v:.2e}" for kk, v in w1.items()})


if __name__ == "__main__":
    main()
