# experiments/plot_weak_star.py
"""Weak* convergence μ_t = μ0·T(t) → μ∞ on R̂ ≅ S¹.

Four panels:
  (a) cylinder: atoms of μ_t on the circle, time as height, μ∞ on top.
  (b) distribution function F_t(θ) on the circular arc against F∞.
      W1 in the coordinate z = arctan α is the L¹ area between the curves.
  (c) pairings ⟨μ_t, f⟩ for f ∈ C_0(R) and f ∈ C(R̂) against ⟨μ∞, f⟩.
  (d) pure transport ν_t = δ_{φ_t(α0)} without reset: for sign=+1,
      ⟨ν_t, f⟩ → 0 for all f ∈ C_0(R) (vague limit 0, mass 1 is lost),
      whereas on R̂ we have ν_t → δ∞. This does not happen for μ_t, because the
      atom mass e^{−λt} vanishes.
"""
import numpy as np
import matplotlib.pyplot as plt
from dcflow.model.generators import DriftResetGenerator, stationary_measure
from dcflow.model.measures import DiracMeasure
from dcflow.solvers.semigroup import SemiGroupEvolution

# Test functions: C_0(R) vanishes at ∞, C(R̂) does not.
# Both forms can be evaluated at α = ∞ (np.inf) without overflow.
def bump(a):
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.asarray(a, dtype=float) ** 2)   # f(∞) = 0


def ramp(a):
    return 1.0 - 1.0 / (1.0 + np.asarray(a, dtype=float))     # f(∞) = 1


TESTS = {
    "1/(1+α²)  ∈ C_0(R)": bump,
    "α/(1+α)  ∈ C(R̂)":    ramp,
}


def to_circle(alpha):
    """R̂ ≅ S¹: α ↦ θ = 2·arctan(α), ∞ ↦ π."""
    return 2.0 * np.arctan(alpha)


mu_inf = stationary_measure   # μ∞ via Gauss-Laguerre, both signs


def exact_cdf_inf(g, grid):
    """F∞(θ) exactly: α∞ = α0·e^{s·k·U}, U ~ Exp(λ), a = tan(θ/2)."""
    r = g.reset_rate / g.k
    with np.errstate(over="ignore", divide="ignore"):
        q = np.tan(np.clip(grid, 0, np.pi) / 2) / g.reset_point
        q = np.where(grid >= np.pi, np.inf, q)
        if g.sign == +1:
            return np.where(q < 1, 0.0, 1.0 - q ** (-r))
        return np.where(q >= 1, 1.0, q ** r)


def cdf_on_circle(mu, grid):
    """F(θ) = μ({θ' ≤ θ}) for normalized μ."""
    mu = mu.normalized()
    th = to_circle(mu.x)
    order = np.argsort(th)
    cum = np.cumsum(mu.w[order])
    idx = np.searchsorted(th[order], grid, side="right")
    return np.concatenate([[0.0], cum])[idx]


def main(k=1.0, lam=0.5, alpha0=1.0, sign=+1, t_max=12.0, n_snap=7):
    g = DriftResetGenerator(k=k, lam=lam, alpha0=alpha0, sign=sign)
    sg = SemiGroupEvolution(g, n_nodes=64)
    mu0 = DiracMeasure(np.array([alpha0]), np.array([1.0]))
    m_inf = mu_inf(g)

    t_snap = np.linspace(0.0, t_max, n_snap)
    with np.errstate(over="ignore"):
        snaps = [sg.evolve(mu0, t) for t in t_snap]
    colors = plt.cm.viridis(np.linspace(0, 0.9, n_snap))

    fig = plt.figure(figsize=(13, 10))
    fig.suptitle(f"Weak* convergence on R̂ ≅ S¹  (sign={sign:+d}, λ={lam}, k={k})",
                 fontsize=12)

    # (a) cylinder: μ_t atoms per time slice, μ∞ on top
    ax = fig.add_subplot(2, 2, 1, projection="3d")
    phi = np.linspace(0, 2 * np.pi, 200)
    z_inf = t_max * 1.15
    w_max = max(m.w.max() for m in snaps[1:] + [m_inf])
    for z, mu in list(zip(t_snap, snaps)) + [(z_inf, m_inf)]:
        ax.plot(np.cos(phi), np.sin(phi), z, color="0.85", lw=0.6)
        th = to_circle(mu.x)
        s = 4 + 80 * np.clip(mu.w / w_max, 0, 1)
        sc = ax.scatter(np.cos(th), np.sin(th), np.full_like(th, z),
                        c=mu.w, s=s, cmap="magma_r", vmin=0, vmax=w_max)
    ts = np.linspace(0, t_max, 300)
    th_atom = to_circle(g.flow(alpha0, ts))
    ax.plot(np.cos(th_atom), np.sin(th_atom), ts, color="C1", lw=1,
            label="transport of the initial atom")
    ax.text(1.1, 0, z_inf, "μ∞", fontsize=10)
    ax.set_xlabel("cos θ")
    ax.set_ylabel("sin θ")
    ax.set_zlabel("t")
    ax.set_title("(a) Atoms of μ_t on the circle")
    ax.view_init(elev=22, azim=-60)
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    fig.colorbar(sc, ax=ax, shrink=0.5, pad=0.1, label="atom weight")

    # (b) distribution functions on the arc θ ∈ [0, π], against the exact F∞.
    # Fine quadrature so that the comb error does not show up as a plateau in W1.
    # W1 in z = θ/2 is ∫|F_t − F∞| dz (as in Observables.wasserstein1).
    ax = fig.add_subplot(2, 2, 2)
    sg_fine = SemiGroupEvolution(g, n_nodes=4000)
    grid = np.linspace(0, np.pi, 20001)
    F_inf = exact_cdf_inf(g, grid)
    for t, c in zip(t_snap, colors):
        with np.errstate(over="ignore"):
            F_t = cdf_on_circle(sg_fine.evolve(mu0, t), grid)
        W1 = np.trapezoid(np.abs(F_t - F_inf), grid / 2)
        ax.plot(grid, F_t, color=c, lw=1.2,
                label=f"t={t:4.1f}, W1={W1:.2e}, e^(−λt)={np.exp(-lam * t):.1e}")
    ax.plot(grid, F_inf, "k--", lw=1.5, label="μ∞ (exact)")
    ax.axvline(np.pi, color="0.6", lw=0.8)
    ax.set_xlabel("θ = 2·arctan α   (π ≙ ∞)")
    ax.set_ylabel("F_t(θ)")
    ax.set_title("(b) Distribution function on R̂")
    ax.legend(fontsize=7, frameon=False, loc="upper left")

    # (c) pairings ⟨μ_t, f⟩ → ⟨μ∞, f⟩
    ax = fig.add_subplot(2, 2, 3)
    tt = np.linspace(0.05, t_max, 120)
    with np.errstate(over="ignore"):
        mus = [sg.evolve(mu0, t) for t in tt]
    for i, (name, f) in enumerate(TESTS.items()):
        ax.plot(tt, [m.integrate(f) for m in mus], color=f"C{i}", label=f"⟨μ_t, f⟩, f={name}")
        ax.axhline(m_inf.integrate(f), color=f"C{i}", ls="--", lw=0.8)
    ax.plot(tt, [m.mass for m in mus], color="0.3", lw=1, label="mass ⟨μ_t, 1⟩")
    ax.set_xlabel("t")
    ax.set_title("(c) Pairings with test functions, dashed: μ∞")
    ax.legend(fontsize=8, frameon=False)

    # (d) pure transport without reset: vague against weak limit
    ax = fig.add_subplot(2, 2, 4)
    with np.errstate(over="ignore"):
        x_t = g.flow(alpha0, tt)
    for i, (name, f) in enumerate(TESTS.items()):
        ax.plot(tt, f(x_t), color=f"C{i}", label=f"⟨ν_t, f⟩, f={name}")
        ax.plot(tt, np.exp(-lam * tt) * f(x_t), color=f"C{i}", ls=":",
                label=f"⟨e^{{−λt}}ν_t, f⟩ (atom part of μ_t)")
    ax.axhline(1.0, color="0.3", lw=1, label="mass ⟨ν_t, 1⟩ = 1")
    ax.set_xlabel("t")
    lim = "δ∞ on R̂, vaguely 0 on R" if sign == +1 else "δ_0"
    ax.set_title(f"(d) ν_t = δ_φt(α0) without reset → {lim}")
    ax.legend(fontsize=7, frameon=False)

    fig.tight_layout()
    tag = "plus" if sign == +1 else "minus"
    fig.savefig(f"results/weak_star_circle_{tag}.png", dpi=200)


if __name__ == "__main__":
    main(sign=+1)
    main(sign=-1)
