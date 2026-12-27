# experiments/hamilton_illustration.py
"""Illustration of H and H_ν in the Yosida planar model (2D spiral with diffusion and reset).

    H f = −(Ax)·∇f − D Δf + λ (f − ∫f dN(x0, v0 I)),   A = −k I + ω J,
    H_ν = ν H (ν + H)^{−1},   exp(−tH_ν) = E[exp(−τH)],  E τ = t,  Var τ = 2t/ν.

  (a) One path of exp(−tH): spiral (drift), jitter (diffusion), jumps (reset).
  (b) Ensemble at time t under H and under H_ν: the random clock smears the angle.
  (c) Mean E[z_t], z = x1 + i x2, exact with rate E or νE/(ν+E), E = λ + k − iω;
      circles: simulation at t = t_snap.
  (d) The map E ↦ νE/(ν+E) for ν ∈ (0, ∞): circular arc from 0 to E.

Run (from the project root):
    python experiments/hamilton_illustration.py
Output: results/hamilton_illustration.png
"""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from dcflow.model.planar_diffusion import PlanarDiffusionResetGenerator
from dcflow.solvers.trajectories import PlanarDiffusionSimulator

# Colors (reference palette of the dataviz skill): categorical blue/orange, ν as a blue ramp
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
C_H, C_NU = "#257de0", "#f47230"
NU_RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]


def random_clock(nu, t, seed, i):
    """τ(t) for path i: Poisson(νt) many Exp(ν) steps. Stream spawn_key=(i, 5)."""
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(i, 5)))
    return rng.exponential(1 / nu, rng.poisson(nu * t)).sum()


def _endpoint(i, sim, x0, t, nu, seed):
    tau = t if nu is None else random_clock(nu, t, seed, i)
    return np.asarray(x0, float) if tau == 0 else sim.path(i, x0, [tau])[-1]


def ensemble(sim, x0, t, n, nu=None, seed=0, n_workers=None):
    """X_t (nu=None) or X_τ(t) for n paths, in parallel, independent of the number of processes."""
    f = partial(_endpoint, sim=sim, x0=x0, t=t, nu=nu, seed=seed)
    with ProcessPoolExecutor(n_workers) as ex:
        return np.array(list(ex.map(f, range(n), chunksize=256)))


def style(ax, title):
    ax.set_title(title, loc="left", color=TEXT, fontsize=11)
    ax.tick_params(colors=TEXT2, labelsize=8)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def main(k=1.0, omega=3.0, lam=0.5, D=0.05, v0=0.01, x0=(1.0, 0.0), nus=(1.0, 4.0, 16.0, 64.0),
         nu_cloud=4.0, t_snap=1.0, t_path=9.0, n_ens=6000, seed=0, path_index=3):
    g = PlanarDiffusionResetGenerator(k, omega, lam, D, x0, sign=-1, reset_var=v0)
    sim = PlanarDiffusionSimulator(g, seed=seed)
    z0 = complex(*x0)
    E = lam + k - 1j * omega
    m_inf = lam * z0 / E                       # stationary mean for sign = −1
    rate = lambda nu: E if nu is None else nu * E / (nu + E)
    mean = lambda t, nu=None: m_inf + (z0 - m_inf) * np.exp(-np.multiply.outer(t, rate(nu)))

    fig, axs = plt.subplots(2, 2, figsize=(11, 10), facecolor="white")
    (a, b), (c, d) = axs

    # (a) one path ------------------------------------------------------------------
    ts = np.linspace(0, t_path, 4000)[1:]
    X = sim.path(path_index, x0, ts)
    r = sim.resets(path_index, t_path)
    seg = np.searchsorted(r, ts, side="right")
    det = z0 * np.exp((-k + 1j * omega) * np.linspace(0, 6, 600))
    a.plot(det.real, det.imag, color=TEXT2, lw=1, ls="--", label="drift only  $-(Ax)\\cdot\\nabla$")
    pieces = np.unique(seg)                    # pieces between resets (empty ones skipped)
    for n, j in enumerate(pieces):
        P = X[seg == j]
        a.plot(P[:, 0], P[:, 1], color=C_H, lw=1.2, alpha=0.55 + 0.45 * (j == pieces[-1]),
               label="drift + diffusion  $-D\\Delta$" if n == 0 else None)
        if j < pieces[-1]:
            Q = X[seg == pieces[n + 1]][0]
            a.annotate("", Q, P[-1], arrowprops=dict(arrowstyle="->", color=C_NU, lw=1.2,
                                                     shrinkA=0, shrinkB=2))
    a.plot([], [], color=C_NU, lw=1.2, label=f"reset  $\\lambda(I-\\rho_0)$, {len(r)}×")
    a.add_patch(plt.Circle(x0, 2 * np.sqrt(v0), fc="none", ec=C_NU, lw=1.5))
    a.annotate("reset packet\n$\\mathcal{N}(x_0, v_0 I)$", x0, (1.05, 0.45), color=TEXT, fontsize=8,
               arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.6))
    a.legend(loc="lower left", fontsize=8, frameon=False)
    style(a, f"(a) One path of $e^{{-tH}}$, $t\\leq{t_path:g}$")

    # (b) ensemble under H and H_ν -------------------------------------------------
    XH = ensemble(sim, x0, t_snap, n_ens, seed=seed)
    XN = ensemble(sim, x0, t_snap, n_ens, nu=nu_cloud, seed=seed)
    b.plot(det.real, det.imag, color=TEXT2, lw=1, ls="--")
    b.scatter(XN[:, 0], XN[:, 1], s=4, color=C_NU, alpha=0.35, lw=0,
              label=f"$e^{{-tH_\\nu}}$, $\\nu={nu_cloud:g}$: clock $\\tau$ with $t\\pm\\sqrt{{2t/\\nu}}$")
    b.scatter(XH[:, 0], XH[:, 1], s=4, color=C_H, alpha=0.35, lw=0, label="$e^{-tH}$")
    b.legend(loc="lower left", fontsize=8, frameon=False, markerscale=4)
    style(b, f"(b) Start at $x_0$, ensemble at $t={t_snap:g}$ (simulation, $n={n_ens}$)")

    # (c) mean ---------------------------------------------------------------------
    tt = np.linspace(0, 12, 2000)
    for nu, col in zip(nus, NU_RAMP):
        m = mean(tt, nu)
        c.plot(m.real, m.imag, color=col, lw=2, label=f"$H_\\nu$, $\\nu={nu:g}$")
        p = mean(t_snap, nu)
        c.plot(p.real, p.imag, "o", ms=8, color=col, mec="white", mew=2)
    m = mean(tt)
    c.plot(m.real, m.imag, color=TEXT, lw=2, label="$H$  ($\\nu\\to\\infty$)")
    p = mean(t_snap)
    c.plot(p.real, p.imag, "o", ms=8, color=TEXT, mec="white", mew=2)
    for Xs, ref, col in ((XH, mean(t_snap), TEXT), (XN, mean(t_snap, nu_cloud), NU_RAMP[1])):
        zs = Xs[:, 0] + 1j * Xs[:, 1]
        c.plot(zs.mean().real, zs.mean().imag, "o", ms=14, mfc="none", mec=col, mew=1.5)
        se = zs.std() / np.sqrt(zs.size)
        print(f"t={t_snap}: |simulation − exact| / SE = {abs(zs.mean() - ref) / se:.2f}")
    c.plot(m_inf.real, m_inf.imag, "x", ms=9, color=TEXT, mew=2)
    c.annotate("$m_\\infty$", (m_inf.real, m_inf.imag), (8, 6), textcoords="offset points",
               color=TEXT, fontsize=9)
    c.legend(loc="lower left", fontsize=8, frameon=False)
    style(c, f"(c) $E[z_t]$; dots: $t={t_snap:g}$, circles: simulation")

    # (d) spectrum -----------------------------------------------------------------
    s = np.logspace(-2, 3, 800)
    arc = s * E / (s + E)
    d.plot(arc.real, arc.imag, color=GRID, lw=6, solid_capstyle="round", zorder=1)
    d.plot(arc.real, arc.imag, color=TEXT2, lw=1, ls="--", zorder=2,
           label="$\\nu E/(\\nu+E)$, $\\nu\\in(0,\\infty)$")
    for nu, col in zip(nus, NU_RAMP):
        q = rate(nu)
        d.plot(q.real, q.imag, "o", ms=9, color=col, mec="white", mew=2, zorder=3)
        d.annotate(f"$\\nu={nu:g}$", (q.real, q.imag), (8, -3), textcoords="offset points",
                   color=TEXT, fontsize=8)
    d.plot(E.real, E.imag, "o", ms=9, color=TEXT, mec="white", mew=2, zorder=3)
    d.annotate("$E=\\lambda+k-i\\omega$", (E.real, E.imag), (8, -3), textcoords="offset points",
               color=TEXT, fontsize=8)
    d.plot(0, 0, "o", ms=6, color=TEXT2)
    d.set_xlabel("Re: damping", color=TEXT2, fontsize=9)
    d.set_ylabel("Im: −frequency", color=TEXT2, fontsize=9)
    d.legend(loc="lower left", fontsize=8, frameon=False)
    style(d, "(d) Eigenvalue $E$ of $H$ and $\\nu E/(\\nu+E)$ of $H_\\nu$")

    for ax in (a, b, c):
        ax.set_aspect("equal")
        ax.set_xlabel("$x_1$", color=TEXT2, fontsize=9)
        ax.set_ylabel("$x_2$", color=TEXT2, fontsize=9)
    for ax in (a, b):
        ax.set_xlim(-0.75, 1.35)
        ax.set_ylim(-0.75, 1.05)
    fig.suptitle(f"Yosida planar: $H$ and $H_\\nu$  ($k={k:g}$, $\\omega={omega:g}$, "
                 f"$\\lambda={lam:g}$, $D={D:g}$, $v_0={v0:g}$)", color=TEXT, fontsize=13, x=0.02,
                 ha="left")
    fig.tight_layout()
    out = Path("results/hamilton_illustration.png")
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"written: {out}")


if __name__ == "__main__":
    main()
