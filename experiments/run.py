import numpy as np
import matplotlib.pyplot as plt

from dcflow.model.measures import DiracMeasure
from dcflow.model.generators import DriftResetGenerator, stationary_measure
from dcflow.solvers.semigroup import SemiGroupEvolution
from dcflow.analysis.observables import Observables
from dcflow.viz.plots import plot_decay


def main(k=1.0, lam=0.5, alpha0=1.0, sign=-1, n_nodes=1024):
    g = DriftResetGenerator(k=k, lam=lam, alpha0=alpha0, sign=sign)
    sg = SemiGroupEvolution(g, n_nodes=n_nodes, rng=np.random.default_rng(0))
    obs = Observables(sigma=0.3)

    mu0 = DiracMeasure(np.array([alpha0]), np.array([1.0]))

    # Reference: μ∞ directly via Gauss-Laguerre. Previously evolve(μ0, 60/λ) with
    # 64 Legendre nodes on [0, 120]: the coarse comb produced a plateau
    # in W1/MMD that has nothing to do with the relaxation.
    ref = stationary_measure(g, n=400)
    ts = np.linspace(0.5, 15.0, 30)
    with np.errstate(over="ignore"):
        mus = [sg.evolve(mu0, t) for t in ts]
    mmd = np.array([obs.mmd(m, ref) for m in mus])
    w1 = np.array([obs.wasserstein1(m, ref) for m in mus])

    # check: Monte Carlo against quadrature
    mc = sg.evolve(mu0, 5.0, method="mc")
    print("MC vs. quadrature, W1:", obs.wasserstein1(mc, sg.evolve(mu0, 5.0)))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    plot_decay(ts, mmd, bound=2 * np.exp(-lam * ts), label="MMD", ax=axes[0])
    # arctan is 1-Lipschitz, hence W1_z ≤ W1_α ≤ α0 e^{−λt} (for sign = −1)
    bound_w1 = alpha0 * np.exp(-lam * ts) if sign == -1 else None
    plot_decay(ts, w1, bound=bound_w1, label="W1", ax=axes[1])
    fig.savefig("results/relaxation.png", dpi=150)


if __name__ == "__main__":
    main()
