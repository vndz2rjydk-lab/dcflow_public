# experiments/weak_convergence.py
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad

from dcflow.model.generators import DriftResetGenerator
from dcflow.model.measures import DiracMeasure
from dcflow.solvers.semigroup import SemiGroupEvolution

# Test functions on R̂: continuous, bounded, with a limit at ∞.
TESTS = {
    "arctan(α)": (np.arctan, np.pi / 2),        # f(∞) = π/2
    "1/(1+α)":   (lambda a: 1 / (1 + a), 1.0),  # f(∞) = 0
}


def exact_mu_t(f, g, t):
    """μ_t(f) exactly, without atom quadrature."""
    lam, k, a0, s = g.reset_rate, g.k, g.reset_point, g.sign
    integrand = lambda r: lam * np.exp(-lam * r) * f(a0 * np.exp(s * k * r))
    I, _ = quad(integrand, 0.0, t)
    return np.exp(-lam * t) * f(a0 * np.exp(s * k * t)) + I


def exact_mu_inf(f, g):
    """μ∞(f) exactly."""
    lam, k, a0, s = g.reset_rate, g.k, g.reset_point, g.sign
    I, _ = quad(lambda r: lam * np.exp(-lam * r) * f(a0 * np.exp(s * k * r)),
                0.0, np.inf)
    return I


def main(k=1.0, lam=0.5, alpha0=1.0, sign=+1, t_max=12.0):
    g = DriftResetGenerator(k=k, lam=lam, alpha0=alpha0, sign=sign)
    sg = SemiGroupEvolution(g, n_nodes=256)
    mu0 = DiracMeasure(np.array([alpha0]), np.array([1.0]))

    ts = np.linspace(0.1, t_max, 60)
    fig, axes = plt.subplots(1, len(TESTS), figsize=(11, 4.5))

    for ax, (name, (f, norm)) in zip(axes, TESTS.items()):
        lim = exact_mu_inf(f, g)
        err_exact = np.array([abs(exact_mu_t(f, g, t) - lim) for t in ts])
        err_dirac = np.array([abs(sg.evolve(mu0, t).integrate(f) - lim) for t in ts])

        ax.semilogy(ts, err_exact, label="exact |μ_t(f) − μ∞(f)|")
        ax.semilogy(ts, err_dirac, "o", ms=3, label="Dirac simulation")
        ax.semilogy(ts, 2 * norm * np.exp(-lam * ts), "--",
                    label="bound 2‖f‖ e^{−λt}")
        ax.set_title(f"f = {name}")
        ax.set_xlabel("t")
        ax.legend(fontsize=8, frameon=False)

    axes[0].set_ylabel("deviation")
    fig.suptitle(f"Weak convergence, sign={sign}, λ={lam}, k={k}")
    fig.tight_layout()
    fig.savefig("results/weak_convergence.png", dpi=150)


if __name__ == "__main__":
    main(sign=+1)
    main(sign=-1)
