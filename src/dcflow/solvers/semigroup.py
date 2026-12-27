"""Euler view: evolution of whole measures μ0 ↦ μ_t as a Dirac comb (Duhamel formula)."""
import numpy as np
from dcflow.model.generators import Generator
from dcflow.model.measures import DiracMeasure


class SemiGroupEvolution:
    """Solution of ∂_t ρ = k ∂_α(αρ) − λρ + λ δ_{α0} on Dirac combs.

    Duhamel formula (source λ δ_{α0} with fixed rate λ, not λ M(t)):
        μ_t = e^{−λt} φ_t # μ0 + ∫_0^t λ e^{−λu} δ_{φ_u(α0)} du.
    The source part does not depend on μ0. It is integrated by quadrature once.
    Mass: M(t) = e^{−λt} M0 + 1 − e^{−λt}, hence dM/dt = λ(1 − M).
    For probability measures (M0 = 1) this agrees with the dual
    Markov semigroup μ ↦ μ·T(t).

    The map is affine and has the semiflow property
    S(t+s) = S(t)∘S(s). evolve(μ, t) computes μ_t directly from μ0.
    Iterating would increase the number of atoms with every step.

    Works for every generator (1D and 2D), since only `flow`,
    `reset_rate` and `reset_point` are used.

    Parameters
    ----------
    generator : Generator
        Model (e.g. DriftResetGenerator, LinearDriftResetGenerator2D).
    n_nodes : int, default 64
        Gauss-Legendre nodes on [0, t] for the source part (method "quadrature").
        The result has n_atoms(μ0) + n_nodes atoms.
    n_samples : int, default 100_000
        Number of particles N for the method "mc".
    rng : np.random.Generator, optional
        Random source for "mc". Default: a new, unseeded generator.
    """

    def __init__(self, generator: Generator, n_nodes: int = 64,
                 n_samples: int = 100_000, rng=None):
        self.g = generator
        self.n_nodes = n_nodes
        self.n_samples = n_samples
        self.rng = rng if rng is not None else np.random.default_rng()

    def evolve(self, mu: DiracMeasure, t: float, method: str = "quadrature") -> DiracMeasure:
        """μ_t = S(t) μ0, directly from the initial measure.

        Parameters
        ----------
        mu : DiracMeasure
            Initial measure μ0, any mass M0.
        t : float
            Time t ≥ 0. For t = 0, `mu` is returned unchanged.
        method : {"quadrature", "mc"}
            "quadrature": deterministic, transported atoms of μ0 with
            weight e^{−λt} plus a Gauss-Legendre comb for the source (source mass
            exactly 1 − e^{−λt}). "mc": unbiased Monte Carlo sample
            with `n_samples` particles.

        Returns
        -------
        DiracMeasure
            The measure μ_t.

        Raises
        ------
        ValueError
            For t < 0 or an unknown method.
        """
        if t < 0:
            raise ValueError("t must be nonnegative")
        if t == 0:
            return mu
        if method == "quadrature":
            return self._quadrature(mu, t)
        if method == "mc":
            return self._monte_carlo(mu, t)
        raise ValueError(f"unknown method: {method}")

    def _quadrature(self, mu, t):
        lam = self.g.reset_rate
        nodes, weights = np.polynomial.legendre.leggauss(self.n_nodes)
        u = 0.5 * t * (nodes + 1.0)                      # nodes on [0, t]
        c = 0.5 * t * weights * lam * np.exp(-lam * u)
        c *= (1.0 - np.exp(-lam * t)) / c.sum()          # exact source mass
        x = np.concatenate([self.g.flow(mu.x, t),
                            self.g.flow(self.g.reset_point, u)])
        w = np.concatenate([mu.w * np.exp(-lam * t), c])
        return DiracMeasure(x, w)

    def _monte_carlo(self, mu, t):
        """Unbiased: particles without reset carry M0/N, with reset 1/N."""
        lam = self.g.reset_rate
        M = mu.mass
        idx = self.rng.choice(mu.x.shape[0], size=self.n_samples, p=mu.w / M)
        x0 = mu.x[idx]
        U = self.rng.exponential(1.0 / lam, size=self.n_samples)  # time since the last reset
        reset = U < t
        sel = reset if x0.ndim == 1 else reset[:, None]          # atoms in R^d
        x = np.where(sel,
                     self.g.flow(self.g.reset_point, U),  # reset in [0, t]
                     self.g.flow(x0, t))                  # no reset
        w = np.where(reset, 1.0, M) / self.n_samples
        return DiracMeasure(x, w)
