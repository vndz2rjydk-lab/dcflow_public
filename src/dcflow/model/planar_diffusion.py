"""2D spiral with diffusion and reset: model and exact references (suffix _pd).

    ∂_t ρ = −∇·(A x ρ) + D Δρ − λ ρ + λ N(x0, v0 I),   A = s·k·I + ω J,   x ∈ R².

Particle picture: dx = A x dt + √(2D) dW (noise constant in x), at rate λ a jump to
x0, for v0 > 0 with Gaussian scatter of variance v0 per axis. D = 0, v0 = 0 is the model
from model/planar.py.

A rotates and stretches isotropically, so a round Gaussian packet stays round:
    N(m, v I) → N(e^{At} m, v(t) I),   v(t) = v e^{2skt} + D (e^{2skt} − 1)/(s k).
ρ_t is therefore a mixture of such packets (GaussianComb), the counterpart of the Dirac comb.

Quantum connection: for s = −1, D = k/4, v0 = 1/4 this is exactly the equation of the
Wigner function of the damped oscillator with coherent reset (model/quantum.py).
"""
from dataclasses import dataclass

import numpy as np

from dcflow.model.measures import DiracMeasure
from dcflow.model.planar import (
    LinearDriftResetGenerator2D, stationary_covariance_2d, stationary_mean_2d,
)


@dataclass(frozen=True)
class GaussianComb:
    """Mixture Σ_j w_j N(m_j, v_j I) on R². v_j = 0 is a Dirac atom.

    Attributes
    ----------
    m : np.ndarray
        Centers, shape (n, 2).
    v : np.ndarray
        Variances per axis, shape (n,), ≥ 0.
    w : np.ndarray
        Weights, shape (n,), ≥ 0. Their sum is the mass.
    """

    m: np.ndarray
    v: np.ndarray
    w: np.ndarray

    def __post_init__(self):
        m, v, w = (np.asarray(a, dtype=float) for a in (self.m, self.v, self.w))
        if m.ndim != 2 or m.shape[1] != 2 or v.shape != (m.shape[0],) or w.shape != v.shape:
            raise ValueError("shapes m: (n, 2), v: (n,), w: (n,) required")
        if np.any(v < 0) or np.any(w < 0):
            raise ValueError("variances and weights must be nonnegative")
        for name, a in (("m", m), ("v", v), ("w", w)):
            object.__setattr__(self, name, a)

    @classmethod
    def from_dirac(cls, mu: DiracMeasure) -> "GaussianComb":
        """Dirac measure with atoms of shape (n, 2) as a comb of width 0."""
        return cls(mu.x, np.zeros(mu.w.size), mu.w)

    @property
    def mass(self) -> float:
        """Total mass Σ w_j."""
        return float(self.w.sum())

    def mean(self) -> np.ndarray:
        """Mean of the normalized measure, shape (2,)."""
        return self.w @ self.m / self.mass

    def covariance(self) -> np.ndarray:
        """Covariance of the normalized measure, shape (2, 2)."""
        d = self.m - self.mean()
        return (d.T @ (self.w[:, None] * d) + self.w @ self.v * np.eye(2)) / self.mass

    def density(self, x, y) -> np.ndarray:
        """Density on the grid x × y, shape (len(y), len(x)). Requires v_j > 0."""
        if np.any(self.v == 0):
            raise ValueError("Dirac atoms (v = 0) have no density")
        with np.errstate(under="ignore"):
            gx, gy = (np.exp(-(np.asarray(q, dtype=float)[:, None] - self.m[:, i]) ** 2 / (2 * self.v))
                      for i, q in enumerate((x, y)))
            return (gy * (self.w / (2 * np.pi * self.v))) @ gx.T


class PlanarDiffusionResetGenerator:
    """A f = (A x)·∇f + D Δf + λ (E f(x0 + √v0 Z) − f),  A = s·k·I + ω J.

    Not a subclass of Generator: for D > 0 there is no deterministic flow.
    The drift part is in `drift`; all references from model/planar.py apply there.

    Parameters
    ----------
    k, omega, lam : float
        Radial rate k > 0, angular velocity ω, reset rate λ > 0.
    D : float
        Diffusion constant D > 0 per axis.
    x0 : array_like, shape (2,), default (1, 0)
        Reset point.
    sign : int, default −1
        −1: spiral towards 0. +1: towards ∞ (exact references are then not available).
    reset_var : float, default 0
        Variance v0 ≥ 0 per axis at the reset.

    Attributes
    ----------
    drift : LinearDriftResetGenerator2D
        The model without diffusion.
    """

    def __init__(self, k: float, omega: float, lam: float, D: float, x0=(1.0, 0.0),
                 sign: int = -1, reset_var: float = 0.0):
        if min(k, lam, D) <= 0 or reset_var < 0:
            raise ValueError("k, λ, D > 0 and reset_var ≥ 0 required")
        self.drift = LinearDriftResetGenerator2D.spiral(k, omega, lam, x0, sign)
        self.k, self.omega, self.sign, self.D = k, omega, sign, D
        self.reset_rate, self.reset_var = lam, reset_var
        self.reset_point = self.drift.reset_point

    @classmethod
    def wigner(cls, k: float, omega: float, lam: float, alpha0: complex):
        """Wigner equation of the damped oscillator with reset to |α0>: D = k/4, v0 = 1/4."""
        return cls(k, omega, lam, k / 4, (np.real(alpha0), np.imag(alpha0)), -1, 0.25)

    def variance(self, v, t):
        """v(t) = v e^{2skt} + D (e^{2skt} − 1)/(s k), per axis."""
        r = self.sign * self.k
        return v * np.exp(2 * r * np.asarray(t)) + self.D * np.expm1(2 * r * np.asarray(t)) / r

    def propagate(self, c: GaussianComb, t) -> GaussianComb:
        """Drift and diffusion without reset; t scalar or shape (n,)."""
        t = np.broadcast_to(np.asarray(t, dtype=float), c.v.shape)
        return GaussianComb(self.drift.flow(c.m, t), self.variance(c.v, t), c.w)


# -- Exact references (s = −1) ---------------------------------------------------

def stationary_mean_pd(g: PlanarDiffusionResetGenerator) -> np.ndarray:
    """m∞ = λ(λI − A)^{-1} x0, independent of D."""
    return stationary_mean_2d(g.drift)


def stationary_covariance_pd(g: PlanarDiffusionResetGenerator) -> np.ndarray:
    """Σ_D = Σ_0 + (2D + λ v0)/(λ + 2k) · I with Σ_0 from the model without diffusion.

    Equivalently: (A − λ/2)S + S(A − λ/2)^T = −λ(x0 x0^T + v0 I) − 2D I, Σ = S − m∞ m∞^T.
    """
    extra = (2 * g.D + g.reset_rate * g.reset_var) / (g.reset_rate + 2 * g.k)
    return stationary_covariance_2d(g.drift) + extra * np.eye(2)      # ValueError for s = +1


def stationary_autocovariance_pd(g: PlanarDiffusionResetGenerator, tau) -> np.ndarray:
    """Cov(x_τ, x_0) = e^{(A−λ)τ} Σ_D, shape τ.shape + (2, 2). Same rates as without diffusion."""
    tau = np.asarray(tau, dtype=float)
    return (np.exp(-g.reset_rate * tau)[..., None, None]
            * (g.drift.expm(tau) @ stationary_covariance_pd(g)))


def integrated_autocorrelation_times_pd(g: PlanarDiffusionResetGenerator) -> np.ndarray:
    """τ_int,i = [(λI − A)^{-1} Σ_D]_ii / Σ_D,ii, shape (2,)."""
    S = stationary_covariance_pd(g)
    return np.diag(np.linalg.solve(g.reset_rate * np.eye(2) - g.drift.A, S)) / np.diag(S)
