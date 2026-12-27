"""Two-dimensional drift-reset model on R̂² ≅ S² (Riemann sphere).

    ∂_t ρ + ∇·(A x ρ) = −λ ρ + λ δ(x − x0),   x ∈ R².

Between resets a particle follows the linear flow φ_t(x) = e^{At} x.
At rate λ it jumps to x0. The 1D model is the case A = −k.
The standard case is the spiral A = s·k·I + ω J, J = [[0, −1], [1, 0]]:
s = −1 pulls towards 0 (Hurwitz), s = +1 pushes mass towards ∞ (north pole of S²).

Exact references (A Hurwitz, i.e. Re σ(A) < 0), B := A − λI:
- Mean:            m∞ = λ (λI − A)^{-1} x0,   E[x_t] = m∞ + e^{Bt}(x_init − m∞)
- Covariance:      (A − λ/2) S + S (A − λ/2)^T = −λ x0 x0^T,  Σ = S − m∞ m∞^T
- Autocovariance:  Cov(x_τ, x_0) = e^{Bτ} Σ  (damped rotation, rate λ+k, frequency ω)
- Time average:    T·Var[(1/T)∫x_i ds] → 2 [(λI − A)^{-1} Σ]_ii
- Spectrum:        S_ii(f) = 2 [(iΩ − B)^{-1} Σ + Σ (−iΩ − B^T)^{-1}]_ii, Ω = 2πf
- Coupling:        P(separated) = e^{−λt}, E|x_t − x'_t| = e^{−λt} |e^{At}(x0 − x0')|
"""
import numpy as np
from scipy.linalg import solve_continuous_lyapunov

from dcflow.model.generators import Generator
from dcflow.model.measures import DiracMeasure

J = np.array([[0.0, -1.0], [1.0, 0.0]])


class LinearDriftResetGenerator2D(Generator):
    """A f(x) = (A x)·∇f(x) + λ (f(x0) − f(x)) on R².

    Flow φ_t(x) = e^{At} x, computed from the eigendecomposition of A
    (vectorized over any number of times). For the standard case of the
    spiral see `spiral`.

    Parameters
    ----------
    A : array_like, shape (2, 2)
        Drift matrix, must be diagonalizable (possibly over ℂ).
    lam : float
        Reset rate λ > 0.
    x0 : array_like, shape (2,)
        Reset point.

    Raises
    ------
    ValueError
        If A is not 2×2 or not diagonalizable.
    """

    def __init__(self, A, lam: float, x0):
        A = np.asarray(A, dtype=float)
        if A.shape != (2, 2):
            raise ValueError("A must be 2×2")
        mu, V = np.linalg.eig(A)
        if abs(np.linalg.det(V)) < 1e-12:
            raise ValueError("A must be diagonalizable")
        self.A = A
        self.reset_rate = lam
        self.reset_point = np.asarray(x0, dtype=float)
        self._mu, self._V, self._Vinv = mu, V, np.linalg.inv(V)

    @classmethod
    def spiral(cls, k: float, omega: float, lam: float, x0=(1.0, 0.0), sign: int = -1):
        """Spiral A = s·k·I + ω J (damped or amplified rotation).

        Parameters
        ----------
        k : float
            Radial rate.
        omega : float
            Angular velocity ω.
        lam : float
            Reset rate λ.
        x0 : tuple, default (1, 0)
            Reset point.
        sign : int, default −1
            −1: spiral towards 0 (Hurwitz), +1: spiral towards ∞.

        Returns
        -------
        LinearDriftResetGenerator2D
            With the additional attributes `k`, `omega`, `sign`.
        """
        if sign not in (-1, 1):
            raise ValueError("sign must be −1 or +1")
        g = cls(sign * k * np.eye(2) + omega * J, lam, x0)
        g.k, g.omega, g.sign = k, omega, sign
        return g

    @property
    def is_hurwitz(self) -> bool:
        """True if Re σ(A) < 0 (precondition of the exact references)."""
        return bool(np.all(self._mu.real < 0))

    def expm(self, t):
        """e^{At} with shape t.shape + (2, 2), via the eigendecomposition."""
        t = np.asarray(t, dtype=float)
        with np.errstate(over="ignore", invalid="ignore"):
            E = np.exp(t[..., None] * self._mu)                   # (..., 2)
            M = np.einsum("ij,...j,jk->...ik", self._V, E, self._Vinv)
        return M.real

    def flow(self, x, t):
        """φ_t(x) = e^{At} x. x: (..., 2), t: scalar or broadcastable to x[..., 0]."""
        with np.errstate(over="ignore", invalid="ignore"):
            return np.einsum("...ij,...j->...i", self.expm(t), np.asarray(x, dtype=float))

    def apply(self, f, df, x):
        """df(x) returns the gradient with shape (..., 2)."""
        x = np.asarray(x, dtype=float)
        drift = x @ self.A.T
        return np.sum(drift * df(x), axis=-1) + self.reset_rate * (f(self.reset_point) - f(x))


def stationary_quantile_comb(g: Generator, n: int = 4000) -> DiracMeasure:
    """μ∞ = law of φ_U(x0), U ~ Exp(λ), via n equally weighted quantiles of U.

    Coarser than Gauss-Laguerre for smooth integrands, but spreads the atoms
    evenly in mass (for plots). Also works for sign = +1.
    """
    u = -np.log1p(-(np.arange(n) + 0.5) / n) / g.reset_rate
    return DiracMeasure(g.flow(g.reset_point, u), np.full(n, 1.0 / n))


# ---------------------------------------------------------------------------
# Exact references (only for Hurwitz A)
# ---------------------------------------------------------------------------

def _require_hurwitz(g):
    if not g.is_hurwitz:
        raise ValueError("exact references only for Hurwitz A (Re σ(A) < 0)")


def _resolvent(g):
    """(λI − A)^{-1}."""
    return np.linalg.inv(g.reset_rate * np.eye(2) - g.A)


def stationary_mean_2d(g) -> np.ndarray:
    """m∞ = λ (λI − A)^{-1} x0, shape (2,)."""
    _require_hurwitz(g)
    return g.reset_rate * _resolvent(g) @ g.reset_point


def mean_at(g, x_init, t) -> np.ndarray:
    """E[x_t] for a start at x_init, shape t.shape + (2,)."""
    m = stationary_mean_2d(g)
    t = np.asarray(t, dtype=float)
    return m + np.exp(-g.reset_rate * t)[..., None] * g.flow(np.asarray(x_init) - m, t)


def stationary_covariance_2d(g) -> np.ndarray:
    """Σ = S − m∞ m∞^T with (A − λ/2) S + S (A − λ/2)^T = −λ x0 x0^T, shape (2, 2)."""
    _require_hurwitz(g)
    lam, x0 = g.reset_rate, g.reset_point
    S = solve_continuous_lyapunov(g.A - 0.5 * lam * np.eye(2), -lam * np.outer(x0, x0))
    m = stationary_mean_2d(g)
    return 0.5 * (S + S.T) - np.outer(m, m)


def stationary_autocovariance_2d(g, tau) -> np.ndarray:
    """C(τ) = Cov(x_τ, x_0) = e^{(A−λ)τ} Σ, shape τ.shape + (2, 2), τ ≥ 0."""
    tau = np.asarray(tau, dtype=float)
    return np.exp(-g.reset_rate * tau)[..., None, None] * (g.expm(tau) @ stationary_covariance_2d(g))


def integrated_autocorrelation_times_2d(g) -> np.ndarray:
    """τ_int,i = ∫_0^∞ C_ii(τ)/C_ii(0) dτ = [(λI − A)^{-1} Σ]_ii / Σ_ii."""
    S = stationary_covariance_2d(g)
    return np.diag(_resolvent(g) @ S) / np.diag(S)


def stationary_spectrum_2d(g, f) -> np.ndarray:
    """One-sided power spectral density S_ii(f), shape f.shape + (2,)."""
    S = stationary_covariance_2d(g)
    B = g.A - g.reset_rate * np.eye(2)
    I = np.eye(2)
    out = []
    for om in 2 * np.pi * np.atleast_1d(np.asarray(f, dtype=float)):
        P = np.linalg.solve(1j * om * I - B, S) + S @ np.linalg.inv(-1j * om * I - B.T)
        out.append(2 * np.diag(P).real)
    return np.array(out).reshape(np.shape(f) + (2,))


def coupling_distance_2d(g, delta0, t) -> np.ndarray:
    """E|x_t − x'_t| under synchronous coupling = e^{−λt} |e^{At} Δ0|."""
    t = np.asarray(t, dtype=float)
    return np.exp(-g.reset_rate * t) * np.linalg.norm(g.flow(np.asarray(delta0), t), axis=-1)
