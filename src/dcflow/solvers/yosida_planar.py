"""Yosida approximation of the 2D spiral with diffusion and reset on R̂² ≅ S², deterministic.

    H f = −(Ax)·∇f − D Δf + λ (f − ∫f dN(x0, v0 I)),   A = s·k·I + ω J.

Drift and diffusion are rotationally symmetric. In polar coordinates the angular
modes û_m(r) = ∫ρ e^{−imθ} dθ therefore decouple; only the reset couples them, and solely through the
total mass. That mass is known in advance in the resolvent equation (as in
solvers/yosida.py). A resolvent step is thus a single complex
tridiagonal system of size (M+1)·J + 1, O(M·J) instead of a 2D factorization.

States: J rings times angle θ, plus one state for ∞ (mass beyond r = R).
Between the rings mass jumps with Scharfetter-Gummel rates (always positive); in the angle,
rotation and diffusion D/r² are exact. This is a Markov process on rings × S¹ ∪ {∞}.
Mass is conserved exactly, positivity up to the truncation of the modes |m| > M.

    exp(−tH_ν) = Σ_n e^{−νt}(νt)^n/n! [ν(ν+H)^{−1}]^n = E[exp(−τH)]

with a random clock τ: E τ = t, Var τ = 2t/ν. Backward Euler with ν = n/t is
the same with Var τ = t/ν.
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.linalg.lapack import zgttrf, zgttrs
from scipy.stats import poisson

from dcflow.model.planar_diffusion import GaussianComb, PlanarDiffusionResetGenerator


def _bernoulli(z):
    """z/(e^z − 1) for z ≠ 0."""
    with np.errstate(over="ignore"):
        return z / np.expm1(z)


class PlanarYosidaSolver:
    """Resolvent, exp(−tH_ν) and implicit Euler for PlanarDiffusionResetGenerator.

    A state u is a complex vector of length n = (M+1)·J + 1: the modes
    m = M, …, 1, 0 with J rings each, followed by the mass at ∞. Shape (n,) or (n, p) for p
    measures at once. The density is real; the modes m < 0 are the complex conjugates.

    Parameters
    ----------
    g : PlanarDiffusionResetGenerator
        Model with reset_var > 0. A reset to a point has no finite number of modes.
    J : int, default 1500
        Number of rings, error of second order in the ring width.
    M : int, default 64
        Highest angular mode. About 6·|x0|/√v0 is needed.
    R : float, optional
        Radius beyond which mass counts towards ∞. Default for sign = −1:
        |x0| + 8 √max(v0, D/k). For sign = +1, R must be given.
    stretch : float, optional
        If omitted, rings of equal width. Otherwise edges r = stretch·sinh(ξ), i.e.
        logarithmic for r ≫ stretch (for the tails at sign = +1). There the
        rates in r are only first order; the radial distribution is reliable.

    Attributes
    ----------
    edges, r, V : np.ndarray
        Ring edges (J+1), ring centers (J) and areas per unit angle (J).
    n : int
        Length of a state.
    n_theta : int
        Number of angles in cell_weights.
    source : np.ndarray
        State of the reset measure N(x0, v0 I).
    """

    def __init__(self, g: PlanarDiffusionResetGenerator, J: int = 1500, M: int = 64,
                 R: float | None = None, stretch: float | None = None):
        if g.reset_var <= 0:
            raise ValueError("reset_var > 0 required, otherwise the mode series does not converge")
        if J < 3 or M < 0:
            raise ValueError("J ≥ 3 and M ≥ 0 required")
        a0 = float(np.linalg.norm(g.reset_point))
        if R is None:
            if g.sign > 0:
                raise ValueError("R must be given for sign = +1")
            R = a0 + 8 * np.sqrt(max(g.reset_var, g.D / g.k))
        if R <= a0:
            raise ValueError("R must be larger than |x0|")
        self.g, self.J, self.M, self.R = g, J, M, float(R)
        self.edges = (np.linspace(0.0, R, J + 1) if stretch is None
                      else stretch * np.sinh(np.linspace(0.0, np.arcsinh(R / stretch), J + 1)))
        e = self.edges
        self.r = 0.5 * (e[1:] + e[:-1])
        self.V = self.r * np.diff(e)
        self.n, self.n_theta = (M + 1) * J + 1, 4 * (M + 1)

        # Jump rates across the outer edge of each ring; beyond the last one lies ∞
        dist = np.append(np.diff(self.r), R - self.r[-1])
        z = g.sign * g.k * e[1:] * dist / g.D
        c = e[1:] * g.D / dist
        right = c * _bernoulli(-z) / self.V
        left = c[:-1] * _bernoulli(z[:-1]) / self.V[1:]
        out = right.copy()
        out[1:] += left
        m = np.arange(M, -1, -1)[:, None]
        self._diag = np.append((out + g.D * m ** 2 / self.r ** 2 + 1j * g.omega * m).ravel(), 0.0)
        low, up = np.zeros((2, M + 1, J), dtype=complex)
        low[:, :-1], up[:, :-1] = right[:-1], left
        low[-1, -1] = right[-1]                       # only mode 0 carries mass to ∞
        self._lower, self._upper = low.ravel(), up.ravel()
        x0 = GaussianComb(g.reset_point[None], np.array([g.reset_var]), np.ones(1))
        self.source = self.project(x0)

    # -- States -----------------------------------------------------------------------

    def project(self, c: GaussianComb) -> np.ndarray:
        """Gaussian comb (all v_j > 0, inside R) as a state. Mass exact, parallel."""
        if np.any(c.v <= 0):
            raise ValueError("Dirac atoms (v = 0) cannot be represented")
        a, sd = np.linalg.norm(c.m, axis=1), np.sqrt(c.v)
        n_q = max(4 * (self.M + 1), int(25 * np.max(a / sd)) + 16)
        th = 2 * np.pi * np.arange(n_q) / n_q
        proj = c.m @ np.stack([np.cos(th), np.sin(th)])
        lo = np.searchsorted(self.r, a - 9 * sd)
        hi = np.searchsorted(self.r, a + 9 * sd)

        def part(index):
            acc = np.zeros((self.J, n_q))
            for i in index:
                r = self.r[lo[i]:hi[i], None]
                acc[lo[i]:hi[i]] += c.w[i] / (2 * np.pi * c.v[i]) * np.exp(
                    -(r ** 2 + a[i] ** 2 - 2 * r * proj[i]) / (2 * c.v[i]))
            return acc

        workers = min(os.cpu_count() or 1, c.w.size)
        with ThreadPoolExecutor(workers) as pool:
            dens = sum(pool.map(part, np.array_split(np.arange(c.w.size), workers)))
        modes = np.fft.rfft(dens, axis=1)[:, :self.M + 1] * (2 * np.pi / n_q) * self.V[:, None]
        modes *= c.mass / modes[:, 0].real.sum()
        return np.append(modes.T[::-1].ravel(), 0.0)

    def infinity(self) -> np.ndarray:
        """State δ_∞."""
        u = np.zeros(self.n, dtype=complex)
        u[-1] = 1.0
        return u

    def modes(self, u) -> np.ndarray:
        """Modes m = 0, …, M of a state, shape (M+1, J), without ∞."""
        return np.asarray(u)[:-1].reshape(self.M + 1, self.J)[::-1]

    def mass(self, u):
        """Total mass including ∞ (per column)."""
        return np.asarray(u)[-(self.J + 1):].real.sum(axis=0)

    def cell_weights(self, u) -> np.ndarray:
        """Mass per angle and ring, shape (n_theta, J), θ_l = 2πl/n_theta, without ∞."""
        return np.fft.irfft(self.modes(u), n=self.n_theta, axis=0)

    def density(self, u) -> np.ndarray:
        """Density ρ(r, θ), shape (n_theta, J)."""
        return self.cell_weights(u) * self.n_theta / (2 * np.pi * self.V)

    def total_variation(self, u) -> float:
        """‖u‖ including ∞, for differences of measures."""
        return float(np.abs(self.cell_weights(u)).sum() + abs(u[-1]))

    def moments(self, u):
        """(E z, E z², E|z|²) of the part in R² (not normalized), z = x1 + i x2. Requires M ≥ 2."""
        q = self.modes(u)
        return (complex(np.conj(q[1] @ self.r)), complex(np.conj(q[2] @ self.r ** 2)),
                float(q[0].real @ self.r ** 2))

    # -- Resolvent ----------------------------------------------------------------------

    def _factor(self, s):
        *lu, info = zgttrf(-self._lower, s + self._diag, -self._upper)
        if info != 0:
            raise RuntimeError(f"zgttrf: info = {info}")
        return lu

    @staticmethod
    def _solve(lu, f):
        x, info = zgttrs(*lu, f.reshape(f.shape[0], -1))
        if info != 0:
            raise RuntimeError(f"zgttrs: info = {info}")
        return x.reshape(f.shape)

    def _markov(self, nu, lu, f):
        """ν(ν + Hᵀ)^{−1} f with a ready factorization lu of ν + λ − T."""
        return self._solve(lu, nu * f + self.g.reset_rate * np.multiply.outer(self.source, self.mass(f)))

    def resolvent(self, u, nu: float) -> np.ndarray:
        """ν(ν + Hᵀ)^{−1} u, the Abel mean of u_t. For ν → 0 it tends to mass·μ∞."""
        if nu <= 0:
            raise ValueError("nu must be positive")
        return self._markov(nu, self._factor(nu + self.g.reset_rate), np.asarray(u, dtype=complex))

    def stationary(self) -> np.ndarray:
        """μ∞ = λ(λ − T)^{−1} N(x0, v0 I), a single solve."""
        lam = self.g.reset_rate
        return self._solve(self._factor(lam), lam * self.source)

    # -- Evolution --------------------------------------------------------------------------

    @staticmethod
    def n_terms(nu: float, t: float) -> int:
        """Number of resolvent steps of evolve_yosida up to time t."""
        return int(np.ceil(nu * t + 10 * np.sqrt(nu * t) + 40))

    def evolve_yosida(self, u, times, nu: float, callback=None) -> np.ndarray:
        """exp(−tH_νᵀ) u, shape (len(times), *u.shape).

        Parameters
        ----------
        u : np.ndarray
            State, shape (n,) or (n, p).
        times : array_like
            Times ≥ 0.
        nu : float
            Yosida parameter ν > 0.
        callback : callable, optional
            Called without arguments after each of the n_terms(nu, max(times)) steps.
        """
        times = np.atleast_1d(np.asarray(times, dtype=float))
        if nu <= 0 or times.min() < 0:
            raise ValueError("nu > 0 and times ≥ 0 required")
        n_max = self.n_terms(nu, times.max())
        P = poisson.pmf(np.arange(n_max + 1), nu * times[:, None])
        P /= P.sum(axis=1, keepdims=True)
        lu = self._factor(nu + self.g.reset_rate)
        v = np.asarray(u, dtype=complex)
        out = np.zeros((times.size, *v.shape), dtype=complex)
        for n in range(n_max + 1):
            if n > 0:
                v = self._markov(nu, lu, v)
                if callback is not None:
                    callback()
            for j in np.flatnonzero(P[:, n] > 1e-30):
                out[j] += P[j, n] * v
        return out

    def evolve_euler(self, u, t: float, n: int, callback=None) -> np.ndarray:
        """n implicit Euler steps, [ν(ν + Hᵀ)^{−1}]^n u with ν = n/t."""
        if t <= 0 or n < 1:
            raise ValueError("t > 0 and n ≥ 1 required")
        nu, v = n / t, np.asarray(u, dtype=complex)
        lu = self._factor(nu + self.g.reset_rate)
        for _ in range(n):
            v = self._markov(nu, lu, v)
            if callback is not None:
                callback()
        return v
