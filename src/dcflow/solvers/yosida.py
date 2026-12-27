"""Yosida approximation of the drift-diffusion-reset model on [0, ∞], deterministic.

On functions f ∈ C([0, ∞]) in x = ln α,

    H f = −D f'' − μ f' + λ (I − ρ0) f,   (ρ0 f)(x) = f(x0),   D = σ²/2.

Measures evolve with the transpose, w_t = exp(−t Hᵀ) w_0. The code uses
B = −Hᵀ. The reset is part of B (rank 1) and not an external source as in
solvers/schroedinger.py. From the resolvent R_ν = (ν − B)^{−1} follow

    Yosida:          H_ν = ν − ν² (ν + H)^{−1} = νH(ν + H)^{−1},  ‖H_ν‖ ≤ 2ν,
                     exp(−t H_νᵀ) = Σ_n e^{−νt} (νt)^n/n! (ν R_ν)^n,
    backward Euler:  (I + (t/n) Hᵀ)^{−n} = (ν R_ν)^n with ν = n/t.

ν R_ν is a transition matrix. Both formulas therefore preserve mass and positivity
for every ν. (ν is the Yosida parameter, λ the reset rate.)

Grid: N nodes in x. The first node stands for α = 0, the last for α = ∞. Mass that
leaves the box flows there and stays until the next reset. In the interior
the jump rates are the same as in SchroedingerSolver, (D/h²) e^{±μh/2D}.
"""
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.linalg.lapack import dgttrf, dgttrs
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import expm_multiply
from scipy.stats import poisson

from dcflow.model.log_diffusion import LogDiffusionResetGenerator
from dcflow.model.measures import DiracMeasure


class YosidaSolver:
    """Grid solver for exp(−tH), exp(−tH_ν) and the resolvent, second order in h.

    Weights w have shape (N,) or (N, m) for m measures at once and may be negative
    (differences of measures).

    Parameters
    ----------
    g : LogDiffusionResetGenerator
        Model (sign = +1 is the Pareto drift towards ∞).
    N : int, default 10_000
        Number of states including 0 and ∞.
    L1, L2 : float
        Box length left and right of x0. x0 always lies on the grid; the lengths
        are shifted by at most h/2 for this.

    Attributes
    ----------
    x : np.ndarray
        Nodes in x = ln α. x[0] and x[-1] are the box boundaries, but the states there
        are α = 0 and α = ∞.
    h : float
        Grid spacing.
    i0 : int
        Index of x0.
    B : scipy.sparse.csr_matrix
        −Hᵀ, i.e. dw/dt = B w. Tridiagonal plus one full row (reset), column sums 0.

    Raises
    ------
    ValueError
        For an invalid box or a too coarse grid (|μ|h/2D > 1).
    """

    def __init__(self, g: LogDiffusionResetGenerator, N: int = 10_000,
                 L1: float = 6.0, L2: float = 44.0):
        if min(L1, L2) <= 0 or N < 5:
            raise ValueError("L1, L2 must be positive and N ≥ 5")
        self.g, self.N = g, N
        self.h = h = (L1 + L2) / (N - 1)
        self.i0 = round(L1 / h)
        if not 1 <= self.i0 <= N - 2:
            raise ValueError("x0 must lie in the interior of the grid")
        self.x = g.x0 + h * (np.arange(N) - self.i0)
        d = g.mu * h / (2 * g.D)
        if abs(d) > 1:
            raise ValueError("grid too coarse: |μ|h/2D > 1")
        right, left = (np.full(N, g.D / h ** 2 * np.exp(s * d)) for s in (1, -1))
        right[[0, -1]] = left[[0, -1]] = 0.0            # only the reset leaves 0 and ∞
        # Drift and diffusion without reset: tridiagonal, column sums 0
        self._lower, self._out, self._upper = right[:-1], right + left, left[1:]
        lam = g.reset_rate
        local = diags([self._lower, -self._out - lam, self._upper], [-1, 0, 1])
        reset = csr_matrix((np.full(N, lam), (np.full(N, self.i0), np.arange(N))), shape=(N, N))
        self.B = csr_matrix(local + reset)

    # -- Measures and weights -------------------------------------------------------

    def weights(self, mu: DiracMeasure) -> np.ndarray:
        """Distribute a measure in α ∈ [0, ∞] onto the grid (linear in x, mass exact).

        Atoms outside the box count towards α = 0 or α = ∞.
        """
        if mu.x.ndim != 1 or np.any(mu.x < 0):
            raise ValueError("atoms must lie in [0, ∞]")
        with np.errstate(divide="ignore"):
            u = np.clip((np.log(mu.x) - self.x[0]) / self.h, 0, self.N - 1)
        j = np.minimum(np.floor(u).astype(int), self.N - 2)
        w = np.zeros(self.N)
        np.add.at(w, j, mu.w * (1 - (u - j)))
        np.add.at(w, j + 1, mu.w * (u - j))
        return w

    def measure(self, w) -> DiracMeasure:
        """Weights as a DiracMeasure with atoms 0, e^x, ∞. Rounding residues < 0 become 0."""
        w = np.asarray(w, dtype=float)
        if w.min() < -1e-10:
            raise ValueError(f"negative weights ({w.min():.1e}), more than rounding error")
        return DiracMeasure(np.concatenate([[0.0], np.exp(self.x[1:-1]), [np.inf]]),
                            np.maximum(w, 0.0))

    # -- Resolvent --------------------------------------------------------------------

    def _factor(self, s):
        """LU factorization of s − T, T = B without reset and without loss λ. O(N)."""
        *lu, info = dgttrf(-self._lower, s + self._out, -self._upper)
        if info != 0:
            raise RuntimeError(f"dgttrf: info = {info}")
        return lu

    def _solve(self, lu, f):
        x, info = dgttrs(*lu, f.reshape(self.N, -1))
        if info != 0:
            raise RuntimeError(f"dgttrs: info = {info}")
        return x.reshape(f.shape)

    def _markov(self, nu, lu, f):
        """ν R_ν f with a ready factorization lu of ν + λ − T.

        Summing (ν − B)w = f gives ν Σw = Σf. So the reset term is
        known and (ν + λ − T) w = f + (λ/ν) (Σf) e_{x0} is purely tridiagonal.
        """
        rhs = nu * f
        rhs[self.i0] += self.g.reset_rate * f.sum(axis=0)
        return self._solve(lu, rhs)

    def resolvent(self, w, nu: float) -> np.ndarray:
        """ν (ν + Hᵀ)^{−1} w = ∫_0^∞ ν e^{−νt} w_t dt, O(N).

        The Abel mean of the solution: ν → ∞ returns w, ν → 0 returns mass(w)·μ∞.
        """
        if nu <= 0:
            raise ValueError("nu must be positive")
        return self._markov(nu, self._factor(nu + self.g.reset_rate), np.asarray(w, dtype=float))

    def stationary_weights(self) -> np.ndarray:
        """Weights of μ∞ = λ (λ − T)^{−1} δ_{x0}, the resolvent without reset at ν = λ.

        Only positive additions and multiplications are involved, so even very small
        weights in the tails are relatively accurate.
        """
        e = np.zeros(self.N)
        e[self.i0] = self.g.reset_rate
        return self._solve(self._factor(self.g.reset_rate), e)

    # -- Evolution ----------------------------------------------------------------------

    def evolve_exact(self, w, times) -> np.ndarray:
        """exp(−t Hᵀ) w for ascending times, shape (len(times), *w.shape).

        Without time-step error (expm_multiply). The cost grows with t·4D/h².
        Weights below ~1e−16 of the total mass are not reliable here.
        """
        v, last, out = np.asarray(w, dtype=float), 0.0, []
        for t in np.atleast_1d(np.asarray(times, dtype=float)):
            if t < last:
                raise ValueError("times must be ascending and ≥ 0")
            if t > last:
                v = expm_multiply((t - last) * self.B, v)
            out.append(v)
            last = t
        return np.stack(out)

    def evolve_yosida(self, w, times, nu: float) -> np.ndarray:
        """exp(−t H_νᵀ) w as a Poisson mixture, shape (len(times), *w.shape).

        Error against evolve_exact to leading order (t/ν) H² w_t. Cost about
        ν·max(times) tridiagonal solves, independent of h.
        """
        if nu <= 0:
            raise ValueError("nu must be positive")
        m = nu * np.atleast_1d(np.asarray(times, dtype=float))
        if m.min() < 0:
            raise ValueError("times must be ≥ 0")
        n_max = int(np.ceil(m.max() + 10 * np.sqrt(m.max()) + 40))
        P = poisson.pmf(np.arange(n_max + 1), m[:, None])
        P /= P.sum(axis=1, keepdims=True)
        lu = self._factor(nu + self.g.reset_rate)
        v = np.asarray(w, dtype=float)
        out = np.zeros((m.size, *v.shape))
        for n in range(n_max + 1):
            if n > 0:
                v = self._markov(nu, lu, v)
            for j in np.flatnonzero(P[:, n] > 1e-30):
                out[j] += P[j, n] * v
        return out

    def evolve_euler(self, w, t: float, n: int) -> np.ndarray:
        """(I + (t/n) Hᵀ)^{−n} w, n implicit Euler steps for dw/dt = −Hᵀ w.

        With ν = n/t the leading error is (t/2ν) H² w_t, half as large as for Yosida.
        """
        if t <= 0 or n < 1:
            raise ValueError("t must be positive and n ≥ 1")
        nu, v = n / t, np.asarray(w, dtype=float)
        lu = self._factor(nu + self.g.reset_rate)
        for _ in range(n):
            v = self._markov(nu, lu, v)
        return v

    # -- Spectrum -------------------------------------------------------------------------

    def yosida_rate(self, nu: float, rate: float | None = None) -> float:
        """νE/(ν + E): eigenvalue of H_ν for the eigenvalue E of H (default E = λ)."""
        E = self.g.reset_rate if rate is None else rate
        return nu * E / (nu + E)

    def spectrum(self, n: int = 6) -> np.ndarray:
        """The n smallest eigenvalues of H: 0, λ and λ + E_j.

        E_j are the eigenvalues of the interior with Dirichlet boundary (symmetrizable). 0 and ∞
        are stationary without reset and give the eigenvalue 0 twice. The reset shifts everything up by λ
        and moves one of these two values back to 0 (μ∞); the other stays at λ.
        """
        m = self.N - 2
        E = eigh_tridiagonal(self._out[1:-1], np.full(m - 1, -self.g.D / self.h ** 2),
                             eigvals_only=True, select="i", select_range=(0, min(n, m) - 1))
        lam = self.g.reset_rate
        return np.concatenate([[0.0, lam], lam + E])[:n]
