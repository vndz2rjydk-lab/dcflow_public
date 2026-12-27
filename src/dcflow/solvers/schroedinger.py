"""Schrödinger solver for ∂_t p = −∂_x(μp) + D ∂_x² p − γp + Q δ(x − x0) in x = ln α.

With p = e^Φ ψ, Φ' = μ/2D, Φ(x0) = 0, ∂_t ψ = −Hψ + source, H = −D ∂_x² + V.

Discretization: on the grid x_i with Dirichlet boundary, mass jumps at rate
(D/h²) e^{±ΔΦ} to the right or left neighbour. The matrix A in the p form and the
symmetric tridiagonal matrix H in the ψ form are exactly similar, A = e^Φ H e^{−Φ}:

    H_{i,i±1} = −D/h²,   H_ii = sum of the jump rates out of i + γ_i = 2D/h² + V + O(h²).

Mass is thus conserved exactly in the interior; it is lost only at the boundary.

Why two forms: in the ψ form the rounding error is ~1e−16·max|ψ|. The
back-transformation multiplies it by e^Φ (default parameters, 30 left of x0:
e^150), so p would be useless there. Measures are therefore evolved in the p form
(off-diagonals of −A ≥ 0, no large factors), the spectrum and ψ norms in the
ψ form.
"""
from functools import cached_property

import numpy as np
from scipy.linalg import eigh_tridiagonal, solve_banded
from scipy.sparse import diags
from scipy.sparse.linalg import expm_multiply

from dcflow.model.log_diffusion import LogDiffusionResetGenerator
from dcflow.model.measures import DiracMeasure


class SchroedingerSolver:
    """Grid solver on [x0 − L1, x0 + L2] with Dirichlet boundary, second order in h.

    Parameters
    ----------
    D : float
        Diffusion constant D > 0.
    mu, gamma : float or callable
        Drift and loss rate, constant or vectorized function of x.
    x0 : float, default 0.0
        Position of the source, always a grid point.
    L1, L2 : float
        Box length left and right of x0 (rounded to multiples of h).
    h : float, default 0.02
        Grid spacing. At x0, p∞ has a boundary layer of width ~D/|μ|, so h ≪ D/|μ|.

    Attributes
    ----------
    x : np.ndarray
        Interior grid points.
    Phi : np.ndarray
        Exponent of the transformation p = e^Φ ψ on the grid.
    diag, off : np.ndarray
        Diagonal and off-diagonal of H.

    Raises
    ------
    ValueError
        For invalid parameters or a too coarse grid (|μ|h/2D > 1).
    """

    def __init__(self, D: float, mu, gamma, x0: float = 0.0,
                 L1: float = 30.0, L2: float = 5.0, h: float = 0.02):
        if min(D, L1, L2, h) <= 0:
            raise ValueError("D, L1, L2 and h must be positive")
        n1, n2 = round(L1 / h), round(L2 / h)
        if min(n1, n2) < 2:
            raise ValueError("box too small for the grid spacing h")
        self.D, self.h, self.x0 = D, h, x0
        self.x = x0 + h * np.arange(-(n1 - 1), n2)
        self._i0 = n1 - 1
        mid = x0 + h * (np.arange(-n1, n2) + 0.5)        # edges, both boundaries included
        dphi = h / (2 * D) * (mu(mid) if callable(mu) else np.full(mid.size, float(mu)))
        if np.abs(dphi).max() > 1:
            raise ValueError("grid too coarse: |μ|h/2D > 1")
        # Constant loss rate (None if position-dependent), determines the source strength
        self._rate = None if callable(gamma) else float(gamma)
        c = gamma(self.x) if callable(gamma) else np.full(self.x.size, float(gamma))
        right, left = D / h ** 2 * np.exp(dphi), D / h ** 2 * np.exp(-dphi)
        self.diag = right[1:] + left[:-1] + c
        self.off = np.full(self.x.size - 1, -D / h ** 2)
        self._lower, self._upper = -right[1:-1], -left[1:-1]      # A in the p form
        self._A = diags([self._lower, self.diag, self._upper], [-1, 0, 1], format="csr")
        Phi = np.concatenate([[0.0], np.cumsum(dphi[1:-1])])
        self.Phi = Phi - Phi[self._i0]

    @classmethod
    def from_generator(cls, g: LogDiffusionResetGenerator, **grid) -> "SchroedingerSolver":
        """Solver for the model g; `grid` are L1, L2 and h."""
        return cls(g.D, g.mu, g.reset_rate, x0=g.x0, **grid)

    # -- p form: measures -----------------------------------------------------------

    def weights(self, mu: DiracMeasure) -> np.ndarray:
        """Distribute a measure in α onto the grid in x = ln α (linear, mass and E[x] exact).

        Raises
        ------
        ValueError
            If an atom lies outside the grid (including α = 0 or ∞).
        """
        with np.errstate(divide="ignore"):
            u = (np.log(mu.x) - self.x[0]) / self.h
        if not np.all((u >= -1e-9) & (u <= self.x.size - 1 + 1e-9)):
            raise ValueError("atom outside the grid")
        j = np.clip(np.floor(u).astype(int), 0, self.x.size - 2)
        f = np.clip(u - j, 0.0, 1.0)
        w = np.zeros(self.x.size)
        np.add.at(w, j, mu.w * (1 - f))
        np.add.at(w, j + 1, mu.w * f)
        return w

    def measure(self, w) -> DiracMeasure:
        """Grid weights w = p·h as a DiracMeasure with atoms α = e^x."""
        return DiracMeasure(np.exp(self.x), w)

    @cached_property
    def stationary_weights(self) -> np.ndarray:
        """Weights of p∞: A w = λ e_{x0}.

        Raises
        ------
        ValueError
            For position-dependent γ. Then the mass-conserving source
            δ(x − x0)∫γp dx would depend on p; that is not implemented.
        """
        if self._rate is None:
            raise ValueError("source only implemented for a constant loss rate γ")
        ab = np.zeros((3, self.x.size))
        ab[0, 1:], ab[1], ab[2, :-1] = self._upper, self.diag, self._lower
        q = np.zeros(self.x.size)
        q[self._i0] = self._rate
        return solve_banded((1, 1), ab, q)

    def stationary(self) -> DiracMeasure:
        """Stationary measure μ∞ of the grid (boundary loss included, so the mass is just below 1)."""
        return self.measure(self.stationary_weights)

    def evolve_homogeneous(self, w, times) -> np.ndarray:
        """e^{−At} w without source for ascending times, e.g. for differences p − p'.

        The matrix exponential is applied without time-step error (expm_multiply).

        Parameters
        ----------
        w : np.ndarray
            Weights, shape (n,) or (n, m) for m vectors. May be negative.
        times : array_like
            Ascending times ≥ 0.

        Returns
        -------
        np.ndarray
            Shape (len(times), *w.shape).
        """
        v, last, out = np.asarray(w, dtype=float), 0.0, []
        for t in np.atleast_1d(np.asarray(times, dtype=float)):
            if t < last:
                raise ValueError("times must be ascending and ≥ 0")
            if t > last:
                v = expm_multiply(-(t - last) * self._A, v)
            out.append(v)
            last = t
        return np.stack(out)

    def evolve_weights(self, w, times) -> np.ndarray:
        """Weights at time t with source, w_t = e^{−At} w + (I − e^{−At}) w∞.

        Shape (len(times), n). Negative rounding residues are set to 0.
        """
        w_inf = self.stationary_weights
        U = self.evolve_homogeneous(np.column_stack([w, w_inf]), times)
        out = U[..., 0] + (w_inf - U[..., 1])
        if out.min() < -1e-10:
            raise RuntimeError(f"negative weights ({out.min():.1e}), more than rounding error")
        return np.maximum(out, 0.0)

    def evolve(self, mu: DiracMeasure, t: float) -> DiracMeasure:
        """μ0 ↦ μ_t with source, atoms on the grid α = e^x."""
        return self.measure(self.evolve_weights(self.weights(mu), [t])[0])

    # -- ψ form: spectrum and ψ norm -------------------------------------------------

    def spectrum(self, n: int = 6) -> np.ndarray:
        """The n smallest eigenvalues of H, ascending."""
        return eigh_tridiagonal(self.diag, self.off, eigvals_only=True,
                                select="i", select_range=(0, n - 1))

    @cached_property
    def _eig(self):
        return eigh_tridiagonal(self.diag, self.off)

    def evolve_psi(self, w, times) -> np.ndarray:
        """ψ_t = e^{−Ht} ψ_0 without source via the eigenbasis, ψ_0 = e^{−Φ} w/h.

        Parameters
        ----------
        w : np.ndarray
            Grid weights in the p form (may be negative), shape (n,).
        times : array_like
            Times ≥ 0.

        Returns
        -------
        np.ndarray
            ψ on the grid, shape (len(times), n). Do not transform back to p with e^Φ
            (rounding error, see the module description).

        Raises
        ------
        ValueError
            If max|Φ| > 300 (risk of overflow). Then make the box smaller.
        """
        if np.abs(self.Phi).max() > 300:
            raise ValueError("max|Φ| > 300: box too large for the ψ form or D too small")
        E, V = self._eig
        c = V.T @ (np.exp(-self.Phi) * np.asarray(w, dtype=float) / self.h)
        return (np.exp(-np.outer(np.atleast_1d(times), E)) * c) @ V.T

    def psi_norm(self, psi) -> np.ndarray:
        """L²(dx) norm of ψ along the last axis."""
        return np.sqrt(self.h * np.sum(np.asarray(psi) ** 2, axis=-1))
