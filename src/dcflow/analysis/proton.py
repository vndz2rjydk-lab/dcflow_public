"""Position, momentum and Wigner representation of density operators on a position grid.

Inputs: ρ in a basis (N, N) and the basis functions psi (n_x, N) on the
equidistant grid x. No knowledge of solvers or generators. Momenta are
wave numbers p/ħ in 1/length.
"""
import numpy as np


def position_density(rho, psi) -> np.ndarray:
    """<x|ρ|x> on the grid, shape (n_x,)."""
    return np.einsum("xm,mn,xn->x", psi, rho, np.conj(psi)).real


def momentum_density(rho, psi, x, p) -> np.ndarray:
    """<p|ρ|p>, shape (len(p),), ∫ dp = Tr ρ.

    A superposition of the wells ±a shows fringes with period π/a here;
    the classical mixture does not.
    """
    phi = np.exp(-1j * np.outer(p, x)) @ psi * (x[1] - x[0]) / np.sqrt(2 * np.pi)
    return position_density(rho, phi)


def position_wigner(rho, psi, x, p) -> np.ndarray:
    """W(x, p) = (1/π) ∫ <x+y|ρ|x−y> e^{−2ipy} dy, shape (len(p), n_x), ∫W dx dp = Tr ρ.

    Valid for |p| < π/(2h) with the grid spacing h; ρ must have vanished at the grid boundary.
    """
    R = np.asarray(psi) @ rho @ np.conj(psi).T
    n, h = len(x), x[1] - x[0]
    out = np.zeros((len(p), n))
    for i in range(n):
        m = min(i, n - 1 - i)
        j = np.arange(-m, m + 1)
        out[:, i] = (np.exp(-2j * h * np.outer(p, j)) @ R[i + j, i - j]).real
    return out * h / np.pi


def wigner_negativity(W, x, p) -> float:
    """∫ max(−W, 0) dx dp, zero for classical phase-space densities."""
    return float(np.maximum(-W, 0).sum() * (x[1] - x[0]) * (p[1] - p[0]))
