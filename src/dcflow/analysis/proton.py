"""Orts-, Impuls- und Wigner-Darstellung von Dichteoperatoren auf einem Ortsgitter.

Eingaben: ρ in einer Basis (N, N) und die Basisfunktionen psi (n_x, N) auf dem
äquidistanten Gitter x. Keine Kenntnis von Löser oder Generator. Impulse sind
Wellenzahlen p/ħ in 1/Länge.
"""
import numpy as np


def position_density(rho, psi) -> np.ndarray:
    """<x|ρ|x> auf dem Gitter, Form (n_x,)."""
    return np.einsum("xm,mn,xn->x", psi, rho, np.conj(psi)).real


def momentum_density(rho, psi, x, p) -> np.ndarray:
    """<p|ρ|p>, Form (len(p),), ∫ dp = Tr ρ.

    Eine Überlagerung der Mulden ±a zeigt hier Streifen mit Periode π/a, die
    klassische Mischung nicht.
    """
    phi = np.exp(-1j * np.outer(p, x)) @ psi * (x[1] - x[0]) / np.sqrt(2 * np.pi)
    return position_density(rho, phi)


def position_wigner(rho, psi, x, p) -> np.ndarray:
    """W(x, p) = (1/π) ∫ <x+y|ρ|x−y> e^{−2ipy} dy, Form (len(p), n_x), ∫W dx dp = Tr ρ.

    Gültig für |p| < π/(2h) mit der Gitterweite h; ρ muss am Gitterrand verschwunden sein.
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
    """∫ max(−W, 0) dx dp, null für klassische Phasenraumdichten."""
    return float(np.maximum(-W, 0).sum() * (x[1] - x[0]) * (p[1] - p[0]))
