"""2D-Spirale mit Diffusion und Reset: Modell und exakte Referenzen (Endung _pd).

    ∂_t ρ = −∇·(A x ρ) + D Δρ − λ ρ + λ N(x0, v0 I),   A = s·k·I + ω J,   x ∈ R².

Teilchenbild: dx = A x dt + √(2D) dW (Rauschen konstant in x), mit Rate λ ein Sprung nach
x0, bei v0 > 0 mit Gauß-Streuung der Varianz v0 je Achse. D = 0, v0 = 0 ist das Modell
aus model/planar.py.

A dreht und streckt isotrop, deshalb bleibt ein rundes Gauß-Paket rund:
    N(m, v I) → N(e^{At} m, v(t) I),   v(t) = v e^{2skt} + D (e^{2skt} − 1)/(s k).
ρ_t ist also eine Mischung solcher Pakete (GaussianComb), das Gegenstück zum Dirac-Kamm.

Quantenanschluss: Für s = −1, D = k/4, v0 = 1/4 ist das genau die Gleichung der
Wigner-Funktion des gedämpften Oszillators mit kohärentem Reset (model/quantum.py).
"""
from dataclasses import dataclass

import numpy as np

from dcflow.model.measures import DiracMeasure
from dcflow.model.planar import (
    LinearDriftResetGenerator2D, stationary_covariance_2d, stationary_mean_2d,
)


@dataclass(frozen=True)
class GaussianComb:
    """Mischung Σ_j w_j N(m_j, v_j I) auf R². v_j = 0 ist ein Dirac-Atom.

    Attributes
    ----------
    m : np.ndarray
        Mittelpunkte, Form (n, 2).
    v : np.ndarray
        Varianzen je Achse, Form (n,), ≥ 0.
    w : np.ndarray
        Gewichte, Form (n,), ≥ 0. Die Summe ist die Masse.
    """

    m: np.ndarray
    v: np.ndarray
    w: np.ndarray

    def __post_init__(self):
        m, v, w = (np.asarray(a, dtype=float) for a in (self.m, self.v, self.w))
        if m.ndim != 2 or m.shape[1] != 2 or v.shape != (m.shape[0],) or w.shape != v.shape:
            raise ValueError("Formen m: (n, 2), v: (n,), w: (n,) nötig")
        if np.any(v < 0) or np.any(w < 0):
            raise ValueError("Varianzen und Gewichte müssen nichtnegativ sein")
        for name, a in (("m", m), ("v", v), ("w", w)):
            object.__setattr__(self, name, a)

    @classmethod
    def from_dirac(cls, mu: DiracMeasure) -> "GaussianComb":
        """Dirac-Maß mit Atomen der Form (n, 2) als Kamm mit Breite 0."""
        return cls(mu.x, np.zeros(mu.w.size), mu.w)

    @property
    def mass(self) -> float:
        """Gesamtmasse Σ w_j."""
        return float(self.w.sum())

    def mean(self) -> np.ndarray:
        """Mittelwert des normierten Maßes, Form (2,)."""
        return self.w @ self.m / self.mass

    def covariance(self) -> np.ndarray:
        """Kovarianz des normierten Maßes, Form (2, 2)."""
        d = self.m - self.mean()
        return (d.T @ (self.w[:, None] * d) + self.w @ self.v * np.eye(2)) / self.mass

    def density(self, x, y) -> np.ndarray:
        """Dichte auf dem Gitter x × y, Form (len(y), len(x)). Braucht v_j > 0."""
        if np.any(self.v == 0):
            raise ValueError("Dirac-Atome (v = 0) haben keine Dichte")
        with np.errstate(under="ignore"):
            gx, gy = (np.exp(-(np.asarray(q, dtype=float)[:, None] - self.m[:, i]) ** 2 / (2 * self.v))
                      for i, q in enumerate((x, y)))
            return (gy * (self.w / (2 * np.pi * self.v))) @ gx.T


class PlanarDiffusionResetGenerator:
    """A f = (A x)·∇f + D Δf + λ (E f(x0 + √v0 Z) − f),  A = s·k·I + ω J.

    Keine Unterklasse von Generator: für D > 0 gibt es keinen deterministischen Fluss.
    Der Driftteil steht in `drift`, dort gelten alle Referenzen aus model/planar.py.

    Parameters
    ----------
    k, omega, lam : float
        Radiale Rate k > 0, Winkelgeschwindigkeit ω, Resetrate λ > 0.
    D : float
        Diffusionskonstante D > 0 je Achse.
    x0 : array_like, Form (2,), default (1, 0)
        Resetpunkt.
    sign : int, default −1
        −1: Spirale nach 0. +1: nach ∞ (exakte Referenzen dann nicht verfügbar).
    reset_var : float, default 0
        Varianz v0 ≥ 0 je Achse beim Reset.

    Attributes
    ----------
    drift : LinearDriftResetGenerator2D
        Das Modell ohne Diffusion.
    """

    def __init__(self, k: float, omega: float, lam: float, D: float, x0=(1.0, 0.0),
                 sign: int = -1, reset_var: float = 0.0):
        if min(k, lam, D) <= 0 or reset_var < 0:
            raise ValueError("k, λ, D > 0 und reset_var ≥ 0 nötig")
        self.drift = LinearDriftResetGenerator2D.spiral(k, omega, lam, x0, sign)
        self.k, self.omega, self.sign, self.D = k, omega, sign, D
        self.reset_rate, self.reset_var = lam, reset_var
        self.reset_point = self.drift.reset_point

    @classmethod
    def wigner(cls, k: float, omega: float, lam: float, alpha0: complex):
        """Wigner-Gleichung des gedämpften Oszillators mit Reset in |α0>: D = k/4, v0 = 1/4."""
        return cls(k, omega, lam, k / 4, (np.real(alpha0), np.imag(alpha0)), -1, 0.25)

    def variance(self, v, t):
        """v(t) = v e^{2skt} + D (e^{2skt} − 1)/(s k), je Achse."""
        r = self.sign * self.k
        return v * np.exp(2 * r * np.asarray(t)) + self.D * np.expm1(2 * r * np.asarray(t)) / r

    def propagate(self, c: GaussianComb, t) -> GaussianComb:
        """Drift und Diffusion ohne Reset; t skalar oder Form (n,)."""
        t = np.broadcast_to(np.asarray(t, dtype=float), c.v.shape)
        return GaussianComb(self.drift.flow(c.m, t), self.variance(c.v, t), c.w)


# -- Exakte Referenzen (s = −1) -------------------------------------------------

def stationary_mean_pd(g: PlanarDiffusionResetGenerator) -> np.ndarray:
    """m∞ = λ(λI − A)^{-1} x0, unabhängig von D."""
    return stationary_mean_2d(g.drift)


def stationary_covariance_pd(g: PlanarDiffusionResetGenerator) -> np.ndarray:
    """Σ_D = Σ_0 + (2D + λ v0)/(λ + 2k) · I mit Σ_0 aus dem Modell ohne Diffusion.

    Äquivalent: (A − λ/2)S + S(A − λ/2)^T = −λ(x0 x0^T + v0 I) − 2D I, Σ = S − m∞ m∞^T.
    """
    extra = (2 * g.D + g.reset_rate * g.reset_var) / (g.reset_rate + 2 * g.k)
    return stationary_covariance_2d(g.drift) + extra * np.eye(2)      # ValueError für s = +1


def stationary_autocovariance_pd(g: PlanarDiffusionResetGenerator, tau) -> np.ndarray:
    """Cov(x_τ, x_0) = e^{(A−λ)τ} Σ_D, Form τ.shape + (2, 2). Raten wie ohne Diffusion."""
    tau = np.asarray(tau, dtype=float)
    return (np.exp(-g.reset_rate * tau)[..., None, None]
            * (g.drift.expm(tau) @ stationary_covariance_pd(g)))


def integrated_autocorrelation_times_pd(g: PlanarDiffusionResetGenerator) -> np.ndarray:
    """τ_int,i = [(λI − A)^{-1} Σ_D]_ii / Σ_D,ii, Form (2,)."""
    S = stationary_covariance_pd(g)
    return np.diag(np.linalg.solve(g.reset_rate * np.eye(2) - g.drift.A, S)) / np.diag(S)
