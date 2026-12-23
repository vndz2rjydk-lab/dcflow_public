"""Euler-Sicht der 2D-Spirale mit Diffusion: ρ_t als Kamm aus Gauß-Paketen."""
import numpy as np

from dcflow.model.measures import DiracMeasure
from dcflow.model.planar_diffusion import GaussianComb, PlanarDiffusionResetGenerator


class GaussianCombSolver:
    """Löser über die Duhamel-Formel, ohne Gitter und ohne Zeitschrittfehler.

        ρ_t = e^{−λt} P_t ρ_0 + ∫_0^t λ e^{−λu} P_u N(x0, v0 I) du,

    P_t ist Drift plus Diffusion ohne Reset. Wie in SemiGroupEvolution hängt die Quelle
    nicht vom Start ab, die Masse folgt M(t) = 1 + (M_0 − 1)e^{−λt}.

    Das Integral läuft über Gauß-Legendre auf Teilstücken, auf denen ein Paket höchstens um
    eine halbe Breite wandert. Für v0 = 0 sind sie zu u = 0 hin geometrisch verfeinert.

    Parameters
    ----------
    generator : PlanarDiffusionResetGenerator
        Modell.
    order : int, default 8
        Gauß-Knoten je Teilstück.
    cutoff : float, default 40.0
        Integration bis u = cutoff/λ, vernachlässigte Masse e^{−cutoff}.
    """

    def __init__(self, generator: PlanarDiffusionResetGenerator, order: int = 8,
                 cutoff: float = 40.0):
        self.g, self.order, self.cutoff = generator, order, cutoff

    def _edges(self, U):
        g = self.g
        speed0 = np.linalg.norm(g.drift.A @ g.reset_point)
        u, edges = 1e-9 * min(U, 1.0), [0.0]
        while u < U:
            edges.append(u)
            width = np.sqrt(g.variance(g.reset_var, u))
            speed = speed0 * np.exp(g.sign * g.k * u)
            step = min(0.5 / g.k, 1.0 / g.reset_rate, 0.5 * width / max(speed, 1e-300))
            # Verdopplung nur nötig, wenn die Breite bei u = 0 verschwindet
            u += step if g.reset_var > 0 else min(step, u)
        return np.array(edges + [U])

    def _source(self, t):
        g = self.g
        edges = self._edges(min(t, self.cutoff / g.reset_rate))
        z, q = np.polynomial.legendre.leggauss(self.order)
        h = 0.5 * np.diff(edges)
        u = (0.5 * (edges[1:] + edges[:-1])[:, None] + h[:, None] * z).ravel()
        w = (h[:, None] * q).ravel() * np.exp(-g.reset_rate * u)
        w *= -np.expm1(-g.reset_rate * t) / w.sum()
        start = GaussianComb(np.tile(g.reset_point, (u.size, 1)), np.full(u.size, g.reset_var), w)
        return g.propagate(start, u)

    def stationary(self) -> GaussianComb:
        """ρ∞ = ∫_0^∞ λ e^{−λu} P_u N(x0, v0 I) du, Masse 1."""
        return self._source(np.inf)

    def evolve(self, rho: GaussianComb | DiracMeasure, t: float) -> GaussianComb:
        """ρ_0 ↦ ρ_t. Ein DiracMeasure (Atome (n, 2)) wird als Kamm der Breite 0 gelesen."""
        if t < 0:
            raise ValueError("t muss nichtnegativ sein")
        if isinstance(rho, DiracMeasure):
            rho = GaussianComb.from_dirac(rho)
        if t == 0:
            return rho
        a, b = self.g.propagate(rho, t), self._source(t)
        return GaussianComb(np.vstack([a.m, b.m]), np.concatenate([a.v, b.v]),
                            np.concatenate([np.exp(-self.g.reset_rate * t) * a.w, b.w]))
