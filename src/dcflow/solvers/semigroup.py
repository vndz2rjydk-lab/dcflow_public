"""Euler-Sicht: Evolution ganzer Maße μ0 ↦ μ_t als Dirac-Kamm (Duhamel-Formel)."""
import numpy as np
from dcflow.model.generators import Generator
from dcflow.model.measures import DiracMeasure


class SemiGroupEvolution:
    """Lösung von ∂_t ρ = k ∂_α(αρ) − λρ + λ δ_{α0} auf Dirac-Kämmen.

    Duhamel-Formel (Quelle λ δ_{α0} mit fester Rate λ, nicht λ M(t)):
        μ_t = e^{−λt} φ_t # μ0 + ∫_0^t λ e^{−λu} δ_{φ_u(α0)} du.
    Der Quellanteil hängt nicht von μ0 ab. Er wird einmal quadriert.
    Masse: M(t) = e^{−λt} M0 + 1 − e^{−λt}, also dM/dt = λ(1 − M).
    Für Wahrscheinlichkeitsmaße (M0 = 1) stimmt das mit der dualen
    Markov-Halbgruppe μ ↦ μ·T(t) überein.

    Die Abbildung ist affin und erfüllt die Halbflusseigenschaft
    S(t+s) = S(t)∘S(s). evolve(μ, t) rechnet direkt von μ0 nach μ_t.
    Iteration würde die Atomzahl bei jedem Schritt vergrößern.

    Funktioniert für jeden Generator (1D und 2D), da nur `flow`,
    `reset_rate` und `reset_point` benutzt werden.

    Parameters
    ----------
    generator : Generator
        Modell (z. B. DriftResetGenerator, LinearDriftResetGenerator2D).
    n_nodes : int, default 64
        Gauß-Legendre-Knoten auf [0, t] für den Quellanteil (Methode "quadrature").
        Das Ergebnis hat n_atoms(μ0) + n_nodes Atome.
    n_samples : int, default 100_000
        Teilchenzahl N für die Methode "mc".
    rng : np.random.Generator, optional
        Zufallsquelle für "mc". Standard: neuer, nicht geseedeter Generator.
    """

    def __init__(self, generator: Generator, n_nodes: int = 64,
                 n_samples: int = 100_000, rng=None):
        self.g = generator
        self.n_nodes = n_nodes
        self.n_samples = n_samples
        self.rng = rng if rng is not None else np.random.default_rng()

    def evolve(self, mu: DiracMeasure, t: float, method: str = "quadrature") -> DiracMeasure:
        """μ_t = S(t) μ0, direkt aus dem Anfangsmaß.

        Parameters
        ----------
        mu : DiracMeasure
            Anfangsmaß μ0, beliebige Masse M0.
        t : float
            Zeit t ≥ 0. Für t = 0 wird `mu` unverändert zurückgegeben.
        method : {"quadrature", "mc"}
            "quadrature": deterministisch, transportierte Atome von μ0 mit
            Gewicht e^{−λt} plus Gauß-Legendre-Kamm für die Quelle (Quellmasse
            exakt 1 − e^{−λt}). "mc": erwartungstreue Monte-Carlo-Stichprobe
            mit `n_samples` Teilchen.

        Returns
        -------
        DiracMeasure
            Das Maß μ_t.

        Raises
        ------
        ValueError
            Für t < 0 oder unbekannte Methode.
        """
        if t < 0:
            raise ValueError("t muss nichtnegativ sein")
        if t == 0:
            return mu
        if method == "quadrature":
            return self._quadrature(mu, t)
        if method == "mc":
            return self._monte_carlo(mu, t)
        raise ValueError(f"unbekannte Methode: {method}")

    def _quadrature(self, mu, t):
        lam = self.g.reset_rate
        nodes, weights = np.polynomial.legendre.leggauss(self.n_nodes)
        u = 0.5 * t * (nodes + 1.0)                      # Knoten auf [0, t]
        c = 0.5 * t * weights * lam * np.exp(-lam * u)
        c *= (1.0 - np.exp(-lam * t)) / c.sum()          # exakte Quellmasse
        x = np.concatenate([self.g.flow(mu.x, t),
                            self.g.flow(self.g.reset_point, u)])
        w = np.concatenate([mu.w * np.exp(-lam * t), c])
        return DiracMeasure(x, w)

    def _monte_carlo(self, mu, t):
        """Erwartungstreu: Teilchen ohne Reset tragen M0/N, mit Reset 1/N."""
        lam = self.g.reset_rate
        M = mu.mass
        idx = self.rng.choice(mu.x.shape[0], size=self.n_samples, p=mu.w / M)
        x0 = mu.x[idx]
        U = self.rng.exponential(1.0 / lam, size=self.n_samples)  # Zeit seit letztem Reset
        reset = U < t
        sel = reset if x0.ndim == 1 else reset[:, None]          # Atome in R^d
        x = np.where(sel,
                     self.g.flow(self.g.reset_point, U),  # Reset in [0, t]
                     self.g.flow(x0, t))                  # kein Reset
        w = np.where(reset, 1.0, M) / self.n_samples
        return DiracMeasure(x, w)
