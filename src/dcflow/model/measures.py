"""Endliche Dirac-Maße (Dirac-Kämme) als gemeinsamer Datentyp aller Schichten."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class DiracMeasure:
    """Endliche Dirac-Mischung μ = Σ_i w_i δ_{x_i} auf R̂ = R ∪ {∞}
    (x mit Form (n,)) oder auf R̂^d (x mit Form (n, d), Atome als Zeilen).

    Der Punkt ∞ wird als np.inf gespeichert.

    Zentraler Datentyp des Projekts: Löser erzeugen DiracMeasure,
    Analysefunktionen (MMD, W1, Aufenthaltsmaß) konsumieren sie.
    Unveränderlich (frozen); Eingaben werden in float-Arrays umgewandelt.

    Parameters
    ----------
    x : np.ndarray
        Atompositionen, Form (n,) in 1D oder (n, d) in R^d. Darf np.inf enthalten.
    w : np.ndarray
        Nichtnegative Gewichte, Form (n,). Die Summe ist die Masse, muss nicht 1 sein.

    Raises
    ------
    ValueError
        Bei falschen Formen oder negativen Gewichten.

    Examples
    --------
    >>> mu = DiracMeasure(np.array([1.0, 0.5]), np.array([0.25, 0.75]))
    >>> mu.mass, mu.integrate(lambda a: a)
    (1.0, 0.625)
    """
    x: np.ndarray
    w: np.ndarray

    def __post_init__(self):
        x = np.asarray(self.x, dtype=float)
        w = np.asarray(self.w, dtype=float)
        if x.ndim not in (1, 2) or w.ndim != 1 or x.shape[0] != w.shape[0]:
            raise ValueError("x: (n,) oder (n, d), w: (n,) mit gleichem n")
        if np.any(w < 0):
            raise ValueError("Gewichte müssen nichtnegativ sein")
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "w", w)

    @property
    def dim(self) -> int:
        """Raumdimension d (1 für Atome der Form (n,))."""
        return 1 if self.x.ndim == 1 else self.x.shape[1]

    @property
    def mass(self) -> float:
        """Gesamtmasse M = Σ_i w_i = ⟨μ, 1⟩."""
        return float(self.w.sum())

    def normalized(self) -> "DiracMeasure":
        """Wahrscheinlichkeitsmaß μ / M (gleiche Atome, Gewichte durch die Masse geteilt)."""
        return DiracMeasure(self.x, self.w / self.mass)

    def integrate(self, f) -> float:
        """∫ f dμ für f ∈ C(R̂), z. B. f(x) = 1/(1+x²) mit f(∞) = 0.

        Parameters
        ----------
        f : callable
            Vektorisierte Testfunktion, wird auf das ganze Atomarray x angewendet.
            Muss bei np.inf auswertbar sein, falls Atome bei ∞ liegen.

        Returns
        -------
        float
            Die Paarung ⟨μ, f⟩ = Σ_i w_i f(x_i).
        """
        return float(np.sum(self.w * f(self.x)))
