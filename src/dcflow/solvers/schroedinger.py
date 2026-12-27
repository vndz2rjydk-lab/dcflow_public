"""Schrödinger-Löser für ∂_t p = −∂_x(μp) + D ∂_x² p − γp + Q δ(x − x0) in x = ln α.

Mit p = e^Φ ψ, Φ' = μ/2D, Φ(x0) = 0 gilt ∂_t ψ = −Hψ + Quelle, H = −D ∂_x² + V.

Diskretisierung: Auf dem Gitter x_i mit Dirichlet-Rand springt Masse mit Rate
(D/h²) e^{±ΔΦ} zum rechten bzw. linken Nachbarn. Die Matrix A in der p-Form und die
symmetrische Tridiagonalmatrix H in der ψ-Form sind exakt ähnlich, A = e^Φ H e^{−Φ}:

    H_{i,i±1} = −D/h²,   H_ii = Summe der Sprungraten aus i + γ_i = 2D/h² + V + O(h²).

Die Masse bleibt so im Inneren exakt erhalten, nur am Rand geht welche verloren.

Warum zwei Formen: In der ψ-Form ist der Rundungsfehler ~1e−16·max|ψ|. Die
Rücktransformation multipliziert ihn mit e^Φ (Standardparameter, 30 links von x0:
e^150), p wäre dort unbrauchbar. Maße werden deshalb in der p-Form entwickelt
(Nebendiagonalen von −A ≥ 0, keine großen Faktoren), Spektrum und ψ-Normen in der
ψ-Form.
"""
from functools import cached_property

import numpy as np
from scipy.linalg import eigh_tridiagonal, solve_banded
from scipy.sparse import diags
from scipy.sparse.linalg import expm_multiply

from dcflow.model.log_diffusion import LogDiffusionResetGenerator
from dcflow.model.measures import DiracMeasure


class SchroedingerSolver:
    """Gitterlöser auf [x0 − L1, x0 + L2] mit Dirichlet-Rand, zweiter Ordnung in h.

    Parameters
    ----------
    D : float
        Diffusionskonstante D > 0.
    mu, gamma : float or callable
        Drift und Verlustrate, konstant oder vektorisierte Funktion von x.
    x0 : float, default 0.0
        Ort der Quelle, immer ein Gitterpunkt.
    L1, L2 : float
        Kastenlänge links und rechts von x0 (auf Vielfache von h gerundet).
    h : float, default 0.02
        Gitterweite. Bei x0 hat p∞ eine Randschicht der Breite ~D/|μ|, also h ≪ D/|μ|.

    Attributes
    ----------
    x : np.ndarray
        Innere Gitterpunkte.
    Phi : np.ndarray
        Exponent der Transformation p = e^Φ ψ auf dem Gitter.
    diag, off : np.ndarray
        Diagonale und Nebendiagonale von H.

    Raises
    ------
    ValueError
        Bei ungültigen Parametern oder zu grobem Gitter (|μ|h/2D > 1).
    """

    def __init__(self, D: float, mu, gamma, x0: float = 0.0,
                 L1: float = 30.0, L2: float = 5.0, h: float = 0.02):
        if min(D, L1, L2, h) <= 0:
            raise ValueError("D, L1, L2 und h müssen positiv sein")
        n1, n2 = round(L1 / h), round(L2 / h)
        if min(n1, n2) < 2:
            raise ValueError("Kasten zu klein für die Gitterweite h")
        self.D, self.h, self.x0 = D, h, x0
        self.x = x0 + h * np.arange(-(n1 - 1), n2)
        self._i0 = n1 - 1
        mid = x0 + h * (np.arange(-n1, n2) + 0.5)        # Kanten, beide Ränder inklusive
        dphi = h / (2 * D) * (mu(mid) if callable(mu) else np.full(mid.size, float(mu)))
        if np.abs(dphi).max() > 1:
            raise ValueError("Gitter zu grob: |μ|h/2D > 1")
        # Konstante Verlustrate (None, falls ortsabhängig), bestimmt die Quellstärke
        self._rate = None if callable(gamma) else float(gamma)
        c = gamma(self.x) if callable(gamma) else np.full(self.x.size, float(gamma))
        right, left = D / h ** 2 * np.exp(dphi), D / h ** 2 * np.exp(-dphi)
        self.diag = right[1:] + left[:-1] + c
        self.off = np.full(self.x.size - 1, -D / h ** 2)
        self._lower, self._upper = -right[1:-1], -left[1:-1]      # A in der p-Form
        self._A = diags([self._lower, self.diag, self._upper], [-1, 0, 1], format="csr")
        Phi = np.concatenate([[0.0], np.cumsum(dphi[1:-1])])
        self.Phi = Phi - Phi[self._i0]

    @classmethod
    def from_generator(cls, g: LogDiffusionResetGenerator, **grid) -> "SchroedingerSolver":
        """Löser für das Modell g; `grid` sind L1, L2 und h."""
        return cls(g.D, g.mu, g.reset_rate, x0=g.x0, **grid)

    # -- p-Form: Maße -----------------------------------------------------------

    def weights(self, mu: DiracMeasure) -> np.ndarray:
        """Maß in α auf das Gitter in x = ln α verteilen (linear, Masse und E[x] exakt).

        Raises
        ------
        ValueError
            Falls ein Atom außerhalb des Gitters liegt (auch α = 0 oder ∞).
        """
        with np.errstate(divide="ignore"):
            u = (np.log(mu.x) - self.x[0]) / self.h
        if not np.all((u >= -1e-9) & (u <= self.x.size - 1 + 1e-9)):
            raise ValueError("Atom außerhalb des Gitters")
        j = np.clip(np.floor(u).astype(int), 0, self.x.size - 2)
        f = np.clip(u - j, 0.0, 1.0)
        w = np.zeros(self.x.size)
        np.add.at(w, j, mu.w * (1 - f))
        np.add.at(w, j + 1, mu.w * f)
        return w

    def measure(self, w) -> DiracMeasure:
        """Gittergewichte w = p·h als DiracMeasure mit Atomen α = e^x."""
        return DiracMeasure(np.exp(self.x), w)

    @cached_property
    def stationary_weights(self) -> np.ndarray:
        """Gewichte von p∞: A w = λ e_{x0}.

        Raises
        ------
        ValueError
            Bei ortsabhängigem γ. Dann hinge die massenerhaltende Quelle
            δ(x − x0)∫γp dx von p ab; das ist nicht implementiert.
        """
        if self._rate is None:
            raise ValueError("Quelle nur für konstante Verlustrate γ implementiert")
        ab = np.zeros((3, self.x.size))
        ab[0, 1:], ab[1], ab[2, :-1] = self._upper, self.diag, self._lower
        q = np.zeros(self.x.size)
        q[self._i0] = self._rate
        return solve_banded((1, 1), ab, q)

    def stationary(self) -> DiracMeasure:
        """Stationäres Maß μ∞ des Gitters (Randverlust inklusive, Masse daher knapp unter 1)."""
        return self.measure(self.stationary_weights)

    def evolve_homogeneous(self, w, times) -> np.ndarray:
        """e^{−At} w ohne Quelle für aufsteigende Zeiten, z. B. für Differenzen p − p'.

        Das Matrixexponential wird ohne Zeitschrittfehler angewandt (expm_multiply).

        Parameters
        ----------
        w : np.ndarray
            Gewichte, Form (n,) oder (n, m) für m Vektoren. Dürfen negativ sein.
        times : array_like
            Aufsteigende Zeiten ≥ 0.

        Returns
        -------
        np.ndarray
            Form (len(times), *w.shape).
        """
        v, last, out = np.asarray(w, dtype=float), 0.0, []
        for t in np.atleast_1d(np.asarray(times, dtype=float)):
            if t < last:
                raise ValueError("times muss aufsteigend und ≥ 0 sein")
            if t > last:
                v = expm_multiply(-(t - last) * self._A, v)
            out.append(v)
            last = t
        return np.stack(out)

    def evolve_weights(self, w, times) -> np.ndarray:
        """Gewichte zur Zeit t mit Quelle, w_t = e^{−At} w + (I − e^{−At}) w∞.

        Form (len(times), n). Negative Rundungsreste werden auf 0 gesetzt.
        """
        w_inf = self.stationary_weights
        U = self.evolve_homogeneous(np.column_stack([w, w_inf]), times)
        out = U[..., 0] + (w_inf - U[..., 1])
        if out.min() < -1e-10:
            raise RuntimeError(f"Negative Gewichte ({out.min():.1e}), mehr als Rundungsfehler")
        return np.maximum(out, 0.0)

    def evolve(self, mu: DiracMeasure, t: float) -> DiracMeasure:
        """μ0 ↦ μ_t mit Quelle, Atome auf dem Gitter α = e^x."""
        return self.measure(self.evolve_weights(self.weights(mu), [t])[0])

    # -- ψ-Form: Spektrum und ψ-Norm ----------------------------------------------

    def spectrum(self, n: int = 6) -> np.ndarray:
        """Die n kleinsten Eigenwerte von H, aufsteigend."""
        return eigh_tridiagonal(self.diag, self.off, eigvals_only=True,
                                select="i", select_range=(0, n - 1))

    @cached_property
    def _eig(self):
        return eigh_tridiagonal(self.diag, self.off)

    def evolve_psi(self, w, times) -> np.ndarray:
        """ψ_t = e^{−Ht} ψ_0 ohne Quelle über die Eigenbasis, ψ_0 = e^{−Φ} w/h.

        Parameters
        ----------
        w : np.ndarray
            Gittergewichte in der p-Form (dürfen negativ sein), Form (n,).
        times : array_like
            Zeiten ≥ 0.

        Returns
        -------
        np.ndarray
            ψ auf dem Gitter, Form (len(times), n). Nicht mit e^Φ zurück nach p
            transformieren (Rundungsfehler, siehe Modulbeschreibung).

        Raises
        ------
        ValueError
            Falls max|Φ| > 300 (Überlaufgefahr). Dann den Kasten verkleinern.
        """
        if np.abs(self.Phi).max() > 300:
            raise ValueError("max|Φ| > 300: Kasten für die ψ-Form zu groß oder D zu klein")
        E, V = self._eig
        c = V.T @ (np.exp(-self.Phi) * np.asarray(w, dtype=float) / self.h)
        return (np.exp(-np.outer(np.atleast_1d(times), E)) * c) @ V.T

    def psi_norm(self, psi) -> np.ndarray:
        """L²(dx)-Norm von ψ entlang der letzten Achse."""
        return np.sqrt(self.h * np.sum(np.asarray(psi) ** 2, axis=-1))
