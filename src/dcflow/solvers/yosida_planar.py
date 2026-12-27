"""Yosida-Approximation der 2D-Spirale mit Diffusion und Reset auf R̂² ≅ S², deterministisch.

    H f = −(Ax)·∇f − D Δf + λ (f − ∫f dN(x0, v0 I)),   A = s·k·I + ω J.

Drift und Diffusion sind drehsymmetrisch. In Polarkoordinaten entkoppeln deshalb die
Winkelmoden û_m(r) = ∫ρ e^{−imθ} dθ, nur der Reset koppelt sie, und zwar allein über die
Gesamtmasse. Die ist in der Resolventengleichung im Voraus bekannt (wie in
solvers/yosida.py). Ein Resolventenschritt ist damit ein einziges komplexes
Tridiagonalsystem der Größe (M+1)·J + 1, O(M·J) statt einer 2D-Faktorisierung.

Zustände: J Ringe mal Winkel θ, dazu ein Zustand für ∞ (Masse jenseits von r = R).
Zwischen den Ringen springt Masse mit Scharfetter-Gummel-Raten (immer positiv), im Winkel
sind Drehung und Diffusion D/r² exakt. Das ist ein Markov-Prozess auf Ringe × S¹ ∪ {∞}.
Masse bleibt exakt erhalten, Positivität bis auf das Abschneiden der Moden |m| > M.

    exp(−tH_ν) = Σ_n e^{−νt}(νt)^n/n! [ν(ν+H)^{−1}]^n = E[exp(−τH)]

mit einer zufälligen Uhr τ: E τ = t, Var τ = 2t/ν. Euler rückwärts mit ν = n/t ist
dasselbe mit Var τ = t/ν.
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.linalg.lapack import zgttrf, zgttrs
from scipy.stats import poisson

from dcflow.model.planar_diffusion import GaussianComb, PlanarDiffusionResetGenerator


def _bernoulli(z):
    """z/(e^z − 1) für z ≠ 0."""
    with np.errstate(over="ignore"):
        return z / np.expm1(z)


class PlanarYosidaSolver:
    """Resolvente, exp(−tH_ν) und impliziter Euler für PlanarDiffusionResetGenerator.

    Ein Zustand u ist ein komplexer Vektor der Länge n = (M+1)·J + 1: die Moden
    m = M, …, 1, 0 mit je J Ringen, danach die Masse bei ∞. Form (n,) oder (n, p) für p
    Maße zugleich. Die Dichte ist reell, Moden m < 0 sind die konjugierten.

    Parameters
    ----------
    g : PlanarDiffusionResetGenerator
        Modell mit reset_var > 0. Ein Reset in einen Punkt hat keine endliche Modenzahl.
    J : int, default 1500
        Zahl der Ringe, Fehler zweiter Ordnung in der Ringbreite.
    M : int, default 64
        Höchste Winkelmode. Nötig etwa 6·|x0|/√v0.
    R : float, optional
        Radius, jenseits dessen Masse zu ∞ zählt. Standard für sign = −1:
        |x0| + 8 √max(v0, D/k). Für sign = +1 muss R angegeben werden.
    stretch : float, optional
        Ohne Angabe gleich breite Ringe. Sonst Kanten r = stretch·sinh(ξ), also
        logarithmisch für r ≫ stretch (für die Ausläufer bei sign = +1). Dort sind die
        Raten in r nur erster Ordnung; verlässlich ist die radiale Verteilung.

    Attributes
    ----------
    edges, r, V : np.ndarray
        Ringkanten (J+1), Ringmitten (J) und Flächen je Winkeleinheit (J).
    n : int
        Länge eines Zustands.
    n_theta : int
        Winkel in cell_weights.
    source : np.ndarray
        Zustand des Resetmaßes N(x0, v0 I).
    """

    def __init__(self, g: PlanarDiffusionResetGenerator, J: int = 1500, M: int = 64,
                 R: float | None = None, stretch: float | None = None):
        if g.reset_var <= 0:
            raise ValueError("reset_var > 0 nötig, sonst konvergiert die Modenreihe nicht")
        if J < 3 or M < 0:
            raise ValueError("J ≥ 3 und M ≥ 0 nötig")
        a0 = float(np.linalg.norm(g.reset_point))
        if R is None:
            if g.sign > 0:
                raise ValueError("Für sign = +1 muss R angegeben werden")
            R = a0 + 8 * np.sqrt(max(g.reset_var, g.D / g.k))
        if R <= a0:
            raise ValueError("R muss größer als |x0| sein")
        self.g, self.J, self.M, self.R = g, J, M, float(R)
        self.edges = (np.linspace(0.0, R, J + 1) if stretch is None
                      else stretch * np.sinh(np.linspace(0.0, np.arcsinh(R / stretch), J + 1)))
        e = self.edges
        self.r = 0.5 * (e[1:] + e[:-1])
        self.V = self.r * np.diff(e)
        self.n, self.n_theta = (M + 1) * J + 1, 4 * (M + 1)

        # Sprungraten über die äußere Kante jedes Rings, hinter der letzten liegt ∞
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
        low[-1, -1] = right[-1]                       # nur die Mode 0 trägt Masse nach ∞
        self._lower, self._upper = low.ravel(), up.ravel()
        x0 = GaussianComb(g.reset_point[None], np.array([g.reset_var]), np.ones(1))
        self.source = self.project(x0)

    # -- Zustände -------------------------------------------------------------------

    def project(self, c: GaussianComb) -> np.ndarray:
        """Gauß-Kamm (alle v_j > 0, innerhalb von R) als Zustand. Masse exakt, parallel."""
        if np.any(c.v <= 0):
            raise ValueError("Dirac-Atome (v = 0) sind nicht darstellbar")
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
        """Zustand δ_∞."""
        u = np.zeros(self.n, dtype=complex)
        u[-1] = 1.0
        return u

    def modes(self, u) -> np.ndarray:
        """Moden m = 0, …, M eines Zustands, Form (M+1, J), ohne ∞."""
        return np.asarray(u)[:-1].reshape(self.M + 1, self.J)[::-1]

    def mass(self, u):
        """Gesamtmasse einschließlich ∞ (je Spalte)."""
        return np.asarray(u)[-(self.J + 1):].real.sum(axis=0)

    def cell_weights(self, u) -> np.ndarray:
        """Masse je Winkel und Ring, Form (n_theta, J), θ_l = 2πl/n_theta, ohne ∞."""
        return np.fft.irfft(self.modes(u), n=self.n_theta, axis=0)

    def density(self, u) -> np.ndarray:
        """Dichte ρ(r, θ), Form (n_theta, J)."""
        return self.cell_weights(u) * self.n_theta / (2 * np.pi * self.V)

    def total_variation(self, u) -> float:
        """‖u‖ einschließlich ∞, für Differenzen von Maßen."""
        return float(np.abs(self.cell_weights(u)).sum() + abs(u[-1]))

    def moments(self, u):
        """(E z, E z², E|z|²) des Anteils in R² (nicht normiert), z = x1 + i x2. Braucht M ≥ 2."""
        q = self.modes(u)
        return (complex(np.conj(q[1] @ self.r)), complex(np.conj(q[2] @ self.r ** 2)),
                float(q[0].real @ self.r ** 2))

    # -- Resolvente --------------------------------------------------------------------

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
        """ν(ν + Hᵀ)^{−1} f mit fertiger Zerlegung lu von ν + λ − T."""
        return self._solve(lu, nu * f + self.g.reset_rate * np.multiply.outer(self.source, self.mass(f)))

    def resolvent(self, u, nu: float) -> np.ndarray:
        """ν(ν + Hᵀ)^{−1} u, das Abel-Mittel von u_t. Für ν → 0 geht es gegen Masse·μ∞."""
        if nu <= 0:
            raise ValueError("nu muss positiv sein")
        return self._markov(nu, self._factor(nu + self.g.reset_rate), np.asarray(u, dtype=complex))

    def stationary(self) -> np.ndarray:
        """μ∞ = λ(λ − T)^{−1} N(x0, v0 I), eine einzige Lösung."""
        lam = self.g.reset_rate
        return self._solve(self._factor(lam), lam * self.source)

    # -- Evolution ------------------------------------------------------------------------

    @staticmethod
    def n_terms(nu: float, t: float) -> int:
        """Zahl der Resolventenschritte von evolve_yosida bis zur Zeit t."""
        return int(np.ceil(nu * t + 10 * np.sqrt(nu * t) + 40))

    def evolve_yosida(self, u, times, nu: float, callback=None) -> np.ndarray:
        """exp(−tH_νᵀ) u, Form (len(times), *u.shape).

        Parameters
        ----------
        u : np.ndarray
            Zustand, Form (n,) oder (n, p).
        times : array_like
            Zeiten ≥ 0.
        nu : float
            Yosida-Parameter ν > 0.
        callback : callable, optional
            Wird nach jedem der n_terms(nu, max(times)) Schritte ohne Argument aufgerufen.
        """
        times = np.atleast_1d(np.asarray(times, dtype=float))
        if nu <= 0 or times.min() < 0:
            raise ValueError("nu > 0 und times ≥ 0 nötig")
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
        """n implizite Euler-Schritte, [ν(ν + Hᵀ)^{−1}]^n u mit ν = n/t."""
        if t <= 0 or n < 1:
            raise ValueError("t > 0 und n ≥ 1 nötig")
        nu, v = n / t, np.asarray(u, dtype=complex)
        lu = self._factor(nu + self.g.reset_rate)
        for _ in range(n):
            v = self._markov(nu, lu, v)
            if callback is not None:
                callback()
        return v
