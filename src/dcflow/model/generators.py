"""Generatoren des Drift-Reset-PDMP (1D), stationäres Maß und exakte Referenzen.

Ein Generator bündelt alles, was das Modell definiert: den deterministischen
Fluss φ_t, die Resetrate λ und den Resetpunkt α0. Löser (solvers/) und
Experimente greifen nur über diese Schnittstelle auf das Modell zu.
"""
from abc import ABC, abstractmethod
from dcflow.model.measures import DiracMeasure
from scipy.linalg import eigh_tridiagonal
import numpy as np


class Generator(ABC):
    """Generator einer Markov-Halbgruppe vom Typ PDMP.

    Abstrakte Schnittstelle: Unterklassen legen den Fluss φ_t fest und
    setzen die Attribute `reset_rate` (λ) und `reset_point` (α0 bzw. x0).

    Attributes
    ----------
    reset_rate : float
        Rate λ > 0 des Poisson-Prozesses der Resets.
    reset_point : float or np.ndarray
        Ziel des Resets (α0 in 1D, x0 mit Form (2,) in 2D).
    """

    reset_rate: float    # λ
    reset_point: float   # α0

    @abstractmethod
    def flow(self, x, t):
        """Deterministischer Fluss φ_t(x) zwischen den Resets. ∞ bleibt ∞.

        Parameters
        ----------
        x : float or np.ndarray
            Startpunkt(e).
        t : float or np.ndarray
            Zeit(en) ≥ 0, broadcastbar gegen x.
        """

    @abstractmethod
    def apply(self, f, df, x):
        """(A f)(x) für Testfunktionen f mit α f'(α) → 0 bei ∞.

        Parameters
        ----------
        f, df : callable
            Testfunktion und ihre Ableitung (bzw. Gradient in 2D).
        x : np.ndarray
            Auswertungspunkte.
        """


class DriftResetGenerator(Generator):
    """A f(x) = s·k·x·f'(x) + λ·(f(α0) − f(x)),  s ∈ {−1, +1}.

    s = −1: Gleichung wie notiert, Träger [0, α0].
    s = +1: Pareto-Variante, Träger [α0, ∞].

    Fluss: φ_t(x) = x·e^{s k t}. Das zugehörige Vorwärtsproblem ist
    ∂_t ρ = k ∂_α(αρ) − λρ + λ δ(α − α0) (für s = −1).

    Parameters
    ----------
    k : float
        Driftrate k > 0.
    lam : float
        Resetrate λ > 0 (wird als `reset_rate` gespeichert).
    alpha0 : float
        Resetpunkt α0 > 0 (wird als `reset_point` gespeichert).
    sign : int, default −1
        Vorzeichen s der Drift: −1 (Drift nach 0) oder +1 (Drift nach ∞).

    Raises
    ------
    ValueError
        Falls `sign` nicht −1 oder +1 ist.
    """

    def __init__(self, k: float, lam: float, alpha0: float, sign: int = -1):
        if sign not in (-1, 1):
            raise ValueError("sign muss −1 oder +1 sein")
        self.k = k
        self.reset_rate = lam
        self.reset_point = alpha0
        self.sign = sign

    def flow(self, x, t):
        """φ_t(x) = x·e^{s k t}, elementweise mit Broadcasting über x und t."""
        return x * np.exp(self.sign * self.k * t)

    def apply(self, f, df, x):
        """(A f)(x) = s k x f'(x) + λ (f(α0) − f(x))."""
        lam, a0 = self.reset_rate, self.reset_point
        return self.sign * self.k * x * df(x) + lam * (f(a0) - f(x))

def _gauss_laguerre(n: int):
    """Gauß-Laguerre-Knoten und -Gewichte nach Golub-Welsch.

    scipy.special.roots_laguerre wertet L_n über Rekursion aus und läuft für
    großes n (≳ 200) über (Gewichte inf/nan, je nach Version alle). Die
    Jacobi-Matrix (Diagonale 2i+1, Nebendiagonale i) ist dagegen stabil und liefert die Knoten.

    Gewichte nicht als (erste Eigenvektorkomponente)²: die ist nur absolut genau (~1e−32),
    für die hinteren Knoten (wahres Gewicht ~e^{−x}) also reines Rundungsrauschen. Bei
    unbeschränkten Integranden (Momente schwerer Schwänze, Atome ~e^{x/r}) wird daraus
    Unsinn. Stattdessen Christoffel-Formel w_j = 1/Σ_{m<n} L_m(x_j)² (L_m orthonormal
    bezüglich e^{−x}), logarithmisch skaliert, also relativ genau. Unterlaufende Gewichte
    (x ≳ 745) werden 0.
    """
    i = np.arange(n, dtype=float)
    x = eigh_tridiagonal(2 * i + 1, i[1:], eigvals_only=True)
    return x, np.exp(_laguerre_log_weights(x, n))


def _laguerre_log_weights(x, n: int) -> np.ndarray:
    """ln w_j = −ln Σ_{m<n} L_m(x_j)², Dreitermrekursion mit Umskalierung gegen Überlauf."""
    x = np.asarray(x, dtype=float)
    p_prev = np.ones_like(x)
    if n == 1:
        return np.zeros_like(x)
    p = 1.0 - x
    S = p_prev ** 2 + p ** 2
    log_scale = np.zeros_like(x)          # wahre Werte = gespeicherte · e^{log_scale}
    step = 100.0 * np.log(10.0)
    for m in range(1, n - 1):
        p_prev, p = p, ((2 * m + 1 - x) * p - m * p_prev) / (m + 1)
        S = S + p ** 2
        big = np.abs(p) > 1e100
        if big.any():
            p[big] *= 1e-100
            p_prev[big] *= 1e-100
            S[big] *= 1e-200
            log_scale[big] += step
    return -(np.log(S) + 2.0 * log_scale)


def stationary_measure(g: Generator, n: int = 200) -> DiracMeasure:
    """μ∞ = ∫_0^∞ λ e^{−λu} δ_{φ_u(α0)} du per Gauß-Laguerre.

    Nutzt g.flow und ist deshalb für beide Vorzeichen korrekt
    (sign=+1 liefert für große u Atome bei ∞). Funktioniert für jeden
    Generator, auch für LinearDriftResetGenerator2D (Atome der Form (n, 2)).

    Parameters
    ----------
    g : Generator
        Modell; benutzt werden `flow`, `reset_rate`, `reset_point`.
    n : int, default 200
        Zahl der Gauß-Laguerre-Knoten. Knoten mit Gewicht 0 (Unterlauf) werden
        verworfen, das Ergebnis kann also weniger als n Atome haben.

    Returns
    -------
    DiracMeasure
        Wahrscheinlichkeitsmaß mit Atomen φ_{u_j}(α0), u_j = x_j / λ.
    """
    x, w = _gauss_laguerre(n)         # ∫ e^{−x} f(x) dx
    # Die Gewichte der hinteren Knoten sind ~e^{−x} < 1e−300, also 0 in double.
    keep = w > 0
    x, w = x[keep], w[keep]
    u = x / g.reset_rate             # Übergang zu ∫ λ e^{−λu} f(u) du
    with np.errstate(over="ignore"):
        atoms = g.flow(g.reset_point, u)
    return DiracMeasure(atoms, w / w.sum())


# ---------------------------------------------------------------------------
# Exakte Referenzen für sign = −1 (Modell aus CLAUDE.md).
# Unter μ∞ gilt α = α0·e^{−kU} mit U ~ Exp(λ).
# ---------------------------------------------------------------------------

def _require_minus(g):
    if getattr(g, "sign", -1) != -1:
        raise ValueError("Exakte Referenzen nur für sign = −1 implementiert")


def stationary_moment(g: DriftResetGenerator, p: float = 1.0) -> float:
    """E∞[α^p] = α0^p · λ / (λ + p k).

    Parameters
    ----------
    g : DriftResetGenerator
        Modell mit sign = −1 (sonst ValueError).
    p : float, default 1.0
        Ordnung des Moments (p > −λ/k).
    """
    _require_minus(g)
    lam, k, a0 = g.reset_rate, g.k, g.reset_point
    return a0 ** p * lam / (lam + p * k)


def stationary_mean(g: DriftResetGenerator) -> float:
    """E∞[α] = α0 λ / (λ + k)."""
    return stationary_moment(g, 1.0)


def stationary_variance(g: DriftResetGenerator) -> float:
    """Var∞[α] = α0² (λ/(λ+2k) − λ²/(λ+k)²)."""
    return stationary_moment(g, 2.0) - stationary_mean(g) ** 2


def stationary_cdf(g: DriftResetGenerator, a):
    """F∞(a) = (a/α0)^{λ/k} auf [0, α0]."""
    _require_minus(g)
    r = g.reset_rate / g.k
    q = np.clip(np.asarray(a, dtype=float) / g.reset_point, 0.0, 1.0)
    return q ** r


def stationary_density(g: DriftResetGenerator, a):
    """ρ∞(a) = (λ/k) α0^{−λ/k} a^{λ/k − 1} auf (0, α0], sonst 0."""
    _require_minus(g)
    r = g.reset_rate / g.k
    a = np.asarray(a, dtype=float)
    inside = (a > 0) & (a <= g.reset_point)
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = r * g.reset_point ** (-r) * a ** (r - 1.0)
    return np.where(inside, rho, 0.0)


def stationary_autocorrelation(g: DriftResetGenerator, tau):
    """Corr∞(α_0, α_τ) = e^{−(λ+k)|τ|}.

    Herleitung: E[α_τ | α_0 = a] = e^{−(λ+k)τ} a + const, also
    Cov(α_0, α_τ) = e^{−(λ+k)τ} Var∞[α].
    """
    _require_minus(g)
    return np.exp(-(g.reset_rate + g.k) * np.abs(np.asarray(tau, dtype=float)))


def integrated_autocorrelation_time(g: DriftResetGenerator) -> float:
    """τ_int = ∫_0^∞ Corr(τ) dτ = 1/(λ+k).

    Für das Zeitmittel gilt Var[(1/T)∫_0^T α ds] ≈ 2 τ_int Var∞[α] / T.
    """
    _require_minus(g)
    return 1.0 / (g.reset_rate + g.k)
