"""Drift-Reset-Modell mit Diffusion in x = ln α: Modell und exakte Referenzen.

Teilchenbild: dX = μ dt + √(2D) dW mit μ = s·k, dazu mit Rate λ ein Sprung nach
x0 = ln α0. Die Dichte p(x) = α ρ(α) erfüllt

    ∂_t p = −μ ∂_x p + D ∂_x² p − λ p + λ δ(x − x0).

Mit p = e^{μ(x−x0)/2D} ψ wird daraus ∂_t ψ = −Hψ + λ δ(x − x0), H = −D ∂_x² + V,
V = μ²/4D + λ (Schrödinger-Gleichung in imaginärer Zeit).

Für D → 0 gehen alle Referenzen in die aus model/generators.py über. Das Maß μ∞
ist das Gesetz von x0 + μU + √(2DU) Z mit U ~ Exp(λ), in α eine doppelte
Pareto-Verteilung auf (0, ∞).
"""
import numpy as np
from scipy.special import erf


class LogDiffusionResetGenerator:
    """A f(x) = μ f'(x) + D f''(x) + λ (f(x0) − f(x)) in x = ln α, μ = s·k.

    Keine Unterklasse von Generator: für D > 0 gibt es keinen deterministischen
    Fluss `flow`. stationary_measure und SemiGroupEvolution sind deshalb nicht
    anwendbar; dafür gibt es solvers/schroedinger.py und LogDiffusionSimulator.

    Parameters
    ----------
    k : float
        Driftrate k > 0.
    lam : float
        Resetrate λ > 0 (wird als `reset_rate` gespeichert).
    alpha0 : float
        Resetpunkt α0 > 0 (wird als `reset_point` gespeichert, ln α0 als `x0`).
    D : float
        Diffusionskonstante D > 0 in x = ln α (multiplikatives Rauschen in α).
    sign : int, default −1
        Vorzeichen s der Drift.

    Attributes
    ----------
    mu : float
        Drift s·k in x.
    R : float
        √(μ² + 4Dλ).
    r_plus, r_minus : float
        Exponenten von p∞: r₊ > 0 links von x0, r₋ < 0 rechts von x0.

    Raises
    ------
    ValueError
        Bei nichtpositiven Parametern oder `sign` ungleich ±1.
    """

    def __init__(self, k: float, lam: float, alpha0: float, D: float, sign: int = -1):
        if sign not in (-1, 1):
            raise ValueError("sign muss −1 oder +1 sein")
        if min(k, lam, alpha0, D) <= 0:
            raise ValueError("k, lam, alpha0 und D müssen positiv sein")
        self.k = k
        self.reset_rate = lam
        self.reset_point = alpha0
        self.D = D
        self.sign = sign
        self.mu = sign * k
        self.x0 = float(np.log(alpha0))
        self.R = float(np.sqrt(self.mu ** 2 + 4 * D * lam))
        # Jeweils die auslöschungsfreie Form; es gilt r₊·|r₋| = λ/D.
        if self.mu < 0:
            self.r_minus = (self.mu - self.R) / (2 * D)
            self.r_plus = 2 * lam / (self.R - self.mu)
        else:
            self.r_plus = (self.mu + self.R) / (2 * D)
            self.r_minus = -2 * lam / (self.R + self.mu)

    def apply(self, f, df, d2f, x):
        """(A f)(x) in der Variablen x = ln α."""
        return (self.mu * df(x) + self.D * d2f(x)
                + self.reset_rate * (f(self.x0) - f(x)))


# -- Stationäres Maß ----------------------------------------------------------

def stationary_log_density_ld(g: LogDiffusionResetGenerator, x):
    """p∞(x) = (λ/R) e^{r±(x−x0)}, Dichte von x = ln α (r₊ links, r₋ rechts von x0)."""
    d = np.asarray(x, dtype=float) - g.x0
    return g.reset_rate / g.R * np.exp(np.where(d < 0, g.r_plus, g.r_minus) * d)


def stationary_density_ld(g: LogDiffusionResetGenerator, a):
    """ρ∞(a) = p∞(ln a)/a für a > 0, sonst 0."""
    a = np.asarray(a, dtype=float)
    safe = np.where(a > 0, a, 1.0)
    return np.where(a > 0, stationary_log_density_ld(g, np.log(safe)) / safe, 0.0)


def stationary_log_cdf_ld(g: LogDiffusionResetGenerator, x):
    """Verteilungsfunktion P∞(ln α ≤ x)."""
    d = np.asarray(x, dtype=float) - g.x0
    c = g.reset_rate / g.R
    left = c / g.r_plus * np.exp(g.r_plus * np.minimum(d, 0.0))
    right = 1.0 + c / g.r_minus * np.exp(g.r_minus * np.maximum(d, 0.0))
    return np.where(d < 0, left, right)


def stationary_cdf_ld(g: LogDiffusionResetGenerator, a):
    """Verteilungsfunktion F∞(a) = P∞(α ≤ a), 0 für a ≤ 0."""
    a = np.asarray(a, dtype=float)
    safe = np.where(a > 0, a, 1.0)
    return np.where(a > 0, stationary_log_cdf_ld(g, np.log(safe)), 0.0)


def stationary_moment_ld(g: LogDiffusionResetGenerator, q: float = 1.0) -> float:
    """E∞[α^q] = α0^q λ / (λ − qμ − Dq²).

    Endlich genau für −r₊ < q < −r₋. Das sind die Nullstellen des Nenners,
    die Bedingung ist also gleichwertig zu λ − qμ − Dq² > 0.

    Raises
    ------
    ValueError
        Falls das Moment nicht endlich ist.
    """
    den = g.reset_rate - q * g.mu - g.D * q * q
    if den <= 0:
        raise ValueError(f"E∞[α^{q:g}] ist unendlich (λ − qμ − Dq² = {den:g} ≤ 0)")
    return g.reset_point ** q * g.reset_rate / den


def stationary_mean_ld(g: LogDiffusionResetGenerator) -> float:
    """E∞[α] = α0 λ/(λ − μ − D); für μ = −k endlich, falls D < λ + k."""
    return stationary_moment_ld(g, 1.0)


def stationary_variance_ld(g: LogDiffusionResetGenerator) -> float:
    """Var∞[α]; für μ = −k endlich, falls 4D < λ + 2k (sonst ValueError)."""
    return stationary_moment_ld(g, 2.0) - stationary_mean_ld(g) ** 2


def stationary_log_mean_ld(g: LogDiffusionResetGenerator) -> float:
    """E∞[ln α] = x0 + μ/λ."""
    return g.x0 + g.mu / g.reset_rate


def stationary_log_variance_ld(g: LogDiffusionResetGenerator) -> float:
    """Var∞[ln α] = μ²/λ² + 2D/λ (immer endlich)."""
    return (g.mu / g.reset_rate) ** 2 + 2 * g.D / g.reset_rate


# -- Zeitabhängige Referenzen ---------------------------------------------------

def relaxation_rates_ld(g: LogDiffusionResetGenerator) -> dict:
    """Raten der Relaxation je Abstand.

    Returns
    -------
    dict
        `tv`: λ. Schranke 2e^{−λt}; für zwei Dirac-Starts kommt t^{−1/2} dazu.
        `w1_log`: λ, W1 in x für zwei Dirac-Starts, exakt.
        `w1`: λ − μ − D, W1 in α für zwei Dirac-Starts, exakt. Negativ heißt Wachstum.
        `psi`: λ + μ²/4D = inf spec H, für ‖ψ‖ (mal t^{−1/4}) und
        punktweise (mal t^{−1/2}) bei zwei Dirac-Starts.
    """
    lam = g.reset_rate
    return {"tv": lam, "w1_log": lam, "w1": lam - g.mu - g.D,
            "psi": lam + g.mu ** 2 / (4 * g.D)}


def mean_at_ld(g: LogDiffusionResetGenerator, a_init: float, t):
    """E[α_t] = e^{−ct} a + E∞[α](1 − e^{−ct}), c = λ − μ − D > 0 (sonst ValueError)."""
    m = stationary_mean_ld(g)
    return m + (a_init - m) * np.exp(-relaxation_rates_ld(g)["w1"] * np.asarray(t, dtype=float))


def stationary_autocorrelation_ld(g: LogDiffusionResetGenerator, tau, log: bool = False):
    """Corr∞ von α (Rate λ − μ − D) oder mit log=True von ln α (Rate λ).

    Für α muss die Varianz endlich sein, sonst ValueError.
    """
    return np.exp(-_acf_rate(g, log) * np.abs(np.asarray(tau, dtype=float)))


def integrated_autocorrelation_time_ld(g: LogDiffusionResetGenerator, log: bool = False) -> float:
    """τ_int = 1/(λ − μ − D) für α, 1/λ für ln α (log=True)."""
    return 1.0 / _acf_rate(g, log)


def _acf_rate(g, log):
    if log:
        return g.reset_rate
    stationary_moment_ld(g, 2.0)          # ValueError bei unendlicher Varianz
    return relaxation_rates_ld(g)["w1"]


def coupling_distance_ld(g: LogDiffusionResetGenerator, a, b, t, log: bool = False):
    """E|α_t − α'_t| bzw. (log=True) E|x_t − x'_t| bei synchroner Kopplung.

    Synchron heißt: gleiche Resetzeiten und gleiche Brownsche Bahn. Beide Bahnen
    bleiben geordnet, deshalb ist das zugleich W1(μ_t, μ'_t) für die Starts δ_a, δ_b.
    """
    r = relaxation_rates_ld(g)
    t = np.asarray(t, dtype=float)
    if log:
        return abs(np.log(a / b)) * np.exp(-r["w1_log"] * t)
    return abs(a - b) * np.exp(-r["w1"] * t)


def total_variation_ld(g: LogDiffusionResetGenerator, a, b, t):
    """∫|p_t − p'_t| dx = 2e^{−λt} erf(|ln(a/b)| / (4√(Dt))) für Starts δ_a, δ_b, t > 0."""
    t = np.asarray(t, dtype=float)
    return 2 * np.exp(-g.reset_rate * t) * erf(abs(np.log(a / b)) / (4 * np.sqrt(g.D * t)))


def log_density_difference_ld(g: LogDiffusionResetGenerator, a, b, x, t):
    """p_t(x) − p'_t(x) für Starts δ_a, δ_b, t > 0: e^{−λt} mal Differenz zweier Gaußdichten."""
    x, t = np.asarray(x, dtype=float), np.asarray(t, dtype=float)
    s2 = 2 * g.D * t

    def gauss(start):
        return np.exp(-(x - np.log(start) - g.mu * t) ** 2 / (2 * s2)) / np.sqrt(2 * np.pi * s2)

    return np.exp(-g.reset_rate * t) * (gauss(a) - gauss(b))


def psi_distance_ld(g: LogDiffusionResetGenerator, a, b, t):
    """‖ψ_t − ψ'_t‖ in L²(dx) für Starts δ_a, δ_b, t > 0, mit p = e^{μ(x−x0)/2D} ψ.

    ‖·‖² = e^{−2Et}(8πDt)^{−1/2} (c_a² + c_b² − 2 c_a c_b e^{−Δ²/8Dt}),
    E = λ + μ²/4D, c = e^{−μ(x_start−x0)/2D}, Δ = ln(a/b).
    """
    t = np.asarray(t, dtype=float)
    xa, xb = np.log(a), np.log(b)
    ca, cb = (np.exp(-g.mu * (x - g.x0) / (2 * g.D)) for x in (xa, xb))
    sq = (ca - cb) ** 2 - 2 * ca * cb * np.expm1(-(xa - xb) ** 2 / (8 * g.D * t))
    E = relaxation_rates_ld(g)["psi"]
    return np.exp(-E * t) * np.sqrt(sq / np.sqrt(8 * np.pi * g.D * t))


# -- Schrödinger-Form und Grenzfall D → 0 ---------------------------------------

def schroedinger_potential(x, D: float, mu, gamma, dmu=0.0):
    """V(x) = μ(x)²/4D + μ'(x)/2 + γ(x) zu p = e^Φ ψ, Φ' = μ/2D.

    Parameters
    ----------
    x : array_like
        Auswertungspunkte.
    D : float
        Diffusionskonstante.
    mu, gamma, dmu : float or callable
        Drift, Verlustrate und Ableitung der Drift, als Konstante oder Funktion von x.
    """
    x = np.asarray(x, dtype=float)
    m, c, dm = (f(x) if callable(f) else f for f in (mu, gamma, dmu))
    return m ** 2 / (4 * D) + dm / 2 + c + np.zeros_like(x)


def w1_to_zero_diffusion(g: LogDiffusionResetGenerator) -> float:
    """W1(μ∞ mit D, μ∞ mit D = 0) in x = ln α, geschlossen. Führend 2D/(e·k) für D → 0.

    Auf der Driftseite von x0 vergleicht man die Überlebensfunktionen A e^{−ry}
    und e^{−ay}, y = |x − x0|, a = λ/k. Sie schneiden sich genau einmal. Auf der anderen
    Seite liegt nur Masse von μ_D.
    """
    a = g.reset_rate / g.k
    r, s = (g.r_plus, -g.r_minus) if g.sign < 0 else (-g.r_minus, g.r_plus)
    A = s / (r + s)
    y = np.log1p(r / s) / (a - r)                       # Schnittpunkt
    near = -np.expm1(-a * y) / a + A * np.expm1(-r * y) / r
    far = A * np.exp(-r * y) / r - np.exp(-a * y) / a
    return float(near + far + (1 - A) / s)
