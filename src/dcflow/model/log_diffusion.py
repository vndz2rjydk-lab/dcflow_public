"""Drift-reset model with diffusion in x = ln α: model and exact references.

Particle picture: dX = μ dt + √(2D) dW with μ = s·k, plus a jump to
x0 = ln α0 at rate λ. The density p(x) = α ρ(α) satisfies

    ∂_t p = −μ ∂_x p + D ∂_x² p − λ p + λ δ(x − x0).

With p = e^{μ(x−x0)/2D} ψ this becomes ∂_t ψ = −Hψ + λ δ(x − x0), H = −D ∂_x² + V,
V = μ²/4D + λ (Schrödinger equation in imaginary time).

For D → 0 all references reduce to those in model/generators.py. The measure μ∞
is the law of x0 + μU + √(2DU) Z with U ~ Exp(λ), in α a double
Pareto distribution on (0, ∞).
"""
import numpy as np
from scipy.special import erf


class LogDiffusionResetGenerator:
    """A f(x) = μ f'(x) + D f''(x) + λ (f(x0) − f(x)) in x = ln α, μ = s·k.

    Not a subclass of Generator: for D > 0 there is no deterministic
    flow `flow`. stationary_measure and SemiGroupEvolution therefore do not
    apply; use solvers/schroedinger.py and LogDiffusionSimulator instead.

    Parameters
    ----------
    k : float
        Drift rate k > 0.
    lam : float
        Reset rate λ > 0 (stored as `reset_rate`).
    alpha0 : float
        Reset point α0 > 0 (stored as `reset_point`, ln α0 as `x0`).
    D : float
        Diffusion constant D > 0 in x = ln α (multiplicative noise in α).
    sign : int, default −1
        Sign s of the drift.

    Attributes
    ----------
    mu : float
        Drift s·k in x.
    R : float
        √(μ² + 4Dλ).
    r_plus, r_minus : float
        Exponents of p∞: r₊ > 0 left of x0, r₋ < 0 right of x0.

    Raises
    ------
    ValueError
        For nonpositive parameters or `sign` not equal to ±1.
    """

    def __init__(self, k: float, lam: float, alpha0: float, D: float, sign: int = -1):
        if sign not in (-1, 1):
            raise ValueError("sign must be −1 or +1")
        if min(k, lam, alpha0, D) <= 0:
            raise ValueError("k, lam, alpha0 and D must be positive")
        self.k = k
        self.reset_rate = lam
        self.reset_point = alpha0
        self.D = D
        self.sign = sign
        self.mu = sign * k
        self.x0 = float(np.log(alpha0))
        self.R = float(np.sqrt(self.mu ** 2 + 4 * D * lam))
        # In each case the form without cancellation; r₊·|r₋| = λ/D.
        if self.mu < 0:
            self.r_minus = (self.mu - self.R) / (2 * D)
            self.r_plus = 2 * lam / (self.R - self.mu)
        else:
            self.r_plus = (self.mu + self.R) / (2 * D)
            self.r_minus = -2 * lam / (self.R + self.mu)

    def apply(self, f, df, d2f, x):
        """(A f)(x) in the variable x = ln α."""
        return (self.mu * df(x) + self.D * d2f(x)
                + self.reset_rate * (f(self.x0) - f(x)))


# -- Stationary measure ---------------------------------------------------------

def stationary_log_density_ld(g: LogDiffusionResetGenerator, x):
    """p∞(x) = (λ/R) e^{r±(x−x0)}, density of x = ln α (r₊ left, r₋ right of x0)."""
    d = np.asarray(x, dtype=float) - g.x0
    return g.reset_rate / g.R * np.exp(np.where(d < 0, g.r_plus, g.r_minus) * d)


def stationary_density_ld(g: LogDiffusionResetGenerator, a):
    """ρ∞(a) = p∞(ln a)/a for a > 0, 0 otherwise."""
    a = np.asarray(a, dtype=float)
    safe = np.where(a > 0, a, 1.0)
    return np.where(a > 0, stationary_log_density_ld(g, np.log(safe)) / safe, 0.0)


def stationary_log_cdf_ld(g: LogDiffusionResetGenerator, x):
    """Distribution function P∞(ln α ≤ x)."""
    d = np.asarray(x, dtype=float) - g.x0
    c = g.reset_rate / g.R
    left = c / g.r_plus * np.exp(g.r_plus * np.minimum(d, 0.0))
    right = 1.0 + c / g.r_minus * np.exp(g.r_minus * np.maximum(d, 0.0))
    return np.where(d < 0, left, right)


def stationary_cdf_ld(g: LogDiffusionResetGenerator, a):
    """Distribution function F∞(a) = P∞(α ≤ a), 0 for a ≤ 0."""
    a = np.asarray(a, dtype=float)
    safe = np.where(a > 0, a, 1.0)
    return np.where(a > 0, stationary_log_cdf_ld(g, np.log(safe)), 0.0)


def stationary_moment_ld(g: LogDiffusionResetGenerator, q: float = 1.0) -> float:
    """E∞[α^q] = α0^q λ / (λ − qμ − Dq²).

    Finite exactly for −r₊ < q < −r₋. These are the roots of the denominator,
    so the condition is equivalent to λ − qμ − Dq² > 0.

    Raises
    ------
    ValueError
        If the moment is not finite.
    """
    den = g.reset_rate - q * g.mu - g.D * q * q
    if den <= 0:
        raise ValueError(f"E∞[α^{q:g}] is infinite (λ − qμ − Dq² = {den:g} ≤ 0)")
    return g.reset_point ** q * g.reset_rate / den


def stationary_mean_ld(g: LogDiffusionResetGenerator) -> float:
    """E∞[α] = α0 λ/(λ − μ − D); for μ = −k finite if D < λ + k."""
    return stationary_moment_ld(g, 1.0)


def stationary_variance_ld(g: LogDiffusionResetGenerator) -> float:
    """Var∞[α]; for μ = −k finite if 4D < λ + 2k (otherwise ValueError)."""
    return stationary_moment_ld(g, 2.0) - stationary_mean_ld(g) ** 2


def stationary_log_mean_ld(g: LogDiffusionResetGenerator) -> float:
    """E∞[ln α] = x0 + μ/λ."""
    return g.x0 + g.mu / g.reset_rate


def stationary_log_variance_ld(g: LogDiffusionResetGenerator) -> float:
    """Var∞[ln α] = μ²/λ² + 2D/λ (always finite)."""
    return (g.mu / g.reset_rate) ** 2 + 2 * g.D / g.reset_rate


# -- Time-dependent references --------------------------------------------------

def relaxation_rates_ld(g: LogDiffusionResetGenerator) -> dict:
    """Relaxation rates per distance.

    Returns
    -------
    dict
        `tv`: λ. Bound 2e^{−λt}; for two Dirac starts a factor t^{−1/2} is added.
        `w1_log`: λ, W1 in x for two Dirac starts, exact.
        `w1`: λ − μ − D, W1 in α for two Dirac starts, exact. Negative means growth.
        `psi`: λ + μ²/4D = inf spec H, for ‖ψ‖ (times t^{−1/4}) and
        pointwise (times t^{−1/2}) for two Dirac starts.
    """
    lam = g.reset_rate
    return {"tv": lam, "w1_log": lam, "w1": lam - g.mu - g.D,
            "psi": lam + g.mu ** 2 / (4 * g.D)}


def mean_at_ld(g: LogDiffusionResetGenerator, a_init: float, t):
    """E[α_t] = e^{−ct} a + E∞[α](1 − e^{−ct}), c = λ − μ − D > 0 (otherwise ValueError)."""
    m = stationary_mean_ld(g)
    return m + (a_init - m) * np.exp(-relaxation_rates_ld(g)["w1"] * np.asarray(t, dtype=float))


def stationary_autocorrelation_ld(g: LogDiffusionResetGenerator, tau, log: bool = False):
    """Corr∞ of α (rate λ − μ − D) or, with log=True, of ln α (rate λ).

    For α the variance must be finite, otherwise ValueError.
    """
    return np.exp(-_acf_rate(g, log) * np.abs(np.asarray(tau, dtype=float)))


def integrated_autocorrelation_time_ld(g: LogDiffusionResetGenerator, log: bool = False) -> float:
    """τ_int = 1/(λ − μ − D) for α, 1/λ for ln α (log=True)."""
    return 1.0 / _acf_rate(g, log)


def _acf_rate(g, log):
    if log:
        return g.reset_rate
    stationary_moment_ld(g, 2.0)          # ValueError for infinite variance
    return relaxation_rates_ld(g)["w1"]


def coupling_distance_ld(g: LogDiffusionResetGenerator, a, b, t, log: bool = False):
    """E|α_t − α'_t| or (log=True) E|x_t − x'_t| under synchronous coupling.

    Synchronous means: same reset times and same Brownian path. Both paths
    stay ordered, so this is also W1(μ_t, μ'_t) for the starts δ_a, δ_b.
    """
    r = relaxation_rates_ld(g)
    t = np.asarray(t, dtype=float)
    if log:
        return abs(np.log(a / b)) * np.exp(-r["w1_log"] * t)
    return abs(a - b) * np.exp(-r["w1"] * t)


def total_variation_ld(g: LogDiffusionResetGenerator, a, b, t):
    """∫|p_t − p'_t| dx = 2e^{−λt} erf(|ln(a/b)| / (4√(Dt))) for starts δ_a, δ_b, t > 0."""
    t = np.asarray(t, dtype=float)
    return 2 * np.exp(-g.reset_rate * t) * erf(abs(np.log(a / b)) / (4 * np.sqrt(g.D * t)))


def log_density_difference_ld(g: LogDiffusionResetGenerator, a, b, x, t):
    """p_t(x) − p'_t(x) for starts δ_a, δ_b, t > 0: e^{−λt} times the difference of two Gaussian densities."""
    x, t = np.asarray(x, dtype=float), np.asarray(t, dtype=float)
    s2 = 2 * g.D * t

    def gauss(start):
        return np.exp(-(x - np.log(start) - g.mu * t) ** 2 / (2 * s2)) / np.sqrt(2 * np.pi * s2)

    return np.exp(-g.reset_rate * t) * (gauss(a) - gauss(b))


def psi_distance_ld(g: LogDiffusionResetGenerator, a, b, t):
    """‖ψ_t − ψ'_t‖ in L²(dx) for starts δ_a, δ_b, t > 0, with p = e^{μ(x−x0)/2D} ψ.

    ‖·‖² = e^{−2Et}(8πDt)^{−1/2} (c_a² + c_b² − 2 c_a c_b e^{−Δ²/8Dt}),
    E = λ + μ²/4D, c = e^{−μ(x_start−x0)/2D}, Δ = ln(a/b).
    """
    t = np.asarray(t, dtype=float)
    xa, xb = np.log(a), np.log(b)
    ca, cb = (np.exp(-g.mu * (x - g.x0) / (2 * g.D)) for x in (xa, xb))
    sq = (ca - cb) ** 2 - 2 * ca * cb * np.expm1(-(xa - xb) ** 2 / (8 * g.D * t))
    E = relaxation_rates_ld(g)["psi"]
    return np.exp(-E * t) * np.sqrt(sq / np.sqrt(8 * np.pi * g.D * t))


# -- Schrödinger form and the limit D → 0 ---------------------------------------

def schroedinger_potential(x, D: float, mu, gamma, dmu=0.0):
    """V(x) = μ(x)²/4D + μ'(x)/2 + γ(x) for p = e^Φ ψ, Φ' = μ/2D.

    Parameters
    ----------
    x : array_like
        Evaluation points.
    D : float
        Diffusion constant.
    mu, gamma, dmu : float or callable
        Drift, loss rate and derivative of the drift, as constants or functions of x.
    """
    x = np.asarray(x, dtype=float)
    m, c, dm = (f(x) if callable(f) else f for f in (mu, gamma, dmu))
    return m ** 2 / (4 * D) + dm / 2 + c + np.zeros_like(x)


def w1_to_zero_diffusion(g: LogDiffusionResetGenerator) -> float:
    """W1(μ∞ with D, μ∞ with D = 0) in x = ln α, closed form. Leading term 2D/(e·k) for D → 0.

    On the drift side of x0 one compares the survival functions A e^{−ry}
    and e^{−ay}, y = |x − x0|, a = λ/k. They intersect exactly once. On the other
    side there is only mass of μ_D.
    """
    a = g.reset_rate / g.k
    r, s = (g.r_plus, -g.r_minus) if g.sign < 0 else (-g.r_minus, g.r_plus)
    A = s / (r + s)
    y = np.log1p(r / s) / (a - r)                       # intersection point
    near = -np.expm1(-a * y) / a + A * np.expm1(-r * y) / r
    far = A * np.exp(-r * y) / r - np.exp(-a * y) / a
    return float(near + far + (1 - A) / s)
