"""Generators of the drift-reset PDMP (1D), stationary measure and exact references.

A generator bundles everything that defines the model: the deterministic
flow φ_t, the reset rate λ and the reset point α0. Solvers (solvers/) and
experiments access the model only through this interface.
"""
from abc import ABC, abstractmethod
from dcflow.model.measures import DiracMeasure
from scipy.linalg import eigh_tridiagonal
import numpy as np


class Generator(ABC):
    """Generator of a Markov semigroup of PDMP type.

    Abstract interface: subclasses define the flow φ_t and
    set the attributes `reset_rate` (λ) and `reset_point` (α0 or x0).

    Attributes
    ----------
    reset_rate : float
        Rate λ > 0 of the Poisson process of resets.
    reset_point : float or np.ndarray
        Target of the reset (α0 in 1D, x0 with shape (2,) in 2D).
    """

    reset_rate: float    # λ
    reset_point: float   # α0

    @abstractmethod
    def flow(self, x, t):
        """Deterministic flow φ_t(x) between resets. ∞ stays ∞.

        Parameters
        ----------
        x : float or np.ndarray
            Starting point(s).
        t : float or np.ndarray
            Time(s) ≥ 0, broadcastable against x.
        """

    @abstractmethod
    def apply(self, f, df, x):
        """(A f)(x) for test functions f with α f'(α) → 0 at ∞.

        Parameters
        ----------
        f, df : callable
            Test function and its derivative (gradient in 2D).
        x : np.ndarray
            Evaluation points.
        """


class DriftResetGenerator(Generator):
    """A f(x) = s·k·x·f'(x) + λ·(f(α0) − f(x)),  s ∈ {−1, +1}.

    s = −1: the equation as written, support [0, α0].
    s = +1: Pareto variant, support [α0, ∞].

    Flow: φ_t(x) = x·e^{s k t}. The corresponding forward problem is
    ∂_t ρ = k ∂_α(αρ) − λρ + λ δ(α − α0) (for s = −1).

    Parameters
    ----------
    k : float
        Drift rate k > 0.
    lam : float
        Reset rate λ > 0 (stored as `reset_rate`).
    alpha0 : float
        Reset point α0 > 0 (stored as `reset_point`).
    sign : int, default −1
        Sign s of the drift: −1 (drift towards 0) or +1 (drift towards ∞).

    Raises
    ------
    ValueError
        If `sign` is not −1 or +1.
    """

    def __init__(self, k: float, lam: float, alpha0: float, sign: int = -1):
        if sign not in (-1, 1):
            raise ValueError("sign must be −1 or +1")
        self.k = k
        self.reset_rate = lam
        self.reset_point = alpha0
        self.sign = sign

    def flow(self, x, t):
        """φ_t(x) = x·e^{s k t}, elementwise with broadcasting over x and t."""
        return x * np.exp(self.sign * self.k * t)

    def apply(self, f, df, x):
        """(A f)(x) = s k x f'(x) + λ (f(α0) − f(x))."""
        lam, a0 = self.reset_rate, self.reset_point
        return self.sign * self.k * x * df(x) + lam * (f(a0) - f(x))

def _gauss_laguerre(n: int):
    """Gauss-Laguerre nodes and weights via Golub-Welsch.

    scipy.special.roots_laguerre evaluates L_n by recursion and overflows for
    large n (≳ 200) (weights inf/nan, all of them depending on the version). The
    Jacobi matrix (diagonal 2i+1, off-diagonal i) is stable, by contrast, and yields the nodes.

    Weights not as (first eigenvector component)²: that is only absolutely accurate (~1e−32),
    so for the far nodes (true weight ~e^{−x}) it is pure rounding noise. For
    unbounded integrands (moments of heavy tails, atoms ~e^{x/r}) this turns into
    nonsense. Instead the Christoffel formula w_j = 1/Σ_{m<n} L_m(x_j)² (L_m orthonormal
    with respect to e^{−x}), scaled logarithmically, hence relatively accurate. Underflowing weights
    (x ≳ 745) become 0.
    """
    i = np.arange(n, dtype=float)
    x = eigh_tridiagonal(2 * i + 1, i[1:], eigvals_only=True)
    return x, np.exp(_laguerre_log_weights(x, n))


def _laguerre_log_weights(x, n: int) -> np.ndarray:
    """ln w_j = −ln Σ_{m<n} L_m(x_j)², three-term recursion with rescaling against overflow."""
    x = np.asarray(x, dtype=float)
    p_prev = np.ones_like(x)
    if n == 1:
        return np.zeros_like(x)
    p = 1.0 - x
    S = p_prev ** 2 + p ** 2
    log_scale = np.zeros_like(x)          # true values = stored values · e^{log_scale}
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
    """μ∞ = ∫_0^∞ λ e^{−λu} δ_{φ_u(α0)} du via Gauss-Laguerre.

    Uses g.flow and is therefore correct for both signs
    (sign=+1 gives atoms at ∞ for large u). Works for every
    generator, including LinearDriftResetGenerator2D (atoms of shape (n, 2)).

    Parameters
    ----------
    g : Generator
        Model; uses `flow`, `reset_rate`, `reset_point`.
    n : int, default 200
        Number of Gauss-Laguerre nodes. Nodes with weight 0 (underflow) are
        dropped, so the result may have fewer than n atoms.

    Returns
    -------
    DiracMeasure
        Probability measure with atoms φ_{u_j}(α0), u_j = x_j / λ.
    """
    x, w = _gauss_laguerre(n)         # ∫ e^{−x} f(x) dx
    # The weights of the far nodes are ~e^{−x} < 1e−300, i.e. 0 in double precision.
    keep = w > 0
    x, w = x[keep], w[keep]
    u = x / g.reset_rate             # change to ∫ λ e^{−λu} f(u) du
    with np.errstate(over="ignore"):
        atoms = g.flow(g.reset_point, u)
    return DiracMeasure(atoms, w / w.sum())


# ---------------------------------------------------------------------------
# Exact references for sign = −1 (basic model).
# Under μ∞, α = α0·e^{−kU} with U ~ Exp(λ).
# ---------------------------------------------------------------------------

def _require_minus(g):
    if getattr(g, "sign", -1) != -1:
        raise ValueError("exact references only implemented for sign = −1")


def stationary_moment(g: DriftResetGenerator, p: float = 1.0) -> float:
    """E∞[α^p] = α0^p · λ / (λ + p k).

    Parameters
    ----------
    g : DriftResetGenerator
        Model with sign = −1 (otherwise ValueError).
    p : float, default 1.0
        Order of the moment (p > −λ/k).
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
    """F∞(a) = (a/α0)^{λ/k} on [0, α0]."""
    _require_minus(g)
    r = g.reset_rate / g.k
    q = np.clip(np.asarray(a, dtype=float) / g.reset_point, 0.0, 1.0)
    return q ** r


def stationary_density(g: DriftResetGenerator, a):
    """ρ∞(a) = (λ/k) α0^{−λ/k} a^{λ/k − 1} on (0, α0], 0 otherwise."""
    _require_minus(g)
    r = g.reset_rate / g.k
    a = np.asarray(a, dtype=float)
    inside = (a > 0) & (a <= g.reset_point)
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = r * g.reset_point ** (-r) * a ** (r - 1.0)
    return np.where(inside, rho, 0.0)


def stationary_autocorrelation(g: DriftResetGenerator, tau):
    """Corr∞(α_0, α_τ) = e^{−(λ+k)|τ|}.

    Derivation: E[α_τ | α_0 = a] = e^{−(λ+k)τ} a + const, hence
    Cov(α_0, α_τ) = e^{−(λ+k)τ} Var∞[α].
    """
    _require_minus(g)
    return np.exp(-(g.reset_rate + g.k) * np.abs(np.asarray(tau, dtype=float)))


def integrated_autocorrelation_time(g: DriftResetGenerator) -> float:
    """τ_int = ∫_0^∞ Corr(τ) dτ = 1/(λ+k).

    For the time average, Var[(1/T)∫_0^T α ds] ≈ 2 τ_int Var∞[α] / T.
    """
    _require_minus(g)
    return 1.0 / (g.reset_rate + g.k)
