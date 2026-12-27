"""Quantum model for the drift-reset process: damped oscillator with reset.

    dρ/dt = iω[n, ρ] + 2k (a ρ a† − ½{n, ρ}) + λ (|φ0><φ0| Tr ρ − ρ),   n = a†a

One mode in the Fock basis |0>, ..., |N−1>. k damps the amplitude <a> (the
energy decays at rate 2k), ω rotates it, and at rate λ the state is reset to φ0.
Convention: [a, a†] = 1, X = (a + a†)/2, Y = (a − a†)/(2i). Then
<a> = <X> + i<Y> is the same coordinate as x1 + i x2 in model/planar.py, and the
vacuum has Var X = Var Y = 1/4.

Reset states:
- coherent |α0>: ρ_t = ∫|z><z| dμ_t(z) with the classical measure μ_t (2D model),
- Fock |1> and cat N±(|α0> ± |−α0>): no classical measure, interference.

Exact references (suffix _q) hold for every φ0 unless stated otherwise.
"""
import numpy as np
from scipy.integrate import quad

from dcflow.model.measures import DiracMeasure
from dcflow.model.planar import LinearDriftResetGenerator2D


# -- States and operators -------------------------------------------------------

def annihilation(N: int) -> np.ndarray:
    """Annihilation operator a in the Fock basis, a|n> = √n |n−1>, shape (N, N)."""
    return np.diag(np.sqrt(np.arange(1.0, N)), 1)


def fock_state(n: int, N: int) -> np.ndarray:
    """Fock state |n>, shape (N,)."""
    if not 0 <= n < N:
        raise ValueError("0 ≤ n < N violated")
    psi = np.zeros(N, dtype=complex)
    psi[n] = 1.0
    return psi


def _coherent_amplitudes(z, N):
    """e^{−|z|²/2} z^n/√n! for n < N, shape z.shape + (N,), not normalized."""
    z = np.asarray(z, dtype=complex)
    ratio = z[..., None] / np.sqrt(np.arange(1.0, N))
    c = np.concatenate([np.ones(z.shape + (1,)), np.cumprod(ratio, axis=-1)], axis=-1)
    return c * np.exp(-0.5 * np.abs(z) ** 2)[..., None]


def coherent_state(alpha: complex, N: int, tol: float = 1e-10) -> np.ndarray:
    """Coherent state |α>, shape (N,), normalized.

    Raises
    ------
    ValueError
        If more than `tol` probability lies outside the basis.
    """
    c = _coherent_amplitudes(alpha, N)
    if 1.0 - np.sum(np.abs(c) ** 2) > tol:
        raise ValueError(f"N = {N} is too small for |α| = {abs(alpha):.3g}")
    return c / np.linalg.norm(c)


def cat_state(alpha: complex, N: int, parity: int = 1) -> np.ndarray:
    """Cat state N±(|α> ± |−α>), shape (N,); parity = +1 even, −1 odd."""
    if parity not in (-1, 1):
        raise ValueError("parity must be −1 or +1")
    if alpha == 0:
        raise ValueError("cat state requires α ≠ 0")
    psi = coherent_state(alpha, N) + parity * coherent_state(-alpha, N)
    return psi / np.linalg.norm(psi)


def density(psi) -> np.ndarray:
    """Pure state as density operator |ψ><ψ|."""
    psi = np.asarray(psi, dtype=complex)
    return np.outer(psi, psi.conj())


def coherent_mixture(mu: DiracMeasure, N: int) -> np.ndarray:
    """ρ = Σ_i w_i |z_i><z_i| for a measure with atoms (Re z, Im z), shape (n, 2).

    μ is the Glauber-Sudarshan P representation of ρ.
    """
    if mu.dim != 2:
        raise ValueError("atoms must have shape (n, 2)")
    V = _coherent_amplitudes(mu.x[:, 0] + 1j * mu.x[:, 1], N)
    return (V.T * mu.w) @ V.conj()


# -- Generator --------------------------------------------------------------------

class QuantumResetGenerator:
    """Parameters of the Lindblad generator with reset to a pure state φ0.

    Not a `Generator` in the sense of model/generators.py, because there is no flow on
    points. `reset_rate` has the same name, however, so
    PDMPSimulator.resets yields the same reset times as in the classical model.

    Parameters
    ----------
    k : float
        Amplitude damping k > 0 (loss rate of quanta 2k<n>).
    omega : float
        Rotation frequency ω.
    lam : float
        Reset rate λ > 0 (stored as `reset_rate`).
    reset_state : array_like, shape (N,)
        φ0 in the Fock basis, normalized on input. N sets the truncation.
    """

    def __init__(self, k: float, omega: float, lam: float, reset_state):
        phi = np.asarray(reset_state, dtype=complex)
        if k <= 0 or lam <= 0:
            raise ValueError("k and λ must be positive")
        if phi.ndim != 1 or phi.size < 2 or np.linalg.norm(phi) == 0:
            raise ValueError("reset_state: vector ≠ 0 of length N ≥ 2")
        self.k, self.omega, self.reset_rate = k, omega, lam
        self.reset_state = phi / np.linalg.norm(phi)

    @property
    def dim(self) -> int:
        """Dimension N of the truncated Fock basis."""
        return self.reset_state.size

    def classical(self, alpha0: complex) -> LinearDriftResetGenerator2D:
        """Classical 2D model with the same k, ω, λ and reset point α0."""
        return LinearDriftResetGenerator2D.spiral(
            self.k, self.omega, self.reset_rate, (np.real(alpha0), np.imag(alpha0)))


# -- Exact references -------------------------------------------------------------

def _amplitude(psi):
    return np.sum(psi[:-1].conj() * psi[1:] * np.sqrt(np.arange(1.0, psi.size)))


def stationary_amplitude_q(g: QuantumResetGenerator) -> complex:
    """<a>∞ = <a>_0 λ / (λ + k − iω)."""
    return complex(_amplitude(g.reset_state) * g.reset_rate
                   / (g.reset_rate + g.k - 1j * g.omega))


def stationary_number_q(g: QuantumResetGenerator) -> float:
    """<n>∞ = <n>_0 λ / (λ + 2k)."""
    n0 = np.arange(g.dim) @ np.abs(g.reset_state) ** 2
    return float(n0 * g.reset_rate / (g.reset_rate + 2 * g.k))


def amplitude_at_q(g: QuantumResetGenerator, a_start: complex, t):
    """<a>_t = <a>∞ + e^{(−λ−k+iω)t} (<a>_start − <a>∞)."""
    a = stationary_amplitude_q(g)
    return a + np.exp((-g.reset_rate - g.k + 1j * g.omega) * np.asarray(t)) * (a_start - a)


def number_at_q(g: QuantumResetGenerator, n_start: float, t):
    """<n>_t = <n>∞ + e^{−(λ+2k)t} (<n>_start − <n>∞)."""
    n = stationary_number_q(g)
    return n + np.exp(-(g.reset_rate + 2 * g.k) * np.asarray(t)) * (n_start - n)


def correlation_q(g: QuantumResetGenerator, tau):
    """<a†(0)a(τ)> − |<a>∞|² = e^{(−λ−k+iω)τ} (<n>∞ − |<a>∞|²), τ ≥ 0."""
    c0 = stationary_number_q(g) - abs(stationary_amplitude_q(g)) ** 2
    return c0 * np.exp((-g.reset_rate - g.k + 1j * g.omega) * np.asarray(tau))


def liouville_spectrum_q(g: QuantumResetGenerator) -> np.ndarray:
    """{0} and −λ − k(m+n) + iω(m−n), (m, n) ≠ (0, 0), for m, n < N; shape (N²,)."""
    m, n = np.meshgrid(np.arange(g.dim), np.arange(g.dim), indexing="ij")
    ev = -g.reset_rate - g.k * (m + n) + 1j * g.omega * (m - n)
    ev[0, 0] = 0.0
    return ev.ravel()


def damped_parity_q(g: QuantumResetGenerator, psi, t):
    """<(−1)^n> after pure damping (without reset) over the time t, starting from ψ.

    Each quantum survives independently with probability η = e^{−2kt}, so
    <Π>_t = Σ_n |ψ_n|² (1 − 2η)^n. For cats this gives
    cosh((1−2η)|α|²)/cosh|α|² (even) or sinh/sinh (odd).
    """
    x = 1.0 - 2.0 * np.exp(-2 * g.k * np.asarray(t, dtype=float))
    return np.polynomial.polynomial.polyval(x, np.abs(np.asarray(psi)) ** 2)


def stationary_parity_q(g: QuantumResetGenerator) -> float:
    """<Π>∞ = ∫_0^∞ λe^{−λu} <Π>_u du (start φ0), substitution v = e^{−λu}."""
    p = np.abs(g.reset_state) ** 2
    r = 2 * g.k / g.reset_rate
    f = lambda v: np.polynomial.polynomial.polyval(1.0 - 2.0 * v ** r, p)
    return float(quad(f, 0.0, 1.0, epsabs=1e-12, epsrel=1e-12, limit=200)[0])


def coherent_trace_distance_q(g: QuantumResetGenerator, delta: complex, t):
    """‖ρ_t − ρ'_t‖_1 = 2e^{−λt} √(1 − exp(−|Δ|²e^{−2kt})) for two coherent starts.

    Transition from rate λ (early, t < ln|Δ|/k) to λ + k (late).
    """
    t = np.asarray(t, dtype=float)
    return 2 * np.exp(-g.reset_rate * t) * np.sqrt(
        -np.expm1(-abs(delta) ** 2 * np.exp(-2 * g.k * t)))


def interference_factor_q(g: QuantumResetGenerator, alpha: complex, t):
    """Factor e^{−2|α|²(1−η)}, η = e^{−2kt}, of the term |α><−α| under damping."""
    return np.exp(2 * abs(alpha) ** 2 * np.expm1(-2 * g.k * np.asarray(t, dtype=float)))
