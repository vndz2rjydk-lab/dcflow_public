"""Quantenmodell zum Drift-Reset-Prozess: gedämpfter Oszillator mit Reset.

    dρ/dt = iω[n, ρ] + 2k (a ρ a† − ½{n, ρ}) + λ (|φ0><φ0| Tr ρ − ρ),   n = a†a

Eine Mode in der Fock-Basis |0>, ..., |N−1>. k dämpft die Amplitude <a> (die
Energie fällt mit 2k), ω dreht sie, mit Rate λ wird der Zustand auf φ0 gesetzt.
Konvention: [a, a†] = 1, X = (a + a†)/2, Y = (a − a†)/(2i). Damit ist
<a> = <X> + i<Y> dieselbe Koordinate wie x1 + i x2 in model/planar.py, und das
Vakuum hat Var X = Var Y = 1/4.

Resetzustände:
- kohärent |α0>: ρ_t = ∫|z><z| dμ_t(z) mit dem klassischen Maß μ_t (2D-Modell),
- Fock |1> und Katze N±(|α0> ± |−α0>): kein klassisches Maß, Interferenz.

Exakte Referenzen (Endung _q) gelten für jedes φ0, wenn nicht anders angegeben.
"""
import numpy as np
from scipy.integrate import quad

from dcflow.model.measures import DiracMeasure
from dcflow.model.planar import LinearDriftResetGenerator2D


# -- Zustände und Operatoren --------------------------------------------------

def annihilation(N: int) -> np.ndarray:
    """Vernichter a in der Fock-Basis, a|n> = √n |n−1>, Form (N, N)."""
    return np.diag(np.sqrt(np.arange(1.0, N)), 1)


def fock_state(n: int, N: int) -> np.ndarray:
    """Fock-Zustand |n>, Form (N,)."""
    if not 0 <= n < N:
        raise ValueError("0 ≤ n < N verletzt")
    psi = np.zeros(N, dtype=complex)
    psi[n] = 1.0
    return psi


def _coherent_amplitudes(z, N):
    """e^{−|z|²/2} z^n/√n! für n < N, Form z.shape + (N,), ohne Normierung."""
    z = np.asarray(z, dtype=complex)
    ratio = z[..., None] / np.sqrt(np.arange(1.0, N))
    c = np.concatenate([np.ones(z.shape + (1,)), np.cumprod(ratio, axis=-1)], axis=-1)
    return c * np.exp(-0.5 * np.abs(z) ** 2)[..., None]


def coherent_state(alpha: complex, N: int, tol: float = 1e-10) -> np.ndarray:
    """Kohärenter Zustand |α>, Form (N,), normiert.

    Raises
    ------
    ValueError
        Falls außerhalb der Basis mehr als `tol` Wahrscheinlichkeit liegt.
    """
    c = _coherent_amplitudes(alpha, N)
    if 1.0 - np.sum(np.abs(c) ** 2) > tol:
        raise ValueError(f"N = {N} ist zu klein für |α| = {abs(alpha):.3g}")
    return c / np.linalg.norm(c)


def cat_state(alpha: complex, N: int, parity: int = 1) -> np.ndarray:
    """Katzenzustand N±(|α> ± |−α>), Form (N,); parity = +1 gerade, −1 ungerade."""
    if parity not in (-1, 1):
        raise ValueError("parity muss −1 oder +1 sein")
    if alpha == 0:
        raise ValueError("Katzenzustand braucht α ≠ 0")
    psi = coherent_state(alpha, N) + parity * coherent_state(-alpha, N)
    return psi / np.linalg.norm(psi)


def density(psi) -> np.ndarray:
    """Reiner Zustand als Dichteoperator |ψ><ψ|."""
    psi = np.asarray(psi, dtype=complex)
    return np.outer(psi, psi.conj())


def coherent_mixture(mu: DiracMeasure, N: int) -> np.ndarray:
    """ρ = Σ_i w_i |z_i><z_i| für ein Maß mit Atomen (Re z, Im z), Form (n, 2).

    μ ist die Glauber-Sudarshan-P-Darstellung von ρ.
    """
    if mu.dim != 2:
        raise ValueError("Atome müssen die Form (n, 2) haben")
    V = _coherent_amplitudes(mu.x[:, 0] + 1j * mu.x[:, 1], N)
    return (V.T * mu.w) @ V.conj()


# -- Generator ----------------------------------------------------------------

class QuantumResetGenerator:
    """Parameter des Lindblad-Generators mit Reset in einen reinen Zustand φ0.

    Kein `Generator` im Sinn von model/generators.py, weil es keinen Fluss auf
    Punkten gibt. `reset_rate` heißt aber gleich, deshalb liefert
    PDMPSimulator.resets dieselben Resetzeiten wie im klassischen Modell.

    Parameters
    ----------
    k : float
        Amplitudendämpfung k > 0 (Verlustrate der Quanten 2k<n>).
    omega : float
        Drehfrequenz ω.
    lam : float
        Resetrate λ > 0 (gespeichert als `reset_rate`).
    reset_state : array_like, Form (N,)
        φ0 in der Fock-Basis, wird normiert. N legt die Abschneidung fest.
    """

    def __init__(self, k: float, omega: float, lam: float, reset_state):
        phi = np.asarray(reset_state, dtype=complex)
        if k <= 0 or lam <= 0:
            raise ValueError("k und λ müssen positiv sein")
        if phi.ndim != 1 or phi.size < 2 or np.linalg.norm(phi) == 0:
            raise ValueError("reset_state: Vektor ≠ 0 der Länge N ≥ 2")
        self.k, self.omega, self.reset_rate = k, omega, lam
        self.reset_state = phi / np.linalg.norm(phi)

    @property
    def dim(self) -> int:
        """Dimension N der abgeschnittenen Fock-Basis."""
        return self.reset_state.size

    def classical(self, alpha0: complex) -> LinearDriftResetGenerator2D:
        """Klassisches 2D-Modell mit gleichem k, ω, λ und Resetpunkt α0."""
        return LinearDriftResetGenerator2D.spiral(
            self.k, self.omega, self.reset_rate, (np.real(alpha0), np.imag(alpha0)))


# -- Exakte Referenzen --------------------------------------------------------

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
    """<a>_t = <a>∞ + e^{(−λ−k+iω)t} (<a>_Start − <a>∞)."""
    a = stationary_amplitude_q(g)
    return a + np.exp((-g.reset_rate - g.k + 1j * g.omega) * np.asarray(t)) * (a_start - a)


def number_at_q(g: QuantumResetGenerator, n_start: float, t):
    """<n>_t = <n>∞ + e^{−(λ+2k)t} (<n>_Start − <n>∞)."""
    n = stationary_number_q(g)
    return n + np.exp(-(g.reset_rate + 2 * g.k) * np.asarray(t)) * (n_start - n)


def correlation_q(g: QuantumResetGenerator, tau):
    """<a†(0)a(τ)> − |<a>∞|² = e^{(−λ−k+iω)τ} (<n>∞ − |<a>∞|²), τ ≥ 0."""
    c0 = stationary_number_q(g) - abs(stationary_amplitude_q(g)) ** 2
    return c0 * np.exp((-g.reset_rate - g.k + 1j * g.omega) * np.asarray(tau))


def liouville_spectrum_q(g: QuantumResetGenerator) -> np.ndarray:
    """{0} und −λ − k(m+n) + iω(m−n), (m, n) ≠ (0, 0), für m, n < N; Form (N²,)."""
    m, n = np.meshgrid(np.arange(g.dim), np.arange(g.dim), indexing="ij")
    ev = -g.reset_rate - g.k * (m + n) + 1j * g.omega * (m - n)
    ev[0, 0] = 0.0
    return ev.ravel()


def damped_parity_q(g: QuantumResetGenerator, psi, t):
    """<(−1)^n> nach reiner Dämpfung (ohne Reset) über die Zeit t, Start ψ.

    Jedes Quant überlebt unabhängig mit Wahrscheinlichkeit η = e^{−2kt}, also
    <Π>_t = Σ_n |ψ_n|² (1 − 2η)^n. Für Katzen ergibt das
    cosh((1−2η)|α|²)/cosh|α|² (gerade) bzw. sinh/sinh (ungerade).
    """
    x = 1.0 - 2.0 * np.exp(-2 * g.k * np.asarray(t, dtype=float))
    return np.polynomial.polynomial.polyval(x, np.abs(np.asarray(psi)) ** 2)


def stationary_parity_q(g: QuantumResetGenerator) -> float:
    """<Π>∞ = ∫_0^∞ λe^{−λu} <Π>_u du (Start φ0), Substitution v = e^{−λu}."""
    p = np.abs(g.reset_state) ** 2
    r = 2 * g.k / g.reset_rate
    f = lambda v: np.polynomial.polynomial.polyval(1.0 - 2.0 * v ** r, p)
    return float(quad(f, 0.0, 1.0, epsabs=1e-12, epsrel=1e-12, limit=200)[0])


def coherent_trace_distance_q(g: QuantumResetGenerator, delta: complex, t):
    """‖ρ_t − ρ'_t‖_1 = 2e^{−λt} √(1 − exp(−|Δ|²e^{−2kt})) für zwei kohärente Starts.

    Übergang von Rate λ (früh, t < ln|Δ|/k) zu λ + k (spät).
    """
    t = np.asarray(t, dtype=float)
    return 2 * np.exp(-g.reset_rate * t) * np.sqrt(
        -np.expm1(-abs(delta) ** 2 * np.exp(-2 * g.k * t)))


def interference_factor_q(g: QuantumResetGenerator, alpha: complex, t):
    """Faktor e^{−2|α|²(1−η)}, η = e^{−2kt}, des Terms |α><−α| unter Dämpfung."""
    return np.exp(2 * abs(alpha) ** 2 * np.expm1(-2 * g.k * np.asarray(t, dtype=float)))
