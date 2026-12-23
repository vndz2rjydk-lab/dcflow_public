"""Euler-Sicht des Quantenmodells: Evolution von Dichteoperatoren ρ_0 ↦ ρ_t."""
import numpy as np
from scipy.special import binom

from dcflow.model.quantum import QuantumResetGenerator, annihilation, density


class LindbladSolver:
    """Löser für dρ/dt = L_D ρ + λ(|φ0><φ0| Tr ρ − ρ) ohne Zeitschrittfehler.

    Die Dämpfung E_t = e^{L_D t} ist in geschlossener Form bekannt (Kraus-Summe),
    alle Summanden haben dasselbe Vorzeichen wie die Einträge von ρ. ρ∞ folgt aus
    einer Rückwärtsrekursion längs der Nebendiagonalen. Damit gilt exakt
        e^{Lt} X = Tr(X) ρ∞ + e^{−λt} E_t(X − Tr(X) ρ∞).
    Dämpfung führt nur nach unten, der Abschneidefehler steckt deshalb allein in
    der Darstellung von φ0 und des Starts.

    Parameters
    ----------
    generator : QuantumResetGenerator
        Modell; `generator.dim` ist die Basisgröße N.
    """

    def __init__(self, generator: QuantumResetGenerator):
        self.g = generator
        m = np.arange(generator.dim)
        self._sqrt_binom = np.sqrt(binom(m[:, None] + m[None, :], m[None, :]))
        self._rho_inf = None

    def damp(self, X, t: float) -> np.ndarray:
        """E_t(X): nur Dämpfung und Drehung, ohne Reset. X beliebig, Form (N, N).

        E_t(X)_mn = e^{iω(m−n)t} η^{(m+n)/2} Σ_l √(C(m+l,l) C(n+l,l)) (1−η)^l X_{m+l,n+l},
        η = e^{−2kt}.
        """
        if t < 0:
            raise ValueError("t muss nichtnegativ sein")
        X = np.asarray(X, dtype=complex)
        N, q = self.g.dim, -np.expm1(-2 * self.g.k * t)
        out = np.zeros((N, N), dtype=complex)
        for l in range(N):
            b = self._sqrt_binom[:N - l, l]
            out[:N - l, :N - l] += q ** l * np.outer(b, b) * X[l:, l:]
        amp = np.exp((-self.g.k + 1j * self.g.omega) * t * np.arange(N))
        return amp[:, None] * out * amp.conj()[None, :]

    def stationary(self, source=None) -> np.ndarray:
        """ρ∞ = ∫_0^∞ λe^{−λu} E_u(source) du.

        Parameters
        ----------
        source : array_like, Form (N, N), optional
            Resetzustand als Dichteoperator. Standard |φ0><φ0|; ein gemischter
            Zustand (z. B. ½(|α0><α0| + |−α0><−α0|)) ist ebenfalls erlaubt.
        """
        if source is None:
            if self._rho_inf is None:
                self._rho_inf = self._solve_stationary(density(self.g.reset_state))
            return self._rho_inf.copy()
        return self._solve_stationary(np.asarray(source, dtype=complex))

    def _solve_stationary(self, S):
        """[λ + k(m+n) − iω(m−n)] ρ_mn = λ S_mn + 2k√((m+1)(n+1)) ρ_{m+1,n+1}."""
        g, N = self.g, self.g.dim
        n = np.arange(N)
        R = np.zeros((N + 1, N + 1), dtype=complex)
        for m in range(N - 1, -1, -1):
            gain = 2 * g.k * np.sqrt((m + 1.0) * (n + 1.0)) * R[m + 1, 1:]
            R[m, :N] = (g.reset_rate * S[m] + gain) / (
                g.reset_rate + g.k * (m + n) - 1j * g.omega * (m - n))
        return R[:N, :N]

    def evolve(self, X, t: float) -> np.ndarray:
        """e^{Lt} X. Linear in X; für einen Zustand ist das ρ_t mit Tr ρ_t = Tr ρ_0."""
        X = np.asarray(X, dtype=complex)
        fixed = np.trace(X) * self.stationary()
        return fixed + np.exp(-self.g.reset_rate * t) * self.damp(X - fixed, t)

    def liouvillian(self) -> np.ndarray:
        """L als N²×N²-Matrix auf zeilenweise gestapeltem ρ (nur für kleine N).

        Aus Operatorprodukten aufgebaut, unabhängig von `damp` und `stationary`.
        """
        g, N = self.g, self.g.dim
        a, I = annihilation(N), np.eye(N)
        n = np.diag(np.arange(float(N)))
        left, right = np.kron(n, I), np.kron(I, n)               # nρ, ρn
        L = (1j * g.omega * (left - right) - g.k * (left + right)
             + 2 * g.k * np.kron(a, a) - g.reset_rate * np.eye(N * N))
        return L + g.reset_rate * np.outer(density(g.reset_state).ravel(), I.ravel())

    def spectrum(self) -> np.ndarray:
        """Numerische Eigenwerte von L, Form (N²,). Aufwand O(N⁶), N ≲ 10.

        L ist stark nichtnormal; die Eigenwerte verlieren mit N schnell an Genauigkeit.
        """
        return np.linalg.eigvals(self.liouvillian())

    def correlation(self, taus) -> np.ndarray:
        """<a†(0)a(τ)> − |<a>∞|² im stationären Zustand über Quantenregression.

        C(τ) = Tr(a e^{Lτ}(ρ∞ a†)) − |<a>∞|², τ ≥ 0.
        """
        a, rho = annihilation(self.g.dim), self.stationary()
        X, mean = rho @ a.T, np.trace(a @ rho)
        return np.array([np.trace(a @ self.evolve(X, float(s)))
                         for s in np.atleast_1d(taus)]) - abs(mean) ** 2
