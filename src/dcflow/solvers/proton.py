"""Euler-Sicht des Protonmodells: Dichteoperatoren ρ_0 ↦ ρ_t im Doppelminimum."""
import numpy as np
from scipy.linalg import expm

from dcflow.model.proton import ProtonResetGenerator


class ProtonSolver:
    """Löser für Tunneln, Impulsstöße und Reset, ohne Zeitschrittfehler.

    Mit dem Generator M ohne Reset und E_t = e^{Mt} gilt wie in `LindbladSolver`
        ρ∞ = λ(λ − M)^{−1} φ0φ0†,   e^{Lt}X = Tr(X) ρ∞ + e^{−λt} E_t(X − Tr(X) ρ∞).
    M ist eine dichte N²×N²-Matrix auf zeilenweise gestapeltem ρ, gedacht für N ≲ 20.

    Parameters
    ----------
    generator : ProtonResetGenerator
        Modell mit N = generator.dim Niveaus.
    """

    def __init__(self, generator: ProtonResetGenerator):
        self.g = g = generator
        K, w = g.kick, g.omegas
        kicks = 0.5 * (np.kron(K, K.conj()) + np.kron(K.conj().T, K.T))
        self.M = (np.diag(-1j * np.subtract.outer(w, w).ravel())
                  + g.kick_rate * (kicks - np.eye(g.dim ** 2)))
        self._rho_inf = None

    def free(self, X, t: float) -> np.ndarray:
        """E_t(X): Tunneln und Stöße ohne Reset, Form (N, N)."""
        if t < 0:
            raise ValueError("t muss nichtnegativ sein")
        X = np.asarray(X, dtype=complex)
        return (expm(self.M * t) @ X.ravel()).reshape(X.shape)

    def stationary(self, source=None) -> np.ndarray:
        """ρ∞ für den Resetzustand φ0 oder einen gemischten Resetzustand `source` (N, N)."""
        if source is None:
            if self._rho_inf is None:
                phi = self.g.reset_state
                self._rho_inf = self.stationary(np.outer(phi, phi.conj()))
            return self._rho_inf.copy()
        S, lam = np.asarray(source, dtype=complex), self.g.reset_rate
        return np.linalg.solve(lam * np.eye(S.size) - self.M, lam * S.ravel()).reshape(S.shape)

    def evolve(self, X, t: float) -> np.ndarray:
        """e^{Lt} X, linear in X und spurerhaltend."""
        X = np.asarray(X, dtype=complex)
        fixed = np.trace(X) * self.stationary()
        return fixed + np.exp(-self.g.reset_rate * t) * self.free(X - fixed, t)

    def liouvillian(self) -> np.ndarray:
        """Voller Generator L mit Reset als N²×N²-Matrix."""
        N, phi = self.g.dim, self.g.reset_state
        reset = np.outer(np.outer(phi, phi.conj()).ravel(), np.eye(N).ravel())
        return self.M + self.g.reset_rate * (reset - np.eye(N * N))

    def spectrum(self) -> np.ndarray:
        """Eigenwerte von L, Form (N²,)."""
        return np.linalg.eigvals(self.liouvillian())

    def correlation(self, O, taus) -> np.ndarray:
        """Re<O(0)O(τ)> − <O>∞² im stationären Zustand (Quantenregression), τ ≥ 0."""
        O, rho = np.asarray(O, dtype=complex), self.stationary()
        mean = np.trace(O @ rho).real
        return np.array([np.trace(O @ self.evolve(rho @ O, float(s))).real
                         for s in np.atleast_1d(taus)]) - mean ** 2
