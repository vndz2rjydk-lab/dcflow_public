"""MMD auf R² zwischen Stichproben, Aufenthaltsmaßen und Gauß-Kämmen; komplexe ACF.

Kämme werden per Duck-Typing benutzt (m, v, w). Keine Kenntnis von Löser oder Generator.
"""
import numpy as np


class PlanarRFF:
    """MMD mit Gauß-Kern auf R² über zufällige Fourier-Merkmale e^{iW·x}/√n.

    Für einen Gauß-Kamm ist die Einbettung exakt seine charakteristische Funktion,
    Σ_j w_j e^{iW·m_j − v_j|W|²/2}, also ohne Stichprobenfehler. Anders als SphereRFF
    braucht der Kern endliche Punkte (keine Masse in ∞).

    Parameters
    ----------
    sigma : float, default 0.3
        Bandbreite des Kerns e^{−|x−y|²/2σ²}.
    n_features : int, default 128
        Zahl der Frequenzen W ~ N(0, σ^{-2} I).
    seed : int, default 0
        Gleicher Seed heißt gleicher Kern.
    """

    _CHUNK = 20_000

    def __init__(self, sigma: float = 0.3, n_features: int = 128, seed: int = 0):
        self.W = np.random.default_rng(seed).normal(0.0, 1.0 / sigma, size=(2, n_features))

    def _sum(self, x):
        return np.exp(1j * (x @ self.W)).sum(axis=0) / np.sqrt(self.W.shape[1])

    def embed_points(self, x) -> np.ndarray:
        """Einbettung des empirischen Maßes der Punkte x, Form (n, 2)."""
        x = np.asarray(x, dtype=float)
        return sum(self._sum(x[i:i + self._CHUNK])
                   for i in range(0, len(x), self._CHUNK)) / len(x)

    def embed_comb(self, c) -> np.ndarray:
        """Exakte Einbettung eines normierten Gauß-Kamms."""
        phase = np.exp(1j * (c.m @ self.W) - 0.5 * np.outer(c.v, np.sum(self.W ** 2, axis=0)))
        return c.w @ phase / c.w.sum() / np.sqrt(self.W.shape[1])

    @staticmethod
    def distance(a, b) -> float:
        """MMD zweier Einbettungen."""
        return float(np.linalg.norm(a - b))

    def occupation_mmd(self, path, n_checks, ref) -> np.ndarray:
        """MMD der Aufenthaltsmaße der ersten n Punkte gegen `ref`, für n in n_checks (aufsteigend)."""
        acc, pos, out = 0.0, 0, []
        for n in n_checks:
            for i in range(pos, n, self._CHUNK):
                acc = acc + self._sum(path[i:min(i + self._CHUNK, n)])
            pos = n
            out.append(self.distance(acc / n, ref))
        return np.array(out)


def complex_autocorrelation(paths, max_lag: int, mean) -> np.ndarray:
    """E[conj(z_0 − m)(z_τ − m)]/E|z − m|² für z = x1 + i x2, Lags 0..max_lag.

    paths hat Form (n_traj, n_t, 2), stationär und äquidistant. Für die Spirale ist das
    e^{(−λ−k+iω)τ}: der Betrag liefert die Rate, die Phase die Frequenz.
    """
    P = np.asarray(paths, dtype=float) - np.asarray(mean)
    z = P[..., 0] + 1j * P[..., 1]
    n = z.shape[1]
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    F = np.fft.fft(z, n=nfft, axis=1)
    c = np.fft.ifft(np.abs(F) ** 2, axis=1)[:, :max_lag + 1].mean(axis=0)
    c = c / (n - np.arange(max_lag + 1))
    return c / c[0].real
