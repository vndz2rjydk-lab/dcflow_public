"""Ergodizität: Ensemble- gegen Zeitmittel (Birkhoff), Korrelation, Kopplung.

Alle Funktionen arbeiten auf Arrays oder DiracMeasure. Sie kennen weder
Löser noch Generator. Exakte Referenzen werden als Zahlen oder Callables
übergeben.
"""
import numpy as np
from scipy.signal import welch

from dcflow.model.measures import DiracMeasure


# -- Mittelwerte und Fehler -------------------------------------------------

def ensemble_mean(values, axis=0):
    """Mittel und Standardfehler über unabhängige Trajektorien."""
    v = np.asarray(values, dtype=float)
    n = v.shape[axis]
    return v.mean(axis=axis), v.std(axis=axis, ddof=1) / np.sqrt(n)


def birkhoff_average(time_integrals, T):
    """A_T = (1/T) ∫_0^T f(α_s) ds aus exakten Zeitintegralen."""
    return np.asarray(time_integrals, dtype=float) / np.asarray(T, dtype=float)


def batch_means(path, n_batches: int = 32):
    """Zeitmittel eines äquidistant abgetasteten Pfades mit Batch-Means-Fehler.

    Die Batches müssen deutlich länger als τ_int sein. Dann sind die
    Batchmittel nahezu unabhängig.
    """
    x = np.asarray(path, dtype=float)
    m = x.size // n_batches
    b = x[: m * n_batches].reshape(n_batches, m).mean(axis=1)
    return float(b.mean()), float(b.std(ddof=1) / np.sqrt(n_batches))


def z_score(a, se_a, b, se_b=0.0):
    """(a − b) / sqrt(se_a² + se_b²)."""
    return float((a - b) / np.sqrt(se_a ** 2 + se_b ** 2))


# -- Maße -------------------------------------------------------------------

def occupation_measure(path) -> DiracMeasure:
    """Empirisches Aufenthaltsmaß (1/T)∫_0^T δ_{α_s} ds auf einem
    äquidistanten Gitter (Rechteckregel). Birkhoff im Maßraum."""
    x = np.asarray(path, dtype=float)
    return DiracMeasure(x, np.full(x.size, 1.0 / x.size))


def ensemble_measure(values) -> DiracMeasure:
    """Empirisches Ensemblemaß (1/N) Σ δ_{α_i(t)}."""
    x = np.asarray(values, dtype=float).ravel()
    return DiracMeasure(x, np.full(x.size, 1.0 / x.size))


def w1_to_cdf(mu: DiracMeasure, cdf, lo: float, hi: float) -> float:
    """W1 in der α-Koordinate gegen ein Maß mit bekannter Verteilungsfunktion.

    W1 = ∫_lo^hi |F_μ(a) − F(a)| da, exakt stückweise zwischen den Atomen
    (F_μ ist eine Treppe, F wird pro Stück mit 8-Punkt-Gauß integriert).
    Ohne Kammfehler der Referenz.

    F darf bei lo eine Potenzsingularität haben (F∞(a) = (a/α0)^{λ/k}).
    Das erste Stück [lo, x_(1)] wird deshalb geometrisch zu lo hin
    verfeinert (Halbierungen), sonst bleibt ein Quadraturfehler ~1e−4.

    Parameters
    ----------
    mu : DiracMeasure
        Empirisches Maß in 1D (wird normiert; Atome außerhalb [lo, hi] werden abgeschnitten).
    cdf : callable
        Vektorisierte Verteilungsfunktion F der Referenz, z. B. stationary_cdf.
    lo, hi : float
        Integrationsintervall, das beide Träger enthält (für das Modell [0, α0]).
    """
    mu = mu.normalized()
    order = np.argsort(mu.x)
    xs = np.clip(mu.x[order], lo, hi)
    Fs = np.cumsum(mu.w[order])
    edges = np.concatenate([[lo], xs, [hi]])
    level = np.concatenate([[0.0], Fs])                    # F_μ auf [edges_j, edges_j+1)
    nodes, weights = np.polynomial.legendre.leggauss(8)
    a, b = edges[:-1], edges[1:]
    # Erstes Stück [lo, b0] → [lo, lo+d·2^−m], …, [lo+d/2, lo+d]
    d = b[0] - lo
    g = lo + d * 2.0 ** -np.arange(60, -1, -1)            # aufsteigend bis b0
    a = np.concatenate([[lo], g[:-1], a[1:]])
    b = np.concatenate([g, b[1:]])
    level = np.concatenate([np.full(g.size, level[0]), level[1:]])
    h = 0.5 * (b - a)
    pts = (0.5 * (a + b))[:, None] + h[:, None] * nodes[None, :]
    vals = np.abs(level[:, None] - cdf(pts))
    return float(np.sum(h * (vals @ weights)))


# -- Kohärenz: zeitliche Korrelation ----------------------------------------

def autocorrelation(paths, max_lag: int, mean=None):
    """Normierte Autokorrelation C(τ)/C(0), gemittelt über Trajektorien.

    paths: (n_traj, n_t), äquidistant und bereits stationär (Burn-in entfernt).
    mean: bekannter stationärer Mittelwert. Sonst wird das Gesamtmittel benutzt.
    Rechnet per FFT, O(n log n) pro Trajektorie.

    Returns
    -------
    np.ndarray
        Korrelation für die Lags 0..max_lag (in Gitterschritten), Wert 1 bei Lag 0.
    """
    X = np.atleast_2d(np.asarray(paths, dtype=float))
    mu = X.mean() if mean is None else mean
    Y = X - mu
    n = Y.shape[1]
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    F = np.fft.rfft(Y, n=nfft, axis=1)
    acov = np.fft.irfft(F * np.conj(F), n=nfft, axis=1)[:, : max_lag + 1]
    acov = acov.mean(axis=0) / (n - np.arange(max_lag + 1))
    return acov / acov[0]


def integrated_autocorrelation_time(acf, dt: float, c: float = 5.0) -> float:
    """τ_int = ∫_0^W C(τ) dτ mit Sokals automatischem Fenster W ≥ c·τ_int(W)."""
    acf = np.asarray(acf, dtype=float)
    tau = dt * (np.cumsum(acf) - 0.5 * acf[0] - 0.5 * acf)   # Trapez bis Lag m
    lags = dt * np.arange(acf.size)
    ok = lags >= c * tau
    ok[0] = False                     # bei Lag 0 gilt 0 ≥ c·0 trivial
    m = int(np.argmax(ok)) if ok.any() else acf.size - 1
    return float(tau[m])


def power_spectrum(paths, dt: float, nperseg: int = 4096, mean=None):
    """Einseitige spektrale Leistungsdichte (Welch), gemittelt über Trajektorien.

    Für C(τ) = σ² e^{−γ|τ|} gilt S(f) = 4 σ² γ / (γ² + (2π f)²) (Lorentz).
    """
    X = np.atleast_2d(np.asarray(paths, dtype=float))
    mu = X.mean() if mean is None else mean
    f, S = welch(X - mu, fs=1.0 / dt, nperseg=min(nperseg, X.shape[1]),
                 detrend=False, axis=1)
    return f, S.mean(axis=0)


# -- Kohärenz: Kopplung -----------------------------------------------------

def coupling_statistics(paths_a, paths_b, tol: float = 0.0):
    """Synchrone Kopplung zweier Ensembles (gleiche Resetzeiten je Index).

    Liefert P(noch nicht verschmolzen)(t) und E|α_t − α'_t| mit Standardfehler.
    Die Kopplung ergibt W1(μ_t, μ'_t) ≤ E|α_t − α'_t|.
    """
    diff = np.asarray(paths_a, dtype=float) - np.asarray(paths_b, dtype=float)
    # (n_traj, n_t) in 1D, (n_traj, n_t, d) in R^d: euklidische Norm
    d = np.abs(diff) if diff.ndim <= 2 else np.linalg.norm(diff, axis=-1)
    p_apart = (d > tol).mean(axis=0)
    mean_d, se_d = ensemble_mean(d, axis=0)
    return p_apart, mean_d, se_d
