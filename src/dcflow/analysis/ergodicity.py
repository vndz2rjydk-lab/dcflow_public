"""Ergodicity: ensemble versus time averages (Birkhoff), correlation, coupling.

All functions work on arrays or DiracMeasure. They know neither
solvers nor generators. Exact references are passed in as numbers or callables.
"""
import numpy as np
from scipy.signal import welch

from dcflow.model.measures import DiracMeasure


# -- Means and errors ---------------------------------------------------------

def ensemble_mean(values, axis=0):
    """Mean and standard error over independent trajectories."""
    v = np.asarray(values, dtype=float)
    n = v.shape[axis]
    return v.mean(axis=axis), v.std(axis=axis, ddof=1) / np.sqrt(n)


def birkhoff_average(time_integrals, T):
    """A_T = (1/T) ∫_0^T f(α_s) ds from exact time integrals."""
    return np.asarray(time_integrals, dtype=float) / np.asarray(T, dtype=float)


def batch_means(path, n_batches: int = 32):
    """Time average of an equidistantly sampled path with batch-means error.

    The batches must be much longer than τ_int. Then the
    batch means are nearly independent.
    """
    x = np.asarray(path, dtype=float)
    m = x.size // n_batches
    b = x[: m * n_batches].reshape(n_batches, m).mean(axis=1)
    return float(b.mean()), float(b.std(ddof=1) / np.sqrt(n_batches))


def z_score(a, se_a, b, se_b=0.0):
    """(a − b) / sqrt(se_a² + se_b²)."""
    return float((a - b) / np.sqrt(se_a ** 2 + se_b ** 2))


# -- Measures -------------------------------------------------------------------

def occupation_measure(path) -> DiracMeasure:
    """Empirical occupation measure (1/T)∫_0^T δ_{α_s} ds on an
    equidistant grid (rectangle rule). Birkhoff in measure space."""
    x = np.asarray(path, dtype=float)
    return DiracMeasure(x, np.full(x.size, 1.0 / x.size))


def ensemble_measure(values) -> DiracMeasure:
    """Empirical ensemble measure (1/N) Σ δ_{α_i(t)}."""
    x = np.asarray(values, dtype=float).ravel()
    return DiracMeasure(x, np.full(x.size, 1.0 / x.size))


def w1_to_cdf(mu: DiracMeasure, cdf, lo: float, hi: float) -> float:
    """W1 in the α coordinate against a measure with known distribution function.

    W1 = ∫_lo^hi |F_μ(a) − F(a)| da, exact piecewise between the atoms
    (F_μ is a staircase, F is integrated per piece with 8-point Gauss).
    No comb error of the reference.

    F may have a power singularity at lo (F∞(a) = (a/α0)^{λ/k}).
    The first piece [lo, x_(1)] is therefore refined geometrically towards lo
    (bisections); otherwise a quadrature error of ~1e−4 remains.

    Parameters
    ----------
    mu : DiracMeasure
        Empirical measure in 1D (normalized; atoms outside [lo, hi] are clipped).
    cdf : callable
        Vectorized distribution function F of the reference, e.g. stationary_cdf.
    lo, hi : float
        Integration interval containing both supports (for the model [0, α0]).
    """
    mu = mu.normalized()
    order = np.argsort(mu.x)
    xs = np.clip(mu.x[order], lo, hi)
    Fs = np.cumsum(mu.w[order])
    edges = np.concatenate([[lo], xs, [hi]])
    level = np.concatenate([[0.0], Fs])                    # F_μ on [edges_j, edges_j+1)
    nodes, weights = np.polynomial.legendre.leggauss(8)
    a, b = edges[:-1], edges[1:]
    # First piece [lo, b0] → [lo, lo+d·2^−m], …, [lo+d/2, lo+d]
    d = b[0] - lo
    g = lo + d * 2.0 ** -np.arange(60, -1, -1)            # ascending up to b0
    a = np.concatenate([[lo], g[:-1], a[1:]])
    b = np.concatenate([g, b[1:]])
    level = np.concatenate([np.full(g.size, level[0]), level[1:]])
    h = 0.5 * (b - a)
    pts = (0.5 * (a + b))[:, None] + h[:, None] * nodes[None, :]
    vals = np.abs(level[:, None] - cdf(pts))
    return float(np.sum(h * (vals @ weights)))


# -- Coherence: temporal correlation ---------------------------------------------

def autocorrelation(paths, max_lag: int, mean=None):
    """Normalized autocorrelation C(τ)/C(0), averaged over trajectories.

    paths: (n_traj, n_t), equidistant and already stationary (burn-in removed).
    mean: known stationary mean. Otherwise the overall mean is used.
    Computed via FFT, O(n log n) per trajectory.

    Returns
    -------
    np.ndarray
        Correlation for the lags 0..max_lag (in grid steps), value 1 at lag 0.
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
    """τ_int = ∫_0^W C(τ) dτ with Sokal's automatic window W ≥ c·τ_int(W)."""
    acf = np.asarray(acf, dtype=float)
    tau = dt * (np.cumsum(acf) - 0.5 * acf[0] - 0.5 * acf)   # trapezoid up to lag m
    lags = dt * np.arange(acf.size)
    ok = lags >= c * tau
    ok[0] = False                     # at lag 0, 0 ≥ c·0 holds trivially
    m = int(np.argmax(ok)) if ok.any() else acf.size - 1
    return float(tau[m])


def power_spectrum(paths, dt: float, nperseg: int = 4096, mean=None):
    """One-sided power spectral density (Welch), averaged over trajectories.

    For C(τ) = σ² e^{−γ|τ|}, S(f) = 4 σ² γ / (γ² + (2π f)²) (Lorentzian).
    """
    X = np.atleast_2d(np.asarray(paths, dtype=float))
    mu = X.mean() if mean is None else mean
    f, S = welch(X - mu, fs=1.0 / dt, nperseg=min(nperseg, X.shape[1]),
                 detrend=False, axis=1)
    return f, S.mean(axis=0)


# -- Coherence: coupling ------------------------------------------------------------

def coupling_statistics(paths_a, paths_b, tol: float = 0.0):
    """Synchronous coupling of two ensembles (same reset times per index).

    Returns P(not yet merged)(t) and E|α_t − α'_t| with standard error.
    The coupling gives W1(μ_t, μ'_t) ≤ E|α_t − α'_t|.
    """
    diff = np.asarray(paths_a, dtype=float) - np.asarray(paths_b, dtype=float)
    # (n_traj, n_t) in 1D, (n_traj, n_t, d) in R^d: Euclidean norm
    d = np.abs(diff) if diff.ndim <= 2 else np.linalg.norm(diff, axis=-1)
    p_apart = (d > tol).mean(axis=0)
    mean_d, se_d = ensemble_mean(d, axis=0)
    return p_apart, mean_d, se_d
