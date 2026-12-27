"""Distances between measures: MMD (RKHS) and Wasserstein-1 on R̂ and R̂² ≅ S²."""
import numpy as np
from scipy.stats import wasserstein_distance


class Observables:
    """MMD in the RKHS and Wasserstein-1 between Dirac combs on R̂.

    The coordinate z = arctan(x) maps R̂ homeomorphically onto [−π/2, π/2],
    with ∞ ↦ π/2. The Gaussian kernel on z is bounded with k(z,z) = 1 and
    characteristic on R̂. W1 stays finite even when mass moves to ∞.
    The MMD values are V-statistics. For MC samples the estimator is
    slightly biased, O(1/N).

    Parameters
    ----------
    sigma : float, default 0.3
        Bandwidth of the Gaussian kernel k(z, z') = exp(−(z − z')² / 2σ²) in z = arctan x.
    chunk : int, default 2000
        Row block size of the kernel matrix (memory O(chunk · n)).
    """

    def __init__(self, sigma: float = 0.3, chunk: int = 2000):
        self.sigma = sigma
        self.chunk = chunk

    @staticmethod
    def _z(x):
        return np.arctan(x)

    def _pair(self, a, b):
        """Σ_ij a.w_i b.w_j k(z_i, z_j), in blocks to save memory."""
        za, zb = self._z(a.x), self._z(b.x)
        total = 0.0
        for i in range(0, za.size, self.chunk):
            d = za[i:i + self.chunk, None] - zb[None, :]
            K = np.exp(-0.5 * (d / self.sigma) ** 2)
            total += a.w[i:i + self.chunk] @ K @ b.w
        return total

    def mmd2(self, mu, nu):
        """Squared MMD ‖m_μ − m_ν‖²_H of the normalized measures (may be < 0 numerically)."""
        mu, nu = mu.normalized(), nu.normalized()
        return self._pair(mu, mu) - 2 * self._pair(mu, nu) + self._pair(nu, nu)

    def mmd(self, mu, nu) -> float:
        """MMD(μ, ν) = sqrt(max(mmd2, 0)) between two DiracMeasure (1D)."""
        return float(np.sqrt(max(self.mmd2(mu, nu), 0.0)))

    def wasserstein1(self, mu, nu) -> float:
        """W1 of the normalized measures in the coordinate z = arctan x (finite even with mass at ∞)."""
        mu, nu = mu.normalized(), nu.normalized()
        return float(wasserstein_distance(self._z(mu.x), self._z(nu.x), mu.w, nu.w))


# -- Distances without compactification ----------------------------------------

def wasserstein1_direct(mu, nu, transform=None) -> float:
    """W1 of the normalized measures directly in the coordinate of the atoms, without arctan.

    Parameters
    ----------
    mu, nu : DiracMeasure
        Measures in 1D with finite atoms.
    transform : callable, optional
        Change of coordinates before the comparison, e.g. np.log for W1 in x = ln α.
    """
    f = transform if transform is not None else (lambda a: a)
    return float(wasserstein_distance(f(mu.x), f(nu.x), mu.w, nu.w))


# -- R̂² ≅ S² ------------------------------------------------------------------

def to_riemann_sphere(x) -> np.ndarray:
    """Inverse stereographic projection R̂² → S² ⊂ R³, ∞ ↦ north pole (0, 0, 1).

    0 ↦ south pole, unit circle ↦ equator. Non-finite points count as ∞.
    """
    x = np.asarray(x, dtype=float)
    finite = np.all(np.isfinite(x), axis=-1)
    xs = np.where(finite[..., None], x, 0.0)
    r2 = np.sum(xs ** 2, axis=-1)
    z = np.concatenate([2 * xs, (r2 - 1)[..., None]], axis=-1) / (r2 + 1)[..., None]
    return np.where(finite[..., None], z, np.array([0.0, 0.0, 1.0]))


class SphereRFF:
    """MMD on R̂² with a Gaussian kernel on S² (after stereographic embedding),
    approximated by random Fourier features φ(z) = D^{-1/2}[cos Wz, sin Wz].

    k̃(z, z') = φ(z)·φ(z') = (1/D) Σ cos(w_j·(z − z')) is itself a positive
    definite kernel. The MMD with respect to k̃ is therefore exactly ‖m_μ − m_ν‖ in R^{2D}
    (no sampling bias from the features, just a different kernel).
    Advantage: embeddings are means, so occupation measures for all T cost O(n D).

    Parameters
    ----------
    sigma : float, default 0.3
        Bandwidth of the Gaussian kernel on S² ⊂ R³.
    n_features : int, default 512
        Number D of frequencies; the embedding has dimension 2D.
    seed : int, default 0
        Seed of the frequencies W ~ N(0, σ^{-2} I). The same seed means the same kernel.
    chunk : int, default 20_000
        Block size when embedding large measures.
    """

    def __init__(self, sigma: float = 0.3, n_features: int = 512, seed: int = 0,
                 chunk: int = 20_000):
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0.0, 1.0 / sigma, size=(3, n_features))
        self.D = n_features
        self.chunk = chunk

    def features(self, x) -> np.ndarray:
        """Features φ(x) after stereographic embedding, shape (..., 2D)."""
        P = to_riemann_sphere(x) @ self.W
        return np.concatenate([np.cos(P), np.sin(P)], axis=-1) / np.sqrt(self.D)

    def embed(self, mu) -> np.ndarray:
        """Kernel mean embedding m_μ = Σ_i w_i φ(x_i) of the normalized measure, shape (2D,)."""
        mu = mu.normalized()
        out = np.zeros(2 * self.D)
        for i in range(0, mu.w.size, self.chunk):
            out += mu.w[i:i + self.chunk] @ self.features(mu.x[i:i + self.chunk])
        return out

    def mmd(self, mu, nu) -> float:
        """‖m_μ − m_ν‖ for DiracMeasure with atoms of shape (n, 2)."""
        return float(np.linalg.norm(self.embed(mu) - self.embed(nu)))

    def occupation_mmd(self, path, n_checks, ref_embedding) -> np.ndarray:
        """MMD((1/n)Σ_{s<n} δ_{x_s}, ref) for every n in n_checks (ascending).

        path: (n_t, 2), equidistant. One cumulative sum over the features.
        """
        n_checks = np.asarray(n_checks, dtype=int)
        out = np.empty(n_checks.size)
        acc, pos, j = np.zeros(2 * self.D), 0, 0
        while j < n_checks.size:
            stop = min(pos + self.chunk, n_checks[j])
            acc += self.features(path[pos:stop]).sum(axis=0)
            pos = stop
            while j < n_checks.size and n_checks[j] == pos:
                out[j] = np.linalg.norm(acc / pos - ref_embedding)
                j += 1
        return out
