"""Finite Dirac measures (Dirac combs) as the common data type of all layers."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class DiracMeasure:
    """Finite Dirac mixture μ = Σ_i w_i δ_{x_i} on R̂ = R ∪ {∞}
    (x with shape (n,)) or on R̂^d (x with shape (n, d), atoms as rows).

    The point ∞ is stored as np.inf.

    Central data type of the project: solvers produce DiracMeasure,
    analysis functions (MMD, W1, occupation measure) consume it.
    Immutable (frozen); inputs are converted to float arrays.

    Parameters
    ----------
    x : np.ndarray
        Atom positions, shape (n,) in 1D or (n, d) in R^d. May contain np.inf.
    w : np.ndarray
        Nonnegative weights, shape (n,). Their sum is the mass and need not be 1.

    Raises
    ------
    ValueError
        For wrong shapes or negative weights.

    Examples
    --------
    >>> mu = DiracMeasure(np.array([1.0, 0.5]), np.array([0.25, 0.75]))
    >>> mu.mass, mu.integrate(lambda a: a)
    (1.0, 0.625)
    """
    x: np.ndarray
    w: np.ndarray

    def __post_init__(self):
        x = np.asarray(self.x, dtype=float)
        w = np.asarray(self.w, dtype=float)
        if x.ndim not in (1, 2) or w.ndim != 1 or x.shape[0] != w.shape[0]:
            raise ValueError("x: (n,) or (n, d), w: (n,) with the same n")
        if np.any(w < 0):
            raise ValueError("weights must be nonnegative")
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "w", w)

    @property
    def dim(self) -> int:
        """Space dimension d (1 for atoms of shape (n,))."""
        return 1 if self.x.ndim == 1 else self.x.shape[1]

    @property
    def mass(self) -> float:
        """Total mass M = Σ_i w_i = ⟨μ, 1⟩."""
        return float(self.w.sum())

    def normalized(self) -> "DiracMeasure":
        """Probability measure μ / M (same atoms, weights divided by the mass)."""
        return DiracMeasure(self.x, self.w / self.mass)

    def integrate(self, f) -> float:
        """∫ f dμ for f ∈ C(R̂), e.g. f(x) = 1/(1+x²) with f(∞) = 0.

        Parameters
        ----------
        f : callable
            Vectorized test function, applied to the whole atom array x.
            Must be defined at np.inf if there are atoms at ∞.

        Returns
        -------
        float
            The pairing ⟨μ, f⟩ = Σ_i w_i f(x_i).
        """
        return float(np.sum(self.w * f(self.x)))
