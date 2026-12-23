"""Auswertung von Dichteoperatoren: Abstände, Phasenraumfunktionen, Parität.

Alle Funktionen arbeiten auf Matrizen in der Fock-Basis (oder DiracMeasure) und
kennen weder Löser noch Generator. Koordinaten: z = x + iy mit <a> = <X> + i<Y>.
"""
import numpy as np
from scipy.special import eval_genlaguerre, gammaln


def expectation(rho, O) -> complex:
    """Tr(ρ O)."""
    return complex(np.sum(np.asarray(rho) * np.asarray(O).T))


def state_defects(rho):
    """(|Tr ρ − 1|, kleinster Eigenwert, max|ρ − ρ†|)."""
    rho = np.asarray(rho)
    lowest = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))[0]
    return (float(abs(np.trace(rho) - 1)), float(lowest),
            float(np.abs(rho - rho.conj().T).max()))


# -- Abstände -----------------------------------------------------------------

def trace_distance(rho, sigma) -> float:
    """‖ρ − σ‖_1 = Σ|Eigenwerte| (ohne Faktor ½, Werte in [0, 2])."""
    d = np.asarray(rho) - np.asarray(sigma)
    return float(np.abs(np.linalg.eigvalsh(0.5 * (d + d.conj().T))).sum())


def hs_distance(rho, sigma) -> float:
    """Hilbert-Schmidt-Abstand ‖ρ − σ‖_HS."""
    return float(np.linalg.norm(np.asarray(rho) - np.asarray(sigma)))


def coherent_mmd(mu, nu) -> float:
    """MMD in R² mit Kern e^{−|z−w|²} (Gauß, σ = 1/√2) für DiracMeasure (n, 2).

    Wegen |<z|w>|² = e^{−|z−w|²} ist das genau ‖ρ_μ − ρ_ν‖_HS für
    ρ_μ = ∫|z><z| dμ(z). Kern auf R², nicht der auf S² aus SphereRFF.
    """
    x = np.concatenate([mu.x, nu.x])
    w = np.concatenate([mu.w, -nu.w])
    d2 = np.sum((x[:, None, :] - x[None, :, :]) ** 2, axis=-1)
    return float(np.sqrt(max(w @ np.exp(-d2) @ w, 0.0)))


def offdiagonal_norm(rho) -> float:
    """Σ_{m≠n} |ρ_mn|, Kohärenz bezüglich der Fock-Basis (0 für Fock-Mischungen)."""
    A = np.abs(np.asarray(rho))
    return float(A.sum() - np.trace(A))


# -- Phasenraum ---------------------------------------------------------------

def parity(rho) -> float:
    """<Π> = Σ_n (−1)^n ρ_nn."""
    p = np.diag(np.asarray(rho)).real
    return float(p[::2].sum() - p[1::2].sum())


def wigner_origin(rho) -> float:
    """W(0) = (2/π) <Π>."""
    return 2 / np.pi * parity(rho)


def wigner(rho, x, y) -> np.ndarray:
    """Wigner-Funktion W(x + iy), Form (len(y), len(x)), ∫W dx dy = Tr ρ.

    W(z) = (2/π) Tr(ρ D(2z) Π) mit den Laguerre-Matrixelementen von D. ρ muss
    hermitesch sein. Einträge |ρ_mn| < 1e−14 werden übersprungen.
    """
    rho = np.asarray(rho)
    X, Y = np.meshgrid(x, y)
    z2, r2 = 2 * (X + 1j * Y), 4 * (X ** 2 + Y ** 2)
    out = np.zeros(X.shape)
    for m in range(rho.shape[0]):
        for n in range(m, rho.shape[0]):
            if abs(rho[m, n]) < 1e-14:
                continue
            c = (-1) ** m * np.exp(0.5 * (gammaln(m + 1) - gammaln(n + 1)))
            term = (rho[m, n] * z2 ** (n - m)).real * eval_genlaguerre(m, n - m, r2)
            out += (1 if m == n else 2) * c * term
    return 2 / np.pi * np.exp(-0.5 * r2) * out


def husimi(rho, x, y) -> np.ndarray:
    """Husimi-Funktion Q(z) = <z|ρ|z>/π ≥ 0, Form (len(y), len(x))."""
    rho = np.asarray(rho)
    X, Y = np.meshgrid(x, y)
    z = (X + 1j * Y).ravel()
    ratio = z[:, None] / np.sqrt(np.arange(1.0, rho.shape[0]))
    V = np.concatenate([np.ones((z.size, 1)), np.cumprod(ratio, axis=1)], axis=1)
    V = V * np.exp(-0.5 * np.abs(z) ** 2)[:, None]
    return (np.einsum("pn,pn->p", V.conj() @ rho, V).real / np.pi).reshape(X.shape)


def husimi_marginals(rho, grid):
    """Randdichten von Q in x und y auf einem äquidistanten Gitter (für beide Achsen).

    Das Gitter muss Q im Wesentlichen enthalten (Breite von Q je Achse: ≥ 1/√2).
    """
    h = grid[1] - grid[0]
    Q = husimi(rho, grid, grid)
    return Q.sum(axis=0) * h, Q.sum(axis=1) * h


def husimi_w1(rho, sigma, grid):
    """W1 zwischen den Husimi-Randverteilungen, (W1 in x, W1 in y).

    W1 = ∫|F − G| auf dem Gitter. Für Zustände gleicher Spur.
    """
    h = grid[1] - grid[0]
    return tuple(float(np.abs(np.cumsum(p - q)).sum() * h ** 2)
                 for p, q in zip(husimi_marginals(rho, grid), husimi_marginals(sigma, grid)))
