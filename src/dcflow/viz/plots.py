"""Kleine Matplotlib-Helfer für Abstandskurven und Histogramme von Dirac-Kämmen."""
import numpy as np
import matplotlib.pyplot as plt


def plot_decay(t, values, bound=None, label="", ax=None):
    """Abstand gegen Zeit, halblogarithmisch, optional mit Schranke."""
    ax = ax or plt.gca()
    ax.semilogy(t, values, "o-", label=label)
    if bound is not None:
        ax.semilogy(t, bound, "--", label=f"Schranke {label}")
    ax.set_xlabel("t")
    ax.legend()
    return ax


def plot_snapshot(mu, bins=200, ax=None):
    """Histogramm eines Dirac-Kamms. Masse bei ∞ wird separat ausgewiesen."""
    ax = ax or plt.gca()
    finite = np.isfinite(mu.x)
    ax.hist(mu.x[finite], bins=bins, weights=mu.w[finite])
    ax.set_xlabel("α")
    ax.set_ylabel("Masse pro Bin")
    inf_mass = mu.w[~finite].sum()
    if inf_mass > 0:
        ax.set_title(f"Masse bei ∞: {inf_mass:.3g}")
    return ax
