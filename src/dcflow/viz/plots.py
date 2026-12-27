"""Small Matplotlib helpers for distance curves and histograms of Dirac combs."""
import numpy as np
import matplotlib.pyplot as plt


def plot_decay(t, values, bound=None, label="", ax=None):
    """Distance against time, semi-logarithmic, optionally with a bound."""
    ax = ax or plt.gca()
    ax.semilogy(t, values, "o-", label=label)
    if bound is not None:
        ax.semilogy(t, bound, "--", label=f"bound {label}")
    ax.set_xlabel("t")
    ax.legend()
    return ax


def plot_snapshot(mu, bins=200, ax=None):
    """Histogram of a Dirac comb. Mass at ∞ is reported separately."""
    ax = ax or plt.gca()
    finite = np.isfinite(mu.x)
    ax.hist(mu.x[finite], bins=bins, weights=mu.w[finite])
    ax.set_xlabel("α")
    ax.set_ylabel("mass per bin")
    inf_mass = mu.w[~finite].sum()
    if inf_mass > 0:
        ax.set_title(f"mass at ∞: {inf_mass:.3g}")
    return ax
