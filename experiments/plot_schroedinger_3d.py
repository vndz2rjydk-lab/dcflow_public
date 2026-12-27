# experiments/plot_schroedinger_3d.py
"""3D-Ansicht der Schrödinger-Lösung über (x, t), x = ln α, Start δ_{α0}.

Links die Dichte p(x, t), rechts dieselbe Lösung als ψ = e^{−Φ} p mit
∂_t ψ = −Hψ + λ δ(x − x0), H = −D ∂_x² + μ²/4D + λ (imaginäre Zeit, ψ reell).
p wandert mit der Drift nach links, ψ bleibt um x0 symmetrisch: die Drift steckt
nur noch in Φ = μ(x − x0)/2D und im konstanten Potential.

Beide Flächen werden getrennt gerechnet (p-Form und Eigenbasis von H), und gegen
die Duhamel-Formel bzw. gegeneinander geprüft.

Ausgabe: results/schroedinger_3d.png, results/schroedinger_3d.html
         (interaktiv, braucht plotly)
"""
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm, to_hex

from dcflow.model import log_diffusion as ld
from dcflow.model.measures import DiracMeasure
from dcflow.solvers.schroedinger import SchroedingerSolver

INK, INK2 = "#191919", "#666666"
# Je Fläche ein Farbton, hell → dunkel
BLUES = LinearSegmentedColormap.from_list("p", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
ORANGES = LinearSegmentedColormap.from_list("psi", ["#fde3d3", "#f9b48a", "#f47230", "#7a2900"])
GAMMA = 0.5             # Farbskala (z/max)^GAMMA, damit die flachen Teile sichtbar bleiben


def density_exact(g, x, t, n=4000):
    """p_t(x) für Start δ_{x0} nach Duhamel, Quadratur in s = √u (glatter Integrand)."""
    def gauss(u):
        return np.exp(-g.reset_rate * u - (x[:, None] - g.x0 - g.mu * u) ** 2 / (4 * g.D * u)
                      ) / np.sqrt(4 * np.pi * g.D * u)
    s = (np.arange(n) + 0.5) * np.sqrt(t) / n
    source = g.reset_rate * (gauss(s ** 2) * 2 * s).sum(axis=1) * np.sqrt(t) / n
    return gauss(np.array([t]))[:, 0] + source


def compute(g, t_min, t_p, t_psi, h, n_t):
    """Flächen (x, t, z, stationäres Profil) für p und ψ sowie die Prüffehler."""
    start = DiracMeasure(np.array([g.reset_point]), np.array([1.0]))

    # p-Form: Der Kasten muss die abwandernde Masse fassen
    spread = 6 * np.sqrt(2 * g.D * t_p)
    sp = SchroedingerSolver.from_generator(g, L1=g.k * t_p + spread, L2=g.k * t_p + spread, h=h)
    tp = np.linspace(t_min, t_p, n_t)
    p = sp.evolve_weights(sp.weights(start), tp) / h

    # ψ-Form: Abweichung von ψ∞ über die Eigenbasis von H, kleiner Kasten genügt
    sq = SchroedingerSolver.from_generator(g, L1=6.0, L2=6.0, h=h)
    tq = np.linspace(t_min, t_psi, n_t)
    w0, w_inf = sq.weights(start), sq.stationary_weights
    psi_inf = np.exp(-sq.Phi) * w_inf / h
    psi = psi_inf + sq.evolve_psi(w0 - w_inf, tq)

    near = np.abs(sq.x - g.x0) < 1.5
    back = np.exp(-sq.Phi[near]) * sq.evolve_weights(w0, tq[-1:])[0, near] / h
    errors = {"p gegen Duhamel": max(np.abs(p[i] - density_exact(g, sp.x, tp[i])).max()
                                     for i in (0, n_t // 2, n_t - 1)),
              "ψ gegen e^(−Φ) p": np.abs(psi[-1, near] - back).max()}
    return ((sp.x, tp, p, sp.stationary_weights / h), (sq.x, tq, psi, psi_inf)), errors


def crop(surface, lo, hi):
    x, t, z, inf = surface
    m = (x >= lo - 1e-9) & (x <= hi + 1e-9)
    return x[m], t, z[:, m], inf[m]


def plot_static(panels, path):
    """Beide Flächen nebeneinander als PNG. Die Zeit läuft auf den Betrachter zu."""
    fig = plt.figure(figsize=(16, 8))
    for i, (x, t, z, inf, cmap, title, zlabel, ridge) in enumerate(panels):
        ax = fig.add_subplot(1, 2, i + 1, projection="3d", computed_zorder=False)
        X, T = np.meshgrid(x, t)
        ax.plot_surface(X, T, z, cmap=cmap, norm=PowerNorm(GAMMA, 0, z.max()), rcount=200,
                        ccount=300, linewidth=0, antialiased=False, zorder=1)
        for j in np.linspace(0, t.size - 1, 13).round().astype(int):
            ax.plot(x, np.full_like(x, t[j]), z[j], color="white", lw=0.7, alpha=0.7, zorder=2)
        ax.plot(x, np.full_like(x, t[-1]), inf, color=INK, ls="--", lw=1.8, zorder=4,
                label="stationäres Profil (t → ∞)")
        if ridge is not None:
            ax.plot(ridge, t, np.zeros_like(t), color=INK2, lw=1.5, zorder=0,
                    label="Drift x0 − kt (am Boden)")
        ax.set(xlim=(x[0], x[-1]), ylim=(t[-1], t[0]), zlim=(0, z.max()))
        ax.set_xlabel("x = ln α", color=INK, labelpad=10)
        ax.set_ylabel("Zeit t", color=INK, labelpad=10)
        ax.set_zlabel(zlabel, color=INK, labelpad=6)
        ax.tick_params(colors=INK2, labelsize=8)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((1, 1, 1, 0))
            axis._axinfo["grid"].update(color="#e5e5e5", linewidth=0.6)
        ax.set_box_aspect((1.4, 1.2, 0.8), zoom=0.95)
        ax.view_init(elev=30, azim=-62)
        ax.set_title(title, fontsize=13, color=INK)
        ax.legend(loc="upper left", fontsize=9, frameon=False)
    fig.subplots_adjust(left=0.01, right=0.96, bottom=0.04, top=0.92, wspace=0.06)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Bild: {path}")


def plot_interactive(panels, path):
    """Beide Flächen als drehbare, eigenständige HTML-Datei (plotly.js eingebettet)."""
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        print(f"plotly nicht installiert, {path} übersprungen (pip install plotly)")
        return
    fig = make_subplots(rows=1, cols=2, specs=[[{"type": "surface"}] * 2],
                        horizontal_spacing=0.02, subplot_titles=[q[5] for q in panels])
    for i, (x, t, z, inf, cmap, _, zlabel, ridge) in enumerate(panels):
        # plotly kennt keine PowerNorm: Stützstellen der Farbskala entsprechend verzerren
        v = np.linspace(0, 1, 33)
        scale = [[float(a), to_hex(cmap(a ** GAMMA))] for a in v ** 2]
        fig.add_trace(go.Surface(
            x=x, y=t, z=z, colorscale=scale, cmin=0, cmax=float(z.max()), showscale=False,
            contours=dict(y=dict(show=True, start=float(t[0]), end=float(t[-1]),
                                 size=float((t[-1] - t[0]) / 12), color="white", width=1)),
            lighting=dict(ambient=0.65, diffuse=0.6, specular=0.2, roughness=0.6),
            hovertemplate=f"x=%{{x:.2f}}<br>t=%{{y:.2f}}<br>{zlabel}=%{{z:.4f}}<extra></extra>",
        ), row=1, col=i + 1)
        fig.add_trace(go.Scatter3d(
            x=x, y=np.full_like(x, t[-1]), z=inf, mode="lines", hoverinfo="skip",
            line=dict(color=INK, width=5, dash="dash"), showlegend=i == 0,
            name="stationäres Profil (t → ∞)"), row=1, col=i + 1)
        if ridge is not None:
            fig.add_trace(go.Scatter3d(
                x=ridge, y=t, z=np.zeros_like(t), mode="lines", hoverinfo="skip",
                line=dict(color=INK2, width=4), name="Drift x0 − kt (am Boden)"),
                row=1, col=i + 1)
        grid = dict(showbackground=False, gridcolor="#e5e5e5", color=INK2)
        fig.update_scenes(
            xaxis=dict(title="x = ln α", range=[x[0], x[-1]], **grid),
            yaxis=dict(title="Zeit t", range=[t[-1], t[0]], **grid),
            zaxis=dict(title=zlabel, range=[0, float(z.max())], **grid),
            aspectmode="manual", aspectratio=dict(x=1.4, y=1.2, z=0.8),
            camera=dict(eye=dict(x=0.85, y=-1.6, z=1.05)), row=1, col=i + 1)
    fig.update_layout(paper_bgcolor="white", font=dict(color=INK),
                      legend=dict(x=0.5, y=0.0, xanchor="center", orientation="h"),
                      margin=dict(l=0, r=0, t=50, b=30))
    fig.write_html(path, include_plotlyjs=True, full_html=True,
                   config=dict(scrollZoom=True, displaylogo=False))
    print(f"interaktive Ansicht: {path}")


def main(k=1.0, lam=0.5, alpha0=1.0, D=0.1, t_min=0.2, t_p=8.0, t_psi=2.0, h=0.02, n_t=120):
    os.makedirs("results", exist_ok=True)
    g = ld.LogDiffusionResetGenerator(k, lam, alpha0, D)
    (sp, sq), errors = compute(g, t_min, t_p, t_psi, h, n_t)
    for name, e in errors.items():
        print(f"max. Abweichung {name}: {e:.1e}")
    par = f"k={k:g}, λ={lam:g}, α0={alpha0:g}, D={D:g}, ab t={t_min:g}"
    panels = [
        (*crop(sp, g.x0 - k * t_p, g.x0 + 1.5), BLUES,
         f"Dichte p(x,t): wandert mit der Drift\n{par}", "p", g.x0 + g.mu * sp[1]),
        (*crop(sq, g.x0 - 1.5, g.x0 + 1.5), ORANGES,
         f"Schrödinger-Form ψ(x,t): symmetrisch um x0\n{par}", "ψ", None)]
    plot_static(panels, "results/schroedinger_3d.png")
    plot_interactive([(*q[:5], q[5].replace("\n", "<br>"), *q[6:]) for q in panels],
                     "results/schroedinger_3d.html")


if __name__ == "__main__":
    main()
