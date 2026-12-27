# experiments/tsallis_sphere_3d.py
"""Interaktive 3D-Ansicht der Maßentwicklung des Tsallis-Modells auf der Riemann-Sphäre.

Gleiche Darstellung wie yosida_planar_sphere_3d.py und planar_diffusion_sphere_3d.py
(Kerneinbettung auf S², Zeitregler, Relief, Beispielbahn), hier für die an die ALICE-Daten
angepassten Modelle aus docs/tsallis.md (Parameter aus Lauf 3, „full syst.“, ρ = 0.5):

- Tsallis (eine Phase): AffineDriftResetGenerator, Drift k(E + c), Reset nach E = 0.
  μ∞ ist exakt eine q-Exponentialverteilung.
- λ wechselt: ModulatedAffineGenerator mit zwei Regimen (hart/weich), Markov-Umgebung.

Ebene: Transversalimpuls p_T ∈ R² (GeV) ≅ S² (inverse stereographische Projektion), Südpol
p_T = 0 (Reset), Nordpol p_T = ∞. Das Modell lebt auf E = m_T − m ≥ 0; gezeigt wird das Bildmaß
unter E ↦ p_T = √(E(E + 2m)). Nach jedem Reset startet das Teilchen in einer gleichverteilten
Richtung (Azimut aus dem Strom spawn_key=(i, 7)); das Maß ist deshalb drehsymmetrisch.

Rechnung (Dirac-Kämme):
- eine Phase: μ_t exakt als Duhamel-Kamm (SemiGroupEvolution, Quadratur);
- λ wechselt: μ_t als Lagrange-Ensemble (ModulatedPDMPSimulator, exakte Bahnen, n Teilchen),
  für endliche Zeiten gibt es keine geschlossene Form;
- t = ∞: exakte Verteilung, die Überlebensfunktion P∞(E > e) zellweise auf das Kugelgitter
  verteilt (ein Gauß-Laguerre-Kamm hat bei p_T → 0 Knotenabstände über der Kernbreite und
  erschiene als Ringe; er dient nur als Kontrolle).
„ohne Reset“ ist exakt: e^{−λt} bzw. π exp(t(Q − Λ)) 1.
Zeit in Einheiten 1/k: die Spektren bestimmen nur Verhältnisse λ/k, nicht k.

Kontrollen vor dem Schreiben (RuntimeError bei Verletzung): Masse jedes Bildes, Konvergenz
gegen μ∞ (MMD(t_max) ≤ 0.1 MMD(0)), Gauß-Laguerre-Kamm von μ∞ gegen das exakte Moment E[α + c],
Lagrange-Ensemble gegen Duhamel-Kamm (eine Phase).

Ausgabe: results/tsallis_sphere_3d.html (läuft offline, braucht plotly zum Erzeugen) und
results/tsallis_sphere_3d_summary.txt (Kontrollen). CI: .github/workflows/tsallis_sphere.yml.
Ausführen: python experiments/tsallis_sphere_3d.py (aus dem Projektwurzelverzeichnis)
"""
import base64
import json
import os

import numpy as np
from scipy.linalg import expm

from dcflow.model.generators import stationary_measure
from dcflow.model.measures import DiracMeasure
from dcflow.model.tsallis import (
    AffineDriftResetGenerator, stationary_measure_modulated, stationary_shifted_moment_affine,
    stationary_shifted_moment_modulated, stationary_survival_affine, stationary_survival_modulated,
)
from dcflow.solvers.semigroup import SemiGroupEvolution
from dcflow.solvers.trajectories import ModulatedPDMPSimulator, PDMPSimulator
from dcflow.analysis.spectra import M_PROTON

from ergodicity_2d import _KEYBOARD_JS
from planar_diffusion_sphere_3d import (
    _PAGE, C1, GAMMA, INK, INK2, SphereEmbedding, angles_json, figure,
)
from tsallis_modulated import m2_generator, m2_knee

RADII_PT = (0.5, 1.0, 2.0, 5.0, 10.0)   # Gradnetz in GeV

# Angepasste Parameter (docs/tsallis.md §6.3, full syst., ρ = 0.5), k = 1
MODELS = [
    ("Tsallis (eine Phase), Klasse I", "affin", (10.79, 6.456)),
    ("Tsallis (eine Phase), Klasse X", "affin", (5.117, 1.088)),
    ("λ wechselt, Klasse I", "moduliert", (8.616, 15.68, -1.744, -0.05995, 0.6021)),
    ("λ wechselt, Klasse V", "moduliert", (1.428, 7.31, -2.242, 0.4572, 0.3954)),
    ("λ wechselt, Klasse X", "moduliert", (2.229, 3.104, -2.856, -3.891, 0.1812)),
]
STARTS = [("alle bei p_T = 0", 0.0), ("Ring bei p_T = 3 GeV", 3.0)]

# Anpassungen der vorhandenen Seite, jede Stelle muss genau einmal vorkommen
_CHANGES = (
    ("<title>2D-Spirale mit Diffusion auf der Riemann-Sphäre</title>",
     "<title>Tsallis-Modell auf der Riemann-Sphäre</title>"),
    ("<h1>2D-Spirale mit Diffusion und Reset auf der Riemann-Sphäre</h1>",
     "<h1>Tsallis-Modell (Beschleunigung mit Reset) auf der Riemann-Sphäre</h1>"),
    ("<p>k = %(k)g, ω = %(omega)g, λ = %(lam)g. Start in x<sub>0</sub>, Relaxation gegen μ<sub>∞</sub>.",
     "<p>Ebene = Transversalimpuls p<sub>T</sub> in GeV, Südpol p<sub>T</sub> = 0 (Reset), Nordpol "
     "p<sub>T</sub> = ∞, Richtung nach jedem Reset gleichverteilt. Parameter aus dem Fit an ALICE pp 13 TeV "
     "(Protonen, full syst.). Zeit in 1/k."),
    ("<span>Diffusion</span>", "<span>Modell</span>"),
    ("<span>Drift</span>", "<span>Start</span>"),
    ("Der Zeitregler löst",
     "Eine Phase: μ<sub>t</sub> exakt als Duhamel-Kamm; λ wechselt: Lagrange-Ensemble exakter Bahnen; "
     "t = ∞: exakte Verteilung μ<sub>∞</sub>. Der Zeitregler löst"),
)


def page_template():
    """_PAGE mit den Texten für das Tsallis-Modell."""
    page = _PAGE
    for old, new in _CHANGES:
        if page.count(old) != 1:
            raise RuntimeError(f"Vorlage geändert, Stelle nicht eindeutig: {old!r}")
        page = page.replace(old, new)
    return page


def pt_of(E):
    """p_T aus der kinetischen Transversalenergie E = m_T − m (∞ bleibt ∞)."""
    E = np.asarray(E, dtype=float)
    return np.sqrt(E * (E + 2.0 * M_PROTON))


def energy_of(pt):
    """E = m_T − m aus p_T."""
    return float(np.hypot(pt, M_PROTON) - M_PROTON)


def _rings(emb, col):
    """Masse je θ-Knoten, gleichmäßig in φ verteilt, Form (n_theta, n_phi)."""
    return np.repeat(col[:, None] / emb.n_phi, emb.n_phi, axis=1)


def radial_masses(emb, r, w):
    """Drehsymmetrisches Maß Σ w_j δ_{|x| = r_j} ⊗ Gleichverteilung auf das Quellgitter.

    Atome bei r = ∞ landen am Nordpol (θ = 0), bilinear wie in SphereEmbedding.masses.
    """
    th = 2 * np.arctan2(1.0, r)                         # θ = 0 ist ∞, θ = π ist 0
    i = th / emb.dth
    i0 = np.minimum(i.astype(int), emb.theta.size - 2)
    f = i - i0
    n = emb.theta.size
    col = np.bincount(i0, w * (1 - f), minlength=n) + np.bincount(i0 + 1, w * f, minlength=n)
    return _rings(emb, col)


def survival_masses(emb, survival):
    """Drehsymmetrisches Maß mit Überlebensfunktion P(E > e) exakt auf die θ-Zellen verteilt.

    Zelle j = [θ_j − Δθ/2, θ_j + Δθ/2] ∩ [0, π]; Masse = P(p_T in der Zelle). Ohne Kamm, also ohne
    Ringartefakte bei Knotenabständen über der Kernbreite.
    """
    edges = np.clip(np.concatenate([emb.theta - emb.dth / 2, [np.pi]]), 0.0, np.pi)
    with np.errstate(divide="ignore"):
        pt = np.where(edges > 0, 1 / np.tan(edges / 2), np.inf)
    pt[-1] = 0.0
    S = survival(np.hypot(pt, M_PROTON) - M_PROTON)     # fällt mit p_T, steigt mit θ
    S[0] = 0.0
    S[-1] = 1.0
    return _rings(emb, np.diff(S))


class TsallisCase:
    """Ein Modell (eine Phase oder λ wechselt) mit einem Startpunkt E0."""

    def __init__(self, kind, theta, E0, seed):
        self.kind, self.theta, self.E0, self.seed = kind, theta, E0, seed
        if kind == "affin":
            r, c = theta
            self.g = AffineDriftResetGenerator(1.0, r, 0.0, c)
            self.sim = PDMPSimulator(self.g, seed=seed)
        else:
            self.g = m2_generator(theta)
            self.sim = ModulatedPDMPSimulator(self.g, seed=seed)

    def note(self):
        if self.kind == "affin":
            r, c = self.theta
            return (f"Eine Phase: λ/k = {r:.2f}, Knie c = {c:.2f} GeV. μ∞ ist exakt eine q-Exponential"
                    f"verteilung (Tsallis) in E = m_T − m mit q = {(r + 2) / (r + 1):.3f}.")
        r_h, d, lg_pi, lg_s, T_s = self.theta
        return (f"Zwei Regime: hart λ_h/k = {r_h:.2f}, weich λ_s/k = {r_h + d:.2f}, Anteil hart "
                f"{100 * 10 ** lg_pi:.2f} %, Wechselrate s/k = {10 ** lg_s:.3g}, T_s = {T_s:.3f} GeV, "
                f"c = {m2_knee(self.theta):.2f} GeV. Selten, aber lange im harten Regime: der flache Schwanz.")

    def measures(self, ts, n):
        """μ_t für alle Zeiten als Dirac-Kämme in E.

        Eine Phase: Duhamel-Kamm mit 6000 Gauß-Legendre-Knoten (bei p_T → 0 ist dp_T/dE
        singulär, gröbere Kämme zerfallen auf der Kugel in Ringe). λ wechselt: Ensemble.
        """
        if self.kind == "affin":
            evo = SemiGroupEvolution(self.g, n_nodes=6000)
            return [evo.evolve(DiracMeasure([self.E0], [1.0]), float(t)) for t in ts]
        X = self.sim.ensemble_paths(self.E0, ts, n)
        return [DiracMeasure(X[:, j], np.full(n, 1.0 / n)) for j in range(ts.size)]

    def survival(self, E):
        """Exakte Überlebensfunktion von μ∞ in E."""
        if self.kind == "affin":
            return stationary_survival_affine(self.g, E)
        return stationary_survival_modulated(self.g, E)

    def comb_check(self):
        """Exakter Kamm von μ∞ (Gauß-Laguerre) gegen die exakte Verteilung: E[(α + c)] relativ."""
        if self.kind == "affin":
            mu, ex = stationary_measure(self.g, 400), stationary_shifted_moment_affine(self.g, 1.0)
        else:
            mu, ex = stationary_measure_modulated(self.g, 400), stationary_shifted_moment_modulated(self.g, 1.0)
        cb = mu.integrate(lambda a: np.where(np.isfinite(a), a + self.g.c, 0.0))
        return abs(cb / ex - 1.0)

    def kept(self, ts):
        """Anteil ohne Reset bis t, exakt."""
        if self.kind == "affin":
            return np.exp(-self.g.reset_rate * ts)
        A = self.g.Q - np.diag(self.g.lam)
        one = np.ones(self.g.n_states)
        return np.array([float(self.g.pi @ expm(t * A) @ one) for t in ts])

    def path(self, i, t):
        """Beispielbahn in Winkeln; Azimut je Abschnitt zwischen Resets aus dem Strom (i, 7).

        Der erste Abschnitt (vor dem ersten Reset) läuft bei φ = 0 auf dem gezeigten Strahl.
        """
        E = self.sim.path(i, self.E0, t)
        r = self.sim.resets(i, t[-1])
        rng = np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=(i, 7)))
        phis = np.concatenate([[0.0], rng.uniform(0.0, 2 * np.pi, r.size)])
        th = 2 * np.arctan2(1.0, pt_of(E))
        ph = phis[np.searchsorted(r, t, side="right")]
        cut = np.searchsorted(t, r)
        th[cut[cut < t.size]] = np.nan
        return angles_json(th, ph)


def surface_text(emb):
    """Hover-Text der Kugel in p_T (GeV) und Azimut."""
    th = emb.theta[::emb.step]
    ph = 2 * np.pi * np.arange(emb.n_phi_out + 1) / emb.n_phi_out
    with np.errstate(divide="ignore"):
        r = np.where(th > 0, 1 / np.tan(th / 2), np.inf)
    return [[("p_T = ∞" if np.isinf(a) else f"p_T = {a:.3g} GeV, Azimut {np.degrees(b):.0f}°") for b in ph]
            for a in r]


def main(seed=0, path_index=3, h=0.06, t_max=4.0, n_t=48, dt=0.002, n=40_000,
         path="results/tsallis_sphere_3d.html", summary="results/tsallis_sphere_3d_summary.txt"):
    """HTML-Ansicht für alle Modelle in MODELS und beide Startmaße in STARTS.

    Die Kontrollen (eine Zeile je Fall) landen zusätzlich in `summary`.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    lines = [f"Tsallis-Modell auf S²: Kontrollen (h = {h:g}, t_max = {t_max:g}/k, Ensemble n = {n}, Seed {seed})",
             "Parameter: docs/tsallis.md §6.3, full syst., ρ = 0.5; k = 1", ""]
    template, emb = page_template(), SphereEmbedding(h)
    ts = t_max * np.linspace(0.0, 1.0, n_t) ** 2
    t_path = dt * np.arange(int(round(t_max / dt)) + 1)
    out = {}
    for a, (label, kind, theta) in enumerate(MODELS):
        for b, (_, pt0) in enumerate(STARTS):
            case = TsallisCase(kind, theta, energy_of(pt0), seed)
            mus = case.measures(ts, n)
            Ws = [radial_masses(emb, pt_of(mu.x), mu.w) for mu in mus]
            Ws.append(survival_masses(emb, case.survival))              # t = ∞, exakt
            mass_err = max(abs(W.sum() - 1.0) for W in Ws)
            parts = [emb.embed(W) for W in Ws]
            fields = np.array([emb.field(E) for _, E in parts])
            kept = case.kept(ts)
            stats = [dict(t=float(t), max=float(f.max()), mmd=emb.mmd(p, parts[-1]), kept=float(q))
                     for t, f, p, q in zip(ts, fields, parts, kept)]
            stats.append(dict(t=None, max=float(fields[-1].max()), mmd=0.0, kept=0.0))
            ratio = stats[-2]["mmd"] / max(stats[0]["mmd"], 1e-300)
            comb = case.comb_check()
            checks = [("Masse", mass_err, 5e-3), ("Konvergenz gegen μ∞", ratio, 0.1),
                      ("Kamm von μ∞", comb, 1e-3)]
            extra = f", Kamm μ∞ E[α+c] rel. {comb:.0e}"
            if kind == "affin":
                # Kontrolle: Lagrange-Ensemble (PDMPSimulator) gegen Duhamel-Kamm bei t_max/4
                j = int(np.searchsorted(ts, t_max / 4))
                X = case.sim.ensemble_paths(case.E0, ts[: j + 1], n)[:, -1]
                mc = emb.embed(radial_masses(emb, pt_of(X), np.full(n, 1.0 / n)))
                dev = emb.mmd(mc, parts[j]) / max(stats[0]["mmd"], 1e-300)
                checks.append(("Ensemble gegen Kamm", dev, 0.05))
                extra += f", Ensemble gegen Kamm {dev:.1e}"
            lines.append(f"{label}, Start {STARTS[b][0]}: |Masse − 1| {mass_err:.0e}, "
                         f"MMD(t_max)/MMD(0) {ratio:.1e}{extra}")
            lines.append("  " + case.note())
            print(lines[-2], flush=True)
            for name, err, tol in checks:
                if not err <= tol:
                    raise RuntimeError(f"Kontrolle {name} ({label}, {STARTS[b][0]}): {err:.1e} > {tol:.0e}")
            level = (fields.clip(min=0) / fields.max(axis=(1, 2), keepdims=True)) ** GAMMA
            out[f"{a}-{b}"] = dict(w=base64.b64encode(np.round(255 * level).astype(np.uint8).tobytes()).decode(),
                                   stats=stats, note=case.note(), path=case.path(path_index, t_path))

    # Linien in Winkeln: Gradnetz p_T = r und Azimut, Strahl ab dem Start (Fluss), Resetpunkt
    t, s, nan = np.linspace(0, 2 * np.pi, 181), np.linspace(0, np.pi, 91), [np.nan]
    th = [q for r in RADII_PT for q in (np.full(t.size, 2 * np.arctan2(1.0, r)), nan)] + [s, nan] * 12
    ph = [q for _ in RADII_PT for q in (t, nan)]
    ph += [q for p in np.radians(np.arange(0, 360, 30)) for q in (np.full(s.size, p), nan)]
    rays = [angles_json(np.linspace(2 * np.arctan2(1.0, pt0), 0.0, 200), np.zeros(200)) for _, pt0 in STARTS]
    eyes = [dict(x=1.1, y=-1.6, z=-1.0), dict(x=1.1, y=-1.6, z=0.4)]
    data = dict(nth=emb.theta[::emb.step].size, nph=emb.n_phi_out, nt=n_t + 1, dt=dt, height=0.35,
                first=2, diffs=[m[0] for m in MODELS], signs=[s_[0] for s_ in STARTS], eyes=eyes,
                grid=angles_json(np.concatenate(th), np.concatenate(ph)), orbits=rays,
                x0=angles_json(np.array([np.pi]), np.array([0.0])), cases=out)

    fig = figure(emb, eyes[0])
    fig.data[0].text = surface_text(emb)
    fig.data[1].name = "Gradnetz (p_T, Azimut)"
    fig.data[2].name = "Fluss ab dem Start (ein Strahl; Richtung nach Reset zufällig)"
    fig.data[3].name = "Resetpunkt p_T = 0"
    z_lab = np.array([(a ** 2 - 1) / (a ** 2 + 1) for a in RADII_PT])
    s_lab = np.sqrt(1 - z_lab ** 2)
    fig.data[6].x = [0, 0, *(1.06 * s_lab * np.cos(-0.6))]
    fig.data[6].y = [0, 0, *(1.06 * s_lab * np.sin(-0.6))]
    fig.data[6].z = [1.45, -1.45, *(1.06 * z_lab)]
    fig.data[6].text = ["∞", "0", *[f"{a:g} GeV" for a in RADII_PT]]
    fig.data[6].textfont = dict(size=[22, 22, *[11] * len(RADII_PT)], color=INK)
    plot = fig.to_html(
        full_html=False, include_plotlyjs=True, div_id="sphere", default_height="100%",
        post_script=_KEYBOARD_JS + "\nwindow.sphereReady = true; if (window.sphereStart) window.sphereStart();",
        config=dict(scrollZoom=True, displaylogo=False, responsive=True))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(template % dict(plot=plot, data=json.dumps(data, allow_nan=False), h=h,
                                 ink=INK, ink2=INK2, c1=C1))
    print(f"interaktive Ansicht: {path} ({os.path.getsize(path) / 1e6:.1f} MB)")
    with open(summary, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"Zusammenfassung: {summary}")


if __name__ == "__main__":
    main()
