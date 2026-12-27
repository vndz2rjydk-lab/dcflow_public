# experiments/yosida_planar_sphere_3d.py
"""Interaktive 3D-Ansicht der Yosida-Approximation exp(−tH_ν) auf der Riemann-Sphäre.

Gleiche Darstellung wie planar_diffusion_sphere_3d.py (Kerneinbettung auf S², Zeitregler,
Relief, Beispielbahn), aber statt der Diffusion ist der Yosida-Parameter ν wählbar:
ν = 1, 4, 16, 64 und zum Vergleich ν → ∞, also exp(−tH) als Gauß-Kamm.

exp(−tH_ν) ist die Entwicklung zu einer zufälligen Uhr τ mit E τ = t, Var τ = 2t/ν: Zu
Poisson-Zeiten der Rate ν rückt τ um eine Exp(ν)-verteilte Zeit vor. Das Teilchen der
Beispielbahn steht deshalb bei X_{τ(t)} auf einer Bahn von exp(−tH) und bewegt sich in
Sprüngen.

Rechnung: PlanarYosidaSolver liefert die Winkelmoden je Ring. Der Kern auf S² ist
drehinvariant und wirkt je Mode einzeln, die Moden gehen also direkt in die Einbettung ein.
Teilergebnisse stehen in data/yosida_planar/ (Option --neu rechnet neu).

Ausgabe: results/yosida_planar_sphere_3d.html (läuft offline, braucht plotly zum Erzeugen)
Ausführen: python experiments/yosida_planar_sphere_3d.py (aus dem Projektwurzelverzeichnis)
"""
import base64
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.sparse import csr_matrix

from dcflow.model.planar_diffusion import PlanarDiffusionResetGenerator
from dcflow.solvers.yosida_planar import PlanarYosidaSolver

from ergodicity_2d import _KEYBOARD_JS
from planar_diffusion_sphere_3d import (
    _PAGE, C1, GAMMA, INK, INK2, RADII, Case, SphereEmbedding, angles_json, figure, sample_path,
    to_angles,
)
from yosida_planar import run_jobs

# Anpassungen der vorhandenen Seite, jede Stelle muss genau einmal vorkommen
_CHANGES = (
    ("<title>2D-Spirale mit Diffusion auf der Riemann-Sphäre</title>",
     "<title>Yosida-Approximation auf der Riemann-Sphäre</title>"),
    ("<h1>2D-Spirale mit Diffusion und Reset auf der Riemann-Sphäre</h1>",
     "<h1>Yosida-Approximation exp(−tH<sub>ν</sub>) der 2D-Spirale mit Diffusion und Reset</h1>"),
    ("<span>Diffusion</span>", "<span>Yosida-Parameter</span>"),
    ('<span class="stat" id="s-max"></span>',
     '<span class="stat" id="s-max"></span><span class="stat" id="s-err"></span>'
     '<span class="stat" id="s-clock"></span>'),
    ("$('s-max').textContent = 'max m = ' + num(s.max, 3);",
     "$('s-max').textContent = 'max m = ' + num(s.max, 3);\n"
     "  $('s-err').textContent = 'MMD zu exp(−tH): ' + num(s.err, 3);\n"
     "  $('s-clock').textContent = s.t === null ? '' : 'Uhr: ' + num(s.t, 2) + ' ± ' + num(s.sd, 2);"),
    ("Math.floor(s.t / D.dt + 1e-6)", "Math.floor(s.tau / D.dt + 1e-6)"),
    ("Der Zeitregler löst", "Uhr: Mittel und Streuung √(2t/ν) der zufälligen Zeit τ; das Teilchen "
     "steht bei τ, nicht bei t. Der Zeitregler löst"),
)


def page_template():
    """_PAGE mit den Texten und Anzeigen für die Yosida-Approximation."""
    page = _PAGE
    for old, new in _CHANGES:
        if page.count(old) != 1:
            raise RuntimeError(f"Vorlage geändert, Stelle nicht eindeutig: {old!r}")
        page = page.replace(old, new)
    return page


def embed_modes(emb, F):
    """Wie SphereEmbedding.embed, aber direkt aus den Moden F, Form (Moden, n_theta)."""
    E = emb.kernel @ np.stack([F.real, F.imag], axis=-1)
    return F, E[..., 0] + 1j * E[..., 1]


class RingsToSphere:
    """Zustände des PlanarYosidaSolver auf das θ-Gitter der Einbettung (linear verteilt)."""

    def __init__(self, solver, emb):
        self.s, self.emb = solver, emb
        i = 2 * np.arctan2(1.0, solver.r) / emb.dth
        i0 = np.minimum(i.astype(int), emb.theta.size - 2)
        j = np.arange(solver.J)
        self.A = csr_matrix((np.concatenate([1 - (i - i0), i - i0]),
                             (np.concatenate([i0, i0 + 1]), np.concatenate([j, j]))),
                            shape=(emb.theta.size, solver.J))

    def __call__(self, u):
        n = min(self.s.M + 1, self.emb.modes)
        F = np.zeros((self.emb.modes, self.emb.theta.size), dtype=complex)
        F[:n] = (self.A @ self.s.modes(u)[:n].T).T
        F[0, 0] += u[-1].real                            # θ = 0 ist der Punkt ∞
        return embed_modes(self.emb, F)


def exact_parts(case, emb, ts):
    """Einbettungen von exp(−tH) für alle Zeiten und μ∞ (Gauß-Kamm), dazu der Massenfehler."""
    S, Ws = np.zeros((emb.theta.size, emb.n_phi)), []
    for k, t in enumerate(ts):
        if k:
            S = S + emb.masses(*case.source(ts[k - 1], t, emb.h))
        Ws.append(S + emb.masses(*case.packets(np.array([t])), np.array([np.exp(-case.lam * t)])))
    Ws.append(S + emb.masses(*case.source(ts[-1], ts[-1] + 30 / case.lam, emb.h)))
    return [emb.embed(W) for W in Ws], max(abs(W.sum() - 1) for W in Ws)


def random_clock(nu, ts, seed, i):
    """τ(t) zu Bahn i: Poisson-Sprünge der Rate ν mit Exp(ν)-verteilter Höhe. Strom (i, 5)."""
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(i, 5)))
    n = int(nu * ts[-1] + 10 * np.sqrt(nu * ts[-1]) + 40)
    jumps = np.cumsum(rng.exponential(1 / nu, n))
    height = np.concatenate([[0.0], np.cumsum(rng.exponential(1 / nu, n))])
    return height[np.searchsorted(jumps, ts, side="right")]


def main(k=1.0, omega=3.0, lam=0.5, D=0.05, v0=0.01, x0=(1.0, 0.0), nus=(1.0, 4.0, 16.0, 64.0),
         M=48, J=(600, 1200), R_out=200.0, seed=0, path_index=1, h=0.06, t_max=12.0, n_t=48,
         dt=0.01, t_path=30.0, n_workers=None, fresh=False,
         path="results/yosida_planar_sphere_3d.html"):
    """HTML-Ansicht für alle `nus` und ν → ∞, je für s = −1 und s = +1.

    J sind die Ringzahlen für s = −1 und s = +1, R_out der Rand für s = +1 (weiter außen
    liegende Masse zählt zu ∞). Vor dem Schreiben laufen Kontrollen (RuntimeError bei
    Verletzung): Masse, μ∞ aus der Resolvente gegen den Gauß-Kamm, und der Abstand zu
    exp(−tH) muss mit wachsendem ν fallen.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    template, emb = page_template(), SphereEmbedding(h)
    ts = t_max * np.linspace(0.0, 1.0, n_t) ** 2
    nus = [float(nu) for nu in nus]
    comma = lambda v: f"{v:.3g}".replace(".", ",")
    labels = [f"ν = {comma(nu)}" for nu in nus] + ["ν → ∞ (exakt)"]
    cases = [Case(k, omega, lam, D, v0, s, x0) for s in (-1, 1)]
    t_fine = dt * np.arange(int(round(t_path / dt)) + 1)

    print("exp(−tH) als Vergleich (Gauß-Kamm) …", flush=True)
    with ThreadPoolExecutor(2) as ex:
        exact = list(ex.map(lambda c: exact_parts(c, emb, ts), cases))

    out = {}
    for b, (case, (ref, ref_mass)) in enumerate(zip(cases, exact)):
        g = PlanarDiffusionResetGenerator(k, omega, lam, D, x0, case.sign, v0)
        grid = {} if case.sign < 0 else dict(R=float(R_out), stretch=0.5)
        s = PlanarYosidaSolver(g, J[b], M, **grid)
        params = ["sphere_3d", k, omega, lam, D, v0, [float(q) for q in x0], case.sign, J[b], M, grid]
        print(f"exp(−tH_ν), s={case.sign:+d}", flush=True)
        res = run_jobs(s, s.source[:, None],
                       {f"{nu:g}": ("yosida", [0], ts.tolist(), nu) for nu in nus},
                       params, n_workers, fresh)
        to_sphere, w_inf = RingsToSphere(s, emb), s.stationary()
        walk = sample_path(case, path_index, seed, t_fine)

        mass_err, worst, end = ref_mass, [], to_sphere(w_inf)
        ref_inf = emb.field(ref[-1][1])
        dev = np.abs(emb.field(end[1]) - ref_inf).max() / ref_inf.max()
        for a, nu in enumerate([*nus, np.inf]):
            if np.isinf(nu):
                parts, lam_nu, tau, sd = ref, lam, ts, np.zeros(n_t)
                note = "exp(−tH) ohne Näherung, gerechnet als Gauß-Kamm."
            else:
                U = res[f"{nu:g}"][..., 0]
                mass_err = max(mass_err, np.abs(s.mass(U.T) - 1).max())
                parts = [to_sphere(u) for u in U] + [end]
                lam_nu, tau = nu * lam / (nu + lam), random_clock(nu, ts, seed, path_index)
                sd = np.sqrt(2 * ts / nu)
                note = f"Zufällige Uhr: Die Rate λ = {comma(lam)} wird zu {comma(lam_nu)}"
                if case.sign < 0:
                    E = lam + k - 1j * omega
                    note += f", die Frequenz ω = {comma(omega)} zu {comma(-(nu * E / (nu + E)).imag)}"
                note += ". μ∞ bleibt gleich."
            fields = np.array([emb.field(E) for _, E in parts])
            err = [emb.mmd(p, q) for p, q in zip(parts, ref)]
            if np.isfinite(nu):
                worst.append(max(err[:-1]))
            stats = [dict(t=float(t), tau=float(tau[j]), sd=float(sd[j]), kept=float(np.exp(-lam_nu * t)))
                     for j, t in enumerate(ts)] + [dict(t=None, tau=None, sd=None, kept=0.0)]
            for q, f, p, e in zip(stats, fields, parts, err):
                q.update(max=float(f.max()), mmd=emb.mmd(p, parts[-1]), err=e)
            level = (fields.clip(min=0) / fields.max(axis=(1, 2), keepdims=True)) ** GAMMA
            out[f"{a}-{b}"] = dict(w=base64.b64encode(np.round(255 * level).astype(np.uint8).tobytes()).decode(),
                                   stats=stats, note=note, path=walk)
        print(f"  |Masse − 1| {mass_err:.0e}, μ∞ gegen Gauß-Kamm rel. {dev:.1e}, größter Abstand zu exp(−tH): "
              + ", ".join(f"ν={nu:g}: {e:.3f}" for nu, e in zip(nus, worst)))
        for name, ok in (("Masse", mass_err <= 5e-3), ("μ∞", dev <= 3e-2),
                         ("Abstand fällt mit ν", np.all(np.diff(np.array(worst)[np.argsort(nus)]) < 0))):
            if not ok:
                raise RuntimeError(f"Kontrolle verletzt (s={case.sign:+d}): {name}")

    # Linien in Winkeln: Gradnetz |x| = r und arg x = φ, Spiralbahnen, Resetpunkt
    t, th_l, nan = np.linspace(0, 2 * np.pi, 181), np.linspace(0, np.pi, 91), [np.nan]
    th = [q for r in RADII for q in (np.full(t.size, 2 * np.arctan2(1.0, r)), nan)] + [th_l, nan] * 12
    ph = [q for _ in RADII for q in (t, nan)]
    ph += [q for p in np.radians(np.arange(0, 360, 30)) for q in (np.full(th_l.size, p), nan)]
    u = np.linspace(0.0, 8.0 / k, 1200)
    orbits = [angles_json(*to_angles(c.drift.flow(np.tile(c.x0, (u.size, 1)), u))) for c in cases]
    eyes = [dict(x=1.1, y=-1.6, z=z) for z in (-1.0, 1.0)]
    data = dict(nth=emb.theta[::emb.step].size, nph=emb.n_phi_out, nt=n_t + 1, dt=dt, height=0.35,
                first=min(1, len(nus)), diffs=labels, signs=["nach 0 (s = −1)", "nach ∞ (s = +1)"],
                eyes=eyes, grid=angles_json(np.concatenate(th), np.concatenate(ph)), orbits=orbits,
                x0=angles_json(*(np.atleast_1d(q) for q in to_angles(np.asarray(x0, dtype=float)))),
                cases=out)
    plot = figure(emb, eyes[0]).to_html(
        full_html=False, include_plotlyjs=True, div_id="sphere", default_height="100%",
        post_script=_KEYBOARD_JS
        + "\nwindow.sphereReady = true; if (window.sphereStart) window.sphereStart();",
        config=dict(scrollZoom=True, displaylogo=False, responsive=True))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(template % dict(plot=plot, data=json.dumps(data, allow_nan=False), k=k, omega=omega,
                                 lam=lam, h=h, ink=INK, ink2=INK2, c1=C1))
    print(f"interaktive Ansicht: {path} ({os.path.getsize(path) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main(fresh="--neu" in sys.argv[1:])
