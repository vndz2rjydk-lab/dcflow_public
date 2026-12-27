# experiments/tsallis_sphere_3d.py
"""Interactive 3D view of the measure evolution of the Tsallis model on the Riemann sphere.

Same presentation as yosida_planar_sphere_3d.py and planar_diffusion_sphere_3d.py
(kernel embedding on S², time slider, relief, sample path), here for the models fitted to the
ALICE data from docs/tsallis.md (parameters from run 3, "full syst.", ρ = 0.5):

- Tsallis (one phase): AffineDriftResetGenerator, drift k(E + c), reset to E = 0.
  μ∞ is exactly a q-exponential distribution.
- λ switches: ModulatedAffineGenerator with two regimes (hard/soft), Markov environment.

Plane: transverse momentum p_T ∈ R² (GeV) ≅ S² (inverse stereographic projection), south pole
p_T = 0 (reset), north pole p_T = ∞. The model lives on E = m_T − m ≥ 0; shown is the image measure
under E ↦ p_T = √(E(E + 2m)). After every reset the particle starts in a uniformly distributed
direction (azimuth from the stream spawn_key=(i, 7)); the measure is therefore rotationally symmetric.

Computation (Dirac combs):
- one phase: μ_t exactly as a Duhamel comb (SemiGroupEvolution, quadrature);
- λ switches: μ_t as a Lagrangian ensemble (ModulatedPDMPSimulator, exact paths, n particles),
  for finite times there is no closed form;
- t = ∞: exact distribution, the survival function P∞(E > e) distributed cell by cell onto the sphere
  grid (a Gauss-Laguerre comb has node spacings above the kernel width at p_T → 0 and
  would appear as rings; it only serves as a check).
"no reset yet" is exact: e^{−λt} or π exp(t(Q − Λ)) 1.
Time in units of 1/k: the spectra only determine ratios λ/k, not k.

Checks before writing (RuntimeError on violation): mass of every frame, convergence
towards μ∞ (MMD(t_max) ≤ 0.1 MMD(0)), Gauss-Laguerre comb of μ∞ against the exact moment E[α + c],
Lagrangian ensemble against Duhamel comb (one phase).

Output: results/tsallis_sphere_3d.html (runs offline, needs plotly to generate) and
results/tsallis_sphere_3d_summary.txt (checks). CI: .github/workflows/tsallis_sphere.yml.
Run: python experiments/tsallis_sphere_3d.py (from the project root)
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

RADII_PT = (0.5, 1.0, 2.0, 5.0, 10.0)   # graticule in GeV

# fitted parameters (docs/tsallis.md §6.3, full syst., ρ = 0.5), k = 1
MODELS = [
    ("Tsallis (one phase), class I", "affine", (10.79, 6.456)),
    ("Tsallis (one phase), class X", "affine", (5.117, 1.088)),
    ("λ switches, class I", "modulated", (8.616, 15.68, -1.744, -0.05995, 0.6021)),
    ("λ switches, class V", "modulated", (1.428, 7.31, -2.242, 0.4572, 0.3954)),
    ("λ switches, class X", "modulated", (2.229, 3.104, -2.856, -3.891, 0.1812)),
]
STARTS = [("all at p_T = 0", 0.0), ("ring at p_T = 3 GeV", 3.0)]

# adaptations of the existing page, every location must occur exactly once
_CHANGES = (
    ("<title>2D spiral with diffusion on the Riemann sphere</title>",
     "<title>Tsallis model on the Riemann sphere</title>"),
    ("<h1>2D spiral with diffusion and reset on the Riemann sphere</h1>",
     "<h1>Tsallis model (acceleration with reset) on the Riemann sphere</h1>"),
    ("<p>k = %(k)g, ω = %(omega)g, λ = %(lam)g. Start at x<sub>0</sub>, relaxation towards μ<sub>∞</sub>.",
     "<p>Plane = transverse momentum p<sub>T</sub> in GeV, south pole p<sub>T</sub> = 0 (reset), north pole "
     "p<sub>T</sub> = ∞, direction uniformly distributed after every reset. Parameters from the fit to ALICE pp 13 TeV "
     "(protons, full syst.). Time in 1/k."),
    ("<span>Diffusion</span>", "<span>Model</span>"),
    ("<span>Drift</span>", "<span>Start</span>"),
    ("The time slider resolves",
     "One phase: μ<sub>t</sub> exactly as a Duhamel comb; λ switches: Lagrangian ensemble of exact paths; "
     "t = ∞: exact distribution μ<sub>∞</sub>. The time slider resolves"),
)


def page_template():
    """_PAGE with the texts for the Tsallis model."""
    page = _PAGE
    for old, new in _CHANGES:
        if page.count(old) != 1:
            raise RuntimeError(f"template changed, location not unique: {old!r}")
        page = page.replace(old, new)
    return page


def pt_of(E):
    """p_T from the transverse kinetic energy E = m_T − m (∞ stays ∞)."""
    E = np.asarray(E, dtype=float)
    return np.sqrt(E * (E + 2.0 * M_PROTON))


def energy_of(pt):
    """E = m_T − m from p_T."""
    return float(np.hypot(pt, M_PROTON) - M_PROTON)


def _rings(emb, col):
    """Mass per θ node, distributed uniformly in φ, shape (n_theta, n_phi)."""
    return np.repeat(col[:, None] / emb.n_phi, emb.n_phi, axis=1)


def radial_masses(emb, r, w):
    """Rotationally symmetric measure Σ w_j δ_{|x| = r_j} ⊗ uniform distribution onto the source grid.

    Atoms at r = ∞ end up at the north pole (θ = 0), bilinear as in SphereEmbedding.masses.
    """
    th = 2 * np.arctan2(1.0, r)                         # θ = 0 is ∞, θ = π is 0
    i = th / emb.dth
    i0 = np.minimum(i.astype(int), emb.theta.size - 2)
    f = i - i0
    n = emb.theta.size
    col = np.bincount(i0, w * (1 - f), minlength=n) + np.bincount(i0 + 1, w * f, minlength=n)
    return _rings(emb, col)


def survival_masses(emb, survival):
    """Rotationally symmetric measure with survival function P(E > e) distributed exactly onto the θ cells.

    Cell j = [θ_j − Δθ/2, θ_j + Δθ/2] ∩ [0, π]; mass = P(p_T in the cell). No comb, hence no
    ring artifacts at node spacings above the kernel width.
    """
    edges = np.clip(np.concatenate([emb.theta - emb.dth / 2, [np.pi]]), 0.0, np.pi)
    with np.errstate(divide="ignore"):
        pt = np.where(edges > 0, 1 / np.tan(edges / 2), np.inf)
    pt[-1] = 0.0
    S = survival(np.hypot(pt, M_PROTON) - M_PROTON)     # decreases with p_T, increases with θ
    S[0] = 0.0
    S[-1] = 1.0
    return _rings(emb, np.diff(S))


class TsallisCase:
    """One model (one phase or λ switches) with a starting point E0."""

    def __init__(self, kind, theta, E0, seed):
        self.kind, self.theta, self.E0, self.seed = kind, theta, E0, seed
        if kind == "affine":
            r, c = theta
            self.g = AffineDriftResetGenerator(1.0, r, 0.0, c)
            self.sim = PDMPSimulator(self.g, seed=seed)
        else:
            self.g = m2_generator(theta)
            self.sim = ModulatedPDMPSimulator(self.g, seed=seed)

    def note(self):
        if self.kind == "affine":
            r, c = self.theta
            return (f"One phase: λ/k = {r:.2f}, knee c = {c:.2f} GeV. μ∞ is exactly a q-exponential "
                    f"distribution (Tsallis) in E = m_T − m with q = {(r + 2) / (r + 1):.3f}.")
        r_h, d, lg_pi, lg_s, T_s = self.theta
        return (f"Two regimes: hard λ_h/k = {r_h:.2f}, soft λ_s/k = {r_h + d:.2f}, hard fraction "
                f"{100 * 10 ** lg_pi:.2f} %, switching rate s/k = {10 ** lg_s:.3g}, T_s = {T_s:.3f} GeV, "
                f"c = {m2_knee(self.theta):.2f} GeV. Rarely, but long in the hard regime: the flat tail.")

    def measures(self, ts, n):
        """μ_t for all times as Dirac combs in E.

        One phase: Duhamel comb with 6000 Gauss-Legendre nodes (at p_T → 0, dp_T/dE is
        singular, coarser combs break up into rings on the sphere). λ switches: ensemble.
        """
        if self.kind == "affine":
            evo = SemiGroupEvolution(self.g, n_nodes=6000)
            return [evo.evolve(DiracMeasure([self.E0], [1.0]), float(t)) for t in ts]
        X = self.sim.ensemble_paths(self.E0, ts, n)
        return [DiracMeasure(X[:, j], np.full(n, 1.0 / n)) for j in range(ts.size)]

    def survival(self, E):
        """Exact survival function of μ∞ in E."""
        if self.kind == "affine":
            return stationary_survival_affine(self.g, E)
        return stationary_survival_modulated(self.g, E)

    def comb_check(self):
        """Exact comb of μ∞ (Gauss-Laguerre) against the exact distribution: E[(α + c)] relative."""
        if self.kind == "affine":
            mu, ex = stationary_measure(self.g, 400), stationary_shifted_moment_affine(self.g, 1.0)
        else:
            mu, ex = stationary_measure_modulated(self.g, 400), stationary_shifted_moment_modulated(self.g, 1.0)
        cb = mu.integrate(lambda a: np.where(np.isfinite(a), a + self.g.c, 0.0))
        return abs(cb / ex - 1.0)

    def kept(self, ts):
        """Fraction without reset up to t, exact."""
        if self.kind == "affine":
            return np.exp(-self.g.reset_rate * ts)
        A = self.g.Q - np.diag(self.g.lam)
        one = np.ones(self.g.n_states)
        return np.array([float(self.g.pi @ expm(t * A) @ one) for t in ts])

    def path(self, i, t):
        """Sample path in angles; azimuth per segment between resets from the stream (i, 7).

        The first segment (before the first reset) runs at φ = 0 on the ray shown.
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
    """Hover text of the sphere in p_T (GeV) and azimuth."""
    th = emb.theta[::emb.step]
    ph = 2 * np.pi * np.arange(emb.n_phi_out + 1) / emb.n_phi_out
    with np.errstate(divide="ignore"):
        r = np.where(th > 0, 1 / np.tan(th / 2), np.inf)
    return [[("p_T = ∞" if np.isinf(a) else f"p_T = {a:.3g} GeV, azimuth {np.degrees(b):.0f}°") for b in ph]
            for a in r]


def main(seed=0, path_index=3, h=0.06, t_max=4.0, n_t=48, dt=0.002, n=40_000,
         path="results/tsallis_sphere_3d.html", summary="results/tsallis_sphere_3d_summary.txt"):
    """HTML view for all models in MODELS and both initial measures in STARTS.

    The checks (one line per case) are also written to `summary`.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    lines = [f"Tsallis model on S²: checks (h = {h:g}, t_max = {t_max:g}/k, ensemble n = {n}, seed {seed})",
             "Parameters: docs/tsallis.md §6.3, full syst., ρ = 0.5; k = 1", ""]
    template, emb = page_template(), SphereEmbedding(h)
    ts = t_max * np.linspace(0.0, 1.0, n_t) ** 2
    t_path = dt * np.arange(int(round(t_max / dt)) + 1)
    out = {}
    for a, (label, kind, theta) in enumerate(MODELS):
        for b, (_, pt0) in enumerate(STARTS):
            case = TsallisCase(kind, theta, energy_of(pt0), seed)
            mus = case.measures(ts, n)
            Ws = [radial_masses(emb, pt_of(mu.x), mu.w) for mu in mus]
            Ws.append(survival_masses(emb, case.survival))              # t = ∞, exact
            mass_err = max(abs(W.sum() - 1.0) for W in Ws)
            parts = [emb.embed(W) for W in Ws]
            fields = np.array([emb.field(E) for _, E in parts])
            kept = case.kept(ts)
            stats = [dict(t=float(t), max=float(f.max()), mmd=emb.mmd(p, parts[-1]), kept=float(q))
                     for t, f, p, q in zip(ts, fields, parts, kept)]
            stats.append(dict(t=None, max=float(fields[-1].max()), mmd=0.0, kept=0.0))
            ratio = stats[-2]["mmd"] / max(stats[0]["mmd"], 1e-300)
            comb = case.comb_check()
            checks = [("mass", mass_err, 5e-3), ("convergence towards μ∞", ratio, 0.1),
                      ("comb of μ∞", comb, 1e-3)]
            extra = f", comb μ∞ E[α+c] rel. {comb:.0e}"
            if kind == "affine":
                # check: Lagrangian ensemble (PDMPSimulator) against Duhamel comb at t_max/4
                j = int(np.searchsorted(ts, t_max / 4))
                X = case.sim.ensemble_paths(case.E0, ts[: j + 1], n)[:, -1]
                mc = emb.embed(radial_masses(emb, pt_of(X), np.full(n, 1.0 / n)))
                dev = emb.mmd(mc, parts[j]) / max(stats[0]["mmd"], 1e-300)
                checks.append(("ensemble against comb", dev, 0.05))
                extra += f", ensemble against comb {dev:.1e}"
            lines.append(f"{label}, start {STARTS[b][0]}: |mass − 1| {mass_err:.0e}, "
                         f"MMD(t_max)/MMD(0) {ratio:.1e}{extra}")
            lines.append("  " + case.note())
            print(lines[-2], flush=True)
            for name, err, tol in checks:
                if not err <= tol:
                    raise RuntimeError(f"check {name} ({label}, {STARTS[b][0]}): {err:.1e} > {tol:.0e}")
            level = (fields.clip(min=0) / fields.max(axis=(1, 2), keepdims=True)) ** GAMMA
            out[f"{a}-{b}"] = dict(w=base64.b64encode(np.round(255 * level).astype(np.uint8).tobytes()).decode(),
                                   stats=stats, note=case.note(), path=case.path(path_index, t_path))

    # lines in angles: graticule p_T = r and azimuth, ray from the start (flow), reset point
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
    fig.data[1].name = "grid (p_T, azimuth)"
    fig.data[2].name = "flow from the start (one ray; direction random after reset)"
    fig.data[3].name = "reset point p_T = 0"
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
    print(f"interactive view: {path} ({os.path.getsize(path) / 1e6:.1f} MB)")
    with open(summary, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"summary: {summary}")


if __name__ == "__main__":
    main()
