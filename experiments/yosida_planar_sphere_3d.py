# experiments/yosida_planar_sphere_3d.py
"""Interactive 3D view of the Yosida approximation exp(−tH_ν) on the Riemann sphere.

Same presentation as planar_diffusion_sphere_3d.py (kernel embedding on S², time slider,
relief, sample path), but instead of the diffusion the Yosida parameter ν is selectable:
ν = 1, 4, 16, 64 and for comparison ν → ∞, i.e. exp(−tH) as a Gaussian comb.

exp(−tH_ν) is the evolution with a random clock τ with E τ = t, Var τ = 2t/ν: at
Poisson times of rate ν, τ advances by an Exp(ν)-distributed time. The particle of the
sample path therefore sits at X_{τ(t)} on a path of exp(−tH) and moves in
jumps.

Computation: PlanarYosidaSolver provides the angular modes per ring. The kernel on S² is
rotation invariant and acts on each mode separately, so the modes enter the embedding directly.
Partial results are stored in data/yosida_planar/ (option --neu recomputes, "neu" = new).

Output: results/yosida_planar_sphere_3d.html (runs offline, needs plotly to generate)
Run: python experiments/yosida_planar_sphere_3d.py (from the project root)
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

# adaptations of the existing page, every location must occur exactly once
_CHANGES = (
    ("<title>2D spiral with diffusion on the Riemann sphere</title>",
     "<title>Yosida approximation on the Riemann sphere</title>"),
    ("<h1>2D spiral with diffusion and reset on the Riemann sphere</h1>",
     "<h1>Yosida approximation exp(−tH<sub>ν</sub>) of the 2D spiral with diffusion and reset</h1>"),
    ("<span>Diffusion</span>", "<span>Yosida parameter</span>"),
    ('<span class="stat" id="s-max"></span>',
     '<span class="stat" id="s-max"></span><span class="stat" id="s-err"></span>'
     '<span class="stat" id="s-clock"></span>'),
    ("$('s-max').textContent = 'max m = ' + num(s.max, 3);",
     "$('s-max').textContent = 'max m = ' + num(s.max, 3);\n"
     "  $('s-err').textContent = 'MMD to exp(−tH): ' + num(s.err, 3);\n"
     "  $('s-clock').textContent = s.t === null ? '' : 'clock: ' + num(s.t, 2) + ' ± ' + num(s.sd, 2);"),
    ("Math.floor(s.t / D.dt + 1e-6)", "Math.floor(s.tau / D.dt + 1e-6)"),
    ("The time slider resolves", "Clock: mean and spread √(2t/ν) of the random time τ; the particle "
     "sits at τ, not at t. The time slider resolves"),
)


def page_template():
    """_PAGE with the texts and displays for the Yosida approximation."""
    page = _PAGE
    for old, new in _CHANGES:
        if page.count(old) != 1:
            raise RuntimeError(f"template changed, location not unique: {old!r}")
        page = page.replace(old, new)
    return page


def embed_modes(emb, F):
    """Like SphereEmbedding.embed, but directly from the modes F, shape (modes, n_theta)."""
    E = emb.kernel @ np.stack([F.real, F.imag], axis=-1)
    return F, E[..., 0] + 1j * E[..., 1]


class RingsToSphere:
    """States of the PlanarYosidaSolver onto the θ grid of the embedding (distributed linearly)."""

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
        F[0, 0] += u[-1].real                            # θ = 0 is the point ∞
        return embed_modes(self.emb, F)


def exact_parts(case, emb, ts):
    """Embeddings of exp(−tH) for all times and μ∞ (Gaussian comb), plus the mass error."""
    S, Ws = np.zeros((emb.theta.size, emb.n_phi)), []
    for k, t in enumerate(ts):
        if k:
            S = S + emb.masses(*case.source(ts[k - 1], t, emb.h))
        Ws.append(S + emb.masses(*case.packets(np.array([t])), np.array([np.exp(-case.lam * t)])))
    Ws.append(S + emb.masses(*case.source(ts[-1], ts[-1] + 30 / case.lam, emb.h)))
    return [emb.embed(W) for W in Ws], max(abs(W.sum() - 1) for W in Ws)


def random_clock(nu, ts, seed, i):
    """τ(t) for path i: Poisson jumps of rate ν with Exp(ν)-distributed height. Stream (i, 5)."""
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(i, 5)))
    n = int(nu * ts[-1] + 10 * np.sqrt(nu * ts[-1]) + 40)
    jumps = np.cumsum(rng.exponential(1 / nu, n))
    height = np.concatenate([[0.0], np.cumsum(rng.exponential(1 / nu, n))])
    return height[np.searchsorted(jumps, ts, side="right")]


def main(k=1.0, omega=3.0, lam=0.5, D=0.05, v0=0.01, x0=(1.0, 0.0), nus=(1.0, 4.0, 16.0, 64.0),
         M=48, J=(600, 1200), R_out=200.0, seed=0, path_index=1, h=0.06, t_max=12.0, n_t=48,
         dt=0.01, t_path=30.0, n_workers=None, fresh=False,
         path="results/yosida_planar_sphere_3d.html"):
    """HTML view for all `nus` and ν → ∞, each for s = −1 and s = +1.

    J are the numbers of rings for s = −1 and s = +1, R_out the boundary for s = +1 (mass
    further out counts towards ∞). Before writing, checks are run (RuntimeError on
    violation): mass, μ∞ from the resolvent against the Gaussian comb, and the distance to
    exp(−tH) must decrease with growing ν.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    template, emb = page_template(), SphereEmbedding(h)
    ts = t_max * np.linspace(0.0, 1.0, n_t) ** 2
    nus = [float(nu) for nu in nus]
    comma = lambda v: f"{v:.3g}"
    labels = [f"ν = {comma(nu)}" for nu in nus] + ["ν → ∞ (exact)"]
    cases = [Case(k, omega, lam, D, v0, s, x0) for s in (-1, 1)]
    t_fine = dt * np.arange(int(round(t_path / dt)) + 1)

    print("exp(−tH) for comparison (Gaussian comb) …", flush=True)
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
                note = "exp(−tH) without approximation, computed as a Gaussian comb."
            else:
                U = res[f"{nu:g}"][..., 0]
                mass_err = max(mass_err, np.abs(s.mass(U.T) - 1).max())
                parts = [to_sphere(u) for u in U] + [end]
                lam_nu, tau = nu * lam / (nu + lam), random_clock(nu, ts, seed, path_index)
                sd = np.sqrt(2 * ts / nu)
                note = f"Random clock: the rate λ = {comma(lam)} becomes {comma(lam_nu)}"
                if case.sign < 0:
                    E = lam + k - 1j * omega
                    note += f", the frequency ω = {comma(omega)} becomes {comma(-(nu * E / (nu + E)).imag)}"
                note += ". μ∞ stays the same."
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
        print(f"  |mass − 1| {mass_err:.0e}, μ∞ against Gaussian comb rel. {dev:.1e}, largest distance to exp(−tH): "
              + ", ".join(f"ν={nu:g}: {e:.3f}" for nu, e in zip(nus, worst)))
        for name, ok in (("mass", mass_err <= 5e-3), ("μ∞", dev <= 3e-2),
                         ("distance decreases with ν", np.all(np.diff(np.array(worst)[np.argsort(nus)]) < 0))):
            if not ok:
                raise RuntimeError(f"check violated (s={case.sign:+d}): {name}")

    # lines in angles: grid |x| = r and arg x = φ, spiral paths, reset point
    t, th_l, nan = np.linspace(0, 2 * np.pi, 181), np.linspace(0, np.pi, 91), [np.nan]
    th = [q for r in RADII for q in (np.full(t.size, 2 * np.arctan2(1.0, r)), nan)] + [th_l, nan] * 12
    ph = [q for _ in RADII for q in (t, nan)]
    ph += [q for p in np.radians(np.arange(0, 360, 30)) for q in (np.full(th_l.size, p), nan)]
    u = np.linspace(0.0, 8.0 / k, 1200)
    orbits = [angles_json(*to_angles(c.drift.flow(np.tile(c.x0, (u.size, 1)), u))) for c in cases]
    eyes = [dict(x=1.1, y=-1.6, z=z) for z in (-1.0, 1.0)]
    data = dict(nth=emb.theta[::emb.step].size, nph=emb.n_phi_out, nt=n_t + 1, dt=dt, height=0.35,
                first=min(1, len(nus)), diffs=labels, signs=["towards 0 (s = −1)", "towards ∞ (s = +1)"],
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
    print(f"interactive view: {path} ({os.path.getsize(path) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main(fresh="--neu" in sys.argv[1:])
