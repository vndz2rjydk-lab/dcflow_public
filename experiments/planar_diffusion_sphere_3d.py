# experiments/planar_diffusion_sphere_3d.py
"""Interactive 3D view of the 2D spiral with diffusion on the Riemann sphere R̂² ≅ S².

As in ergodicity_2d.py, the kernel embedding on S² ⊂ R³ is shown,
    m_t(p) = ∫ exp(−|p − S(x)|²/2h²) dμ_t(x),   S = inverse stereographic projection,
here with a time slider: start at x0 (t = 0), then μ_t → μ∞. Selectable are D (with D = 0 for
comparison), the quantum case D = k/4, v0 = 1/4 and both directions of the dynamics:
s = −1 (spiral towards 0, south pole) and s = +1 (spiral towards ∞, north pole).

Computation: μ_t is a Gaussian comb (Duhamel). Every packet is distributed onto a sphere grid (θ, φ).
The kernel is rotation invariant, so in φ it is a convolution with exact
Fourier coefficients (Bessel functions I_m):
    e^{−(1 − p·q)/h²} = e^{−κ(1 − cos(θ−θ'))} Σ_m [e^{−z} I_m(z)] e^{im(φ−φ')},
    κ = 1/h², z = κ sin θ sin θ'.

Output: results/planar_diffusion_sphere_3d.html (runs offline, needs plotly to generate)
Run: python experiments/planar_diffusion_sphere_3d.py (from the project root)
"""
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import os

import numpy as np
import plotly.graph_objects as go
from matplotlib.colors import to_hex
from scipy.special import ive

from dcflow.model.planar import LinearDriftResetGenerator2D, stationary_quantile_comb
from dcflow.model.planar_diffusion import PlanarDiffusionResetGenerator
from dcflow.solvers.trajectories import PlanarDiffusionSimulator, PlanarPDMPSimulator
from dcflow.analysis.observables import to_riemann_sphere

from ergodicity_2d import _KEYBOARD_JS, DENSITY, gauss_embedding

C1, C2 = "#257de0", "#f47230"
INK, INK2 = "#191919", "#666666"
GAMMA = 0.5                       # exponent of the color scale, as in ergodicity_2d.py
RADII = (0.25, 0.5, 1.0, 2.0, 4.0)


def to_angles(x):
    """(θ, φ) of the image points on S²: r = cot(θ/2), θ = 0 is ∞, θ = π is 0."""
    return 2 * np.arctan2(1.0, np.hypot(x[..., 0], x[..., 1])), np.arctan2(x[..., 1], x[..., 0])


class SphereEmbedding:
    """Kernel embedding of Gaussian packets on S² via a grid (θ_j, φ_l) with masses W_jl.

    Parameters
    ----------
    h : float
        Width of the Gaussian kernel in R³.
    n_theta, n_phi : int
        Source grid; θ contains both poles.
    step, n_phi_out : int
        Output grid: every step-th θ value, n_phi_out values in φ.
    """

    def __init__(self, h=0.06, n_theta=361, n_phi=512, step=4, n_phi_out=180):
        self.h, self.n_phi, self.step, self.n_phi_out = h, n_phi, step, n_phi_out
        self.theta = np.linspace(0.0, np.pi, n_theta)
        self.dth, self.dph = np.pi / (n_theta - 1), 2 * np.pi / n_phi
        # grid points and cell areas in R²; the cell around ∞ stays empty (packets there are
        # narrow on S² and are distributed as points)
        r = np.zeros(n_theta)
        r[1:-1] = 1 / np.tan(self.theta[1:-1] / 2)
        ph = self.dph * np.arange(n_phi)
        self.gx, self.gy = r[:, None] * np.cos(ph), r[:, None] * np.sin(ph)
        R2 = np.zeros(n_theta)                             # outer cell boundary, squared
        R2[1:] = np.tan((self.theta[1:] - self.dth / 2) / 2) ** -2.0
        self.area = np.zeros((n_theta, 1))
        self.area[1:, 0] = 0.5 * self.dph * (R2[1:] - np.append(R2[2:], 0.0))
        # Fourier coefficients of the kernel, shape (modes, θ, θ')
        kappa = 1 / h ** 2
        self.modes = n_phi_out // 2
        s = np.sin(self.theta)
        z = kappa * np.outer(s, s).clip(min=0.0)
        damp = np.exp(-kappa * (1 - np.cos(self.theta[:, None] - self.theta)))
        self.kernel = np.array([damp * ive(m, z) for m in range(self.modes)])
        self.nodes, self.weights = np.polynomial.hermite.hermgauss(12)

    def masses(self, m, v, w):
        """Distribute Σ_j w_j N(m_j, v_j I) onto the source grid, shape (n_theta, n_phi)."""
        width = 2 * np.sqrt(v) / (1 + np.sum(m ** 2, axis=1))   # standard deviation on S²
        wide = width > self.h
        W = np.zeros((self.theta.size, self.n_phi))
        # narrow packets: Gauss-Hermite points, bilinear onto the neighboring nodes
        if np.any(~wide):
            a, b = (q.ravel() for q in np.meshgrid(self.nodes, self.nodes))
            q = np.outer(self.weights, self.weights).ravel() / np.pi
            pts = m[~wide, None, :] + np.sqrt(2 * v[~wide])[:, None, None] * np.stack([a, b], 1)
            th, ph = to_angles(pts.reshape(-1, 2))
            c = np.outer(w[~wide], q).ravel()
            i, l = th / self.dth, (ph / self.dph) % self.n_phi
            i0 = np.minimum(i.astype(int), self.theta.size - 2)
            l0 = np.floor(l).astype(int)
            fi, fl = i - i0, l - l0
            for di, ci in ((0, 1 - fi), (1, fi)):
                for dl, cl in ((0, 1 - fl), (1, fl)):
                    k = (i0 + di) * self.n_phi + (l0 + dl) % self.n_phi
                    W += np.bincount(k, c * ci * cl, minlength=W.size).reshape(W.shape)
        # wide packets: density times cell area
        for j in np.flatnonzero(wide):
            d2 = (self.gx - m[j, 0]) ** 2 + (self.gy - m[j, 1]) ** 2
            W += w[j] / (2 * np.pi * v[j]) * np.exp(-d2 / (2 * v[j])) * self.area
        return W

    def embed(self, W):
        """Fourier coefficients F of W and of m_μ, both with shape (modes, n_theta)."""
        F = np.fft.rfft(W, axis=1)[:, :self.modes].T
        E = self.kernel @ np.stack([F.real, F.imag], axis=-1)
        return F, E[..., 0] + 1j * E[..., 1]

    def field(self, E):
        """m_μ on the output grid, shape (n_theta_out, n_phi_out)."""
        return self.n_phi_out * np.fft.irfft(E[:, ::self.step], n=self.n_phi_out, axis=0).T

    def mmd(self, A, B):
        """‖m_μ − m_ν‖ in the RKHS of the kernel, A and B from `embed`."""
        q = np.sum(np.conj(A[0] - B[0]) * (A[1] - B[1]), axis=1).real
        return float(np.sqrt(max(q[0] + 2 * q[1:].sum(), 0.0)))

    def points(self):
        """Output grid as points in R³, shape (n_theta_out · n_phi_out, 3)."""
        th, ph = np.meshgrid(self.theta[::self.step],
                             2 * np.pi * np.arange(self.n_phi_out) / self.n_phi_out, indexing="ij")
        return np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1).reshape(-1, 3)


class Case:
    """One parameter set. D = 0 is the model from model/planar.py (packets of width 0)."""

    def __init__(self, k, omega, lam, D, v0, sign, x0):
        self.drift = LinearDriftResetGenerator2D.spiral(k, omega, lam, x0, sign)
        self.g = (PlanarDiffusionResetGenerator(k, omega, lam, D, x0, sign, v0) if D > 0 else None)
        self.k, self.omega, self.lam, self.D, self.v0, self.sign = k, omega, lam, D, v0, sign
        self.x0 = np.asarray(x0, dtype=float)

    def packets(self, u):
        """Centers and variances of the reset packet after the running time u, shape (n,)."""
        m = self.drift.flow(np.tile(self.x0, (u.size, 1)), u)
        return m, np.zeros(u.size) if self.g is None else self.g.variance(self.v0, u)

    def source(self, t0, t1, h, order=6):
        """Nodes for ∫_{t0}^{t1} λ e^{−λu} P_u N(x0, v0 I) du.

        On every sub-interval the packet moves on S² by at most half the width of
        packet or kernel; the smoothing makes a refinement at u = 0 unnecessary.
        """
        edges, u = [t0], t0
        while u < t1:
            (m,), (v,) = self.packets(np.array([u]))
            r = np.hypot(*m)
            c = 2 / (1 + r ** 2)
            speed = np.hypot(self.k, self.omega) * r * c
            u += min(0.25 / self.k, 0.5 / self.lam, 0.5 * max(np.sqrt(v) * c, h) / max(speed, 1e-300))
            edges.append(min(u, t1))
        z, q = np.polynomial.legendre.leggauss(order)
        edges = np.array(edges)
        half = 0.5 * np.diff(edges)[:, None]
        u = (0.5 * (edges[1:] + edges[:-1])[:, None] + half * z).ravel()
        return (*self.packets(u), (half * q).ravel() * self.lam * np.exp(-self.lam * u))

    def frames(self, emb, ts):
        """m_t for all times and finally m_∞, plus key figures and the mass error."""
        S, Ws = np.zeros((emb.theta.size, emb.n_phi)), []
        for k, t in enumerate(ts):
            if k:
                S = S + emb.masses(*self.source(ts[k - 1], t, emb.h))
            Ws.append(S + emb.masses(*self.packets(np.array([t])), np.array([np.exp(-self.lam * t)])))
        Ws.append(S + emb.masses(*self.source(ts[-1], ts[-1] + 30 / self.lam, emb.h)))
        mass_err = max(abs(W.sum() - 1) for W in Ws)
        parts = [emb.embed(W) for W in Ws]
        fields = np.array([emb.field(E) for _, E in parts])
        stats = [dict(t=None if k == len(ts) else float(ts[k]), max=float(f.max()),
                      mmd=emb.mmd(p, parts[-1]),
                      kept=0.0 if k == len(ts) else float(np.exp(-self.lam * ts[k])))
                 for k, (f, p) in enumerate(zip(fields, parts))]
        return fields, stats, mass_err

    def simulator(self, seed):
        return (PlanarPDMPSimulator(self.drift, seed=seed) if self.g is None
                else PlanarDiffusionSimulator(self.g, seed=seed))

    def reference(self, points, h, seed, n=20_000):
        """Independent computation of m_∞: direct kernel sum over atoms or simulated points."""
        if self.g is None:
            mu = stationary_quantile_comb(self.drift, 4000)
            x, w = mu.x, mu.w
        else:
            x = self.simulator(seed).ensemble_paths(self.x0, np.array([0.0, 12 / self.lam]), n)[:, -1]
            w = np.full(n, 1 / n)
        return gauss_embedding(points, to_riemann_sphere(x), w, h)


def angles_json(th, ph):
    """Angles as lists for JSON; NaN becomes null (gap in the line)."""
    clean = lambda a: [None if np.isnan(v) else round(float(v), 4) for v in a]
    return dict(th=clean(th), ph=clean(ph))


def sample_path(case, i, seed, t):
    """Path i in angles, with a gap at every reset (value at the reset step omitted)."""
    sim = case.simulator(seed)
    th, ph = to_angles(sim.path(i, case.x0, t))
    cut = np.searchsorted(t, sim.resets(i, t[-1]))
    th[cut[cut < t.size]] = np.nan
    return angles_json(th, ph)


_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>2D spiral with diffusion on the Riemann sphere</title>
<style>
 body {margin:0; height:100vh; display:flex; flex-direction:column; background:#fff;
       color:%(ink)s; font:14px system-ui, sans-serif}
 header {padding:12px 20px 0} h1 {font-size:18px; margin:0 0 4px}
 p {margin:0; color:%(ink2)s}
 .row {display:flex; flex-wrap:wrap; gap:8px 20px; align-items:center; padding:10px 20px 0}
 button {font:inherit; color:inherit; background:#fff; border:1px solid #ccc; border-radius:6px;
         padding:5px 12px; cursor:pointer}
 button[aria-pressed=true] {background:#e6f0fc; border-color:%(c1)s}
 #time {flex:1 1 240px; accent-color:%(c1)s} #play {width:92px}
 .stat {font-variant-numeric:tabular-nums; min-width:104px}
 #plot {flex:1; min-height:360px} #plot > div {height:100%%}
 footer {padding:0 20px 10px; color:%(ink2)s; font-size:12px}
</style></head><body>
<header><h1>2D spiral with diffusion and reset on the Riemann sphere</h1>
<p>k = %(k)g, ω = %(omega)g, λ = %(lam)g. Start at x<sub>0</sub>, relaxation towards μ<sub>∞</sub>.
<span id="note"></span></p></header>
<div class="row"><span>Diffusion</span><span id="diffs"></span>
<span>Drift</span><span id="signs"></span>
<span><button id="relief">Relief</button> <button id="track">Sample path</button></span></div>
<div class="row"><button id="play">▶ Start</button>
<input id="time" type="range" min="0" value="0" aria-label="Time">
<span class="stat" id="s-t"></span><span class="stat" id="s-mmd"></span>
<span class="stat" id="s-kept"></span><span class="stat" id="s-max"></span></div>
<div id="plot">%(plot)s</div>
<footer>Drag: rotate · Scroll/pinch: zoom · Arrow keys, +/−, 0: view · Space: start/pause ·
Color: kernel embedding m (Gaussian kernel, width h = %(h)g), normalized to max = 1 at each time; max m = 1 would mean all
mass in one point. MMD = distance to μ<sub>∞</sub> in the RKHS of this kernel. The time slider resolves early times
more finely (t ∝ step²), the last step is t = ∞.</footer>
<script>
(function () {
const D = %(data)s;
const gd = document.getElementById('sphere'), $ = id => document.getElementById(id);
const nr = D.nth, nc = D.nph, nt = D.nt, cache = {};
let diff = D.first, sign = 0, i = nt - 1, relief = false, track = false;
let playing = false, busy = false, dirty = false, held = false;
function frames(key) {
  if (!cache[key]) cache[key] = Uint8Array.from(atob(D.cases[key].w), c => c.charCodeAt(0));
  return cache[key];
}
const num = (v, d) => (Math.abs(v) < 0.5 * 10 ** -d ? 0 : v).toFixed(d).replace('-', '−');
// color value 0…1 at (row, column), columns periodic
const at = (F, r, c) => F[(i * nr + r) * nc + (c >= nc ? c - nc : c)] / 255;
function level(F, th, ph) {
  const a = th / Math.PI * (nr - 1), r = Math.min(Math.floor(a), nr - 2), f = a - r;
  let b = ph / (2 * Math.PI); b = (b - Math.floor(b)) * nc;
  const c = Math.min(Math.floor(b), nc - 1), g = b - c;
  return (1 - f) * ((1 - g) * at(F, r, c) + g * at(F, r, c + 1))
       + f * ((1 - g) * at(F, r + 1, c) + g * at(F, r + 1, c + 1));
}
// line from angles, lifted onto the surface in relief mode
function line(F, L, lift, from, to) {
  const x = [], y = [], z = [];
  for (let j = from; j < to; j++) {
    const th = L.th[j], ph = L.ph[j];
    if (th === null || ph === null) { x.push(null); y.push(null); z.push(null); continue; }
    const R = lift + (relief ? D.height * level(F, th, ph) : 0);
    x.push(R * Math.sin(th) * Math.cos(ph)); y.push(R * Math.sin(th) * Math.sin(ph)); z.push(R * Math.cos(th));
  }
  return {x, y, z};
}
function surface(F) {
  const x = [], y = [], z = [], color = [];
  for (let r = 0; r < nr; r++) {
    const th = Math.PI * r / (nr - 1), X = [], Y = [], Z = [], C = [];
    for (let c = 0; c <= nc; c++) {
      const ph = 2 * Math.PI * c / nc, v = at(F, r, c), R = 1 + (relief ? D.height * v : 0);
      C.push(v); X.push(R * Math.sin(th) * Math.cos(ph)); Y.push(R * Math.sin(th) * Math.sin(ph));
      Z.push(R * Math.cos(th));
    }
    x.push(X); y.push(Y); z.push(Z); color.push(C);
  }
  return {x: [x], y: [y], z: [z], surfacecolor: [color]};
}
async function draw() {
  if (busy || held) { dirty = true; return; }
  busy = true; dirty = false;
  const key = diff + '-' + sign, F = frames(key), q = D.cases[key], s = q.stats[i], L = q.path;
  $('time').value = i;
  $('s-t').textContent = 't = ' + (s.t === null ? '∞' : num(s.t, 3));
  $('s-mmd').textContent = 'MMD(μₜ, μ∞) = ' + num(s.mmd, 3);
  $('s-kept').textContent = 'no reset yet: ' + num(100 * s.kept, 1) + ' %%';
  $('s-max').textContent = 'max m = ' + num(s.max, 3);
  $('note').textContent = q.note;
  const end = s.t === null ? L.th.length : Math.min(Math.floor(s.t / D.dt + 1e-6) + 1, L.th.length);
  let head = end - 1;
  while (head > 0 && L.th[head] === null) head--;
  const none = {x: [null], y: [null], z: [null]};
  const lines = [line(F, D.grid, 1.003, 0, D.grid.th.length),
                 line(F, D.orbits[sign], 1.005, 0, D.orbits[sign].th.length),
                 line(F, D.x0, 1.012, 0, 1),
                 track ? line(F, L, 1.009, 0, end) : none,
                 track ? line(F, L, 1.014, head, head + 1) : none];
  try {
    await Plotly.restyle(gd, surface(F), [0]);
    await Plotly.restyle(gd, {x: lines.map(l => l.x), y: lines.map(l => l.y), z: lines.map(l => l.z),
                              showlegend: [true, true, true, track, track]}, [1, 2, 3, 4, 5]);
  } finally { busy = false; }
  if (dirty) draw();
}
function play(on) {
  if (on && i >= nt - 1) i = 0;
  playing = on; $('play').textContent = on ? '❚❚ Pause' : '▶ Start';
  clearTimeout(tick.id);
  if (on) { draw(); tick.id = setTimeout(tick, 90); }
}
function tick() {
  if (!playing) return;
  if (!busy && !held) { if (i >= nt - 1) return play(false); i++; draw(); }
  clearTimeout(tick.id); tick.id = setTimeout(tick, 90);
}
function group(box, labels, get, set) {
  const mark = () => [...box.children].forEach((b, j) => b.setAttribute('aria-pressed', j === get()));
  labels.forEach((text, j) => {
    const b = document.createElement('button');
    b.textContent = text; b.style.marginRight = '6px';
    b.onclick = () => { set(j); mark(); draw(); };
    box.append(b);
  });
  mark();
}
function toggle(id, get, set) {
  const mark = () => $(id).setAttribute('aria-pressed', get());
  $(id).onclick = () => { set(!get()); mark(); draw(); };
  mark();
}
const view = () => Plotly.relayout(gd, {'scene.camera.eye': {...D.eyes[sign]}, 'scene.camera.up': {x: 0, y: 0, z: 1}});
group($('diffs'), D.diffs, () => diff, j => { diff = j; });
group($('signs'), D.signs, () => sign, j => { if (j !== sign) { sign = j; view(); } });
toggle('relief', () => relief, v => { relief = v; });
toggle('track', () => track, v => { track = v; });
$('time').max = nt - 1;
$('time').oninput = e => { play(false); i = +e.target.value; draw(); };
$('time').addEventListener('keydown', e => e.stopPropagation());
$('play').onclick = () => play(!playing);
document.addEventListener('keydown', e => {
  if (e.key === ' ' && e.target.tagName !== 'BUTTON') { e.preventDefault(); play(!playing); }
});
// key 0: view of the selected drift direction (before the general keyboard control)
window.addEventListener('keydown', e => {
  if (e.key === '0') { e.preventDefault(); e.stopPropagation(); view(); }
}, true);
// Do not redraw while rotating, otherwise the camera jumps.
gd.addEventListener('pointerdown', () => { held = true; }, true);
for (const ev of ['pointerup', 'pointercancel'])
  window.addEventListener(ev, () => setTimeout(() => { held = false; if (dirty) draw(); }, 50), true);
// Draw only once Plotly.newPlot has finished (counterpart in post_script).
if (window.sphereReady) draw(); else window.sphereStart = draw;
})();
</script></body></html>
"""


def figure(emb, eye):
    """Plotly figure with empty traces; colors and lines are set by the page script."""
    th = emb.theta[::emb.step]
    ph = 2 * np.pi * np.arange(emb.n_phi_out + 1) / emb.n_phi_out
    T, P = np.meshgrid(th, ph, indexing="ij")
    with np.errstate(divide="ignore"):
        r = np.where(T[:, 0] > 0, 1 / np.tan(T[:, 0] / 2), np.inf)
    text = [[("x = ∞" if np.isinf(a) else f"|x| = {a:.3g}, arg x = {np.degrees(b):.0f}°") for b in ph]
            for a in r]
    ticks = [0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1]
    z_lab = np.array([(a ** 2 - 1) / (a ** 2 + 1) for a in RADII])
    s_lab = np.sqrt(1 - z_lab ** 2)

    def curve(name, **kw):
        return go.Scatter3d(x=[None], y=[None], z=[None], name=name, hoverinfo="skip", **kw)

    fig = go.Figure([
        go.Surface(x=np.sin(T) * np.cos(P), y=np.sin(T) * np.sin(P), z=np.cos(T),
                   surfacecolor=np.zeros_like(T), cmin=0, cmax=1,
                   colorscale=[[v, to_hex(DENSITY(v))] for v in np.linspace(0, 1, 25)],
                   colorbar=dict(title=dict(text="m / max m", side="right"),
                                 tickvals=[v ** GAMMA for v in ticks],
                                 ticktext=[f"{v:g}" for v in ticks], len=0.6, thickness=14),
                   lighting=dict(ambient=0.75, diffuse=0.35, specular=0.05, roughness=0.9),
                   contours={a: dict(highlight=False) for a in "xyz"},
                   text=text, hovertemplate="%{text}<extra></extra>", name="kernel embedding"),
        curve("grid (|x|, arg x)", mode="lines", line=dict(color="#c8c8c8", width=2)),
        curve("path of x0 without noise (support for D = 0)", mode="lines", line=dict(color=INK, width=2)),
        curve("reset point x0", mode="markers",
              marker=dict(size=7, color=C1, line=dict(color="white", width=2))),
        curve("sample path", mode="lines", line=dict(color=C1, width=3)),
        curve("particle", mode="markers",
              marker=dict(size=6, color=C2, line=dict(color="white", width=2))),
        go.Scatter3d(x=[0, 0, *(1.06 * s_lab * np.cos(-0.6))], y=[0, 0, *(1.06 * s_lab * np.sin(-0.6))],
                     z=[1.45, -1.45, *(1.06 * z_lab)], mode="text",
                     text=["∞", "0", *[f"|x|={a:g}" for a in RADII]],
                     textfont=dict(size=[22, 22, *[11] * len(RADII)], color=INK),
                     hoverinfo="skip", showlegend=False),
    ])
    axis = dict(visible=False, range=[-1.5, 1.5])
    fig.update_layout(
        scene=dict(xaxis=axis, yaxis=axis, zaxis=axis, aspectmode="cube",
                   camera=dict(eye=eye, projection=dict(type="orthographic"))),
        legend=dict(x=0.01, y=0.98), uirevision="fixed", autosize=True,
        paper_bgcolor="white", font=dict(color=INK), margin=dict(l=0, r=0, t=0, b=0))
    return fig


def main(k=1.0, omega=3.0, lam=0.5, Ds=(0.005, 0.05), x0=(1.0, 0.0), seed=0, path_index=1,
         h=0.06, t_max=12.0, n_t=48, dt=0.01, n_workers=4,
         path="results/planar_diffusion_sphere_3d.html"):
    """HTML view for D = 0, all `Ds` and the quantum case, each for s = −1 and s = +1.

    Before writing, checks are run (RuntimeError on violation): total mass of every
    frame and m_∞ against an independent kernel sum (D = 0: quantile comb, D > 0: simulation).
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    emb = SphereEmbedding(h)
    ts = t_max * np.linspace(0.0, 1.0, n_t) ** 2
    params = [(0.0, 0.0), *((D, 0.0) for D in Ds), (k / 4, 0.25)]
    comma = lambda v: f"{v:g}"
    labels = [f"D = {comma(D)}" + (", v₀ = 1/4" if v0 else "") for D, v0 in params]
    keys = [(a, b) for a in range(len(params)) for b in range(2)]
    cases = [Case(k, omega, lam, *params[a], (-1, 1)[b], x0) for a, b in keys]

    # threads suffice: NumPy and SciPy release the GIL, the kernel table is shared
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        results = list(ex.map(lambda c: c.frames(emb, ts), cases))

    sub = np.arange(0, emb.theta[::emb.step].size * emb.n_phi_out, 7)
    points, t_path = emb.points()[sub], dt * np.arange(int(round(t_max / dt)) + 1)
    out = {}
    for (a, b), case, (fields, stats, mass_err) in zip(keys, cases, results):
        dev = np.abs(fields[-1].ravel()[sub] - case.reference(points, h, seed)).max()
        print(f"{labels[a]}, s={case.sign:+d}: |mass − 1| {mass_err:.0e}, "
              f"m_∞ against direct computation {dev:.1e}, MMD {stats[0]['mmd']:.3f} → {stats[-2]['mmd']:.1e}")
        for name, err, tol in (("mass", mass_err, 5e-3), ("m_∞", dev, 2e-2)):
            if not err <= tol:
                raise RuntimeError(f"check {name} ({labels[a]}, s={case.sign:+d}): {err:.1e} > {tol:.0e}")
        level = (fields.clip(min=0) / fields.max(axis=(1, 2), keepdims=True)) ** GAMMA
        if case.g is None:
            note = "Without diffusion: the measure lies on the spiral path, the width comes only from the kernel."
        elif case.v0 and case.sign < 0:
            note = ("Quantum case: μₜ is the Wigner function of the damped oscillator with "
                    "coherent reset.")
        elif case.sign < 0:
            note = "The diffusion broadens the measure around the spiral path."
        else:
            note = "The mass moves towards ∞, at the north pole the measure stays finite."
        out[f"{a}-{b}"] = dict(w=base64.b64encode(np.round(255 * level).astype(np.uint8).tobytes()).decode(),
                               stats=stats, note=note, path=sample_path(case, path_index, seed, t_path))

    # lines in angles: grid |x| = r and arg x = φ, spiral paths, reset point
    t, s, nan = np.linspace(0, 2 * np.pi, 181), np.linspace(0, np.pi, 91), [np.nan]
    th = [q for r in RADII for q in (np.full(t.size, 2 * np.arctan2(1.0, r)), nan)] + [s, nan] * 12
    ph = [q for _ in RADII for q in (t, nan)]
    ph += [q for p in np.radians(np.arange(0, 360, 30)) for q in (np.full(s.size, p), nan)]
    u = np.linspace(0.0, 8.0 / k, 1200)
    orbits = [angles_json(*to_angles(c.drift.flow(np.tile(c.x0, (u.size, 1)), u))) for c in cases[:2]]
    eyes = [dict(x=1.1, y=-1.6, z=z) for z in (-1.0, 1.0)]
    data = dict(nth=emb.theta[::emb.step].size, nph=emb.n_phi_out, nt=n_t + 1, dt=dt, height=0.35,
                first=len(Ds), diffs=labels, signs=["towards 0 (s = −1)", "towards ∞ (s = +1)"], eyes=eyes,
                grid=angles_json(np.concatenate(th), np.concatenate(ph)), orbits=orbits,
                x0=angles_json(*(np.atleast_1d(q) for q in to_angles(np.asarray(x0, dtype=float)))),
                cases=out)
    plot = figure(emb, eyes[0]).to_html(
        full_html=False, include_plotlyjs=True, div_id="sphere", default_height="100%",
        post_script=_KEYBOARD_JS
        + "\nwindow.sphereReady = true; if (window.sphereStart) window.sphereStart();",
        config=dict(scrollZoom=True, displaylogo=False, responsive=True))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(_PAGE % dict(plot=plot, data=json.dumps(data, allow_nan=False), k=k, omega=omega,
                              lam=lam, h=h, ink=INK, ink2=INK2, c1=C1))
    print(f"interactive view: {path} ({os.path.getsize(path) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
