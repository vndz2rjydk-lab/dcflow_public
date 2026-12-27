# experiments/proton_wigner_3d.py
"""Interaktive 3D-Ansicht der Wigner-Funktion W_t(x, p) des Protons im Doppelminimum.

Start im Resetzustand, dann ρ_t = e^{Lt} ρ_0 → ρ∞: Tunneln zwischen den Mulden,
Dekohärenz durch Impulsstöße (γ), Reset (λ). Die Streifen bei x = 0 sind die Kohärenz
zwischen |L> und |R>; die klassische Mischung hat am Anfang keine.

W ist linear in ρ. Die HTML-Datei enthält deshalb nur die Wigner-Funktionen der
hermiteschen Basis und die Koeffizienten von ρ_t, der Browser bildet die Summe.

Ausgabe: results/proton_wigner_3d.html (läuft offline, braucht plotly zum Erzeugen)
Ausführen: python experiments/proton_wigner_3d.py (aus dem Projektwurzelverzeichnis)
"""
import base64
import json
import os

import numpy as np
import plotly.graph_objects as go
from scipy.linalg import expm

from dcflow.model.proton import HBAR, ProtonDoubleWell, ProtonResetGenerator, superposition
from dcflow.model.quantum import density
from dcflow.solvers.proton import ProtonSolver
from dcflow.analysis import proton as pa

from ergodicity_2d import _KEYBOARD_JS

C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2 = "#191919", "#666666"
W_MAX = 1 / np.pi                 # |W| ≤ 1/π für jeden Zustand (∫W dx dp = 1)
Z_FLOOR = -0.48                   # Höhe der Karte unter der Fläche
Z_TOP = 0.36
V_SCALE = 0.12                    # Höhe der Barriere V_b auf der Rückwand


def wigner_basis(well, p):
    """Wigner-Funktionen der reellen Basis hermitescher Matrizen, Form (N², n_p, n_x).

    Reihenfolge wie `coefficients`: erst Re ρ_mn für m ≤ n, dann Im ρ_mn für m < n.
    """
    N, out = well.energies.size, []
    for z, offset in ((1.0, 0), (1j, 1)):
        for m, n in zip(*np.triu_indices(N, offset)):
            E = np.zeros((N, N), dtype=complex)
            E[m, n], E[n, m] = z, np.conj(z)
            out.append(pa.position_wigner(E, well.psi, well.x, p))
    return np.array(out)


def coefficients(rhos):
    """Koeffizienten von ρ (…, N, N) in der Basis von `wigner_basis`, Form (…, N²)."""
    N = rhos.shape[-1]
    (a, b), (c, d) = np.triu_indices(N), np.triu_indices(N, 1)
    return np.concatenate([rhos[..., a, b].real, rhos[..., c, d].imag], axis=-1)


def path(g, dt, n_t):
    """ρ_t für t = 0, dt, …, (n_t − 1)dt mit Start im Resetzustand, Form (n_t, N, N)."""
    solver, start = ProtonSolver(g), density(g.reset_state)
    step, v = expm(solver.liouvillian() * dt), start.ravel()
    out = [v]
    for _ in range(n_t - 1):
        v = step @ v
        out.append(v)
    rhos = np.array(out).reshape(n_t, g.dim, g.dim)
    err = np.abs(rhos[-1] - solver.evolve(start, (n_t - 1) * dt)).max()
    if err > 1e-9:
        raise RuntimeError(f"Zeitschritte gegen ProtonSolver: {err:.1e}")
    return rhos


def all_paths(well, lam, gamma, phi, dt, n_t):
    """(ρ_t je Resetzustand [S, L, Mischung], Generator).

    Die Mischung ist der Mittelwert der Läufe mit Start und Reset in L bzw. R, denn die
    Gleichung ist linear im Paar (Zustand, Resetquelle).
    """
    left, right = well.localized_states()
    gens = [ProtonResetGenerator.from_well(well, lam, gamma, v)
            for v in (superposition(left, right, phi), left, right)]
    S, L, R = (path(g, dt, n_t) for g in gens)
    return [S, L, 0.5 * (L + R)], gens[0]


_PAGE = """<!DOCTYPE html>
<html lang="de"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Proton im Doppelminimum: Wigner-Funktion W_t(x, p)</title>
<style>
 body {margin:0; height:100vh; display:flex; flex-direction:column; background:#fff;
       color:%(ink)s; font:14px system-ui, sans-serif}
 header {padding:12px 20px 0} h1 {font-size:18px; margin:0 0 4px}
 p {margin:0; color:%(ink2)s}
 .row {display:flex; flex-wrap:wrap; gap:8px 20px; align-items:center; padding:10px 20px 0}
 button {font:inherit; color:inherit; background:#fff; border:1px solid #ccc; border-radius:6px;
         padding:5px 12px; margin-right:6px; cursor:pointer}
 button[aria-pressed=true] {background:#e6f0fc; border-color:%(c1)s}
 .track {flex:1 1 320px; min-width:240px}
 .track svg {display:block; width:100%%; height:52px; border-bottom:1px solid #ccc}
 .track input {display:block; width:100%%; margin:4px 0 0; accent-color:%(c1)s}
 .track .cap {display:flex; justify-content:space-between; color:%(ink2)s; font-size:12px}
 #play {width:92px; margin:0}
 .stat {font-variant-numeric:tabular-nums; min-width:112px}
 #plot {flex:1; min-height:360px} #plot > div {height:100%%}
 footer {padding:0 20px 10px; color:%(ink2)s; font-size:12px}
</style></head><body>
<header><h1>Proton im Doppelminimum: Wigner-Funktion W<sub>t</sub>(x, p)</h1>
<p>Barriere %(barrier)g meV, Mulden bei ±%(a)g Å, Tunnelperiode %(period).3f ps.
Blau: W &gt; 0, orange: W &lt; 0 (nichtklassisch).</p></header>
<div class="row"><span>Start und Reset in <span id="states"></span></span>
<span>Stöße <span id="gammas"></span></span><span>Reset <span id="lams"></span></span></div>
<div class="row"><button id="play">▶ Start</button>
<div class="track"><div class="cap"><span>P(Proton rechts) von 0 bis 1, gestrichelt: stationär</span>
<span id="tmax"></span></div>
<svg viewBox="0 0 1000 100" preserveAspectRatio="none" role="img" aria-label="P(Proton rechts) gegen Zeit">
<g fill="none" vector-effect="non-scaling-stroke">
<path id="inf" stroke="%(ink)s" stroke-dasharray="5 4" vector-effect="non-scaling-stroke"/>
<path id="curve" stroke="%(c1)s" stroke-width="2" vector-effect="non-scaling-stroke"/>
<path id="cursor" stroke="%(ink2)s" vector-effect="non-scaling-stroke"/></g></svg>
<input id="time" type="range" min="0" value="0" aria-label="Zeit"></div></div>
<div class="row"><span class="stat" id="s-t"></span><span class="stat" id="s-pr"></span>
<span class="stat" id="s-coh"></span><span class="stat" id="s-pur"></span>
<span class="stat" id="s-min"></span><span class="stat" id="s-neg"></span></div>
<div id="plot">%(plot)s</div>
<footer>Ziehen: drehen · Scrollen/Pinch: zoomen · Pfeiltasten, +/−, 0: Ansicht · Leertaste: Start/Pause.
Kohärenz = 2|ρ<sub>LR</sub>|, Negativität = ∫ max(−W, 0) dx dp. Randverteilungen und V(x) auf den
Rückwänden sind skaliert.</footer>
<script>
(function () {
const D = %(data)s;
const gd = document.getElementById('wigner'), $ = id => document.getElementById(id);
const {nx, np, nt, K} = D, size = nx * np;
let state = 0, gam = D.gamma0, lam = D.lam0, i = 0, playing = false, busy = false, dirty = false, held = false;
const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer;
const basis = new Int16Array(bytes(D.basis)), coef = {};
const floor = Array.from({length: np}, () => new Float32Array(nx).fill(D.floor));
const num = (v, d) => (Math.abs(v) < 0.5 * 10 ** -d ? 0 : v).toFixed(d).replace('-', '−').replace('.', ',');
const key = () => state + '-' + gam + '-' + lam;
function wigner(k) {
  const c = coef[k] || (coef[k] = new Float32Array(bytes(D.cases[k].c))), W = new Float32Array(size);
  for (let b = 0; b < K; b++) {
    const f = c[i * K + b] * D.scale;
    if (Math.abs(f) < 1e-10) continue;
    for (let j = 0, o = b * size; j < size; j++) W[j] += f * basis[o + j];
  }
  return W;
}
function curve() {
  const s = D.cases[key()], y = v => (100 * (1 - v)).toFixed(2);
  $('curve').setAttribute('d', 'M' + s.stats.map((q, j) => (1000 * j / (nt - 1)).toFixed(1) + ' ' + y(q.pr)).join('L'));
  $('inf').setAttribute('d', 'M0 ' + y(s.prInf) + 'H1000');
}
async function draw() {
  if (busy || held) { dirty = true; return; }
  busy = true; dirty = false;
  const k = key(), s = D.cases[k].stats[i], W = wigner(k), Z = [];
  const mx = new Array(nx).fill(0), mp = new Array(np).fill(0);
  for (let r = 0; r < np; r++) {
    Z.push(W.subarray(r * nx, (r + 1) * nx));
    for (let q = 0; q < nx; q++) { mx[q] += Z[r][q] * D.mx; mp[r] += Z[r][q] * D.mp; }
  }
  $('time').value = i;
  $('cursor').setAttribute('d', 'M' + 1000 * i / (nt - 1) + ' 0V100');
  $('s-t').textContent = 't = ' + num(i * D.dt, 3) + ' ps';
  $('s-pr').textContent = 'P(rechts) = ' + num(s.pr, 3);
  $('s-coh').textContent = 'Kohärenz = ' + num(s.coh, 3);
  $('s-pur').textContent = 'Reinheit = ' + num(s.pur, 3);
  $('s-min').textContent = 'min W = ' + num(s.min, 3);
  $('s-neg').textContent = 'Negativität = ' + num(s.neg, 3);
  try {
    await Plotly.restyle(gd, {z: [Z, floor], surfacecolor: [Z, Z]}, [0, 1]);
    await Plotly.restyle(gd, {z: [mx, mp]}, [2, 3]);
  } finally { busy = false; }
  if (dirty) draw();
}
function play(on) {
  if (on && i >= nt - 1) i = 0;
  playing = on; $('play').textContent = on ? '❚❚ Pause' : '▶ Start';
  clearTimeout(tick.id);
  if (on) { draw(); tick.id = setTimeout(tick, 70); }
}
function tick() {
  if (!playing) return;
  if (!busy && !held) { if (i >= nt - 1) return play(false); i++; draw(); }
  clearTimeout(tick.id); tick.id = setTimeout(tick, 70);
}
function group(box, labels, get, set) {
  const mark = () => [...box.children].forEach((b, j) => b.setAttribute('aria-pressed', j === get()));
  labels.forEach((text, j) => {
    const b = document.createElement('button');
    b.textContent = text;
    b.onclick = () => { set(j); mark(); curve(); draw(); };
    box.append(b);
  });
  mark();
}
group($('states'), D.states, () => state, j => { state = j; i = 0; });
group($('gammas'), D.gammas.map(r => 'γ/Δ = ' + String(r).replace('.', ',')), () => gam, j => { gam = j; });
group($('lams'), D.lams.map(r => 'λ/Δ = ' + String(r).replace('.', ',')), () => lam, j => { lam = j; });
$('tmax').textContent = 't bis ' + num((nt - 1) * D.dt, 2) + ' ps';
$('time').max = nt - 1;
$('time').oninput = e => { play(false); i = +e.target.value; draw(); };
$('time').addEventListener('keydown', e => e.stopPropagation());
$('play').onclick = () => play(!playing);
document.addEventListener('keydown', e => {
  if (e.key === ' ' && e.target.tagName !== 'BUTTON') { e.preventDefault(); play(!playing); }
});
// Während des Drehens nicht neu zeichnen, sonst springt die Kamera.
gd.addEventListener('pointerdown', () => { held = true; }, true);
for (const ev of ['pointerup', 'pointercancel'])
  window.addEventListener(ev, () => setTimeout(() => { held = false; if (dirty) draw(); }, 50), true);
curve();
// Erst zeichnen, wenn Plotly.newPlot fertig ist (Gegenstück im post_script).
if (window.wignerReady) draw(); else window.wignerStart = draw;
})();
</script></body></html>
"""


def figure(well, x, p, W0, mx, mp):
    """Plotly-Figur: Fläche W, Karte mit Separatrix, Randverteilungen und V(x) an den Wänden."""
    scale = [[0, "#a8410c"], [0.25, C2], [0.5, "#f2f2f2"], [0.75, C1], [1, "#124a8c"]]
    color = dict(colorscale=scale, cmin=-W_MAX, cmax=W_MAX)
    mesh = lambda g: dict(show=True, color="rgba(25,25,25,0.18)", width=1, start=g[0],
                          end=g[-1], size=4 * (g[1] - g[0]), highlight=False)
    off = dict(highlight=False)
    line = lambda xs, ps, zs, name, **kw: go.Scatter3d(
        x=xs, y=ps, z=zs, mode="lines", name=name, hoverinfo="skip", line=kw)
    V = well.potential(x) / well.barrier * V_SCALE
    V = np.where(V <= Z_TOP, V, np.nan)
    # Separatrix H(x, p) = V_b: trennt klassisch die Bahnen in einer Mulde von denen darüber
    u = np.linspace(-np.sqrt(2) * well.a, np.sqrt(2) * well.a, 401)
    q = np.sqrt(np.maximum(well.barrier - well.potential(u), 0) / well.kinetic)
    return go.Figure([
        go.Surface(x=x, y=p, z=W0, surfacecolor=W0, **color, name="W",
                   contours=dict(x=mesh(x), y=mesh(p), z=off),
                   colorbar=dict(title=dict(text="W", side="top"), len=0.6, thickness=14),
                   lighting=dict(ambient=0.65, diffuse=0.55, specular=0.15, roughness=0.6),
                   hovertemplate="x = %{x:.2f} Å<br>p/ħ = %{y:.1f} Å⁻¹<br>W = %{z:.3f}<extra></extra>"),
        go.Surface(x=x, y=p, z=np.full_like(W0, Z_FLOOR), surfacecolor=W0, **color,
                   showscale=False, hoverinfo="skip", name="Karte",
                   contours=dict(x=off, y=off, z=off),
                   lighting=dict(ambient=1, diffuse=0, specular=0)),
        line(x, np.full(x.size, p[-1]), W0.sum(axis=0) * mx, "Ortsdichte ∫W dp", color=C3, width=6),
        line(np.full(p.size, x[0]), p, W0.sum(axis=1) * mp, "Impulsdichte ∫W dx", color="#8e5bd0", width=6),
        line(x, np.full(x.size, p[-1]), V, "Potential V(x)", color=INK2, width=3),
        line(np.r_[u, u[::-1]], np.r_[q, -q[::-1]], np.full(2 * u.size, Z_FLOOR + 0.004),
             "klassische Separatrix H = V_b", color=INK, width=3),
    ], layout=_layout(x, p))


def _layout(x, p):
    axis = dict(showbackground=False, gridcolor="#e5e5e5", zerolinecolor="#cccccc",
                tickfont=dict(color=INK2), showspikes=False)
    return dict(
        scene=dict(xaxis=dict(axis, title="x [Å]", range=[x[0], x[-1]]),
                   yaxis=dict(axis, title="p/ħ [1/Å]", range=[p[0], p[-1]]),
                   zaxis=dict(axis, title="W", range=[Z_FLOOR, Z_TOP],
                              tickvals=[-0.3, -0.15, 0, 0.15, 0.3]),
                   aspectmode="manual", aspectratio=dict(x=1.2, y=1.3, z=0.95),
                   camera=dict(eye=dict(x=1.35, y=-1.45, z=0.75))),
        legend=dict(x=0.01, y=0.98), uirevision="fest", autosize=True,
        paper_bgcolor="white", font=dict(color=INK), margin=dict(l=0, r=0, t=0, b=0))


def main(barrier=250.0, a=0.35, n_levels=14, lams_rel=(0.1, 0.5), gammas_rel=(0.0, 0.2, 1.0),
         phi=np.pi / 2, t_max=20.0, n_t=121, p_max=25.0, n_p=81,
         out="results/proton_wigner_3d.html"):
    """HTML-Ansicht für die Resetzustände S, L, Mischung und alle Paare (γ, λ) erzeugen.

    Raten in Einheiten der Tunnelfrequenz Δ, `t_max` in 1/Δ.
    """
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    well = ProtonDoubleWell(barrier, a, n_levels=n_levels)
    delta = well.splitting / HBAR
    dt, p = t_max / (n_t - 1) / delta, np.linspace(-p_max, p_max, n_p)
    mid = well.x.size // 2
    sel = np.arange(mid - 80, mid + 81, 2)               # |x| ≤ 2a, jeder zweite Gitterpunkt
    x = well.x[sel]
    full = wigner_basis(well, p)                        # (K, n_p, n_x) auf dem ganzen Gitter
    B = full[:, :, sel].reshape(len(full), -1)
    b_max = np.abs(B).max()
    q = np.round(B / b_max * 32767).astype("<i2")
    cell = (x[1] - x[0]) * (p[1] - p[0])

    # Abschneidung: ungünstigster Fall (viele Stöße, seltener Reset) gegen N + 4 Niveaus
    big = ProtonDoubleWell(barrier, a, n_levels=n_levels + 4)
    ends = [pa.position_wigner(all_paths(w, min(lams_rel) * delta, max(gammas_rel) * delta,
                                         phi, dt, n_t)[0][0][-1], w.psi, w.x, p)
            for w in (well, big)]
    errs = {"Abschneidung": np.abs(ends[0] - ends[1]).max()}
    tols = {"Abschneidung": 5e-3, "Browser-Summe": 1e-4, "|W| − 1/π": 1e-6,   # float32-Koeffizienten
            "∫W − 1": 2e-2, "Ortsdichte": 5e-2}
    record = lambda name, err: errs.__setitem__(name, max(errs.get(name, 0.0), float(err)))

    names = ["Überlagerung" + (" (|L⟩ + i|R⟩)/√2" if np.isclose(phi, np.pi / 2) else ""),
             "links |L⟩", "Mischung L/R"]
    cases, first, peak = {}, None, [0.0, 0.0]
    for j, gam in enumerate(gammas_rel):
        for l, lam in enumerate(lams_rel):
            paths, g = all_paths(well, lam * delta, gam * delta, phi, dt, n_t)
            left, right = density(g.left), density(g.right)
            s = ProtonSolver(g)
            infs = [s.stationary(), s.stationary(left), s.stationary(0.5 * (left + right))]
            for k, (rhos, inf) in enumerate(zip(paths, infs)):
                c = coefficients(rhos).astype("<f4")
                W = c @ B
                first = W[0].reshape(n_p, -1) if first is None else first
                i = n_t // 3
                direct = pa.position_wigner(rhos[i], well.psi, well.x, p)
                record("Browser-Summe", np.abs(c[i] @ q * (b_max / 32767) - direct[:, sel].ravel()).max())
                record("|W| − 1/π", np.abs(W).max() - W_MAX)
                record("∫W − 1", np.abs(W.sum(axis=1) * cell - 1).max())
                dens = pa.position_density(rhos[i], well.psi)[sel]
                mx = W.reshape(n_t, n_p, -1).sum(axis=1) * (p[1] - p[0])
                mp = W.reshape(n_t, n_p, -1).sum(axis=2) * (x[1] - x[0])
                record("Ortsdichte", np.abs(mx[i] - dens).max() / dens.max())
                peak = [max(peak[0], mx.max()), max(peak[1], mp.max())]
                pr = np.einsum("mn,tnm->t", g.operators[0], rhos).real
                coh = 2 * np.abs(np.einsum("m,tmn,n->t", g.left.conj(), rhos, g.right))
                pur = np.einsum("tmn,tnm->t", rhos, rhos).real
                neg = np.maximum(-W, 0).sum(axis=1) * cell
                cases[f"{k}-{j}-{l}"] = dict(
                    c=base64.b64encode(c.tobytes()).decode(),
                    prInf=round(float(np.trace(g.operators[0] @ inf).real), 5),
                    stats=[dict(pr=round(float(v[0]), 5), coh=round(float(v[1]), 5),
                                pur=round(float(v[2]), 5), min=round(float(v[3]), 5),
                                neg=round(float(v[4]), 5))
                           for v in zip(pr, coh, pur, W.min(axis=1), neg)])
                print(f"{names[k]}, γ/Δ={gam:g}, λ/Δ={lam:g}: P_R {pr[0]:.3f} → {pr[-1]:.3f}, "
                      f"Negativität {neg[0]:.3f} → {neg[-1]:.3f}")
    print("Kontrollen: " + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()))
    bad = [k for k, v in errs.items() if v > tols[k]]
    if bad:
        raise RuntimeError("Kontrolle verletzt: " + ", ".join(bad))

    # gemeinsame Skalierung je Wand, damit die Höhen zwischen den Fällen vergleichbar sind
    mx, mp = 0.33 * (p[1] - p[0]) / peak[0], 0.33 * (x[1] - x[0]) / peak[1]
    data = dict(nx=x.size, np=n_p, nt=n_t, K=len(B), dt=dt, scale=b_max / 32767, floor=Z_FLOOR,
                mx=mx, mp=mp, states=names, gammas=list(gammas_rel), lams=list(lams_rel),
                gamma0=min(1, len(gammas_rel) - 1), lam0=0,
                basis=base64.b64encode(q.tobytes()).decode(), cases=cases)
    plot = figure(well, x, p, first, mx, mp).to_html(
        full_html=False, include_plotlyjs=True, div_id="wigner", default_height="100%",
        post_script=_KEYBOARD_JS
        + "\nwindow.wignerReady = true; if (window.wignerStart) window.wignerStart();",
        config=dict(scrollZoom=True, displaylogo=False, responsive=True))
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(_PAGE % dict(plot=plot, data=json.dumps(data), barrier=barrier, a=a,
                              period=2 * np.pi / delta, ink=INK, ink2=INK2, c1=C1))
    print(f"interaktive Ansicht: {out} ({os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
