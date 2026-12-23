# experiments/quantum_wigner_3d.py
"""Interaktive 3D-Ansicht der Wigner-Funktion W_t(x, y) des Quantenmodells.

Start im Resetzustand, ρ_0 = |φ0><φ0|, dann ρ_t = e^{Lt} ρ_0 → ρ∞. Dämpfung und Reset
machen aus dem reinen Zustand ein Gemisch, eine Wellenfunktion ψ_t gibt es für ρ_t
nicht. Die Wigner-Funktion bestimmt ρ_t vollständig; W < 0 ist nichtklassisch.

Ausgabe: results/quantum_wigner_3d.html (läuft offline, braucht plotly zum Erzeugen)
Ausführen: python experiments/quantum_wigner_3d.py (aus dem Projektwurzelverzeichnis)
"""
import base64
import json
import os

import numpy as np
import plotly.graph_objects as go

from dcflow.model.quantum import (
    QuantumResetGenerator, cat_state, coherent_state, density, fock_state,
)
from dcflow.solvers.lindblad import LindbladSolver
from dcflow.analysis import quantum as qa

from ergodicity_2d import _KEYBOARD_JS

C1, C2 = "#257de0", "#f47230"
INK, INK2 = "#191919", "#666666"
W_MAX = 2 / np.pi                 # |W| ≤ 2/π für jeden Zustand
Z_FLOOR = -0.95                   # Höhe der Karte unter der Fläche


def wigner_basis(N, x):
    """Wigner-Funktionen der hermiteschen Basis: W = Σ_{m≤n} Re ρ_mn·R + Im ρ_mn·I.

    W ist linear in ρ. Einmal berechnet, kostet jedes weitere ρ nur ein Matrixprodukt.
    """
    pairs, R, I = np.triu_indices(N), [], []
    for m, n in zip(*pairs):
        E = np.zeros((N, N), dtype=complex)
        E[m, n] = E[n, m] = 1.0
        R.append(qa.wigner(E, x, x).ravel())
        E[m, n], E[n, m] = 1j, -1j
        I.append(np.zeros(x.size ** 2) if m == n else qa.wigner(E, x, x).ravel())
    return pairs, np.array(R), np.array(I)


def wigner_frames(g, ts, x, basis):
    """W_t auf dem Gitter, Form (len(ts), n, n), und Kennzahlen je Zeit."""
    s, start = LindbladSolver(g), density(g.reset_state)
    (m, n), R, I = basis
    rhos = np.array([s.evolve(start, t) for t in ts])
    c = rhos[:, m, n]
    W = (c.real @ R + c.imag @ I).reshape(len(ts), x.size, x.size)
    h2 = (x[1] - x[0]) ** 2

    # Kontrollen: Basis gegen direkte Rechnung, Normierung, Ursprung, Schranke, Grenzwert
    mid, o = len(ts) // 3, x.size // 2
    errs = {
        "Basis": np.abs(W[mid] - qa.wigner(rhos[mid], x, x)).max(),
        "∫W − 1": np.abs(W.sum(axis=(1, 2)) * h2 - 1).max(),
        "W(0)": max(abs(W[i, o, o] - qa.wigner_origin(r)) for i, r in enumerate(rhos)),
        "|W| − 2/π": max(np.abs(W).max() - W_MAX, 0.0),
    }
    for (key, err), tol in zip(errs.items(), (1e-10, 1e-3, 1e-10, 1e-10)):
        if err > tol:
            raise RuntimeError(f"Kontrolle {key}: {err:.1e} > {tol:.0e}")
    rest = np.abs(W[-1] - qa.wigner(s.stationary(), x, x)).max()
    stats = [dict(t=float(t), min=float(w.min()), neg=float(np.clip(-w, 0, None).sum() * h2),
                  par=qa.parity(r)) for t, w, r in zip(ts, W, rhos)]
    return W, stats, errs, rest


_PAGE = """<!DOCTYPE html>
<html lang="de"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Wigner-Funktion W_t(x, y)</title>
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
<header><h1>Wigner-Funktion W<sub>t</sub>(x, y): gedämpfter Oszillator mit Reset</h1>
<p>k = %(k)g, ω = %(omega)g. Start im Resetzustand, Relaxation gegen W<sub>∞</sub>.
Blau: W &gt; 0, orange: W &lt; 0 (nichtklassisch).</p></header>
<div class="row"><span>Resetzustand</span><span id="states"></span>
<span>Resetrate</span><span id="rates"></span></div>
<div class="row"><button id="play">▶ Start</button>
<input id="time" type="range" min="0" value="0" aria-label="Zeit">
<span class="stat" id="s-t"></span><span class="stat" id="s-min"></span>
<span class="stat" id="s-neg"></span><span class="stat" id="s-par"></span></div>
<div id="plot">%(plot)s</div>
<footer>Ziehen: drehen · Scrollen/Pinch: zoomen · Pfeiltasten, +/−, 0: Ansicht ·
Leertaste: Start/Pause · Der Zeitregler löst frühe Zeiten feiner auf (t ∝ Schritt²).
Negativität = ∫ max(−W, 0) dx dy.</footer>
<script>
(function () {
const D =%(data)s;
const gd = document.getElementById('wigner'), $ = id => document.getElementById(id);
const n = D.n, nt = D.nt, cache = {};
let state = 0, rate = D.rates.length - 1, i = 0, playing = false, busy = false, dirty = false, held = false;
const floor = Array.from({length: n}, () => new Float32Array(n).fill(D.floor));
function frames(key) {
  if (!cache[key]) {
    const b = Uint8Array.from(atob(D.cases[key].w), c => c.charCodeAt(0));
    cache[key] = Float32Array.from(new Int16Array(b.buffer), v => v * D.scale);
  }
  return cache[key];
}
const num = (v, d) => (Math.abs(v) < 0.5 * 10 ** -d ? 0 : v).toFixed(d).replace('-', '−').replace('.', ',');
async function draw() {
  if (busy || held) { dirty = true; return; }
  busy = true; dirty = false;
  const key = state + '-' + rate, F = frames(key), s = D.cases[key].stats[i], Z = [];
  for (let r = 0; r < n; r++) Z.push(F.subarray((i * n + r) * n, (i * n + r + 1) * n));
  $('time').value = i;
  $('s-t').textContent = 't = ' + num(s.t, 3);
  $('s-min').textContent = 'min W = ' + num(s.min, 3);
  $('s-neg').textContent = 'Negativität = ' + num(s.neg, 3);
  $('s-par').textContent = '⟨Π⟩ = ' + num(s.par, 3);
  const path = D.paths[state];
  await Plotly.restyle(gd, {z: [Z, floor], surfacecolor: [Z, Z]}, [0, 1]);
  if (draw.path !== state) {
    draw.path = state;
    await Plotly.restyle(gd, {x: [path.x], y: [path.y], z: [path.x.map(v => v === null ? null : D.floor + 0.01)],
                              visible: path.x.length > 0}, [2]);
  }
  busy = false;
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
  labels.forEach((text, j) => {
    const b = document.createElement('button');
    b.textContent = text; b.style.marginRight = '6px';
    b.onclick = () => { set(j); mark(); draw(); };
    box.append(b);
  });
  const mark = () => [...box.children].forEach((b, j) => b.setAttribute('aria-pressed', j === get()));
  mark();
}
group($('states'), D.states, () => state, j => { state = j; i = 0; });
group($('rates'), D.rates.map(r => 'λ = ' + num(r, 1)), () => rate, j => { rate = j; });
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
// Erst zeichnen, wenn Plotly.newPlot fertig ist (Gegenstück im post_script).
if (window.wignerReady) draw(); else window.wignerStart = draw;
})();
</script></body></html>
"""


def figure(x, W0):
    """Plotly-Figur: Fläche W, Karte darunter, klassische Bahn auf der Karte."""
    scale = [[0, "#a8410c"], [0.25, C2], [0.5, "#f2f2f2"], [0.75, C1], [1, "#124a8c"]]
    color = dict(colorscale=scale, cmin=-W_MAX, cmax=W_MAX)
    mesh = dict(show=True, color="rgba(25,25,25,0.18)", width=1, start=x[0], end=x[-1],
                size=4 * (x[1] - x[0]), highlight=False)
    fig = go.Figure([
        go.Surface(x=x, y=x, z=W0, surfacecolor=W0, **color, name="W",
                   contours=dict(x=mesh, y=mesh, z=dict(highlight=False)),
                   colorbar=dict(title=dict(text="W", side="top"), len=0.6, thickness=14),
                   lighting=dict(ambient=0.65, diffuse=0.55, specular=0.15, roughness=0.6),
                   hovertemplate="x = %{x:.2f}<br>y = %{y:.2f}<br>W = %{z:.3f}<extra></extra>"),
        go.Surface(x=x, y=x, z=np.full_like(W0, Z_FLOOR), surfacecolor=W0, **color,
                   showscale=False, hoverinfo="skip", name="Karte",
                   contours=dict(x=dict(highlight=False), y=dict(highlight=False),
                                 z=dict(highlight=False)),
                   lighting=dict(ambient=1, diffuse=0, specular=0)),
        go.Scatter3d(x=[0], y=[0], z=[Z_FLOOR], mode="lines", line=dict(color=INK, width=3),
                     hoverinfo="skip", showlegend=True,
                     name="klassische Bahn α0 e^((−k+iω)t) ohne Reset"),
    ])
    axis = dict(showbackground=False, gridcolor="#e5e5e5", zerolinecolor="#cccccc",
                tickfont=dict(color=INK2), range=[x[0], x[-1]], showspikes=False)
    fig.update_layout(
        scene=dict(xaxis=dict(axis, title="x = Re z"), yaxis=dict(axis, title="y = Im z"),
                   zaxis=dict(axis, title="W", range=[Z_FLOOR, 0.7],
                              tickvals=[-0.6, -0.3, 0, 0.3, 0.6]),
                   aspectmode="manual", aspectratio=dict(x=1.2, y=1.2, z=0.95),
                   camera=dict(eye=dict(x=1.35, y=-1.45, z=0.75))),
        legend=dict(x=0.01, y=0.98), uirevision="fest", autosize=True,
        paper_bgcolor="white", font=dict(color=INK), margin=dict(l=0, r=0, t=0, b=0))
    return fig


def main(k=1.0, omega=3.0, lams=(0.5, 4.0), alpha0=1.0, alpha_cat=2.0, N=40,
         t_max=4.0, n_t=61, x_max=3.8, n_x=81, path="results/quantum_wigner_3d.html"):
    """HTML-Ansicht für drei Resetzustände und die Resetraten `lams` erzeugen.

    Die kritische Rate für den Fock-Reset ist λ = 2k; die Standardwerte liegen
    darunter und darüber.
    """
    if n_x % 2 == 0:
        raise ValueError("n_x muss ungerade sein (Gitterpunkt im Ursprung)")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    x = np.linspace(-x_max, x_max, n_x)
    ts = t_max * np.linspace(0.0, 1.0, n_t) ** 2          # früh fein: Dekohärenzrate 4k|α0|²
    states = [(f"Katze |α0| = {alpha_cat:g}", cat_state(alpha_cat, N), (alpha_cat, -alpha_cat)),
              ("Fock |1⟩", fock_state(1, N), ()),
              (f"kohärent α0 = {alpha0:g}", coherent_state(alpha0, N), (alpha0,))]
    basis = wigner_basis(N, x)

    cases, first = {}, None
    for a, (label, phi, _) in enumerate(states):
        for b, lam in enumerate(lams):
            W, stats, errs, rest = wigner_frames(
                QuantumResetGenerator(k, omega, lam, phi), ts, x, basis)
            first = W[0] if first is None else first
            q = np.round(W / W_MAX * 32767).astype("<i2")
            cases[f"{a}-{b}"] = dict(w=base64.b64encode(q.tobytes()).decode(), stats=stats)
            print(f"{label}, λ={lam:g}: min W {stats[0]['min']:+.3f} → {stats[-1]['min']:+.3f}, "
                  + ", ".join(f"{key} {e:.0e}" for key, e in errs.items())
                  + f", max|W_T − W∞| {rest:.0e}")

    u = np.linspace(0.0, 5.0 / k, 300)
    paths = []
    for _, _, points in states:
        z = [c * np.exp((-k + 1j * omega) * u) for c in points]
        # None trennt die Teilbahnen
        paths.append(dict(x=[v for p in z for v in (*np.round(p.real, 4).tolist(), None)],
                          y=[v for p in z for v in (*np.round(p.imag, 4).tolist(), None)]))
    data = dict(n=n_x, nt=n_t, scale=W_MAX / 32767, floor=Z_FLOOR, rates=list(lams),
                states=[s[0] for s in states], paths=paths, cases=cases)
    plot = figure(x, first).to_html(
        full_html=False, include_plotlyjs=True, div_id="wigner", default_height="100%",
        post_script=_KEYBOARD_JS
        + "\nwindow.wignerReady = true; if (window.wignerStart) window.wignerStart();",
        config=dict(scrollZoom=True, displaylogo=False, responsive=True))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(_PAGE % dict(plot=plot, data=json.dumps(data), k=k, omega=omega,
                              ink=INK, ink2=INK2, c1=C1))
    print(f"interaktive Ansicht: {path} ({os.path.getsize(path) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
