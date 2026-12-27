# experiments/yosida_planar.py
"""Yosida-Approximation exp(−tH_ν) der 2D-Spirale mit Diffusion und Reset. Kriterien Z1–Z8.

  Z1  Masse und Positivität bis t = 60/λ.
  Z2  μ∞ aus einer Resolvente gegen den Gauß-Kamm; Mittel und Kovarianz; Ordnung in h.
  Z3  Fehler in ν gegen den exakten Gauß-Kamm: Ordnung 1, Yosida doppelt so groß wie Euler.
  Z4  E[z_t] und E|z_t|² mit den Raten νE/(ν + E), E = λ + k − iω bzw. λ + 2k.
  Z5  Totalvariation: δ_∞ gegen ein endliches Maß fällt genau mit νλ/(ν + λ).
  Z6  Ergodizität über die Resolvente: Abel-Mittel → μ∞ für ν → 0.
  Z7  μ∞ gegen die Simulation (PlanarDiffusionSimulator).
  Z8  Drift nach ∞ (sign = +1): Potenzgesetz P(|x| > r) ~ r^(−λ/k) und Masse bei ∞.

Die langen Rechnungen laufen parallel mit Fortschrittsbalken. Jedes Teilergebnis wird
sofort in data/yosida_planar/ gespeichert und beim nächsten Lauf wiederverwendet, auch
nach einem Abbruch. Geänderte Parameter oder ein geänderter Löser rechnen neu.

Ausführen (aus dem Projektwurzelverzeichnis):
    python experiments/yosida_planar.py          # benutzt vorhandene Teilergebnisse
    python experiments/yosida_planar.py --neu    # rechnet alles neu

Ausgabe: results/yosida_planar.png, results/yosida_planar_summary.txt
"""
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, wait
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from scipy.stats import ncx2

from dcflow.analysis import ergodicity as erg
from dcflow.model import planar_diffusion as pd_model
from dcflow.model.planar_diffusion import (
    GaussianComb, PlanarDiffusionResetGenerator, stationary_covariance_pd, stationary_mean_pd,
)
from dcflow.solvers import yosida_planar
from dcflow.solvers.planar_diffusion import GaussianCombSolver
from dcflow.solvers.trajectories import PlanarDiffusionSimulator
from dcflow.solvers.yosida_planar import PlanarYosidaSolver

C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2 = "#191919", "#666666"
REF = dict(color=INK, ls="--", lw=1.2)
BLUES = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#6aabf1", C1, "#0b2d57"])
DATA = Path("data/yosida_planar")


# -- Fortschritt, Teilergebnisse, Prozesse -------------------------------------------

class Progress:
    """Balken im Terminal. Ohne Terminal (Logdatei) eine Zeile je 10 %."""

    def __init__(self, total, width=40):
        self.total, self.width = max(total, 1), width
        self.tic, self.tty, self.step = time.perf_counter(), sys.stdout.isatty(), -1

    def show(self, done):
        f = min(done / self.total, 1.0)
        el = time.perf_counter() - self.tic
        n = int(f * self.width)
        rest = f", noch ca. {el * (1 - f) / f:.0f} s" if 0.02 < f < 1 else ""
        line = f"[{'█' * n}{'░' * (self.width - n)}] {100 * f:3.0f} %  {el:.0f} s{rest}"
        if self.tty:
            print(f"\r{line:<90}", end="\n" if f >= 1 else "", flush=True)
        elif int(10 * f) > self.step:
            self.step = int(10 * f)
            print(line, flush=True)


_CTX = None


def _init(counter, solver, start):
    global _CTX
    _CTX = counter, solver, start


def _run(kind, cols, times, nu):
    """Eine Teilrechnung im Arbeitsprozess, Form (len(times), n, len(cols))."""
    counter, solver, start = _CTX

    def tick():
        with counter.get_lock():
            counter.value += len(cols)

    if kind == "yosida":
        return solver.evolve_yosida(start[:, cols], times, nu, tick)
    return solver.evolve_euler(start[:, cols], times[0], round(nu * times[0]), tick)[None]


def _work(kind, cols, times, nu):
    """Zahl der Resolventenschritte mal Spalten."""
    steps = PlanarYosidaSolver.n_terms(nu, max(times)) if kind == "yosida" else round(nu * times[0])
    return steps * len(cols)


def run_jobs(solver, start, jobs, params, n_workers=None, fresh=False):
    """Alle Teilrechnungen (Name → (kind, cols, times, nu)), aus data/ oder parallel neu."""
    DATA.mkdir(parents=True, exist_ok=True)
    code = b"".join(Path(m.__file__).read_bytes() for m in (yosida_planar, pd_model))
    files = {name: DATA / (hashlib.sha256(json.dumps([params, job]).encode() + code).hexdigest()[:20]
                           + ".npy") for name, job in jobs.items()}
    res = {name: np.load(f) for name, f in files.items() if f.exists() and not fresh}
    todo = sorted((n for n in jobs if n not in res), key=lambda n: -_work(*jobs[n]))
    if res:
        print(f"{len(res)} von {len(jobs)} Teilergebnissen aus {DATA}/ geladen")
    if not todo:
        return res
    workers = min(n_workers or os.cpu_count() or 1, len(todo))
    print(f"{len(todo)} Teilrechnungen, {solver.n} komplexe Unbekannte, {workers} Prozesse")
    ctx = mp.get_context("spawn")
    counter = ctx.Value("q", 0)
    bar = Progress(sum(_work(*jobs[n]) for n in todo))
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=_init,
                             initargs=(counter, solver, start)) as pool:
        futures = {pool.submit(_run, *jobs[n]): n for n in todo}
        pending = set(futures)
        while pending:
            done, pending = wait(pending, timeout=0.25)
            for f in done:
                name = futures[f]
                res[name] = f.result()
                tmp = files[name].with_suffix(".tmp.npy")      # nie eine halbe Datei
                np.save(tmp, res[name])
                os.replace(tmp, files[name])
            if pending:
                bar.show(min(counter.value, bar.total - 1))
    bar.show(bar.total)
    return res


# -- Hilfen ----------------------------------------------------------------------------

def style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlabel(xlabel, fontsize=9, color=INK2)
    ax.set_ylabel(ylabel, fontsize=9, color=INK2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)


def slope(x, y):
    return np.polyfit(np.log(x), np.log(y), 1)[0]


def packet(x, v):
    return GaussianComb(np.array([x], dtype=float), np.array([v]), np.ones(1))


def draw_density(ax, s, u, x0, title, vmax=None):
    """Dichte als Farbkarte in x1, x2. Gibt die Obergrenze der Farbskala zurück."""
    step = max(1, s.J // 400)
    rho = s.density(u)[:, ::step]
    rho = np.vstack([rho, rho[:1]])
    th = 2 * np.pi * np.arange(s.n_theta + 1)[:, None] / s.n_theta
    vmax = float(rho.max()) if vmax is None else vmax
    ax.pcolormesh(s.r[::step] * np.cos(th), s.r[::step] * np.sin(th), np.clip(rho, 0, vmax), cmap=BLUES,
                  shading="gouraud", rasterized=True, norm=PowerNorm(0.5, 0, vmax))
    ax.plot(*x0, "o", ms=6, color=C2, mec="white", mew=1.2)
    style(ax, title, "x1", "x2")
    ax.grid(False)
    ax.set_aspect("equal")
    L = 1.6 * max(1.0, np.linalg.norm(x0))
    ax.set_xlim(-L, L)
    ax.set_ylim(-L, L)
    return vmax


def main(k=1.0, omega=3.0, lam=0.5, D=0.05, x0=(1.0, 0.0), v0=0.01, other=(-0.3, 0.4),
         J=1500, M=64, t=1.0, nus=(32, 128, 512, 2048), nus_low=(0.5, 2.0, 16.0),
         seed=0, n_workers=None, n_ens=20_000, t_ens=30.0, R_tail=1e6, J_tail=4000, fresh=False):
    os.makedirs("results", exist_ok=True)
    tic = time.perf_counter()
    g = PlanarDiffusionResetGenerator(k, omega, lam, D, x0, -1, v0)
    s, comb = PlanarYosidaSolver(g, J, M), GaussianCombSolver(g)
    # Drei Starts: Resetpaket, zweites Paket, δ_∞
    start = np.column_stack([s.source, s.project(packet(other, v0)), s.infinity()])
    t_long, ts = 60.0 / lam, [float(q) for q in np.linspace(0.0, 8.0, 9)]
    nus = np.array(nus, dtype=float)
    jobs = {"lang Yosida": ("yosida", [0, 1, 2], [t_long], 16.0),
            "lang Euler": ("euler", [0, 1, 2], [t_long], 16.0)}
    for nu in nus.tolist():
        jobs[f"Yosida {nu:g}"] = ("yosida", [0], [t], nu)
        jobs[f"Euler {nu:g}"] = ("euler", [0], [t], nu)
    for nu in nus_low:
        jobs[f"Kurve {nu:g}"] = ("yosida", [0, 1, 2], ts, float(nu))
    params = [k, omega, lam, D, list(map(float, x0)), v0, list(map(float, other)), J, M]
    res = run_jobs(s, start, jobs, params, n_workers, fresh)

    print("Referenzen (Gauß-Kamm), Simulation, Auswertung …", flush=True)
    w_inf, rho_inf = s.stationary(), comb.stationary()
    tv = s.total_variation
    m_inf, S = complex(*stationary_mean_pd(g)), stationary_covariance_pd(g)
    r2_inf = np.trace(S) + abs(m_inf) ** 2
    lines = [f"Parameter: k={k:g}, ω={omega:g}, λ={lam:g}, D={D:g}, x0={tuple(x0)}, v0={v0:g}, seed={seed}",
             f"Gitter: J={J} Ringe bis R={s.R:.3f} (h={s.R / J:.2e}), Moden |m| ≤ {M}, "
             f"{s.n} komplexe Unbekannte", ""]
    passed = {}

    def verdict(key, ok, text):
        passed[key] = bool(ok)
        lines.extend([f"    -> {'OK' if ok else 'AUFFÄLLIG'} ({text})", ""])

    # ---- Z1 Masse und Positivität -----------------------------------------------
    d_mass = max(np.abs(s.mass(U) - 1).max() for W in res.values() for U in W)
    neg = max(-np.minimum(s.cell_weights(U[:, c]), 0).sum()
              for W in res.values() for U in W for c in range(U.shape[1]))
    lines.append(f"[Z1] Alle Rechnungen, t ≤ {t_long:g}: max|M − 1| = {d_mass:.1e}, negative Masse ≤ {neg:.1e}")
    verdict("Z1", d_mass < 1e-8 and neg < 1e-6, "1e−8, 1e−6")

    # ---- Z2 Stationäres Maß -------------------------------------------------------
    e_tv = tv(w_inf - s.project(rho_inf))
    half = PlanarYosidaSolver(g, J // 2, M, s.R)
    order = np.log2(half.total_variation(half.stationary() - half.project(rho_inf)) / e_tv)
    z, z2, r2 = s.moments(w_inf)
    e_mom = max(abs(z - m_inf), abs(r2 - r2_inf),
                abs(z2 - (S[0, 0] - S[1, 1] + 2j * S[0, 1] + m_inf ** 2)))
    e_erg = max(tv(res[name][0][:, c] - w_inf) for name in ("lang Yosida", "lang Euler") for c in range(3))
    lines += [f"[Z2] μ∞ aus einer Resolvente gegen Gauß-Kamm ({rho_inf.w.size} Pakete): TV {e_tv:.1e}, "
              f"Ordnung in h {order:.2f}",
              f"    Mittel und zweite Momente gegen exakt: {e_mom:.1e}",
              f"    Alle drei Starts (auch δ_∞) bei t={t_long:g} gegen μ∞: TV {e_erg:.1e}"]
    verdict("Z2", e_tv < 1e-3 and abs(order - 2) < 0.2 and e_mom < 1e-3 and e_erg < 1e-8,
            "TV 1e−3, Ordnung 2 ± 0.2, Momente 1e−3, 1e−8")

    # ---- Z3 Fehler in ν --------------------------------------------------------------
    ref = s.project(comb.evolve(packet(x0, v0), t))
    err = {name: np.array([tv(res[f"{name} {nu:g}"][0][:, 0] - ref) for nu in nus])
           for name in ("Yosida", "Euler")}
    sl3 = {name: slope(nus[-2:], e[-2:]) for name, e in err.items()}
    ratio = err["Yosida"][-1] / err["Euler"][-1]
    lines.append(f"[Z3] TV gegen den exakten Gauß-Kamm bei t={t:g}")
    lines += [f"    ν={nu:6g}: Yosida {a:.2e}, Euler {b:.2e}"
              for nu, a, b in zip(nus, err["Yosida"], err["Euler"])]
    lines.append(f"    Steigung (letzte zwei ν): Yosida {sl3['Yosida']:.2f}, Euler {sl3['Euler']:.2f}; "
                 f"Yosida/Euler = {ratio:.3f}")
    verdict("Z3", max(abs(a + 1) for a in sl3.values()) < 0.1 and abs(ratio - 2) < 0.1,
            "Steigung −1 ± 0.1, Verhältnis 2 ± 0.1")

    # ---- Z4 Mittel und zweites Moment ----------------------------------------------------
    E1, E2, zb, tt = lam + k - 1j * omega, lam + 2 * k, complex(*other), np.array(ts)

    def rate(nu, E):
        return nu * E / (nu + E)

    def mean_exact(tq, r):
        return m_inf + (zb - m_inf) * np.exp(-r * tq)

    means, e4 = {}, 0.0
    lines.append("[Z4] Start im zweiten Paket, Rate νE/(ν+E): Realteil Dämpfung, −Imaginärteil Frequenz")
    for nu in nus_low:
        mom = [s.moments(U[:, 1]) for U in res[f"Kurve {nu:g}"]]
        means[nu] = np.array([q[0] for q in mom])
        r2_ex = r2_inf + (abs(zb) ** 2 + 2 * v0 - r2_inf) * np.exp(-rate(nu, E2) * tt)
        d = max(np.abs(means[nu] - mean_exact(tt, rate(nu, E1))).max(),
                np.abs(np.array([q[2] for q in mom]) - r2_ex).max())
        e4 = max(e4, d)
        lines.append(f"    ν={nu:4g}: Rate {rate(nu, E1).real:.4f} (H: {E1.real:g}), "
                     f"Frequenz {-rate(nu, E1).imag:.4f} (H: {omega:g}), max Abweichung {d:.1e}")
    verdict("Z4", e4 < 1e-3, "1e−3")

    # ---- Z5 Totalvariation --------------------------------------------------------------------
    tv5 = {nu: np.array([[tv(U[:, 2] - U[:, 0]), tv(U[:, 1] - U[:, 0])] for U in res[f"Kurve {nu:g}"]])
           for nu in nus_low}
    bound5 = {nu: 2 * np.exp(-rate(nu, lam) * tt) for nu in nus_low}
    e5 = max(np.abs(tv5[nu][:, 0] / bound5[nu] - 1).max() for nu in nus_low)
    ok5 = all(np.all(tv5[nu][:, 1] <= bound5[nu] * (1 + 1e-6)) for nu in nus_low)
    lines.append(f"[Z5] δ_∞ gegen Resetpaket: rel. Abweichung von 2e^(−νλt/(ν+λ)) {e5:.1e}; "
                 f"zwei endliche Starts darunter: {'ja' if ok5 else 'nein'}")
    verdict("Z5", e5 < 1e-6 and ok5, "1e−6")

    # ---- Z6 Abel-Mittel -------------------------------------------------------------------------
    nu6 = np.logspace(-4, 3, 22)
    abel = np.array([[tv(a[:, 0] - w_inf), tv(a[:, 2] - a[:, 0])]
                     for a in (s.resolvent(start, nu) for nu in nu6)])
    bound6 = 2 * nu6 / (nu6 + lam)
    sl6, e6 = slope(nu6[:4], abel[:4, 0]), np.abs(abel[:, 1] / bound6 - 1).max()
    lines.append(f"[Z6] Abel-Mittel → μ∞ für ν → 0: Steigung {sl6:.4f}; "
                 f"δ_∞ gegen Resetpaket, rel. Abweichung von 2ν/(ν+λ) {e6:.1e}")
    verdict("Z6", abs(sl6 - 1) < 0.01 and e6 < 1e-6 and np.all(abel[:, 0] <= bound6 * (1 + 1e-6)),
            "Steigung 1 ± 0.01, 1e−6, Schranke")

    # ---- Z7 Simulation -----------------------------------------------------------------------------
    X = PlanarDiffusionSimulator(g, seed, n_workers).ensemble_paths(
        g.reset_point, [0.0, t_ens], n_ens)[:, -1]
    rad = np.linalg.norm(X, axis=1)
    z7 = [erg.z_score(*erg.ensemble_mean(v), q)
          for v, q in ((X[:, 0], z.real), (X[:, 1], z.imag), (rad ** 2, r2))]
    F = np.cumsum(s.modes(w_inf)[0].real)
    for q in (0.1, 0.5, 0.9):
        i = np.searchsorted(F, q)
        z7.append((np.mean(rad <= s.edges[i + 1]) - F[i]) / np.sqrt(F[i] * (1 - F[i]) / n_ens))
    lines.append(f"[Z7] Simulation, N={n_ens}, t={t_ens:g}: z (x1, x2, |x|², P(|x|≤r) bei 10, 50, 90 %) = "
                 + ", ".join(f"{q:+.2f}" for q in z7))
    verdict("Z7", np.abs(z7).max() < 3, "|z| < 3")

    # ---- Z8 Ausläufer bei Drift nach ∞ ------------------------------------------------------------------
    gp = PlanarDiffusionResetGenerator(k, omega, lam, D, x0, 1, v0)
    # Weit außen überwiegt die Drift, das Verfahren ist dort erster Ordnung in der Ringbreite δ:
    # q_δ = (λ/k)(1 − δ(1 + λ/2k)), der Fehler von P(|x| > r) wächst also wie δ ln r.
    # Extrapolation in ln P aus J und 2J Ringen (jede zweite Kante gemeinsam) hebt das auf.
    # radial genügt m = 0
    sp, sp2 = (PlanarYosidaSolver(gp, n * J_tail, 0, R_tail, stretch=0.5) for n in (1, 2))
    # raw[j]: Masse jenseits edges[j], der letzte Eintrag ist v_∞
    raw, raw2 = (np.cumsum(q.stationary().real[::-1])[::-1] for q in (sp, sp2))
    raw2 = raw2[::2]
    tail = raw2 ** 2 / raw
    j8 = np.searchsorted(sp.edges, np.geomspace(10.0, R_tail / 10, 25))
    cp = GaussianCombSolver(gp).stationary()
    nc = np.sum(cp.m ** 2, axis=1) / cp.v

    def tail_exact(r):
        return float(cp.w @ ncx2.sf(r ** 2 / cp.v, 2, nc))

    ex8 = np.array([tail_exact(r) for r in sp.edges[j8]])
    inf_ex = tail_exact(R_tail)
    lines.append(f"[Z8] sign = +1, R={R_tail:g}: P(|x|>r) ~ r^(−q), exakt q = λ/k = {lam / k:g}, "
                 f"v_∞ = {inf_ex:.4e}")
    for label, v in ((f"J={J_tail}", raw), (f"J={2 * J_tail}", raw2), ("extrapoliert", tail)):
        q8, e8 = -slope(sp.edges[j8], v[j8]), np.abs(v[j8] / ex8 - 1).max()
        e_inf = abs(v[-1] / inf_ex - 1)
        lines.append(f"    {label:<13} q = {q8:.6f}, max rel. Fehler gegen Gauß-Kamm {e8:.1e}, "
                     f"v_∞ = {v[-1]:.4e} (rel. Fehler {e_inf:.1e})")
    # q8, e8, e_inf gehören jetzt zum extrapolierten Ergebnis
    verdict("Z8", abs(q8 * k / lam - 1) < 1e-3 and e8 < 5e-3 and e_inf < 5e-3,
            "extrapoliert: q rel. 1e−3, 5e−3, 5e−3")

    # ---- Abbildung -----------------------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 4, figsize=(20, 9.5), constrained_layout=True)
    fig.suptitle(f"Yosida-Approximation der 2D-Spirale  (k={k:g}, ω={omega:g}, λ={lam:g}, D={D:g}, v0={v0:g})",
                 fontsize=12, color=INK)
    vmax = draw_density(axes[0, 0], s, ref, x0, f"exp(−tH), t={t:g} (Gauß-Kamm)")
    draw_density(axes[0, 1], s, res[f"Yosida {nus[0]:g}"][0][:, 0], x0,
                 f"exp(−tH_ν), ν={nus[0]:g}, gleiche Farbskala", vmax)
    draw_density(axes[0, 2], s, w_inf, x0, "μ∞ aus einer Resolvente")

    ax = axes[0, 3]
    for nu, col in zip(nus_low, (C1, C2, C3)):
        ax.semilogy(tt, tv5[nu][:, 0], "o", color=col, ms=5, label=f"δ_∞ gegen Resetpaket, ν={nu:g}")
        ax.semilogy(tt, bound5[nu], **REF)
    ax.plot([], [], **REF, label="2e^(−νλt/(ν+λ))")
    style(ax, "(Z5) Kontraktion", "t", "Totalvariation")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1, 0]
    for (name, e), col in zip(err.items(), (C1, C2)):
        ax.loglog(nus, e, "o-", color=col, ms=5, lw=2, label=name)
    ax.loglog(nus, err["Yosida"][-1] * nus[-1] / nus, **REF, label="∝ 1/ν")
    style(ax, "(Z3) Fehler der Yosida-Approximation", "ν", "TV gegen exp(−tH)")
    ax.legend(fontsize=8, frameon=False)

    ax, tq = axes[1, 1], np.linspace(0, ts[-1], 400)
    ax.plot(tq, mean_exact(tq, E1).real, color=INK, lw=1.2, label="exp(−tH)")
    for nu, col in zip(nus_low, (C1, C2, C3)):
        ax.plot(tq, mean_exact(tq, rate(nu, E1)).real, color=col, lw=1.8)
        ax.plot(tt, means[nu].real, "o", color=col, ms=5, label=f"ν={nu:g} (Linie: exakt)")
    style(ax, "(Z4) Yosida ändert Dämpfung und Frequenz", "t", "E[x1]")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1, 2]
    ax.loglog(nu6, abel[:, 0], "o-", color=C1, ms=4, lw=1.5, label="‖ν(ν+H)⁻¹μ_0 − μ∞‖")
    ax.loglog(nu6, bound6, **REF, label="Schranke 2ν/(ν+λ)")
    style(ax, "(Z6) Ergodizität: Abel-Mittel für ν → 0", "ν", "Totalvariation")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1, 3]
    sel = sp.edges > 0.1
    ax.loglog(sp.edges[sel], tail[sel], color=C1, lw=2, label="Resolvente, extrapoliert")
    ax.loglog(sp.edges[j8], ex8, "o", color=C2, ms=4, label="Gauß-Kamm")
    ax.loglog(sp.edges[j8], ex8[0] * (sp.edges[j8] / sp.edges[j8[0]]) ** (-lam / k), **REF,
              label=f"r^(−λ/k), λ/k = {lam / k:g}")
    style(ax, "(Z8) Ausläufer von μ∞ bei Drift nach ∞", "r", "P(|x| > r)")
    ax.legend(fontsize=8, frameon=False)
    fig.savefig("results/yosida_planar.png", dpi=160)
    plt.close(fig)

    lines.append("Ergebnis: " + ", ".join(f"{key} {'OK' if ok else 'AUFFÄLLIG'}" for key, ok in passed.items()))
    lines.append(f"Laufzeit {time.perf_counter() - tic:.1f} s")
    text = "\n".join(lines)
    with open("results/yosida_planar_summary.txt", "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print("\n" + text)
    return passed


if __name__ == "__main__":
    # Exit-Code 1, wenn ein Kriterium auffällig ist (für CI)
    sys.exit(0 if all(main(fresh="--neu" in sys.argv[1:]).values()) else 1)
